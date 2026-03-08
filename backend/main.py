"""
Future Health Trajectory — FastAPI backend.
Endpoints: health check, prognosis-only, full pipeline (photo + form → Path A/B images + prognosis).
"""
import base64
from typing import Any, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.prognosis import compute_prognosis
from backend.image_pipeline import generate_future_images
from backend.env import (
    HealthState,
    Action,
    CarbBucket,
    StepsBucket,
    aggressive_action,
    default_action,
    optimize,
    risk_from_state,
    rollout,
)
from backend.whoop import whoop_recovery_to_state_fields, whoop_recoveries_to_rolling_avg, whoop_parse_csv
from backend.schemas import (
    Condition,
    Ethnicity,
    HealthInput,
    PrognosisResult,
    Sex,
    TrajectoryActionPoint,
    TrajectoryOptimizeRequest,
    TrajectoryOptimizeResponse,
    TrajectoryStatePoint,
)

app = FastAPI(
    title="Future Health Trajectory API",
    description="Multimodal demo: photo + health inputs → future self images (Path A / Path B) + prognosis.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


def _safe_sex(s: str) -> Sex:
    try:
        return Sex(s.lower().strip())
    except ValueError:
        return Sex.OTHER

def _safe_ethnicity(s: str) -> Ethnicity:
    try:
        return Ethnicity(s.lower().strip())
    except ValueError:
        return Ethnicity.OTHER

def _safe_condition(s: str) -> Condition:
    try:
        return Condition(s.lower().strip())
    except ValueError:
        return Condition.OBESITY_METABOLIC


@app.post("/prognosis", response_model=PrognosisResult)
def prognosis(
    age: int = Form(..., ge=18, le=100),
    sex: str = Form(...),
    bmi: float = Form(..., ge=14.0, le=60.0),
    ethnicity: str = Form(default="other"),
    condition: str = Form(default="obesity_metabolic"),
    years_ahead: int = Form(default=5, ge=1, le=20),
):
    """Compute prognosis and visual-delta params from health inputs only."""
    inp = HealthInput(
        age=age,
        sex=_safe_sex(sex),
        bmi=bmi,
        ethnicity=_safe_ethnicity(ethnicity),
        condition=_safe_condition(condition),
        years_ahead=years_ahead,
    )
    return compute_prognosis(inp)


def _parse_form(
    age: int,
    sex: str,
    bmi: float,
    ethnicity: str,
    condition: str,
    years_ahead: int,
) -> HealthInput:
    return HealthInput(
        age=age,
        sex=_safe_sex(sex),
        bmi=bmi,
        ethnicity=_safe_ethnicity(ethnicity),
        condition=_safe_condition(condition),
        years_ahead=years_ahead,
    )


@app.post("/trajectory")
async def trajectory(
    age: int = Form(..., ge=18, le=100),
    sex: str = Form(...),
    bmi: float = Form(..., ge=14.0, le=60.0),
    ethnicity: str = Form(default="other"),
    condition: str = Form(default="obesity_metabolic"),
    years_ahead: int = Form(default=5, ge=1, le=20),
    photo: Optional[UploadFile] = File(None),
    use_mock: Optional[str] = Form(None),  # "true" to force mock images
):
    """
    Full pipeline: health form + optional photo → prognosis + Path A and Path B images.
    Returns JSON with base64-encoded images and prognosis.
    """
    inp = _parse_form(age, sex, bmi, ethnicity, condition, years_ahead)
    prognosis_result = compute_prognosis(inp)

    image_bytes: Optional[bytes] = None
    if photo and photo.filename:
        image_bytes = await photo.read()

    force_mock = use_mock and use_mock.lower() in ("true", "1", "yes")
    img_a, img_b, source_a, source_b = generate_future_images(image_bytes, prognosis_result, use_mock=force_mock)

    return {
        "prognosis": prognosis_result.model_dump(),
        "image_path_a_base64": base64.b64encode(img_a).decode("utf-8"),
        "image_path_b_base64": base64.b64encode(img_b).decode("utf-8"),
        "image_source_a": source_a,
        "image_source_b": source_b,
    }


@app.get("/trajectory/image/a")
def get_placeholder_a():
    """Return placeholder Path A image (for demo/backup)."""
    img_a, _, _, _ = generate_future_images(None, _dummy_prognosis(), use_mock=True)
    return Response(content=img_a, media_type="image/png")


@app.get("/trajectory/image/b")
def get_placeholder_b():
    """Return placeholder Path B image (for demo/backup)."""
    _, img_b, _, _ = generate_future_images(None, _dummy_prognosis(), use_mock=True)
    return Response(content=img_b, media_type="image/png")


def _dummy_prognosis() -> PrognosisResult:
    from backend.schemas import VisualDelta
    return PrognosisResult(
        risk_score_path_a=0.6,
        risk_score_path_b=0.3,
        summary_path_a="Path A: no change.",
        summary_path_b="Path B: with intervention.",
        visual_delta=VisualDelta(),
        citations=[],
        intervention_description="",
    )


def _state_to_point(state: HealthState, week: int) -> TrajectoryStatePoint:
    return TrajectoryStatePoint(
        week=week,
        bmi=round(state.bmi, 2),
        resting_hr=round(state.resting_hr, 1),
        hrv_ms=round(state.hrv_ms, 1),
        risk=round(risk_from_state(state), 4),
    )


def _intervention_description(intervention_key: str) -> str:
    """Human-readable description for demo explainability (integration guide)."""
    descriptions = {
        "low_carb+low_steps": "Reduce carbs and add light walking; small sustainable changes.",
        "low_carb+mid_steps": "Lower carb intake with moderate daily steps (e.g. 5–10k).",
        "low_carb+high_steps": "Low carb with high activity; strongest impact on weight and heart health.",
        "mid_carb+low_steps": "Keep moderate carbs with light activity; maintenance level.",
        "mid_carb+mid_steps": "Balanced diet and moderate steps; steady improvement.",
        "mid_carb+high_steps": "Moderate carbs with high steps; good balance of adherence and results.",
        "high_carb+low_steps": "Higher carbs with little activity; risk may drift up.",
        "high_carb+mid_steps": "Higher carbs with moderate steps; some offset from activity.",
        "high_carb+high_steps": "Higher carbs but high activity; activity helps offset diet.",
    }
    return descriptions.get(intervention_key, intervention_key.replace("_", " ").replace("+", " + "))


@app.post("/trajectory/optimize", response_model=TrajectoryOptimizeResponse)
def trajectory_optimize(body: TrajectoryOptimizeRequest):
    """
    Receding-horizon trajectory optimization: given current state, returns
    current trajectory (baseline policy) and alternative trajectory (optimized),
    plus recommended actions for the next 1-2 weeks.
    """
    state = HealthState(
        bmi=body.bmi,
        resting_hr=body.resting_hr,
        hrv_ms=body.hrv_ms,
        age=body.age,
        sex=body.sex,
        ethnicity=body.ethnicity,
    )
    horizon = body.horizon_weeks

    # Baseline action sequence for "current trajectory"
    if body.baseline_actions:
        baseline = [
            Action(carb=CarbBucket(p.carb), steps=StepsBucket(p.steps))
            for p in body.baseline_actions
        ]
        # Pad to horizon if shorter
        while len(baseline) < horizon:
            baseline.append(default_action())
        baseline = baseline[:horizon]
    else:
        baseline = [default_action()] * horizon

    current_traj = rollout(state, baseline)
    current_points = [_state_to_point(s, w) for w, s in enumerate(current_traj)]

    best_actions, alternative_traj = optimize(
        state, horizon, n_samples=body.n_samples, gamma=body.gamma
    )
    alternative_points = [_state_to_point(s, w) for w, s in enumerate(alternative_traj)]

    # Aggressive trajectory: fixed max intervention every week (guide §6)
    aggressive_baseline = [aggressive_action()] * horizon
    aggressive_traj = rollout(state, aggressive_baseline)
    aggressive_points = [_state_to_point(s, w) for w, s in enumerate(aggressive_traj)]

    recommended = [
        TrajectoryActionPoint(carb=int(a.carb), steps=int(a.steps))
        for a in best_actions[:2]
    ]
    if len(best_actions) < 2:
        recommended = [
            TrajectoryActionPoint(carb=int(a.carb), steps=int(a.steps))
            for a in best_actions
        ]

    # Recommendation extraction from moderate (optimized) trajectory (guide §6)
    carb_names = ["low_carb", "mid_carb", "high_carb"]
    steps_names = ["low_steps", "mid_steps", "high_steps"]
    action_counts: dict[str, int] = {}
    for a in best_actions:
        key = f"{carb_names[int(a.carb)]}+{steps_names[int(a.steps)]}"
        action_counts[key] = action_counts.get(key, 0) + 1
    sorted_actions = sorted(action_counts.items(), key=lambda x: -x[1])
    recommendations = []
    for i, (intervention, count) in enumerate(sorted_actions[:5]):
        priority = "high" if count > horizon // 2 else "medium" if count > horizon // 4 else "low"
        pct = round(100.0 * count / horizon, 1) if horizon else 0.0
        recommendations.append({
            "intervention": intervention,
            "frequency": count,
            "percentage": pct,
            "priority": priority,
            "description": _intervention_description(intervention),
        })

    risk_start = current_points[0].risk if current_points else risk_cur
    risk_reduction_moderate = (risk_start - alternative_points[-1].risk) / risk_start * 100 if risk_start > 0 and alternative_points else None
    risk_reduction_aggressive = (risk_start - aggressive_points[-1].risk) / risk_start * 100 if risk_start > 0 and aggressive_points else None

    return TrajectoryOptimizeResponse(
        current_trajectory=current_points,
        alternative_trajectory=alternative_points,
        recommended_actions=recommended,
        risk_at_end_current=current_points[-1].risk if current_points else 0.0,
        risk_at_end_alternative=alternative_points[-1].risk if alternative_points else 0.0,
        risk_at_start=risk_start,
        risk_reduction_moderate_pct=round(risk_reduction_moderate, 1) if risk_reduction_moderate is not None else None,
        risk_reduction_aggressive_pct=round(risk_reduction_aggressive, 1) if risk_reduction_aggressive is not None else None,
        aggressive_trajectory=aggressive_points,
        risk_at_end_aggressive=aggressive_points[-1].risk if aggressive_points else None,
        recommendations=recommendations,
    )


@app.post("/whoop/parse")
def whoop_parse(body: Any):
    """
    Parse WHOOP Recovery JSON (single object or array of objects).
    Returns resting_hr and hrv_ms for use in Trajectory optimizer state.
    """
    if isinstance(body, list):
        result = whoop_recoveries_to_rolling_avg(body)
    else:
        result = whoop_recovery_to_state_fields(body)
    return result


@app.post("/whoop/parse-csv")
async def whoop_parse_csv_upload(file: UploadFile = File(...)):
    """
    Parse WHOOP physiological_cycles.csv upload. Returns resting_hr and hrv_ms
    (average over last 7 rows) for use in Trajectory optimizer state.
    """
    content = await file.read()
    return whoop_parse_csv(content)
