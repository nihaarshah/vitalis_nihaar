"""
Prognosis module: maps health inputs to risk trajectory and visual-delta params.
Science-backed, rule-based for interpretability and citations.
Focus: obesity/metabolic syndrome (MVP condition).
"""
from backend.schemas import (
    Condition,
    Ethnicity,
    HealthInput,
    PrognosisResult,
    Sex,
    VisualDelta,
)

# Ethnicity-adjusted relative risk multipliers from literature
# (simplified for demo; refs: NHANES, UK Biobank, ethnicity-adjusted CVD/Diabetes cohorts)
ETHNICITY_RISK_MULTIPLIER = {
    Ethnicity.WHITE: 1.0,
    Ethnicity.BLACK: 1.15,
    Ethnicity.SOUTH_ASIAN: 1.4,
    Ethnicity.EAST_ASIAN: 1.1,
    Ethnicity.HISPANIC_LATINO: 1.2,
    Ethnicity.OTHER: 1.1,
}


def _base_risk_bmi_age(bmi: float, age: int, sex: Sex) -> float:
    """
    Simple base risk from BMI and age.
    Ref: Framingham-style risk functions; WHO BMI categories.
    """
    # Normalized BMI component (e.g. >25 = overweight, >30 = obese)
    if bmi < 18.5:
        bmi_risk = 0.3
    elif bmi < 25:
        bmi_risk = 0.2
    elif bmi < 30:
        bmi_risk = 0.5
    else:
        bmi_risk = 0.85
    age_risk = min(1.0, 0.2 + (age - 30) * 0.015) if age >= 30 else 0.2
    return min(1.0, 0.4 * bmi_risk + 0.6 * age_risk)


def _bmi_trajectory_no_change(bmi: float, years: int, condition: Condition) -> float:
    """
    Expected BMI change if no intervention (weight creep).
    Ref: Look AHEAD, longitudinal cohort studies (average ~0.3–0.5 kg/m²/year in at-risk).
    """
    annual_delta = 0.0
    if condition in (Condition.OBESITY_METABOLIC, Condition.DIABETES):
        annual_delta = 0.4
    elif condition == Condition.HEART_DISEASE:
        annual_delta = 0.25
    return bmi + annual_delta * years


def _bmi_trajectory_with_intervention(bmi: float, years: int, condition: Condition) -> float:
    """
    Expected BMI with intervention (e.g. −5% weight, +150 min/week activity).
    Ref: Look AHEAD (lifestyle intervention ~−5–10% weight at 1 year); DPP.
    """
    if condition == Condition.NONE:
        return bmi - 0.2 * years  # slight improvement
    # e.g. −5% weight in year 1, then modest maintenance
    reduction_first_year = bmi * 0.05
    maintenance_per_year = 0.1
    total_reduction = reduction_first_year + maintenance_per_year * (years - 1) if years >= 1 else 0
    return max(18.5, bmi - total_reduction)


def compute_prognosis(inp: HealthInput) -> PrognosisResult:
    """
    Compute risk and visual-delta params for Path A (no change) and Path B (intervention).
    """
    mult = ETHNICITY_RISK_MULTIPLIER.get(inp.ethnicity, 1.1)
    base = _base_risk_bmi_age(inp.bmi, inp.age, inp.sex) * mult

    bmi_a = _bmi_trajectory_no_change(inp.bmi, inp.years_ahead, inp.condition)
    bmi_b = _bmi_trajectory_with_intervention(inp.bmi, inp.years_ahead, inp.condition)

    risk_a = min(1.0, base * (1 + 0.3 * (inp.years_ahead / 5)))
    risk_b = min(1.0, base * 0.6)  # meaningful reduction with intervention

    bmi_delta_a = bmi_a - inp.bmi
    bmi_delta_b = bmi_b - inp.bmi

    # Skin aging: worse with higher BMI/risk (simplified)
    skin_a = 1.0 + 0.15 * (risk_a) + 0.02 * inp.years_ahead
    skin_b = 1.0 + 0.05 * inp.years_ahead

    vitality_a = max(0, 1.0 - risk_a * 0.8)
    vitality_b = min(1.0, 0.6 + (1 - risk_b) * 0.4)

    prompt_a = (
        f"aging, tired, unhealthy lifestyle, "
        f"slightly overweight, {inp.years_ahead} years older, realistic photo"
    )
    prompt_b = (
        f"healthy, active, well-rested, "
        f"healthy weight, {inp.years_ahead} years older, realistic photo"
    )

    citations = [
        "Framingham Heart Study – cardiovascular risk factors and BMI trajectories.",
        "Look AHEAD – lifestyle intervention and weight change in diabetes (Look AHEAD Research Group).",
        "Ethnicity-adjusted risk: NHANES, UK Biobank, and South Asian cohort studies (e.g. MASALA).",
    ]

    intervention_description = (
        "Path B assumes sustained lifestyle changes: ~5% weight reduction in year 1, "
        "150+ min/week moderate activity, improved diet (evidence: Look AHEAD, DPP)."
    )

    summary_a = (
        f"If you continue your current trajectory, models suggest your metabolic/cardiovascular "
        f"risk could increase (BMI trend +{bmi_delta_a:.1f} over {inp.years_ahead} years). "
        f"This is for motivation only — discuss with your doctor."
    )
    summary_b = (
        f"With sustained lifestyle changes (weight management, regular activity), "
        f"your projected risk is lower (BMI trend {bmi_delta_b:+.1f} over {inp.years_ahead} years). "
        f"Discuss a plan with your doctor."
    )

    return PrognosisResult(
        risk_score_path_a=round(risk_a, 3),
        risk_score_path_b=round(risk_b, 3),
        summary_path_a=summary_a,
        summary_path_b=summary_b,
        visual_delta=VisualDelta(
            bmi_delta_path_a=round(bmi_delta_a, 2),
            bmi_delta_path_b=round(bmi_delta_b, 2),
            skin_aging_factor_a=round(skin_a, 2),
            skin_aging_factor_b=round(skin_b, 2),
            vitality_a=round(vitality_a, 2),
            vitality_b=round(vitality_b, 2),
            prompt_suffix_a=prompt_a,
            prompt_suffix_b=prompt_b,
        ),
        citations=citations,
        intervention_description=intervention_description,
    )
