"""Request/response schemas for the Future Health Trajectory API."""
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Sex(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"


class Ethnicity(str, Enum):
    """Simplified for demo; maps to literature risk multipliers."""
    WHITE = "white"
    BLACK = "black"
    SOUTH_ASIAN = "south_asian"
    EAST_ASIAN = "east_asian"
    HISPANIC_LATINO = "hispanic_latino"
    OTHER = "other"


class Condition(str, Enum):
    """Single condition for MVP; obesity/metabolic as primary."""
    OBESITY_METABOLIC = "obesity_metabolic"
    DIABETES = "diabetes"
    HEART_DISEASE = "heart_disease"
    NONE = "none"


class HealthInput(BaseModel):
    """Minimal health inputs (EHR-style tabular)."""
    age: int = Field(ge=18, le=100)
    sex: Sex
    bmi: float = Field(ge=14.0, le=60.0)
    ethnicity: Ethnicity = Ethnicity.OTHER
    condition: Condition = Condition.OBESITY_METABOLIC
    years_ahead: int = Field(default=5, ge=1, le=20)


class VisualDelta(BaseModel):
    """Parameters used to condition image generation."""
    bmi_delta_path_a: float = 0.0   # change if no intervention
    bmi_delta_path_b: float = 0.0    # change with intervention (e.g. negative)
    skin_aging_factor_a: float = 1.0
    skin_aging_factor_b: float = 1.0
    vitality_a: float = 0.0   # 0 = low, 1 = high
    vitality_b: float = 1.0
    prompt_suffix_a: str = ""
    prompt_suffix_b: str = ""


class PrognosisResult(BaseModel):
    """Prognosis output: risk + visual deltas + citations."""
    risk_score_path_a: float = Field(ge=0, le=1)
    risk_score_path_b: float = Field(ge=0, le=1)
    summary_path_a: str = ""
    summary_path_b: str = ""
    visual_delta: VisualDelta = Field(default_factory=VisualDelta)
    citations: list[str] = Field(default_factory=list)
    intervention_description: str = ""


# --- Trajectory optimize (RL env) API ---
class TrajectoryStatePoint(BaseModel):
    """One point on a trajectory (per week)."""
    week: int
    bmi: float
    resting_hr: float
    hrv_ms: float
    risk: float


class TrajectoryActionPoint(BaseModel):
    """Action for one week: carb bucket 0=low, 1=mid, 2=high; steps bucket 0=low, 1=mid, 2=high."""
    carb: int = Field(ge=0, le=2)
    steps: int = Field(ge=0, le=2)


class TrajectoryOptimizeRequest(BaseModel):
    """Current state + optional baseline action sequence for 'current trajectory'."""
    bmi: float = Field(ge=14.0, le=60.0)
    resting_hr: float = Field(ge=40.0, le=120.0)
    hrv_ms: float = Field(ge=10.0, le=200.0)
    age: int = Field(ge=18, le=100)
    sex: Sex
    ethnicity: Ethnicity = Ethnicity.OTHER
    horizon_weeks: int = Field(default=52, ge=1, le=52)
    baseline_actions: Optional[list[TrajectoryActionPoint]] = None
    n_samples: int = Field(default=1000, ge=100, le=5000)
    gamma: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Discount factor; None = terminal reward only")


class TrajectoryOptimizeResponse(BaseModel):
    """Current trajectory, alternative (optimized), optional aggressive trajectory, and recommended actions."""
    current_trajectory: list[TrajectoryStatePoint]
    alternative_trajectory: list[TrajectoryStatePoint]
    recommended_actions: list[TrajectoryActionPoint]
    risk_at_end_current: float
    risk_at_end_alternative: float
    risk_at_start: Optional[float] = None  # baseline risk for reduction %
    risk_reduction_moderate_pct: Optional[float] = None  # (start - end_moderate) / start * 100
    risk_reduction_aggressive_pct: Optional[float] = None
    aggressive_trajectory: Optional[list[TrajectoryStatePoint]] = None
    risk_at_end_aggressive: Optional[float] = None
    recommendations: Optional[list[dict]] = None  # intervention, frequency, percentage, priority, description
