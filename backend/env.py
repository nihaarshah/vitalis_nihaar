"""
RL-style health trajectory environment: state, action, transition.
One step = one week. Horizon = 52 weeks (1 year).
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional

from backend.schemas import Ethnicity, Sex
from backend.prognosis import ETHNICITY_RISK_MULTIPLIER, _base_risk_bmi_age


# --- Action space (discrete buckets) ---
class CarbBucket(IntEnum):
    """% calories from carbs: low <30%, mid 30-50%, high >50%."""
    LOW = 0   # ~20% midpoint
    MID = 1   # ~40%
    HIGH = 2  # ~60%


class StepsBucket(IntEnum):
    """Steps per day: <5k, 5-10k, 10k+."""
    LOW = 0    # ~2.5k
    MID = 1    # ~7.5k
    HIGH = 2   # ~12k


class SleepBucket(IntEnum):
    """Target sleep (guide-style optional intervention)."""
    MAINTAIN = 0
    TARGET_7H = 1
    TARGET_8H = 2


@dataclass
class Action:
    carb: CarbBucket
    steps: StepsBucket
    sleep: Optional[SleepBucket] = None  # optional extension


# --- State ---
@dataclass
class HealthState:
    """Controlled/observed (WHOOP + user) + fixed demographics. Optional fields align with guide §2."""
    bmi: float
    resting_hr: float   # bpm, 7-day avg
    hrv_ms: float      # e.g. RMSSD, 7-day avg
    age: int
    sex: Sex
    ethnicity: Ethnicity
    # Optional extensions (guide: cardiovascular, behavioral, temporal)
    systolic_bp: Optional[float] = None   # mmHg
    diastolic_bp: Optional[float] = None
    sleep_hours_per_night: Optional[float] = None
    stress_level: Optional[float] = None   # 0-10
    diet_quality_score: Optional[float] = None  # 0-100
    time_step: Optional[int] = None  # week index 0..horizon-1

    def copy(self) -> "HealthState":
        return HealthState(
            bmi=self.bmi,
            resting_hr=self.resting_hr,
            hrv_ms=self.hrv_ms,
            age=self.age,
            sex=self.sex,
            ethnicity=self.ethnicity,
            systolic_bp=self.systolic_bp,
            diastolic_bp=self.diastolic_bp,
            sleep_hours_per_night=self.sleep_hours_per_night,
            stress_level=self.stress_level,
            diet_quality_score=self.diet_quality_score,
            time_step=self.time_step,
        )


# --- Transition (per week, literature-based) ---
# Refs: Look AHEAD, DPP; ~0.4 kg/m²/year weight creep vs ~5% weight loss with intervention
WEEKS_PER_YEAR = 52
BMI_CREEP_PER_WEEK = 0.4 / WEEKS_PER_YEAR   # ~0.0077 if no intervention
# With intervention: e.g. -2.5% BMI per year with good actions -> ~-0.05 per week for strong action
BMI_IMPROVE_PER_WEEK_HIGH_STEPS = 0.012   # high steps + low/mid carb
BMI_IMPROVE_PER_WEEK_MID_STEPS = 0.004
BMI_IMPROVE_PER_WEEK_LOW_STEPS = -BMI_CREEP_PER_WEEK  # drift up

# Carb effect: lower carb -> more BMI loss when combined with activity
CARB_FACTOR_LOW = 1.2   # low carb amplifies loss
CARB_FACTOR_MID = 1.0
CARB_FACTOR_HIGH = 0.6  # high carb reduces loss

# Resting HR: improve with fitness (high steps), drift up with sedentary
RHR_IMPROVE_PER_WEEK = 0.15   # bpm drop per week with high steps
RHR_DRIFT_PER_WEEK = 0.03     # bpm rise with low steps

# HRV: improve with activity and recovery
HRV_IMPROVE_PER_WEEK = 0.4    # ms per week with high steps
HRV_DRIFT_PER_WEEK = -0.15    # ms per week with low steps


def step_env(state: HealthState, action: Action) -> HealthState:
    """
    One-week transition. Compounds over 52 steps for 1-year trajectory.
    """
    next_state = state.copy()

    # BMI delta
    if action.steps == StepsBucket.HIGH:
        base_delta = -BMI_IMPROVE_PER_WEEK_HIGH_STEPS
    elif action.steps == StepsBucket.MID:
        base_delta = -BMI_IMPROVE_PER_WEEK_MID_STEPS
    else:
        base_delta = BMI_CREEP_PER_WEEK

    if action.carb == CarbBucket.LOW:
        carb_f = CARB_FACTOR_LOW
    elif action.carb == CarbBucket.MID:
        carb_f = CARB_FACTOR_MID
    else:
        carb_f = CARB_FACTOR_HIGH

    bmi_delta = base_delta * carb_f
    next_state.bmi = max(18.5, min(50.0, state.bmi + bmi_delta))

    # Resting HR
    if action.steps == StepsBucket.HIGH:
        next_state.resting_hr = max(45, state.resting_hr - RHR_IMPROVE_PER_WEEK)
    elif action.steps == StepsBucket.LOW:
        next_state.resting_hr = min(120, state.resting_hr + RHR_DRIFT_PER_WEEK)
    else:
        next_state.resting_hr = state.resting_hr

    # HRV
    if action.steps == StepsBucket.HIGH:
        next_state.hrv_ms = min(150, state.hrv_ms + HRV_IMPROVE_PER_WEEK)
    elif action.steps == StepsBucket.LOW:
        next_state.hrv_ms = max(15, state.hrv_ms + HRV_DRIFT_PER_WEEK)
    else:
        next_state.hrv_ms = state.hrv_ms

    # Age advances one week (negligible for 1 year)
    next_state.age = state.age  # keep fixed for horizon

    # Optional: time_step for guide-style temporal state
    if state.time_step is not None:
        next_state.time_step = state.time_step + 1
    # Optional: slight stress/diet improvement with high steps (behavioral)
    if state.stress_level is not None and action.steps == StepsBucket.HIGH:
        next_state.stress_level = max(0.0, state.stress_level - 0.1)
    elif state.stress_level is not None:
        next_state.stress_level = state.stress_level
    if state.diet_quality_score is not None and action.carb != CarbBucket.HIGH:
        next_state.diet_quality_score = min(100.0, state.diet_quality_score + 0.5)
    elif state.diet_quality_score is not None:
        next_state.diet_quality_score = state.diet_quality_score
    if state.systolic_bp is not None and action.steps == StepsBucket.HIGH:
        next_state.systolic_bp = max(90, (state.systolic_bp or 120) - 0.2)
    elif state.systolic_bp is not None:
        next_state.systolic_bp = state.systolic_bp
    if state.diastolic_bp is not None:
        next_state.diastolic_bp = state.diastolic_bp
    # Optional: sleep intervention (guide-style) or pass-through
    if action.sleep == SleepBucket.TARGET_7H:
        next_state.sleep_hours_per_night = 7.0
    elif action.sleep == SleepBucket.TARGET_8H:
        next_state.sleep_hours_per_night = 8.0
    elif state.sleep_hours_per_night is not None:
        next_state.sleep_hours_per_night = state.sleep_hours_per_night

    return next_state


def risk_from_state(state: HealthState) -> float:
    """
    Heart disease / CVD risk score in [0, 1] from current state.
    Uses existing BMI/age/sex/ethnicity logic plus resting HR, HRV, and optional BP.
    """
    base = _base_risk_bmi_age(state.bmi, state.age, state.sex)
    mult = ETHNICITY_RISK_MULTIPLIER.get(state.ethnicity, 1.1)
    risk = base * mult
    # Resting HR: higher RHR -> higher risk (~1% per bpm above 60)
    risk *= 1.0 + 0.01 * max(0, state.resting_hr - 60)
    # HRV: higher HRV -> lower risk (e.g. 30ms baseline, each 10ms above reduces ~2%)
    risk *= 1.0 - 0.002 * max(0, state.hrv_ms - 30)
    # Optional: systolic BP (guide cardiovascular)
    if state.systolic_bp is not None:
        if state.systolic_bp >= 140:
            risk *= 1.15
        elif state.systolic_bp >= 130:
            risk *= 1.05
    return min(1.0, max(0.0, risk))


def step_reward(prev_state: HealthState, next_state: HealthState) -> float:
    """
    Per-step reward (guide-style): negative of risk at next state.
    Scale to [-100, 100] for stability when using discounting.
    """
    r = risk_from_state(next_state)
    return -r * 100.0


def discounted_return(
    trajectory: List[HealthState],
    gamma: float = 0.99,
    include_terminal: bool = True,
) -> float:
    """
    Cumulative discounted reward: sum_{t=0}^{T-1} gamma^t * r_t + (optional) gamma^T * r_T.
    r_t = step_reward(s_t, s_{t+1}). With include_terminal=True, last term uses -risk(s_T)*100.
    """
    if len(trajectory) < 2:
        return 0.0
    total = 0.0
    for t in range(len(trajectory) - 1):
        total += (gamma**t) * step_reward(trajectory[t], trajectory[t + 1])
    if include_terminal and len(trajectory) >= 1:
        total += (gamma ** (len(trajectory) - 1)) * (-risk_from_state(trajectory[-1]) * 100.0)
    return total


def default_action() -> Action:
    """Baseline policy: mid carbs, mid steps."""
    return Action(carb=CarbBucket.MID, steps=StepsBucket.MID)


def aggressive_action() -> Action:
    """Aggressive intervention: low carb, high steps (guide §6 status_quo / moderate / aggressive)."""
    return Action(carb=CarbBucket.LOW, steps=StepsBucket.HIGH)


def all_actions() -> List[Action]:
    """All 9 combinations for grid search or sampling."""
    out: List[Action] = []
    for c in CarbBucket:
        for s in StepsBucket:
            out.append(Action(carb=c, steps=s))
    return out


# --- Rollout and optimization ---
def rollout(state: HealthState, action_sequence: List[Action]) -> List[HealthState]:
    """Roll out trajectory from state using given action sequence. Includes initial state."""
    trajectory: List[HealthState] = [state]
    s = state.copy()
    for a in action_sequence:
        s = step_env(s, a)
        trajectory.append(s)
    return trajectory


def optimize(
    state: HealthState,
    horizon: int,
    n_samples: int = 1000,
    seed: int | None = None,
    gamma: float | None = None,
) -> tuple[List[Action], List[HealthState]]:
    """
    Random shooting: sample n_samples action sequences of length horizon,
    roll out each, return best sequence.
    If gamma is None: reward = -risk(s_T) only (terminal reward).
    If gamma is float (e.g. 0.99): reward = discounted cumulative per-step reward.
    """
    import random
    rng = random.Random(seed)
    actions_list = all_actions()

    best_reward = float("-inf")
    best_actions: List[Action] = []
    best_trajectory: List[HealthState] = []

    for _ in range(n_samples):
        seq = [rng.choice(actions_list) for _ in range(horizon)]
        traj = rollout(state, seq)
        if gamma is not None:
            reward = discounted_return(traj, gamma=gamma, include_terminal=True)
        else:
            reward = -risk_from_state(traj[-1])
        if reward > best_reward:
            best_reward = reward
            best_actions = seq
            best_trajectory = traj

    return best_actions, best_trajectory
