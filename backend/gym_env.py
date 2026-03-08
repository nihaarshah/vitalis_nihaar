"""
Gymnasium wrapper for the health trajectory env (PPO-ready).
Maps HealthState <-> obs vector, Action <-> discrete action index 0..8.
"""
from typing import Any

import numpy as np

from backend.env import (
    Action,
    CarbBucket,
    HealthState,
    StepsBucket,
    all_actions,
    default_action,
    risk_from_state,
    step_env,
    step_reward,
)
from backend.schemas import Ethnicity, Sex

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

# Action index: 0..8 = (carb, steps) in order LOW/MID/HIGH x LOW/MID/HIGH
ACTION_LIST = all_actions()


def _state_to_obs(state: HealthState) -> np.ndarray:
    """Flatten state to a fixed-size vector for the agent. Normalized to roughly [0,1] where sensible."""
    bmi_n = np.clip(state.bmi / 50.0, 0.0, 1.0)
    hr_n = np.clip(state.resting_hr / 120.0, 0.0, 1.0)
    hrv_n = np.clip(state.hrv_ms / 150.0, 0.0, 1.0)
    age_n = np.clip(state.age / 100.0, 0.0, 1.0)
    sex_idx = 0 if state.sex == Sex.MALE else 1 if state.sex == Sex.FEMALE else 2
    eth_idx = (
        0 if state.ethnicity == Ethnicity.WHITE else
        1 if state.ethnicity == Ethnicity.BLACK else
        2 if state.ethnicity == Ethnicity.SOUTH_ASIAN else
        3 if state.ethnicity == Ethnicity.EAST_ASIAN else
        4 if state.ethnicity == Ethnicity.HISPANIC_LATINO else 5
    )
    return np.array(
        [bmi_n, hr_n, hrv_n, age_n, sex_idx / 2.0, eth_idx / 5.0],
        dtype=np.float32,
    )


def _action_from_idx(idx: int) -> Action:
    """Map discrete action index 0..8 to Action."""
    return ACTION_LIST[idx % len(ACTION_LIST)]


def _idx_from_action(a: Action) -> int:
    """Map Action to index 0..8."""
    for i, x in enumerate(ACTION_LIST):
        if x.carb == a.carb and x.steps == a.steps:
            return i
    return 0


if gym is not None and spaces is not None:

    class HealthTrajectoryGymEnv(gym.Env):
        """
        Gymnasium environment for health trajectory optimization.
        State: 6-dim normalized vector (bmi, resting_hr, hrv_ms, age, sex, ethnicity).
        Action: discrete 0..8 (9 combos of carb x steps).
        Reward: per-step -risk*100; optional discount in training.
        """

        metadata = {"render_modes": ["human"]}

        def __init__(
            self,
            initial_state: HealthState,
            max_steps: int = 52,
            render_mode: str | None = None,
        ):
            super().__init__()
            self.initial_state = initial_state
            self.max_steps = max_steps
            self.render_mode = render_mode
            self._state: HealthState = initial_state.copy()
            self._step = 0

            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(6,),
                dtype=np.float32,
            )
            self.action_space = spaces.Discrete(9)

        def reset(
            self,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            super().reset(seed=seed)
            self._state = self.initial_state.copy()
            self._step = 0
            return _state_to_obs(self._state), {"risk": risk_from_state(self._state)}

        def step(
            self,
            action: int,
        ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            a = _action_from_idx(int(action))
            next_state = step_env(self._state, a)
            reward = step_reward(self._state, next_state)
            self._state = next_state
            self._step += 1
            terminated = self._step >= self.max_steps
            truncated = False
            info = {
                "risk": risk_from_state(self._state),
                "step": self._step,
                "action_idx": action,
            }
            return (
                _state_to_obs(self._state),
                float(reward),
                terminated,
                truncated,
                info,
            )

        def render(self) -> None:
            if self.render_mode == "human":
                risk = risk_from_state(self._state)
                print(
                    f"Step {self._step}: BMI={self._state.bmi:.1f} "
                    f"RHR={self._state.resting_hr:.0f} HRV={self._state.hrv_ms:.0f} "
                    f"risk={risk:.2%}"
                )

else:
    HealthTrajectoryGymEnv = None  # type: ignore[misc, assignment]
