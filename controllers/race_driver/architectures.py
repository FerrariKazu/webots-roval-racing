"""Starter robotics control architectures for the 5 Roval Raceway cars.

Each class implements the same `plan(state, dt)` interface so all 5 historical
paradigms can be compared fairly inside `controllers/race_driver/race_driver.py`
and validated against `tests/webots_mock.py` before live ODE runs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ControlCommand:
    """Normalized actuator output expected by `race_driver.py`."""

    throttle: float
    brake: float
    steer: float
    target_lane: str  # "RIGHT" | "LEFT" | "CENTER"
    replan_ms: float
    architecture: str
    reason: str = ""


class BaseArchitecture:
    """Shared contract across all 5 robotics architectures."""

    name: str = "base"

    def __init__(self, car_id: int = 1, seed: int = 42) -> None:
        self.car_id = car_id
        self.rng = random.Random(seed + car_id)
        self.current_lane: str = "RIGHT"
        self.step_count: int = 0

    def reset(self) -> None:
        self.current_lane = "RIGHT"
        self.step_count = 0

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        raise NotImplementedError

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _lane_offset(target_lane: str, lane_width: float = 3.5) -> float:
        if target_lane == "LEFT":
            return lane_width * 0.5
        if target_lane == "CENTER":
            return 0.0
        return -lane_width * 0.5


class SPAPlanner(BaseArchitecture):
    """Car 1 — Classical Sense-Plan-Act (Deliberative).

    Recomputes a full lane/corridor plan on *every* tick using the current
    state and obstacle clusters. Useful for benchmarking planning latency and
    brittleness under fast-changing traffic.
    """

    name = "SPA_Deliberative"

    def __init__(self, car_id: int = 1, seed: int = 42, lookahead_steps: int = 12) -> None:
        super().__init__(car_id=car_id, seed=seed)
        self.lookahead_steps = lookahead_steps

    def _compute_full_plan(self, state: Dict[str, Any]) -> Tuple[str, float, str]:
        speed = float(state.get("speed", 0.0))
        front_dist = float(state.get("front_obstacle_dist", 999.0))
        left_clear = bool(state.get("left_lane_clear", True))
        spotter_clear = bool(state.get("spotter_clear", True))
        yellow_flag = bool(state.get("yellow_flag", False))

        # Simulated multi-step horizon evaluation on every single tick.
        horizon_cost = 0.0
        for step_idx in range(1, self.lookahead_steps + 1):
            projected_d = front_dist - speed * (step_idx * 0.05)
            horizon_cost += 1.0 / max(0.5, projected_d)

        target_lane = "RIGHT"
        reason = "spa_replan_cruise"
        if yellow_flag:
            target_lane = "RIGHT"
            reason = "spa_yellow_hold"
        elif front_dist < 14.0 and left_clear and spotter_clear:
            target_lane = "LEFT"
            reason = f"spa_replan_pass(cost={horizon_cost:.2f})"
        elif self.current_lane == "LEFT" and (front_dist > 22.0 and spotter_clear):
            target_lane = "RIGHT"
            reason = "spa_replan_merge"

        target_speed = 14.0 if not yellow_flag else 8.0
        if front_dist < 10.0 and target_lane == self.current_lane:
            target_speed = min(target_speed, max(4.0, speed * 0.7))
        return target_lane, target_speed, reason

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        t0 = time.perf_counter()
        self.step_count += 1

        target_lane, target_speed, reason = self._compute_full_plan(state)
        self.current_lane = target_lane

        speed = float(state.get("speed", 0.0))
        lane_error = float(state.get("lane_error", 0.0))
        heading_error = float(state.get("heading_error", 0.0))
        offset_bias = self._lane_offset(target_lane) * 0.02

        steer = self._clamp(0.65 * lane_error + 0.45 * heading_error + offset_bias, -1.0, 1.0)
        speed_err = target_speed - speed
        throttle = self._clamp(speed_err * 0.12, 0.0, 1.0) if speed_err >= 0 else 0.0
        brake = self._clamp(-speed_err * 0.18, 0.0, 1.0) if speed_err < 0 else 0.0

        replan_ms = (time.perf_counter() - t0) * 1000.0
        return ControlCommand(throttle, brake, steer, target_lane, replan_ms, self.name, reason)


class RandomBaseline(BaseArchitecture):
    """Car 2 — Stochastic / Open-Loop Baseline.

    Applies bounded random steering/throttle perturbations with no world model.
    Acts as a raw null-baseline for collision rates and lap completion.
    """

    name = "Stochastic_Baseline"

    def __init__(self, car_id: int = 2, seed: int = 42, hold_ticks: int = 15) -> None:
        super().__init__(car_id=car_id, seed=seed)
        self.hold_ticks = hold_ticks
        self._active_steer = 0.0
        self._active_throttle = 0.4

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        t0 = time.perf_counter()
        self.step_count += 1

        if self.step_count % self.hold_ticks == 1:
            self._active_steer = self.rng.uniform(-0.45, 0.45)
            self._active_throttle = self.rng.uniform(0.15, 0.75)
            self.current_lane = self.rng.choice(["RIGHT", "LEFT"])

        brake = 0.25 if self.rng.random() < 0.05 else 0.0
        throttle = 0.0 if brake > 0.0 else self._active_throttle
        replan_ms = (time.perf_counter() - t0) * 1000.0
        return ControlCommand(
            throttle=throttle,
            brake=brake,
            steer=self._active_steer,
            target_lane=self.current_lane,
            replan_ms=replan_ms,
            architecture=self.name,
            reason="random_hold",
        )


class HybridPlanner(BaseArchitecture):
    """Car 3 — Hybrid / 3-Layer Deliberative-Reactive.

    Stays in a fast reactive lane-following loop most of the time and only
    triggers deliberate overtaking/merge planning when a blockage or gap event occurs.
    """

    name = "Hybrid_3Layer"

    def __init__(self, car_id: int = 3, seed: int = 42) -> None:
        super().__init__(car_id=car_id, seed=seed)
        self._pass_cooldown = 0.0

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        t0 = time.perf_counter()
        self.step_count += 1
        self._pass_cooldown = max(0.0, self._pass_cooldown - max(dt, 0.0))

        speed = float(state.get("speed", 0.0))
        front_dist = float(state.get("front_obstacle_dist", 999.0))
        left_clear = bool(state.get("left_lane_clear", True))
        spotter_clear = bool(state.get("spotter_clear", True))
        yellow_flag = bool(state.get("yellow_flag", False))
        lane_error = float(state.get("lane_error", 0.0))
        heading_error = float(state.get("heading_error", 0.0))

        target_lane = self.current_lane
        target_speed = 15.0 if not yellow_flag else 8.0
        reason = "reactive_track"

        # Deliberative trigger: invoked only when an exception occurs.
        needs_replan = (
            yellow_flag
            or (self.current_lane == "RIGHT" and front_dist < 13.0 and self._pass_cooldown == 0.0)
            or (self.current_lane == "LEFT" and front_dist > 20.0 and spotter_clear)
        )

        if needs_replan:
            if yellow_flag:
                target_lane = "RIGHT"
                reason = "deliberative_yellow_merge"
            elif self.current_lane == "RIGHT" and left_clear and spotter_clear:
                target_lane = "LEFT"
                target_speed = 17.0
                self._pass_cooldown = 2.0
                reason = "deliberative_overtake_left"
            elif self.current_lane == "LEFT" and front_dist > 20.0 and spotter_clear:
                target_lane = "RIGHT"
                reason = "deliberative_merge_right"
            else:
                target_speed = min(target_speed, max(3.0, speed * 0.65))
                reason = "deliberative_follow_hold"

        self.current_lane = target_lane
        steer = self._clamp(0.70 * lane_error + 0.45 * heading_error, -1.0, 1.0)
        speed_err = target_speed - speed
        throttle = self._clamp(speed_err * 0.14, 0.0, 1.0) if speed_err >= 0 else 0.0
        brake = self._clamp(-speed_err * 0.20, 0.0, 1.0) if speed_err < 0 else 0.0

        replan_ms = (time.perf_counter() - t0) * 1000.0
        return ControlCommand(throttle, brake, steer, target_lane, replan_ms, self.name, reason)


class SubsumptionPlanner(BaseArchitecture):
    """Car 4 — Behavior-Based / Subsumption (Brooks-style).

    Parallel priority layers where higher-priority reflexes suppress lower ones
    without constructing a global trajectory plan.
    """

    name = "Subsumption_Reactive"

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        t0 = time.perf_counter()
        self.step_count += 1

        speed = float(state.get("speed", 0.0))
        wall_dist = float(state.get("wall_dist", 999.0))
        front_dist = float(state.get("front_obstacle_dist", 999.0))
        left_clear = bool(state.get("left_lane_clear", True))
        spotter_clear = bool(state.get("spotter_clear", True))
        lane_error = float(state.get("lane_error", 0.0))
        heading_error = float(state.get("heading_error", 0.0))

        # Layer 0 (lowest): cruise
        cmd = ControlCommand(0.55, 0.0, 0.0, "RIGHT", 0.0, self.name, "layer0_cruise")

        # Layer 1: lane follow
        steer_lane = self._clamp(0.60 * lane_error + 0.40 * heading_error, -0.8, 0.8)
        cmd = ControlCommand(0.50, 0.0, steer_lane, self.current_lane, 0.0, self.name, "layer1_lane_keep")

        # Layer 2: opportunistic pass / merge (subsumes lane_keep)
        if front_dist < 11.0 and left_clear and spotter_clear:
            self.current_lane = "LEFT"
            cmd = ControlCommand(0.68, 0.0, self._clamp(steer_lane + 0.15, -1.0, 1.0), "LEFT", 0.0, self.name, "layer2_pass")
        elif self.current_lane == "LEFT" and front_dist > 18.0 and spotter_clear:
            self.current_lane = "RIGHT"
            cmd = ControlCommand(0.52, 0.0, self._clamp(steer_lane - 0.15, -1.0, 1.0), "RIGHT", 0.0, self.name, "layer2_merge")

        # Layer 3: collision brake (subsumes pass/cruise)
        if front_dist < 5.5 and speed > 3.0:
            cmd = ControlCommand(0.0, 0.75, steer_lane, self.current_lane, 0.0, self.name, "layer3_brake")

        # Layer 4 (highest): wall-avoidance reflex
        if wall_dist < 1.2:
            push_steer = -math.copysign(0.7, lane_error if abs(lane_error) > 1e-3 else 1.0)
            cmd = ControlCommand(0.15, 0.30, push_steer, self.current_lane, 0.0, self.name, "layer4_wall_reflex")

        cmd.replan_ms = (time.perf_counter() - t0) * 1000.0
        return cmd


class LearnedGuardedPlanner(BaseArchitecture):
    """Car 5 — Learning-Based Policy + Safety Shield.

    Drop-in placeholder for a policy network (BC/RL/ONNX) wrapped by a
    deterministic shield that blocks unsafe braking distances or wall excursions.
    """

    name = "Learned_Guarded"

    def __init__(self, car_id: int = 5, seed: int = 42, model: Optional[Any] = None) -> None:
        super().__init__(car_id=car_id, seed=seed)
        self.model = model

    def _predict_raw_policy(self, state: Dict[str, Any]) -> Tuple[float, float, float, str]:
        if self.model is not None and hasattr(self.model, "predict"):
            action = self.model.predict(state)
            return (
                float(action.get("throttle", 0.5)),
                float(action.get("brake", 0.0)),
                float(action.get("steer", 0.0)),
                str(action.get("target_lane", self.current_lane)),
            )

        # Heuristic surrogate until trained weights are loaded.
        lane_error = float(state.get("lane_error", 0.0))
        heading_error = float(state.get("heading_error", 0.0))
        front_dist = float(state.get("front_obstacle_dist", 999.0))
        target_lane = "LEFT" if front_dist < 12.0 else "RIGHT"
        steer = self._clamp(0.68 * lane_error + 0.42 * heading_error, -1.0, 1.0)
        return 0.62, 0.0, steer, target_lane

    def plan(self, state: Dict[str, Any], dt: float) -> ControlCommand:
        t0 = time.perf_counter()
        self.step_count += 1

        throttle, brake, steer, target_lane = self._predict_raw_policy(state)
        front_dist = float(state.get("front_obstacle_dist", 999.0))
        spotter_clear = bool(state.get("spotter_clear", True))
        wall_dist = float(state.get("wall_dist", 999.0))
        reason = "policy_nominal"

        # Safety shield overrides
        if target_lane == "LEFT" and not spotter_clear:
            target_lane = "RIGHT"
            reason = "shield_blocked_spotter"
        if front_dist < 6.0:
            throttle = 0.0
            brake = max(brake, 0.80)
            reason = "shield_ttc_brake"
        if wall_dist < 1.0:
            throttle = min(throttle, 0.20)
            steer = self._clamp(-steer * 0.5, -0.6, 0.6)
            reason = "shield_wall_guard"

        self.current_lane = target_lane
        replan_ms = (time.perf_counter() - t0) * 1000.0
        return ControlCommand(
            throttle=self._clamp(throttle, 0.0, 1.0),
            brake=self._clamp(brake, 0.0, 1.0),
            steer=self._clamp(steer, -1.0, 1.0),
            target_lane=target_lane,
            replan_ms=replan_ms,
            architecture=self.name,
            reason=reason,
        )


ARCHITECTURE_REGISTRY: Dict[str, type[BaseArchitecture]] = {
    "hero": SPAPlanner,
    "apex_pro": RandomBaseline,
    "nascar_drafter": HybridPlanner,
    "late_braker": SubsumptionPlanner,
    "chaotic_rookie": LearnedGuardedPlanner,
}


def build_architecture(controller_arg: str, car_id: int = 1, seed: int = 42) -> BaseArchitecture:
    """Resolve the car's `controllerArgs` token to its robotics architecture."""
    cls = ARCHITECTURE_REGISTRY.get(controller_arg, HybridPlanner)
    return cls(car_id=car_id, seed=seed)