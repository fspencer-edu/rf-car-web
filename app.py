from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import List, Tuple

from flask import Flask, jsonify, render_template

app = Flask(__name__)


# -----------------------------
# Track geometry
# -----------------------------
CENTER_X = 520.0
CENTER_Y = 330.0
TRACK_RX = 340.0
TRACK_RY = 210.0
TRACK_WIDTH = 92.0
LANE_WIDTH = TRACK_WIDTH / 2.0
START_THETA = math.pi
DT = 0.08
MAX_STEPS = 900
POPULATION_SIZE = 10
KEEP_TOP_K = 3
SENSOR_ANGLES = [-0.95, -0.45, 0.0, 0.45, 0.95]
SENSOR_MAX_DIST = 140.0


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def track_radius(theta: float) -> float:
    # Adds a small wave so the course feels more like a real track than a perfect oval.
    return 1.0 + 0.08 * math.sin(3 * theta + 0.4) + 0.05 * math.cos(5 * theta - 0.8)


def centerline(theta: float) -> Tuple[float, float]:
    s = track_radius(theta)
    return (
        CENTER_X + TRACK_RX * s * math.cos(theta),
        CENTER_Y + TRACK_RY * s * math.sin(theta),
    )


def sample_track_points(n: int = 240) -> dict:
    center = []
    inner = []
    outer = []
    for i in range(n + 1):
        th = (i / n) * math.tau
        cx, cy = centerline(th)
        vx = cx - CENTER_X
        vy = cy - CENTER_Y
        norm = math.hypot(vx, vy) + 1e-6
        ux, uy = vx / norm, vy / norm
        center.append({"x": cx, "y": cy})
        inner.append({"x": cx - ux * TRACK_WIDTH / 2.0, "y": cy - uy * TRACK_WIDTH / 2.0})
        outer.append({"x": cx + ux * TRACK_WIDTH / 2.0, "y": cy + uy * TRACK_WIDTH / 2.0})
    return {"center": center, "inner": inner, "outer": outer}


TRACK_POINTS = sample_track_points()


def track_coordinates(x: float, y: float) -> Tuple[float, float, float, float, float, float]:
    # Returns theta, radial_error, tangent_angle, progress_ratio, cx, cy
    dx = x - CENTER_X
    dy = y - CENTER_Y
    theta = math.atan2(dy / TRACK_RY, dx / TRACK_RX)
    cx, cy = centerline(theta)
    vx = cx - CENTER_X
    vy = cy - CENTER_Y
    norm = math.hypot(vx, vy) + 1e-6
    ux, uy = vx / norm, vy / norm

    rx = x - cx
    ry = y - cy
    radial_error = rx * ux + ry * uy

    eps = 0.01
    x2, y2 = centerline(theta + eps)
    tangent_angle = math.atan2(y2 - cy, x2 - cx)
    progress_ratio = ((theta - START_THETA) % math.tau) / math.tau
    return theta, radial_error, tangent_angle, progress_ratio, cx, cy


def on_track(x: float, y: float) -> bool:
    _, radial_error, _, _, _, _ = track_coordinates(x, y)
    return abs(radial_error) <= TRACK_WIDTH / 2.0


def lane_penalty(radial_error: float) -> float:
    # Encourage staying near the lane center without making it impossible to recover.
    return (abs(radial_error) / (TRACK_WIDTH / 2.0)) ** 1.35


@dataclass
class Car:
    x: float
    y: float
    heading: float
    speed: float = 0.0
    crashed: bool = False
    lap_count: int = 0
    progress: float = 0.0
    last_progress: float = 0.0
    trail: List[dict] = field(default_factory=list)

    def reset(self) -> None:
        x, y = centerline(START_THETA)
        _, _, tangent, progress, _, _ = track_coordinates(x, y)
        self.x = x
        self.y = y
        self.heading = tangent
        self.speed = 0.0
        self.crashed = False
        self.lap_count = 0
        self.progress = progress
        self.last_progress = progress
        self.trail = [{"x": self.x, "y": self.y}]


class SimplePolicy:
    def __init__(self, weights: List[List[float]] | None = None, bias: List[float] | None = None):
        self.weights = weights or [[random.uniform(-1.1, 1.1) for _ in range(7)] for _ in range(2)]
        self.bias = bias or [random.uniform(-0.3, 0.3), random.uniform(-0.3, 0.3)]

    def act(self, state: List[float]) -> Tuple[float, float]:
        out = []
        for row, b in zip(self.weights, self.bias):
            s = sum(w * v for w, v in zip(row, state)) + b
            out.append(math.tanh(s))
        steer = max(-1.0, min(1.0, out[0]))
        throttle = max(-1.0, min(1.0, out[1]))
        return steer, throttle

    def clone_mutated(self, sigma: float = 0.18) -> "SimplePolicy":
        new_weights = [[w + random.gauss(0, sigma) for w in row] for row in self.weights]
        new_bias = [b + random.gauss(0, sigma) for b in self.bias]
        return SimplePolicy(new_weights, new_bias)

    def as_dict(self) -> dict:
        return {"weights": self.weights, "bias": self.bias}


class DrivingTrainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.track = TRACK_POINTS
        x, y = centerline(START_THETA)
        _, _, tangent, progress, _, _ = track_coordinates(x, y)
        self.car = Car(x=x, y=y, heading=tangent, progress=progress, last_progress=progress)
        self.population: List[SimplePolicy] = [SimplePolicy() for _ in range(POPULATION_SIZE)]
        self.population_index = 0
        self.generation = 1
        self.episode = 1
        self.steps = 0
        self.episode_reward = 0.0
        self.best_reward = -10**9
        self.best_trails: List[dict] = []
        self.last_runs: List[dict] = []
        self.current_sensors = [SENSOR_MAX_DIST] * len(SENSOR_ANGLES)
        self.current_action = {"steer": 0.0, "throttle": 0.0}
        self.running = True
        self.car.reset()

    def cast_sensor(self, rel_angle: float) -> float:
        angle = self.car.heading + rel_angle
        step = 5.0
        d = 0.0
        while d < SENSOR_MAX_DIST:
            px = self.car.x + math.cos(angle) * d
            py = self.car.y + math.sin(angle) * d
            if not on_track(px, py):
                return d
            d += step
        return SENSOR_MAX_DIST

    def build_state(self) -> List[float]:
        sensors = [self.cast_sensor(a) / SENSOR_MAX_DIST for a in SENSOR_ANGLES]
        self.current_sensors = [round(s * SENSOR_MAX_DIST, 1) for s in sensors]
        _, radial_error, tangent, _, _, _ = track_coordinates(self.car.x, self.car.y)
        heading_error = wrap_angle(self.car.heading - tangent) / math.pi
        radial_norm = radial_error / (TRACK_WIDTH / 2.0)
        speed_norm = self.car.speed / 9.0
        return [*sensors, heading_error, radial_norm, speed_norm]

    def step_car(self, steer: float, throttle: float) -> float:
        self.current_action = {"steer": steer, "throttle": throttle}
        self.car.speed += throttle * 0.42
        self.car.speed *= 0.965
        self.car.speed = max(0.0, min(8.6, self.car.speed))
        self.car.heading += steer * (0.04 + 0.02 * (self.car.speed / 8.6))

        self.car.x += math.cos(self.car.heading) * self.car.speed * 2.1
        self.car.y += math.sin(self.car.heading) * self.car.speed * 2.1
        self.car.trail.append({"x": self.car.x, "y": self.car.y})
        if len(self.car.trail) > 500:
            self.car.trail = self.car.trail[-500:]

        theta, radial_error, tangent, progress, _, _ = track_coordinates(self.car.x, self.car.y)
        progress_delta = progress - self.car.last_progress
        if progress_delta < -0.5:
            progress_delta += 1.0
        elif progress_delta > 0.5:
            progress_delta -= 1.0

        reward = 0.0
        reward += progress_delta * 150.0
        reward += max(0.0, self.car.speed) * 0.05
        reward -= abs(wrap_angle(self.car.heading - tangent)) * 0.22
        reward -= lane_penalty(radial_error) * 0.7
        reward -= 0.03

        if not on_track(self.car.x, self.car.y):
            reward -= 90.0
            self.car.crashed = True
        else:
            if abs(radial_error) > LANE_WIDTH * 0.85:
                reward -= 0.8  # near edge of lane / on shoulder feel

        if progress_delta < -0.02:
            reward -= 3.5

        if self.car.last_progress > 0.85 and progress < 0.15 and not self.car.crashed:
            self.car.lap_count += 1
            reward += 120.0

        self.car.last_progress = progress
        self.car.progress = progress
        return reward

    def finish_episode(self):
        reward = self.episode_reward
        trail_copy = list(self.car.trail)
        run_data = {
            "generation": self.generation,
            "episode": self.episode,
            "reward": round(reward, 2),
            "laps": self.car.lap_count,
            "trail": trail_copy,
        }
        self.last_runs.append(run_data)
        self.last_runs = self.last_runs[-8:]

        if reward > self.best_reward:
            self.best_reward = reward
            self.best_trails.insert(0, run_data)
            self.best_trails = sorted(self.best_trails, key=lambda r: r["reward"], reverse=True)[:5]

        self.population_index += 1
        self.episode += 1

        if self.population_index >= len(self.population):
            self.evolve_generation()
            self.population_index = 0
            self.generation += 1

        self.steps = 0
        self.episode_reward = 0.0
        self.car.reset()

    def evolve_generation(self):
        scored = []
        recent = self.last_runs[-len(self.population):]
        for i, run in enumerate(recent):
            scored.append((run["reward"], self.population[i]))
        scored.sort(key=lambda x: x[0], reverse=True)
        elites = [p for _, p in scored[:KEEP_TOP_K]] or self.population[:KEEP_TOP_K]
        new_pop = [elites[0]]
        while len(new_pop) < POPULATION_SIZE:
            parent = random.choice(elites)
            sigma = max(0.05, 0.22 - self.generation * 0.002)
            new_pop.append(parent.clone_mutated(sigma=sigma))
        self.population = new_pop

    def tick(self):
        state = self.build_state()
        policy = self.population[self.population_index]
        steer, throttle = policy.act(state)
        reward = self.step_car(steer, throttle)
        self.episode_reward += reward
        self.steps += 1
        if self.car.crashed or self.steps >= MAX_STEPS:
            self.finish_episode()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "track": self.track,
                "car": {
                    "x": self.car.x,
                    "y": self.car.y,
                    "heading": self.car.heading,
                    "speed": round(self.car.speed, 2),
                    "laps": self.car.lap_count,
                    "progress": round(self.car.progress, 3),
                    "trail": self.car.trail[-180:],
                    "crashed": self.car.crashed,
                },
                "metrics": {
                    "generation": self.generation,
                    "episode": self.episode,
                    "agent_index": self.population_index + 1,
                    "population_size": POPULATION_SIZE,
                    "steps": self.steps,
                    "episode_reward": round(self.episode_reward, 2),
                    "best_reward": round(self.best_reward, 2) if self.best_reward > -10**8 else None,
                },
                "sensors": self.current_sensors,
                "action": self.current_action,
                "history": [
                    {"generation": r["generation"], "episode": r["episode"], "reward": r["reward"], "laps": r["laps"]}
                    for r in reversed(self.last_runs[-6:])
                ],
                "best_runs": [
                    {
                        "generation": r["generation"],
                        "episode": r["episode"],
                        "reward": r["reward"],
                        "laps": r["laps"],
                        "trail": r["trail"][::2],
                    }
                    for r in self.best_trails[:3]
                ],
            }


trainer = DrivingTrainer()


def training_loop():
    while trainer.running:
        with trainer.lock:
            trainer.tick()
        time.sleep(DT)


threading.Thread(target=training_loop, daemon=True).start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(trainer.snapshot())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global trainer
    with trainer.lock:
        trainer.running = False
    trainer = DrivingTrainer()
    threading.Thread(target=training_loop, daemon=True).start()
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
