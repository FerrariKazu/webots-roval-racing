"""Roval race driver controller (one controller, five personalities).

controllerArgs[0] selects the personality:
  hero            Car #1  manual + AI-assist hybrid (WASD / arrows / SPACE boost, P = autopilot)
  apex_pro        Car #2  F1 precision: geometric apex line, PID braking, friction-circle throttle
  nascar_drafter  Car #3  LiDAR wake-hunter: tucks in behind, slingshots with boost on straights
  late_braker     Car #4  brakes ~15 % later than optimal, takes wide defensive/offensive lines
  chaotic_rookie  Car #5  steering noise, sometimes brakes far too late into the hairpin (no ABS)

All tunables live in PERSONALITIES and the constants below.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_planner import (Track, PathPlanner, LidarProcessor, PID, VEHICLE_MODEL,  # noqa: E402
                          clamp, wrap_angle)
from telemetry_hud import TelemetryHUD  # noqa: E402

INF = float("inf")
KEY_W, KEY_A, KEY_S, KEY_D, KEY_P, KEY_SPACE = 87, 65, 83, 68, 80, 32
KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN = 314, 316, 315, 317
KEY_MASK, SHIFT_FLAG = 0xFFFF, 65536
GEAR_KMH = (0, 55, 95, 135, 175, 215, 250)           # upshift speeds -> gears 1..7
SURFACE_GRIP = {"dry": 1.0, "wet": 0.5, "oil": 0.05, "curb": 0.69, "grass": 0.44}   # mu / mu_dry

PERSONALITIES = {
    "hero_auto": dict(label="HERO (AUTOPILOT)", steer="stanley", speed_factor=0.98, pid=True, circle=True,
                      abs=True, style="clean", boost="straight"),
    "apex_pro": dict(label="THE APEX PURIST", steer="stanley", speed_factor=0.99, pid=True, circle=True,
                     abs=True, style="clean", boost="straight", aggr=0.9),
    "nascar_drafter": dict(label="THE SLIPSTREAM SPECIALIST", steer="stanley", speed_factor=0.985, pid=True,
                           circle=True, abs=True, style="draft", boost="lunge", aggr=1.0, side_gap=3.3),
    "late_braker": dict(label="THE DEFENSIVE RACER", steer="stanley", speed_factor=0.97, pid=True, circle=True,
                        abs=True, style="dive", boost="none", brake_scale=1.03, wide=0.4, aggr=1.05,
                        side_gap=3.4),
    "chaotic_rookie": dict(label="THE ROOKIE", steer="stanley", speed_factor=0.95, pid=True,
                           circle=True, abs=True, style="dive", boost="none", noise=0.0015, aggr=1.05,
                           side_gap=3.4, jitter=0.25, late_prob=0.08, late_scale=1.01),
}
DEFAULT_NAMES = {"hero": "HERO", "apex_pro": "APEX PURIST", "nascar_drafter": "DRAFTER",
                 "late_braker": "LATE BRAKER", "chaotic_rookie": "ROOKIE"}


class BoostSystem:
    """DRS / push-to-pass: temporary top-speed + torque surge, then a cooldown to recharge."""
    DURATION, RECHARGE, REARM = 4.0, 12.0, 0.30
    TORQUE_MULT, SPEED_MULT = 1.30, 1.10

    def __init__(self):
        self.reset()

    def reset(self):
        """Restore full boost charge and unlock the system."""
        self.charge, self.active, self.locked = 1.0, False, False

    def update(self, dt, want):
        """Drain boost while active (4 s) or recharge (12 s); lock until 30% rearm if emptied."""
        if self.locked and self.charge >= self.REARM:
            self.locked = False
        self.active = bool(want) and not self.locked and self.charge > 0.02
        if self.active:
            self.charge = max(0.0, self.charge - dt / self.DURATION)
            if self.charge <= 0.0:
                self.active, self.locked = False, True
        else:
            self.charge = min(1.0, self.charge + dt / self.RECHARGE)
        return self.active


class TireModel:
    """Grip degrades with distance and cornering load; grip% also reflects the surface."""

    def __init__(self):
        self.wear = 0.0

    def update(self, dist, lat_acc):
        """Accumulate tyre wear from distance travelled and lateral acceleration load."""
        self.wear += dist * 1.0e-5 * (1.0 + 2.0 * min(1.0, abs(lat_acc) / 20.0))

    @property
    def factor(self):
        """Remaining tyre grip multiplier, floored at 70%."""
        return max(0.70, 1.0 - self.wear)


class Drivetrain:
    """Four velocity-controlled wheel motors: rear-wheel drive, 4-wheel brakes, ABS and TCS."""
    BIAS = {"fl": 1.0, "fr": 1.0, "rl": 0.8, "rr": 0.8}

    def __init__(self, robot, ts, model):
        self.m = model
        self.dt = ts / 1000.0
        self.tags = ("fl", "fr", "rl", "rr")
        self.wheel = {t: robot.getDevice("wheel_" + t) for t in self.tags}
        self.steer = {t: robot.getDevice("steer_" + t) for t in self.tags}
        self.ps = {t: robot.getDevice("ps_" + t) for t in self.tags}
        self.prev = {t: None for t in self.tags}
        self.omega = {t: 0.0 for t in self.tags}
        for t in self.tags:
            self.ps[t].enable(ts)
            self.wheel[t].setPosition(INF)
            self.wheel[t].setVelocity(0.0)
            self.wheel[t].setAvailableTorque(0.0)
            self.steer[t].setPosition(0.0)
        self.max_tq = min(w.getMaxTorque() for w in self.wheel.values())
        self.abs_active = False
        self.tcs_active = False

    def read_wheels(self):
        """Differentiate wheel position sensors to estimate angular speed (rad/s) for ABS and TCS."""
        for t in self.tags:
            a = self.ps[t].getValue()
            if self.prev[t] is not None and a == a:
                self.omega[t] = abs(a - self.prev[t]) / self.dt
            self.prev[t] = a

    def set_steer(self, delta):
        """Apply Ackermann steering geometry to the front wheels (rear axle stays straight)."""
        L, T = self.m["wheelbase"], self.m["track_width"]
        td = math.tan(delta)
        dl = math.atan2(L * td, L - 0.5 * T * td)      # Ackermann: left wheel is inner for delta > 0
        dr = math.atan2(L * td, L + 0.5 * T * td)
        self.steer["fl"].setPosition(dl)
        self.steer["fr"].setPosition(dr)
        self.steer["rl"].setPosition(0.0)
        self.steer["rr"].setPosition(0.0)

    def apply(self, throttle, brake, v, abs_on=True, tcs_on=True, torque_scale=1.0, boost=None, reverse=False):
        """Drive the 4 wheel motors with 4-wheel braking (ABS), rear-wheel drive (TCS), or reverse."""
        r = self.m["wheel_radius"]
        vw = max(v, 0.0) / r
        drive_nom = self.m["drive_force"] * r / 2.0
        vmax_w = self.m["vmax"] / r * (BoostSystem.SPEED_MULT if boost else 1.0)
        tq_mult = BoostSystem.TORQUE_MULT if boost else 1.0
        self.abs_active = self.tcs_active = False
        if brake > 0.02:
            for t in self.tags:
                tq = brake * self.m["brake_torque"] * self.BIAS[t]
                if abs_on and v > 6.0 and (vw - self.omega[t]) > 0.18 * vw:
                    tq *= 0.35
                    self.abs_active = True
                self.wheel[t].setVelocity(0.0)
                self.wheel[t].setAvailableTorque(clamp(tq, 0.0, self.max_tq))
        elif throttle > 0.01:
            for t in ("fl", "fr"):
                self.wheel[t].setAvailableTorque(0.0)
            for t in ("rl", "rr"):
                tq = throttle * drive_nom * torque_scale * tq_mult
                if tcs_on and v > 3.0 and self.omega[t] > 1.3 * vw + 6.0:
                    tq *= 0.5
                    self.tcs_active = True
                self.wheel[t].setVelocity(vmax_w)
                self.wheel[t].setAvailableTorque(clamp(tq, 0.0, self.max_tq))
        elif reverse:
            for t in ("fl", "fr"):
                self.wheel[t].setAvailableTorque(0.0)
            for t in ("rl", "rr"):
                self.wheel[t].setVelocity(-18.0)
                self.wheel[t].setAvailableTorque(850.0)
        else:
            for t in self.tags:
                self.wheel[t].setAvailableTorque(0.0)


class RaceDriver:
    """Main Webots robot controller: handles sensors, planning, recovery, HUD, and hero manual input."""

    def __init__(self, robot, args=None):
        self.robot = robot
        args = list(args or [])
        self.pname = args[0] if args else "apex_pro"
        self.ts = int(robot.getBasicTimeStep())
        self.dt = self.ts / 1000.0
        cd = (robot.getCustomData() or "0:DRIVER").split(":", 1)
        try:
            self.number = int(cd[0])
        except ValueError:
            self.number = 0
        self.name = cd[1] if len(cd) > 1 else DEFAULT_NAMES.get(self.pname, "DRIVER")
        self.is_hero = self.pname == "hero"
        self.autopilot = not self.is_hero
        self.pers = dict(PERSONALITIES["hero_auto" if self.is_hero else self.pname])
        self.model = dict(VEHICLE_MODEL)
        self.track = Track.load()
        self.model.update(self.track.model)
        self.rng = random.Random(1000 + self.number)

        # devices
        self.gps = robot.getDevice("gps"); self.gps.enable(self.ts)
        self.imu = robot.getDevice("imu"); self.imu.enable(self.ts)
        self.gyro = robot.getDevice("gyro"); self.gyro.enable(self.ts)
        self.compass = robot.getDevice("compass"); self.compass.enable(self.ts)
        self.lidar = robot.getDevice("lidar"); self.lidar.enable(self.ts * 6)
        self.rx = robot.getDevice("rx"); self.rx.enable(self.ts); self.rx.setChannel(1)
        self.tx = robot.getDevice("tx"); self.tx.setChannel(2)
        self.hud = TelemetryHUD(robot.getDevice("hud"), self.track)
        self.kb = None
        if self.is_hero:
            self.kb = robot.getKeyboard()
            self.kb.enable(self.ts)
        self.drive = Drivetrain(robot, self.ts, self.model)
        self.lp = LidarProcessor(self.lidar.getFov(), self.lidar.getHorizontalResolution(), self.lidar.getMaxRange())

        params = {k: self.pers[k] for k in ("steer", "speed_factor", "brake_scale", "wide", "style", "aggr",
                                            "side_gap", "jitter") if k in self.pers}
        self.planner = PathPlanner(self.track, params)
        self.pid = PID(1.1, 0.25, 0.04)
        self.boost = BoostSystem()
        self.tires = TireModel()

        self.race = {}
        self.epoch = -1
        self.t_last_tx = 0.0
        self.step_n = 0
        self.prev_keys = set()
        self.pos = (0.0, 0.0, 0.0)
        self.prev_pos = None
        self.yaw = 0.0
        self.speed = 0.0
        self.v_fwd = 0.0
        self.vel_head = 0.0
        self.yaw_rate = 0.0
        self.dets = []
        self.delta = 0.0
        self.m_thr = self.m_brk = self.m_steer = 0.0
        self.brake_cmd = 0.0
        self.noise = 0.0
        self.rookie_late = False
        self.in_zone = False
        self.hold = True
        self._spotter_vcap = None
        self._rec_state = "RACE"
        self._rec_t = 0.0
        self._rec_anchor = None
        self._prog_anchor = None
        self.last = {"throttle": 0.0, "brake": 1.0, "steer": 0.0}
        self.mode = "MANUAL+ASSIST" if self.is_hero else "AI"
        print("[%s] #%d %s ready (%s)" % (robot.getName(), self.number, self.name, self.pers["label"]))
        if self.is_hero:
            print("[HERO] W/Up throttle | S/Down brake | A,D/Left,Right steer | SPACE boost/DRS | P autopilot toggle")

    # ------------------------------------------------------------------ io
    def _read_messages(self):
        """Drain the channel-1 receiver queue and keep the latest Race Director state broadcast."""
        while self.rx.getQueueLength() > 0:
            try:
                msg = self.rx.getString()
            except Exception:
                msg = bytes(self.rx.getBytes()).decode("utf-8")
            self.rx.nextPacket()
            try:
                import json
                data = json.loads(msg)
            except ValueError:
                continue
            if data.get("type") == "state":
                self.race = data

    def _sense(self):
        """Read GPS, IMU, Gyro, and wheel encoders; compute signed forward speed `v_fwd`."""
        self.pos = tuple(self.gps.getValues())
        self.yaw = self.imu.getRollPitchYaw()[2]
        self.speed = self.gps.getSpeed()
        sv = self.gps.getSpeedVector()
        self.v_fwd = sv[0] * math.cos(self.yaw) + sv[1] * math.sin(self.yaw)
        if self.speed > 3.0:
            self.vel_head = math.atan2(sv[1], sv[0])
        else:
            self.vel_head = self.yaw
        self.yaw_rate = self.gyro.getValues()[2]
        self.drive.read_wheels()

    def _me(self):
        """Return this car's entry from the latest director broadcast (empty dict if unavailable)."""
        return self.race.get("cars", {}).get(str(self.number), {})

    def _keys(self):
        """Collect currently pressed keyboard codes, filtering out Shift+W (director weather toggle)."""
        keys, raw = set(), self.kb.getKey()
        while raw != -1:
            code = raw & KEY_MASK
            if code == KEY_W and (raw & SHIFT_FLAG):      # Shift+W belongs to the weather toggle
                raw = self.kb.getKey()
                continue
            keys.add(code)
            raw = self.kb.getKey()
        return keys

    # ------------------------------------------------------------------ reset
    def _reset(self):
        """Reset planner, PID, boost, tyre wear, and recovery state on director epoch change."""
        self.planner.reset()
        self.pid.reset()
        self.boost.reset()
        self.tires = TireModel()
        self.delta = 0.0
        self.m_thr = self.m_brk = self.m_steer = 0.0
        self.brake_cmd = 0.0
        self.dets = []
        self.prev_pos = None
        self.rookie_late = False
        self.hold = True
        self._spotter_vcap = None
        self._rec_state = "RACE"
        self._rec_t = 0.0
        self._rec_anchor = None
        self._prog_anchor = None

    # ------------------------------------------------------------------ control laws
    def _gear(self):
        """Map current speed (km/h) to a 1..7 display gear."""
        kmh = self.speed * 3.6
        g = 1
        for i, thr in enumerate(GEAR_KMH):
            if kmh >= thr:
                g = i + 1
        return min(7, g)

    def _surface(self):
        """Current surface tag ('dry', 'wet', 'oil', 'curb', 'grass') reported by the director."""
        return self._me().get("surf", "dry")

    def _grip_scale(self):
        """Effective dry-relative grip multiplier combining weather and tyre wear."""
        weather = SURFACE_GRIP["wet"] if self.race.get("wet") else 1.0
        return clamp(weather * self.tires.factor, 0.3, 1.0)

    def _counter_steer(self):
        """Yaw-rate / slip-angle based counter-steer (drift catching)."""
        if self.speed < 10.0:
            return 0.0
        beta = wrap_angle(self.vel_head - self.yaw)
        if abs(beta) < 0.08:
            return 0.0
        return clamp(1.1 * (beta - math.copysign(0.08, beta)), -0.3, 0.3)

    def _ai_longitudinal(self, v_t, plan):
        """Convert target speed `v_t` and profile feed-forward `a_ref` into (throttle, brake) pedals."""
        v, dt, p = self.speed, self.dt, self.pers
        err = v_t - v
        a_ff = plan["a_ref"] if v > v_t * 0.9 or plan["a_ref"] < -4.0 else 0.0     # profile feed-forward
        cap = 14.0
        if p["pid"]:
            u = self.pid.step(err, dt)
            thr = clamp(u / 3.0, 0.0, 1.0)
            brk = clamp(-(u + 0.9 * a_ff) / cap, 0.0, 1.0) if (u + 0.9 * a_ff) < 0 else 0.0
            # smooth braking: slew-rate limit pedal application
            brk = min(brk, self.brake_cmd + 14.0 * dt) if brk > self.brake_cmd else brk
        else:
            thr = clamp(0.5 * err, 0.0, 1.0)
            brk = clamp(-0.35 * err - 0.8 * a_ff / cap, 0.0, 1.0)
        self.brake_cmd = brk
        if p["circle"] and thr > 0.0:                     # friction-circle throttle on corner exit
            mu = self.model["mu_dry"] * self._grip_scale()
            a_max = max(2.0, mu * (self.model["g"] + self.model["k_df"] * v * v) * 0.95)
            thr = min(thr, 0.12 + math.sqrt(max(0.0, 1.0 - (v * abs(self.yaw_rate) / a_max) ** 2)))
        if brk > 0.02:
            thr = 0.0
        return thr, brk

    def _rookie_events(self, idx):
        """Trigger occasional late braking for the rookie personality inside the hairpin entry zone."""
        z = self.track.zones.get("hairpin")
        if not z or "late_prob" not in self.pers:
            return None
        s, e = z["start"], z["apex"]
        n = self.track.n
        inside = ((idx - s) % n) <= ((e - s) % n)
        if inside and not self.in_zone:
            self.rookie_late = self.rng.random() < self.pers["late_prob"]
        self.in_zone = inside
        return self.pers["late_scale"] if (inside and self.rookie_late) else None

    def _spotter(self):
        """Blind-spot guard + forward collision check using broadcast car positions."""
        self._spotter_vcap = None
        cars = self.race.get("cars")
        if not cars:
            return 0.0
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        push = 0.0
        v_cap = None
        for k, c in cars.items():
            if int(k) == self.number:
                continue
            dx, dy = c["x"] - self.pos[0], c["y"] - self.pos[1]
            along, side = dx * cy + dy * sy, -dx * sy + dy * cy
            if abs(along) < 6.5 and abs(side) < 3.4:
                mag = 3.4 - abs(side)
                direction = -1.0 if side > 0 else 1.0           # side > 0: other car is on my left -> go right
                if abs(side) < 0.3:
                    direction = 1.0 if self.number > int(k) else -1.0
                if abs(mag) > abs(push):
                    push = direction * mag
            if 2.0 < along < 10.5 and abs(side) < 1.8:
                other_v = float(c.get("v", self.speed))
                along_pred = along + (other_v - self.speed) * 0.35
                cap = max(0.0, other_v + math.sqrt(2.0 * 6.0 * max(0.0, along_pred - 9.0)) - 1.0)
                v_cap = cap if v_cap is None else min(v_cap, cap)
        self._spotter_vcap = v_cap
        return push

    def _plan(self, yellow, ahead_info):
        """Gather race flags, weather grip, and spotter inputs, then invoke `PathPlanner.plan`."""
        me = self._me()
        brake_scale = self._rookie_events(self.planner.idx) if self.planner.idx is not None else None
        slip = bool(me.get("slip"))
        kw = dict(grip_scale=self._grip_scale(), yellow=yellow, slip_active=slip, brake_scale=brake_scale,
                  side_push=self._spotter())
        if self._spotter_vcap is not None:
            kw["speed_cap"] = self._spotter_vcap
        if yellow and ahead_info:
            kw["ahead_gap"], kw["ahead_speed"] = ahead_info
        if me.get("finished") or self.race.get("phase") == "finished":
            kw["speed_cap"] = min(kw["speed_cap"], 22.0) if "speed_cap" in kw else 22.0
        return self.planner.plan(self.pos[0], self.pos[1], self.yaw, self.speed, self.dt,
                                 self.dets, **kw)

    def _ahead_info(self):
        """Return `(gap_m, speed_mps)` to the car immediately ahead for yellow-flag spacing."""
        me = self._me()
        n = me.get("ahead_n")
        if n is None or me.get("gap_ahead_m") is None:
            return None
        other = self.race.get("cars", {}).get(str(n), {})
        return (me["gap_ahead_m"], other.get("v", self.speed))

    # ------------------------------------------------------------------ main step
    def update(self):
        """Run one simulation tick: sense, poll LiDAR at 20 Hz, plan/recover, actuate, and send telemetry."""
        self.step_n += 1
        self._read_messages()
        self._sense()
        t = self.robot.getTime()
        ep = self.race.get("epoch", 0)
        if ep != self.epoch:
            self.epoch = ep
            self._reset()
        phase = self.race.get("phase", "countdown")
        yellow = bool(self.race.get("yellow"))
        keys = self._keys() if self.kb else set()            # polled every step, also during the countdown
        if self.is_hero:
            self._hero_toggle(keys)
        if self.prev_pos is not None:
            d = math.hypot(self.pos[0] - self.prev_pos[0], self.pos[1] - self.prev_pos[1])
            self.tires.update(d, self.speed * self.yaw_rate)
        self.prev_pos = self.pos

        if self.step_n % 6 == 0:                          # LiDAR runs at 20 Hz
            ranges = self.lidar.getRangeImage()
            idx = self.planner.idx if self.planner.idx is not None else self.track.nearest(self.pos[0], self.pos[1])
            self.dets = self.lp.detections(ranges, (self.pos[0], self.pos[1], self.yaw), self.track, idx)

        reverse_ai = False
        if phase == "countdown":                          # hold on the grid
            self.hold = True
            plan = self._plan(False, None)
            thr, brk, steer = 0.0, 1.0, 0.0
            boost_on = False
        else:
            self.hold = False
            plan = self._plan(yellow, self._ahead_info())
            if self.is_hero and not self.autopilot:
                thr, brk, steer, boost_want = self._manual(plan, yellow, keys)
            else:
                v_t = plan["v_target"]
                boost_want = False
                bm = self.pers["boost"]
                if not yellow and plan["boost_ok"]:
                    if bm == "straight":
                        boost_want = (self.boost.active or self.boost.charge > 0.95) and v_t > 55.0
                    elif bm == "lunge":
                        boost_want = plan["obstacle"]["boost"] or (self.boost.active and self.boost.charge > 0.02)
                if self.boost.active and plan["boost_ok"]:
                    v_t *= 1.07
                thr, brk = self._ai_longitudinal(v_t, plan)
                steer = plan["steer"] + self._counter_steer()
                if "noise" in self.pers:
                    self.noise += 0.08 * (self.rng.uniform(-1, 1) * self.pers["noise"] * 3.0 - self.noise)
                    steer += self.noise * (0.5 + min(1.0, self.speed / 40.0))

                # 3-state recovery machine: RACE -> REVERSE -> ALIGN -> RACE (supports 3-point U-turns)
                idx = plan["idx"]
                lat = plan["lat"]
                hw = plan["hw"]
                rl_h = self.track.rl_h[idx]
                h_err = wrap_angle(rl_h - self.yaw)
                target_h = rl_h - 0.6 * clamp(lat / max(hw, 1.0), -1.0, 1.0)
                err_rec = wrap_angle(target_h - self.yaw)
                if self._rec_state == "REVERSE":
                    self._rec_t += self.dt
                    reverse_ai = self.v_fwd > -5.5
                    thr, brk, boost_want = 0.0, 0.0, False
                    # In reverse, +steer swings nose right (decreases yaw), so steer opposite to err_rec
                    steer = clamp(-1.4 * err_rec, -0.48, 0.48)
                    rev_stalled = False
                    if self._rec_anchor is None:
                        self._rec_anchor = (self.pos[0], self.pos[1], t)
                    elif t - self._rec_anchor[2] >= 0.7:
                        if math.hypot(self.pos[0] - self._rec_anchor[0], self.pos[1] - self._rec_anchor[1]) < 0.35:
                            rev_stalled = True
                        self._rec_anchor = (self.pos[0], self.pos[1], t)
                    if (self._rec_t >= 0.6 and abs(h_err) < 1.2 and abs(lat) < hw - 2.0) or rev_stalled or self._rec_t >= 1.8:
                        self._rec_state = "ALIGN"
                        self._rec_t = 0.0
                        self._rec_anchor = None
                elif self._rec_state == "ALIGN":
                    self._rec_t += self.dt
                    v_align = 6.5 if abs(err_rec) > 0.7 else 11.0
                    thr, brk = self._ai_longitudinal(v_align, plan)
                    boost_want = False
                    steer = clamp(1.2 * err_rec, -0.48, 0.48)
                    fwd_stalled = False
                    if self._rec_anchor is None:
                        self._rec_anchor = (self.pos[0], self.pos[1], t)
                    elif t - self._rec_anchor[2] >= 0.7:
                        if math.hypot(self.pos[0] - self._rec_anchor[0], self.pos[1] - self._rec_anchor[1]) < 0.35:
                            fwd_stalled = True
                        self._rec_anchor = (self.pos[0], self.pos[1], t)
                    near_wall_bad = abs(lat) > hw - 1.3 and abs(err_rec) > 0.5
                    aligned = abs(h_err) < 0.45 and abs(lat) < hw - 1.2
                    if aligned and self._rec_t >= 0.3:
                        self._rec_state = "RACE"
                        self._rec_t = 0.0
                        self._rec_anchor = None
                        self._prog_anchor = None
                        self.pid.reset()
                    elif fwd_stalled or (self._rec_t >= 0.5 and near_wall_bad) or self._rec_t >= 2.0:
                        self._rec_state = "REVERSE"
                        self._rec_t = 0.0
                        self._rec_anchor = None
                else:
                    if self._prog_anchor is None:
                        prog = self.track.progress(self.pos[0], self.pos[1], idx)
                        self._prog_anchor = (prog, t)
                    else:
                        ap, at = self._prog_anchor
                        wrong_way = abs(h_err) > 1.7 and abs(self.v_fwd) < 9.0
                        if wrong_way or t - at >= 1.2:
                            prog = self.track.progress(self.pos[0], self.pos[1], idx)
                            moved = (prog - ap + 0.5 * self.track.length) % self.track.length - 0.5 * self.track.length
                            car_block = ((plan["obstacle"].get("ahead_r") is not None and
                                          plan["obstacle"]["ahead_r"] < 10.0) or self._spotter_vcap is not None)
                            stalled = abs(moved) < 1.5 and abs(self.v_fwd) < 4.0 and plan["v_target"] > 4.0
                            if (wrong_way or stalled) and not yellow and not car_block:
                                self._rec_state = "REVERSE" if (abs(lat) > hw - 2.5 or abs(self.v_fwd) < 2.5) else "ALIGN"
                                self._rec_t = 0.0
                                self._rec_anchor = None
                            else:
                                self._prog_anchor = (prog, t)
            boost_on = self.boost.update(self.dt, boost_want and not yellow)
            if brk > 0.02:
                boost_on = False

        # steering with rate limit
        rate = 2.2 if (self.is_hero and not self.autopilot) else 1.8
        steer = clamp(steer, -0.5, 0.5)
        self.delta += clamp(steer - self.delta, -rate * self.dt, rate * self.dt)
        self.drive.set_steer(self.delta)
        tq_scale = math.sqrt(self.tires.factor) * min(1.0, self._grip_scale() + 0.3)
        reverse = (self.is_hero and not self.autopilot and getattr(self, "_reverse", False)) or (
            phase != "countdown" and reverse_ai)
        self.drive.apply(thr, brk, self.speed, abs_on=self.pers["abs"], tcs_on=True, torque_scale=tq_scale,
                         boost=boost_on, reverse=reverse)
        self.last = {"throttle": thr, "brake": brk, "steer": self.delta}

        # status to the director (10 Hz) and HUD (15 Hz, focused car only)
        if t - self.t_last_tx >= 0.1:
            self.t_last_tx = t
            import json
            self.tx.send(json.dumps({"n": self.number, "boost": bool(boost_on), "mode": self.mode,
                                     "abs": self.drive.abs_active}).encode("utf-8"))
        if self.step_n % 8 == 0 and self.race.get("focus", 1) == self.number:
            self.hud.render(self._telemetry(boost_on), self.race)

    def _telemetry(self, boost_on):
        """Build the telemetry dictionary consumed by `TelemetryHUD.render`."""
        me = self._me()
        surf = SURFACE_GRIP.get(self._surface(), 1.0)
        return {"number": self.number, "name": self.name, "speed_kmh": self.speed * 3.6, "gear": self._gear(),
                "grip_pct": 100.0 * self.tires.factor * surf, "boost_charge": self.boost.charge,
                "boost_active": bool(boost_on), "slipstream": bool(me.get("slip")),
                "on_oil": self._surface() == "oil", "mode": self.mode if not self.is_hero else
                ("AUTOPILOT" if self.autopilot else "MANUAL+ASSIST")}

    # ------------------------------------------------------------------ hero manual mode
    def _hero_toggle(self, keys):
        """P toggles autopilot at any time (edge triggered)."""
        if KEY_P in keys and KEY_P not in self.prev_keys:
            self.autopilot = not self.autopilot
            self.mode = "AUTOPILOT" if self.autopilot else "MANUAL+ASSIST"
            self.pid.reset()
            self.m_thr = self.m_brk = self.m_steer = 0.0
            print("[HERO] %s" % ("autopilot engaged (press P to take over)" if self.autopilot else "manual control"))
        self.prev_keys = keys

    def _manual(self, plan, yellow, keys):
        """Map WASD/arrows + SPACE into smooth throttle/brake/steer with AI stability and safety assists."""
        dt, v = self.dt, self.speed
        up = KEY_W in keys or KEY_UP in keys
        down = KEY_S in keys or KEY_DOWN in keys
        left = KEY_A in keys or KEY_LEFT in keys
        right = KEY_D in keys or KEY_RIGHT in keys
        self._reverse = down and self.v_fwd < 0.8 and not up

        self.m_thr += clamp((1.0 if up else 0.0) - self.m_thr, -6.0 * dt, 3.0 * dt)
        brake_t = 1.0 if (down and not self._reverse) else 0.0
        self.m_brk += clamp(brake_t - self.m_brk, -8.0 * dt, 5.0 * dt)
        key_steer = (1.0 if left else 0.0) - (1.0 if right else 0.0)
        self.m_steer += clamp(key_steer - self.m_steer, -4.0 * dt, 2.5 * dt)
        # speed-sensitive steering: the key commands a fraction of ~18 m/s^2 of lateral acceleration
        dmax = min(0.45, math.atan(0.9 * self.model["wheelbase"] * 18.0 / (v * v + 25.0)))
        steer = self.m_steer * dmax
        thr, brk = self.m_thr, self.m_brk

        # ---- AI assists
        steer += self._counter_steer()                                    # stability / drift catch
        hw, lat = plan["hw"], plan["lat"]
        if abs(lat) > hw - 1.2 and key_steer * lat >= 0 and v > 8.0:      # edge guard: steer back
            steer += clamp(-0.0045 * (abs(lat) - (hw - 1.2)) * math.copysign(1, lat) * v, -0.08, 0.08)
            thr *= 0.5
        ob = plan["obstacle"]
        if ob["ahead_r"] is not None and ob["ahead_r"] < 0.6 * v + 5.0 and self.planner.obst.closing > 4.0:
            brk = max(brk, clamp(0.12 * (self.planner.obst.closing), 0.0, 1.0))   # collision mitigation
            thr = 0.0
        if yellow and v > plan["v_target"]:                                # safety-car speed limiter (60 %)
            thr = 0.0
            if v > 1.1 * plan["v_target"]:
                brk = max(brk, 0.4)
        if brk > 0.02:
            thr = 0.0
        return thr, brk, steer, (KEY_SPACE in keys)


def main():
    """Entry point called by Webots when launching the `race_driver` controller."""
    from controller import Robot
    robot = Robot()
    driver = RaceDriver(robot, sys.argv[1:])
    while robot.step(driver.ts) != -1:
        driver.update()


if __name__ == "__main__":
    main()
