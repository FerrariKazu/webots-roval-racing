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
import json

try:
    from architectures import build_architecture  # noqa: E402
except ImportError:
    build_architecture = None

USE_ARCH_ACTUATORS = False  # set True to let architectures.py replace AI pedal/steer outputs
if build_architecture:
    USE_ARCH_ACTUATORS = True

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
    # Boost lasts 4 s, takes 12 s to recharge, and unlocks at 30% charge.
    DURATION, RECHARGE, REARM = 4.0, 12.0, 0.30
    # Boost multiplies wheel torque by 1.30x and top wheel speed by 1.10x.
    TORQUE_MULT, SPEED_MULT = 1.30, 1.10

    def __init__(self):
        # Start with a full, unlocked boost tank.
        self.reset()

    def reset(self):
        """Restore full boost charge and unlock the system."""
        # Full charge (1.0), inactive, and not locked out.
        self.charge, self.active, self.locked = 1.0, False, False

    def update(self, dt, want):
        """Drain boost while active (4 s) or recharge (12 s); lock until 30% rearm if emptied."""
        # Clear lockout once charge recovers past the rearm threshold.
        if self.locked and self.charge >= self.REARM:
            self.locked = False  # allow boost to be triggered again
        # Engage boost only if requested, unlocked, and above 2% charge.
        self.active = bool(want) and not self.locked and self.charge > 0.02
        # Drain or recharge depending on whether boost is active this tick.
        if self.active:
            # Subtract elapsed fraction of total boost duration, floored at 0.
            self.charge = max(0.0, self.charge - dt / self.DURATION)
            # Lock out boost when the tank hits zero so it must recharge to 30%.
            if self.charge <= 0.0:
                self.active, self.locked = False, True  # stop boost and set lockout
        else:
            # Refill charge linearly toward 1.0 over the recharge period.
            self.charge = min(1.0, self.charge + dt / self.RECHARGE)
        # Return whether boost is active on this step.
        return self.active


class TireModel:
    """Grip degrades with distance and cornering load; grip% also reflects the surface."""

    def __init__(self):
        # Start on fresh tyres with zero accumulated wear.
        self.wear = 0.0

    def update(self, dist, lat_acc):
        """Accumulate tyre wear from distance travelled and lateral acceleration load."""
        # Scale base distance wear up to 3x under high lateral G-load (capped at 20 m/s^2).
        self.wear += dist * 1.0e-5 * (1.0 + 2.0 * min(1.0, abs(lat_acc) / 20.0))

    @property
    def factor(self):
        """Remaining tyre grip multiplier, floored at 70%."""
        # Never let worn tyres drop below 70% grip.
        return max(0.70, 1.0 - self.wear)


class Drivetrain:
    """Four velocity-controlled wheel motors: rear-wheel drive, 4-wheel brakes, ABS and TCS."""
    # Front-biased brake torque split (100% front, 80% rear).
    BIAS = {"fl": 1.0, "fr": 1.0, "rl": 0.8, "rr": 0.8}

    def __init__(self, robot, ts, model):
        # Store vehicle physics constants for wheel-speed and torque math.
        self.m = model
        # Convert millisecond timestep to seconds for wheel differentiation.
        self.dt = ts / 1000.0
        # Wheel corner tags: front-left, front-right, rear-left, rear-right.
        self.tags = ("fl", "fr", "rl", "rr")
        # Grab all four drive wheel motor devices.
        self.wheel = {t: robot.getDevice("wheel_" + t) for t in self.tags}
        # Grab all four steering hinge motor devices.
        self.steer = {t: robot.getDevice("steer_" + t) for t in self.tags}
        # Grab all four wheel position sensors for angular speed estimation.
        self.ps = {t: robot.getDevice("ps_" + t) for t in self.tags}
        # Previous wheel angles (None until the first sensor reading arrives).
        self.prev = {t: None for t in self.tags}
        # Estimated angular speed (rad/s) for each wheel.
        self.omega = {t: 0.0 for t in self.tags}
        # Initialize each wheel sensor, drive motor, and steering joint.
        for t in self.tags:
            self.ps[t].enable(ts)  # sample wheel encoder at the basic timestep
            self.wheel[t].setPosition(INF)  # put wheel motor in velocity-control mode
            self.wheel[t].setVelocity(0.0)  # start with zero target wheel speed
            self.wheel[t].setAvailableTorque(0.0)  # start coasting with zero torque
            self.steer[t].setPosition(0.0)  # center steering angle
        # Clamp future torque commands to the weakest motor's hardware limit.
        self.max_tq = min(w.getMaxTorque() for w in self.wheel.values())
        # Flags set when ABS or TCS intervenes on the current step.
        self.abs_active = False
        self.tcs_active = False  # cleared each tick in apply()

    def read_wheels(self):
        """Differentiate wheel position sensors to estimate angular speed (rad/s) for ABS and TCS."""
        # Update angular speed estimate for each of the four wheels.
        for t in self.tags:
            a = self.ps[t].getValue()  # read current cumulative wheel angle (rad)
            # Compute |d(angle)/dt| if we have a valid previous non-NaN sample.
            if self.prev[t] is not None and a == a:
                self.omega[t] = abs(a - self.prev[t]) / self.dt  # angular speed in rad/s
            self.prev[t] = a  # save current angle for next tick

    def set_steer(self, delta):
        """Apply Ackermann steering geometry to the front wheels (rear axle stays straight)."""
        # Unpack wheelbase and track width for Ackermann angles.
        L, T = self.m["wheelbase"], self.m["track_width"]
        # Tangent of center steering angle.
        td = math.tan(delta)
        dl = math.atan2(L * td, L - 0.5 * T * td)      # Ackermann: left wheel is inner for delta > 0
        dr = math.atan2(L * td, L + 0.5 * T * td)      # right wheel Ackermann angle
        self.steer["fl"].setPosition(dl)  # command front-left steering joint
        self.steer["fr"].setPosition(dr)  # command front-right steering joint
        self.steer["rl"].setPosition(0.0)  # keep rear-left wheel straight
        self.steer["rr"].setPosition(0.0)  # keep rear-right wheel straight

    def apply(self, throttle, brake, v, abs_on=True, tcs_on=True, torque_scale=1.0, boost=None, reverse=False):
        """Drive the 4 wheel motors with 4-wheel braking (ABS), rear-wheel drive (TCS), or reverse."""
        # Wheel radius in meters.
        r = self.m["wheel_radius"]
        # Expected free-rolling wheel angular speed (rad/s) at vehicle speed v.
        vw = max(v, 0.0) / r
        # Nominal per-rear-wheel drive torque from total drive force.
        drive_nom = self.m["drive_force"] * r / 2.0
        # Top wheel angular speed, raised when boost is active.
        vmax_w = self.m["vmax"] / r * (BoostSystem.SPEED_MULT if boost else 1.0)
        # Torque multiplier from boost if active.
        tq_mult = BoostSystem.TORQUE_MULT if boost else 1.0
        # Reset intervention flags before evaluating this step's commands.
        self.abs_active = self.tcs_active = False
        # Braking takes priority over throttle and reverse.
        if brake > 0.02:
            # Apply proportional braking torque to all four wheels.
            for t in self.tags:
                tq = brake * self.m["brake_torque"] * self.BIAS[t]  # raw brake torque with axle bias
                # Cut brake torque to 35% if wheel speed drops >18% below road speed (ABS).
                if abs_on and v > 6.0 and (vw - self.omega[t]) > 0.18 * vw:
                    tq *= 0.35  # release pressure to prevent lockup
                    self.abs_active = True  # flag ABS active for telemetry
                self.wheel[t].setVelocity(0.0)  # brake toward zero wheel speed
                self.wheel[t].setAvailableTorque(clamp(tq, 0.0, self.max_tq))  # apply clamped brake torque
        elif throttle > 0.01:
            # Freewheel the front axle under rear-wheel drive.
            for t in ("fl", "fr"):
                self.wheel[t].setAvailableTorque(0.0)  # zero torque on front wheels
            # Drive the rear axle with optional traction control.
            for t in ("rl", "rr"):
                tq = throttle * drive_nom * torque_scale * tq_mult  # requested rear wheel torque
                # Halve torque if rear wheel spins >30% + 6 rad/s faster than road speed (TCS).
                if tcs_on and v > 3.0 and self.omega[t] > 1.3 * vw + 6.0:
                    tq *= 0.5  # cut power to regain rear traction
                    self.tcs_active = True  # flag TCS active
                self.wheel[t].setVelocity(vmax_w)  # set target top wheel speed
                self.wheel[t].setAvailableTorque(clamp(tq, 0.0, self.max_tq))  # apply clamped drive torque
        elif reverse:
            # Leave front wheels unpowered while reversing.
            for t in ("fl", "fr"):
                self.wheel[t].setAvailableTorque(0.0)  # coast front axle
            # Spin rear wheels backward at fixed speed and torque.
            for t in ("rl", "rr"):
                self.wheel[t].setVelocity(-18.0)  # reverse angular speed (rad/s)
                self.wheel[t].setAvailableTorque(850.0)  # reverse torque limit
        else:
            # Coast with all four motors unpowered when no pedal or reverse is active.
            for t in self.tags:
                self.wheel[t].setAvailableTorque(0.0)  # zero torque on all wheels


class RaceDriver:
    """Main Webots robot controller: handles sensors, planning, recovery, HUD, and hero manual input."""

    def __init__(self, robot, args=None):
        # Store Webots Robot instance.
        self.robot = robot
        # Normalize controllerArgs to a list.
        args = list(args or [])
        # Pick personality name from controllerArgs[0], defaulting to apex_pro.
        self.pname = args[0] if args else "apex_pro"
        # Read simulation basic time step in milliseconds.
        self.ts = int(robot.getBasicTimeStep())
        # Convert basic time step to seconds.
        self.dt = self.ts / 1000.0
        # Parse "number:name" from robot customData.
        cd = (robot.getCustomData() or "0:DRIVER").split(":", 1)
        # Parse car number safely, falling back to 0 if malformed.
        try:
            self.number = int(cd[0])
        except ValueError:
            self.number = 0  # fallback car number when customData has no integer prefix
        # Use name from customData or fall back to default name for this personality.
        self.name = cd[1] if len(cd) > 1 else DEFAULT_NAMES.get(self.pname, "DRIVER")
        # Flag whether this car is the player-controlled hero car.
        self.is_hero = self.pname == "hero"
        # Hero starts in manual+assist; all other cars start in AI autopilot.
        self.autopilot = not self.is_hero
        # Copy personality tuning dict so per-car edits don't mutate the global table.
        self.pers = dict(PERSONALITIES["hero_auto" if self.is_hero else self.pname])
        # Copy base vehicle physics parameters.
        self.model = dict(VEHICLE_MODEL)
        # Load track geometry, racing line, and track-specific model overrides.
        self.track = Track.load()
        # Merge any track-level vehicle model overrides into this car's model.
        self.model.update(self.track.model)
        # Seed a deterministic per-car RNG for rookie mistakes and steering noise.
        self.rng = random.Random(1000 + self.number)
        self.arch = build_architecture(self.pname, car_id=self.number) if build_architecture else None
        self.arch_name = self.arch.name if self.arch else self.pname
        self.arch_replan_ms = 0.0
        self._last_spotter_push = 0.0
        # devices
        self.gps = robot.getDevice("gps"); self.gps.enable(self.ts)  # 3D position and velocity vector
        self.imu = robot.getDevice("imu"); self.imu.enable(self.ts)  # roll/pitch/yaw orientation
        self.gyro = robot.getDevice("gyro"); self.gyro.enable(self.ts)  # angular velocity (yaw rate)
        self.compass = robot.getDevice("compass"); self.compass.enable(self.ts)  # heading sensor
        self.lidar = robot.getDevice("lidar"); self.lidar.enable(self.ts * 6)  # 20 Hz LiDAR scan
        self.rx = robot.getDevice("rx"); self.rx.enable(self.ts); self.rx.setChannel(1)  # director broadcast receiver
        self.tx = robot.getDevice("tx"); self.tx.setChannel(2)  # car-to-director status transmitter
        # Initialize on-screen telemetry HUD renderer.
        self.hud = TelemetryHUD(robot.getDevice("hud"), self.track)
        # Only the hero car reads keyboard input.
        self.kb = None
        if self.is_hero:
            self.kb = robot.getKeyboard()  # grab Webots keyboard handle
            self.kb.enable(self.ts)  # poll keyboard every basic timestep
        # Create drivetrain controller for the four wheel and steer motors.
        self.drive = Drivetrain(robot, self.ts, self.model)
        # Create LiDAR obstacle/slipstream processor from sensor specs.
        self.lp = LidarProcessor(self.lidar.getFov(), self.lidar.getHorizontalResolution(), self.lidar.getMaxRange())

        # Extract planner-relevant personality keys and build the path planner.
        params = {k: self.pers[k] for k in ("steer", "speed_factor", "brake_scale", "wide", "style", "aggr",
                                            "side_gap", "jitter") if k in self.pers}
        self.planner = PathPlanner(self.track, params)  # geometric + obstacle path planner
        # Longitudinal speed PID controller.
        self.pid = PID(1.1, 0.25, 0.04)
        # Push-to-pass boost state machine.
        self.boost = BoostSystem()
        # Tyre wear tracker.
        self.tires = TireModel()

        # Latest race state dict received from the Race Director.
        self.race = {}
        # Last seen race epoch (used to detect restarts/resets).
        self.epoch = -1
        # Timestamp of last status packet sent to the director.
        self.t_last_tx = 0.0
        # Simulation step counter for 20 Hz LiDAR and 15 Hz HUD throttling.
        self.step_n = 0
        # Keyboard keys held on the previous step (for edge-triggered toggles).
        self.prev_keys = set()
        # Current 3D world position (x, y, z).
        self.pos = (0.0, 0.0, 0.0)
        # Previous 3D position for distance-based tyre wear.
        self.prev_pos = None
        # Current vehicle yaw angle (rad).
        self.yaw = 0.0
        # Scalar ground speed (m/s).
        self.speed = 0.0
        # Signed speed along the car's forward axis (negative when reversing).
        self.v_fwd = 0.0
        # Direction of travel (velocity vector angle, or yaw when nearly stopped).
        self.vel_head = 0.0
        # Yaw angular velocity around Z (rad/s).
        self.yaw_rate = 0.0
        # Latest LiDAR obstacle detections.
        self.dets = []
        # Rate-limited steering angle actually sent to the wheels.
        self.delta = 0.0
        # Smoothed manual throttle, brake, and steer inputs.
        self.m_thr = self.m_brk = self.m_steer = 0.0
        # Previous AI brake command for brake slew-rate limiting.
        self.brake_cmd = 0.0
        # Filtered steering noise state (used by chaotic_rookie).
        self.noise = 0.0
        # Whether rookie rolled a late-brake event on this hairpin entry.
        self.rookie_late = False
        # Whether the car was inside the hairpin zone on the previous tick.
        self.in_zone = False
        # True while holding on the starting grid during countdown.
        self.hold = True
        # Speed cap (m/s) imposed by the spotter when following closely.
        self._spotter_vcap = None
        # Recovery state machine mode: "RACE", "REVERSE", or "ALIGN".
        self._rec_state = "RACE"
        # Time spent in the current recovery state (seconds).
        self._rec_t = 0.0
        # (x, y, t) anchor used to detect stalls during recovery.
        self._rec_anchor = None
        # (progress, t) anchor used to detect lack of forward progress in RACE mode.
        self._prog_anchor = None
        # Last applied pedal and steering commands.
        self.last = {"throttle": 0.0, "brake": 1.0, "steer": 0.0}
        # Mode label shown in HUD and director telemetry.
        self.mode = "MANUAL+ASSIST" if self.is_hero else "AI"
        # Log startup identity and personality to the Webots console.
        print("[%s] #%d %s ready (%s)" % (robot.getName(), self.number, self.name, self.pers["label"]))
        print("[ARCH] #%d %s -> %s" % (self.number, self.pname, self.arch_name))
        # Print keyboard controls if this is the hero car.
        if self.is_hero:
            print("[HERO] W/Up throttle | S/Down brake | A,D/Left,Right steer | SPACE boost/DRS | P autopilot toggle")

    # ------------------------------------------------------------------ io
    def _read_messages(self):
        """Drain the channel-1 receiver queue and keep the latest Race Director state broadcast."""
        # Consume every queued packet so we always act on the freshest state.
        while self.rx.getQueueLength() > 0:
            # Read packet payload as string (with bytes fallback for older Webots APIs).
            try:
                msg = self.rx.getString()  # preferred Webots string getter
            except Exception:
                msg = bytes(self.rx.getBytes()).decode("utf-8")  # fallback byte decoding
            self.rx.nextPacket()  # pop packet from the receiver queue
            # Parse JSON payload, ignoring malformed packets.
            try:
                import json  # local import for JSON decoding
                data = json.loads(msg)  # decode director broadcast
            except ValueError:
                continue  # skip corrupt or partial JSON
            # Keep only director state broadcasts.
            if data.get("type") == "state":
                self.race = data  # overwrite cached race state

    def _sense(self):
        """Read GPS, IMU, Gyro, and wheel encoders; compute signed forward speed `v_fwd`."""
        # Read 3D world position from GPS.
        self.pos = tuple(self.gps.getValues())
        # Read yaw angle (index 2 of roll/pitch/yaw) from IMU.
        self.yaw = self.imu.getRollPitchYaw()[2]
        # Read scalar speed magnitude from GPS.
        self.speed = self.gps.getSpeed()
        # Read 3D velocity vector to compute signed forward speed and travel heading.
        sv = self.gps.getSpeedVector()
        # Project velocity onto the car's heading vector.
        self.v_fwd = sv[0] * math.cos(self.yaw) + sv[1] * math.sin(self.yaw)
        # Use velocity vector angle above 3 m/s; fall back to body yaw at low speed.
        if self.speed > 3.0:
            self.vel_head = math.atan2(sv[1], sv[0])  # direction of motion
        else:
            self.vel_head = self.yaw  # avoid noisy atan2 near standstill
        # Read Z-axis yaw rate (rad/s) from gyro.
        self.yaw_rate = self.gyro.getValues()[2]
        # Update wheel angular speeds from wheel position sensors.
        self.drive.read_wheels()

    def _me(self):
        """Return this car's entry from the latest director broadcast (empty dict if unavailable)."""
        # Look up our car number (string key in JSON) in the director's cars dict.
        return self.race.get("cars", {}).get(str(self.number), {})

    def _keys(self):
        """Collect currently pressed keyboard codes, filtering out Shift+W (director weather toggle)."""
        # Start with empty key set and read first queued key code.
        keys, raw = set(), self.kb.getKey()
        # Drain Webots keyboard buffer (-1 marks end of queue).
        while raw != -1:
            code = raw & KEY_MASK  # strip modifier flags to get base key code
            if code == KEY_W and (raw & SHIFT_FLAG):      # Shift+W belongs to the weather toggle
                raw = self.kb.getKey()  # advance to next key without recording W
                continue  # skip adding W so weather toggle doesn't accelerate the car
            keys.add(code)  # record pressed key
            raw = self.kb.getKey()  # fetch next key in queue
        # Return all active key codes for this tick.
        return keys

    # ------------------------------------------------------------------ reset
    def _reset(self):
        """Reset planner, PID, boost, tyre wear, and recovery state on director epoch change."""
        # Reset path planner state and cached index.
        if self.arch is not None:
            self.arch.reset()
        self.arch_replan_ms = 0.0
        # self._last_spotter_push = 0.0

        self.planner.reset()
        # Clear PID integral and derivative history.
        self.pid.reset()
        # Restore full boost charge.
        self.boost.reset()
        # Fit a fresh set of tyres.
        self.tires = TireModel()
        # Center rate-limited steering angle.
        self.delta = 0.0
        # Zero smoothed manual inputs.
        self.m_thr = self.m_brk = self.m_steer = 0.0
        # Zero previous AI brake command.
        self.brake_cmd = 0.0
        # Clear stale LiDAR detections.
        self.dets = []
        # Clear previous position so first step doesn't jump tyre wear.
        self.prev_pos = None
        # Reset rookie late-brake flag.
        self.rookie_late = False
        # Hold on grid until race starts.
        self.hold = True
        # Clear spotter speed cap.
        self._spotter_vcap = None
        # Return recovery state machine to normal racing.
        self._rec_state = "RACE"
        # Reset recovery timer.
        self._rec_t = 0.0
        # Clear recovery stall anchor.
        self._rec_anchor = None
        # Clear race progress stall anchor.
        self._prog_anchor = None

    # ------------------------------------------------------------------ control laws
    def _gear(self):
        """Map current speed (km/h) to a 1..7 display gear."""
        # Convert m/s to km/h.
        kmh = self.speed * 3.6
        # Start in 1st gear.
        g = 1
        # Find the highest upshift threshold exceeded by current speed.
        for i, thr in enumerate(GEAR_KMH):
            if kmh >= thr:
                g = i + 1  # bump gear index (1-based)
        # Clamp display gear to 7th.
        return min(7, g)

    def _surface(self):
        """Current surface tag ('dry', 'wet', 'oil', 'curb', 'grass') reported by the director."""
        # Default to 'dry' if no director entry is present yet.
        return self._me().get("surf", "dry")

    def _grip_scale(self):
        """Effective dry-relative grip multiplier combining weather and tyre wear."""
        # Apply wet track grip penalty when rain is active.
        weather = SURFACE_GRIP["wet"] if self.race.get("wet") else 1.0
        # Combine weather and tyre wear, floored at 0.30.
        return clamp(weather * self.tires.factor, 0.3, 1.0)

    def _counter_steer(self):
        """Yaw-rate / slip-angle based counter-steer (drift catching)."""
        # Skip counter-steer at low speeds where slip angle is noisy.
        if self.speed < 10.0:
            return 0.0  # no drift correction below 10 m/s
        # Compute sideslip angle (travel direction minus car heading).
        beta = wrap_angle(self.vel_head - self.yaw)
        # Ignore small slip angles inside a 0.08 rad deadband.
        if abs(beta) < 0.08:
            return 0.0  # within normal cornering slip
        # Steer into the slide proportionally past the deadband, capped at +/-0.3 rad.
        return clamp(1.1 * (beta - math.copysign(0.08, beta)), -0.3, 0.3)

    def _ai_longitudinal(self, v_t, plan):
        """Convert target speed `v_t` and profile feed-forward `a_ref` into (throttle, brake) pedals."""
        # Alias speed, timestep, and personality dict for readability.
        v, dt, p = self.speed, self.dt, self.pers
        # Positive error means we need to accelerate; negative means slow down.
        err = v_t - v
        a_ff = plan["a_ref"] if v > v_t * 0.9 or plan["a_ref"] < -4.0 else 0.0     # profile feed-forward
        # Max expected deceleration (m/s^2) used to normalize brake pedal output.
        cap = 14.0
        # Use PID + feed-forward when enabled, otherwise simple proportional control.
        if p["pid"]:
            u = self.pid.step(err, dt)  # PID longitudinal acceleration demand
            thr = clamp(u / 3.0, 0.0, 1.0)  # scale positive demand into [0, 1] throttle
            brk = clamp(-(u + 0.9 * a_ff) / cap, 0.0, 1.0) if (u + 0.9 * a_ff) < 0 else 0.0  # brake on negative demand
            # smooth braking: slew-rate limit pedal application
            brk = min(brk, self.brake_cmd + 14.0 * dt) if brk > self.brake_cmd else brk
        else:
            thr = clamp(0.5 * err, 0.0, 1.0)  # proportional throttle fallback
            brk = clamp(-0.35 * err - 0.8 * a_ff / cap, 0.0, 1.0)  # proportional + FF brake fallback
        # Remember brake command for next tick's slew-rate limiter.
        self.brake_cmd = brk
        if p["circle"] and thr > 0.0:                     # friction-circle throttle on corner exit
            mu = self.model["mu_dry"] * self._grip_scale()  # available surface friction
            a_max = max(2.0, mu * (self.model["g"] + self.model["k_df"] * v * v) * 0.95)  # total grip budget with downforce
            thr = min(thr, 0.12 + math.sqrt(max(0.0, 1.0 - (v * abs(self.yaw_rate) / a_max) ** 2)))  # trim throttle by lateral G used
        # Never overlap throttle and brake.
        if brk > 0.02:
            thr = 0.0  # cut throttle whenever braking
        # Return (throttle, brake) pedal values in [0, 1].
        return thr, brk

    def _rookie_events(self, idx):
        """Trigger occasional late braking for the rookie personality inside the hairpin entry zone."""
        # Look up hairpin track zone; bail if missing or not a rookie personality.
        z = self.track.zones.get("hairpin")
        if not z or "late_prob" not in self.pers:
            return None  # no late-brake event for non-rookie cars
        # Unpack hairpin start and apex waypoint indices.
        s, e = z["start"], z["apex"]
        # Total number of track waypoints for wraparound indexing.
        n = self.track.n
        # Check whether current waypoint index is inside [start, apex] modulo n.
        inside = ((idx - s) % n) <= ((e - s) % n)
        # Roll once upon entering the hairpin zone to decide if rookie brakes late.
        if inside and not self.in_zone:
            self.rookie_late = self.rng.random() < self.pers["late_prob"]  # random late-brake trigger
        # Save zone membership for edge detection next tick.
        self.in_zone = inside
        # Return late-brake scale while inside the zone on a triggered roll.
        return self.pers["late_scale"] if (inside and self.rookie_late) else None

    def _spotter(self):
        """Blind-spot guard + forward collision check using broadcast car positions."""
        # Reset forward speed cap before scanning other cars.
        self._spotter_vcap = None
        # Read latest car positions from the director broadcast.
        cars = self.race.get("cars")
        if not cars:
            return 0.0  # no other cars reported yet
        # Precompute heading unit vector components.
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        # Lateral avoidance push (+ left, - right) and tightest forward speed cap.
        push = 0.0
        v_cap = None  # None means no car blocking directly ahead
        # Inspect every other car in the race.
        for k, c in cars.items():
            if int(k) == self.number:
                continue  # skip ourselves
            # Vector from our car to the other car in world XY.
            dx, dy = c["x"] - self.pos[0], c["y"] - self.pos[1]
            # Transform into car-local coordinates: longitudinal (along) and lateral (side, +left).
            along, side = dx * cy + dy * sy, -dx * sy + dy * cy
            # Side-by-side proximity check: push away if another car is overlapping our box.
            if abs(along) < 6.5 and abs(side) < 3.4:
                mag = 3.4 - abs(side)  # overlap depth in meters
                direction = -1.0 if side > 0 else 1.0           # side > 0: other car is on my left -> go right
                # Break near-zero lateral ties deterministically by car number.
                if abs(side) < 0.3:
                    direction = 1.0 if self.number > int(k) else -1.0  # higher car number yields left
                # Keep the strongest lateral push across all nearby cars.
                if abs(mag) > abs(push):
                    push = direction * mag  # signed lateral push magnitude
            # Forward cone check: cap speed if another car is 2..10.5 m directly ahead.
            if 2.0 < along < 10.5 and abs(side) < 1.8:
                other_v = float(c.get("v", self.speed))  # lead car speed (m/s)
                along_pred = along + (other_v - self.speed) * 0.35  # predicted gap after 0.35 s reaction
                cap = max(0.0, other_v + math.sqrt(2.0 * 6.0 * max(0.0, along_pred - 9.0)) - 1.0)  # safe following speed
                v_cap = cap if v_cap is None else min(v_cap, cap)  # keep lowest cap
        # Store forward speed cap for _plan().
        self._spotter_vcap = v_cap
        # Return lateral avoidance push to the planner.
        self._last_spotter_push = push
        return push

    def _plan(self, yellow, ahead_info):
        """Gather race flags, weather grip, and spotter inputs, then invoke `PathPlanner.plan`."""
        # Read this car's latest director status entry.
        me = self._me()
        # Check for rookie hairpin late-brake modifier if planner has a valid track index.
        brake_scale = self._rookie_events(self.planner.idx) if self.planner.idx is not None else None
        # Check whether the director says we are currently in a slipstream.
        slip = bool(me.get("slip"))
        # Pack grip, flag, slipstream, and spotter inputs for the planner.
        kw = dict(grip_scale=self._grip_scale(), yellow=yellow, slip_active=slip, brake_scale=brake_scale,
                  side_push=self._spotter())
        # Forward spotter speed cap if a car is directly ahead.
        if self._spotter_vcap is not None:
            kw["speed_cap"] = self._spotter_vcap  # limit speed to avoid rear-ending
        # Pass gap/speed to the car ahead during yellow flags for spacing control.
        if yellow and ahead_info:
            kw["ahead_gap"], kw["ahead_speed"] = ahead_info  # yellow-flag convoy spacing
        # Slow down to a 22 m/s cooldown pace after finishing the race.
        if me.get("finished") or self.race.get("phase") == "finished":
            kw["speed_cap"] = min(kw["speed_cap"], 22.0) if "speed_cap" in kw else 22.0  # post-finish cooldown cap
        # Run path planner and return target speed, steering, and obstacle info.
        return self.planner.plan(self.pos[0], self.pos[1], self.yaw, self.speed, self.dt,
                                 self.dets, **kw)

    def _arch_state(self, plan, yellow):
        ob = plan.get("obstacle") or {}
        ahead_r = ob.get("ahead_r")
        front_dist = float(ahead_r) if ahead_r is not None else 999.0
        idx = plan.get("idx", 0)
        lat = float(plan.get("lat", 0.0))
        hw = float(plan.get("hw", 8.0))
        rl_h = self.track.rl_h[idx] if 0 <= idx < self.track.n else self.yaw
        return {
            "speed": self.speed,
            "front_obstacle_dist": front_dist,
            "left_lane_clear": not bool(ob.get("left_blocked", False)),
            "spotter_clear": abs(self._last_spotter_push) < 0.4 and self._spotter_vcap is None,
            "wall_dist": max(0.0, hw - abs(lat)),
            "lane_error": clamp(-lat / max(hw * 0.5, 1.0), -2.0, 2.0),
            "heading_error": wrap_angle(rl_h - self.yaw),
            "yellow_flag": bool(yellow),
        }

    def _ahead_info(self):
        """Return `(gap_m, speed_mps)` to the car immediately ahead for yellow-flag spacing."""
        # Read our director entry.
        me = self._me()
        # Get car number and gap (meters) to the car ahead in race order.
        n = me.get("ahead_n")
        if n is None or me.get("gap_ahead_m") is None:
            return None  # no car ahead or gap not yet computed
        # Look up the car ahead's speed from the director broadcast.
        other = self.race.get("cars", {}).get(str(n), {})
        return (me["gap_ahead_m"], other.get("v", self.speed))  # (gap_m, speed_mps)

    # ------------------------------------------------------------------ main step
    def update(self):
        """Run one simulation tick: sense, poll LiDAR at 20 Hz, plan/recover, actuate, and send telemetry."""
        # Advance tick counter.
        self.step_n += 1
        # Drain incoming Race Director state broadcasts.
        self._read_messages()
        # Sample GPS, IMU, gyro, and wheel encoders.
        self._sense()
        # Current simulation time in seconds.
        t = self.robot.getTime()
        # Check if the director bumped the race epoch (restart/reset).
        ep = self.race.get("epoch", 0)
        if ep != self.epoch:
            self.epoch = ep  # sync local epoch
            self._reset()  # reset planner, PID, boost, tyres, and recovery state
        # Read current race phase and yellow-flag state.
        phase = self.race.get("phase", "countdown")
        yellow = bool(self.race.get("yellow"))  # True during safety-car / caution periods
        keys = self._keys() if self.kb else set()            # polled every step, also during the countdown
        # Handle P-key autopilot toggle for the hero car.
        if self.is_hero:
            self._hero_toggle(keys)  # edge-triggered manual/autopilot switch
        # Accumulate tyre wear from distance moved and lateral G since last tick.
        if self.prev_pos is not None:
            d = math.hypot(self.pos[0] - self.prev_pos[0], self.pos[1] - self.prev_pos[1])  # step distance (m)
            self.tires.update(d, self.speed * self.yaw_rate)  # wear scales with speed * yaw_rate
        # Save current position for next tick's distance calculation.
        self.prev_pos = self.pos

        if self.step_n % 6 == 0:                          # LiDAR runs at 20 Hz
            ranges = self.lidar.getRangeImage()  # raw LiDAR distance scan
            idx = self.planner.idx if self.planner.idx is not None else self.track.nearest(self.pos[0], self.pos[1])  # current track index
            self.dets = self.lp.detections(ranges, (self.pos[0], self.pos[1], self.yaw), self.track, idx)  # extract obstacle list

        # Default to forward driving unless AI recovery requests reverse.
        reverse_ai = False
        if phase == "countdown":                          # hold on the grid
            self.hold = True  # mark car as holding on starting grid
            plan = self._plan(False, None)  # keep planner index/preview warm
            thr, brk, steer = 0.0, 1.0, 0.0  # full brake, zero throttle, straight wheels
            boost_on = False  # no boost during countdown
            self.arch_replan_ms = 0.0
        else:
            # Race is live: release grid hold and run path planner.
            self.hold = False
            plan = self._plan(yellow, self._ahead_info())  # plan target speed, steering, and obstacles
            # Branch between manual+assist (hero) and AI autopilot.
            if self.is_hero and not self.autopilot:
                thr, brk, steer, boost_want = self._manual(plan, yellow, keys)  # manual pedals/steer + assists
                self.arch_replan_ms = 0.0
            else:
                arch_cmd = None
                if self.arch is not None:
                    arch_cmd = self.arch.plan(self._arch_state(plan, yellow), self.dt)
                    self.arch_replan_ms = float(arch_cmd.replan_ms)

                if USE_ARCH_ACTUATORS and arch_cmd is not None:
                    thr, brk, steer = arch_cmd.throttle, arch_cmd.brake, arch_cmd.steer * 0.5
                    boost_want = False
                else:
                    v_t = plan["v_target"]
                # Start from planner's target speed and no boost request.
                v_t = plan["v_target"]
                boost_want = False  # boost request flag for this step
                bm = self.pers["boost"]  # personality boost strategy ("straight", "lunge", "none")
                # Request boost on straights or overtakes when not under yellow flag.
                if not yellow and plan["boost_ok"]:
                    if bm == "straight":
                        boost_want = (self.boost.active or self.boost.charge > 0.95) and v_t > 55.0  # use on fast straights when nearly full
                    elif bm == "lunge":
                        boost_want = plan["obstacle"]["boost"] or (self.boost.active and self.boost.charge > 0.02)  # lunge past cars or drain active boost
                # Raise target speed by 7% while boost is actively pushing.
                if self.boost.active and plan["boost_ok"]:
                    v_t *= 1.07  # extra target speed headroom under boost
                # Compute AI throttle and brake from target speed.
                thr, brk = self._ai_longitudinal(v_t, plan)
                # Combine planned steering with slip-angle counter-steer.
                steer = plan["steer"] + self._counter_steer()
                # Add low-pass filtered steering noise for chaotic_rookie.
                if "noise" in self.pers:
                    self.noise += 0.08 * (self.rng.uniform(-1, 1) * self.pers["noise"] * 3.0 - self.noise)  # smooth random wander
                    steer += self.noise * (0.5 + min(1.0, self.speed / 40.0))  # scale wander with speed

                # 3-state recovery machine: RACE -> REVERSE -> ALIGN -> RACE (supports 3-point U-turns)
                idx = plan["idx"]  # nearest track waypoint index
                lat = plan["lat"]  # signed lateral offset from centerline (m)
                hw = plan["hw"]  # track half-width at idx (m)
                rl_h = self.track.rl_h[idx]  # racing-line heading at idx (rad)
                h_err = wrap_angle(rl_h - self.yaw)  # heading error relative to racing line
                target_h = rl_h - 0.6 * clamp(lat / max(hw, 1.0), -1.0, 1.0)  # angled heading back toward centerline
                err_rec = wrap_angle(target_h - self.yaw)  # heading error toward recovery target
                # State 1: REVERSE — back away from wall or wrong-way jam.
                if self._rec_state == "REVERSE":
                    self._rec_t += self.dt  # accumulate time in REVERSE
                    reverse_ai = self.v_fwd > -5.5  # cap reverse speed around 5.5 m/s
                    thr, brk, boost_want = 0.0, 0.0, False  # no forward throttle/brake/boost while reversing
                    # In reverse, +steer swings nose right (decreases yaw), so steer opposite to err_rec
                    steer = clamp(-1.4 * err_rec, -0.48, 0.48)
                    rev_stalled = False  # set if car stops moving in reverse (e.g. rear against wall)
                    # Check every 0.7 s whether reverse is actually moving the car.
                    if self._rec_anchor is None:
                        self._rec_anchor = (self.pos[0], self.pos[1], t)  # start stall window
                    elif t - self._rec_anchor[2] >= 0.7:
                        if math.hypot(self.pos[0] - self._rec_anchor[0], self.pos[1] - self._rec_anchor[1]) < 0.35:
                            rev_stalled = True  # moved < 0.35 m in 0.7 s -> rear blocked
                        self._rec_anchor = (self.pos[0], self.pos[1], t)  # reset stall window
                    # Switch to ALIGN once roughly pointed forward, stalled in reverse, or timed out at 1.8 s.
                    if (self._rec_t >= 0.6 and abs(h_err) < 1.2 and abs(lat) < hw - 2.0) or rev_stalled or self._rec_t >= 1.8:
                        self._rec_state = "ALIGN"  # transition to forward alignment
                        self._rec_t = 0.0  # reset state timer
                        self._rec_anchor = None  # clear stall anchor for ALIGN
                # State 2: ALIGN — drive slowly forward to straighten onto the track.
                elif self._rec_state == "ALIGN":
                    self._rec_t += self.dt  # accumulate time in ALIGN
                    v_align = 6.5 if abs(err_rec) > 0.7 else 11.0  # slower when still turning sharply
                    thr, brk = self._ai_longitudinal(v_align, plan)  # track alignment speed
                    boost_want = False  # never boost during recovery
                    steer = clamp(1.2 * err_rec, -0.48, 0.48)  # steer toward recovery target heading
                    fwd_stalled = False  # set if car gets stuck driving forward
                    # Check every 0.7 s whether forward alignment is making progress.
                    if self._rec_anchor is None:
                        self._rec_anchor = (self.pos[0], self.pos[1], t)  # start stall window
                    elif t - self._rec_anchor[2] >= 0.7:
                        if math.hypot(self.pos[0] - self._rec_anchor[0], self.pos[1] - self._rec_anchor[1]) < 0.35:
                            fwd_stalled = True  # moved < 0.35 m in 0.7 s -> front blocked
                        self._rec_anchor = (self.pos[0], self.pos[1], t)  # reset stall window
                    near_wall_bad = abs(lat) > hw - 1.3 and abs(err_rec) > 0.5  # pinned near wall facing wrong way
                    aligned = abs(h_err) < 0.45 and abs(lat) < hw - 1.2  # safely inside track and aligned
                    # Return to RACE once aligned for >= 0.3 s.
                    if aligned and self._rec_t >= 0.3:
                        self._rec_state = "RACE"  # resume normal racing
                        self._rec_t = 0.0  # reset recovery timer
                        self._rec_anchor = None  # clear recovery stall anchor
                        self._prog_anchor = None  # reset race progress monitor
                        self.pid.reset()  # clear integral windup from recovery
                    # Otherwise back up again if stalled, pinned at wall, or timed out at 2.0 s.
                    elif fwd_stalled or (self._rec_t >= 0.5 and near_wall_bad) or self._rec_t >= 2.0:
                        self._rec_state = "REVERSE"  # complete 3-point turn by reversing
                        self._rec_t = 0.0  # reset recovery timer
                        self._rec_anchor = None  # clear stall anchor
                # State 3: RACE — monitor for wrong-way facing or stalled track progress.
                else:
                    if self._prog_anchor is None:
                        prog = self.track.progress(self.pos[0], self.pos[1], idx)  # current along-track meters
                        self._prog_anchor = (prog, t)  # seed progress window
                    else:
                        ap, at = self._prog_anchor  # unpack anchored progress and timestamp
                        wrong_way = abs(h_err) > 1.7 and abs(self.v_fwd) < 9.0  # facing >~97 deg off-line at low speed
                        # Evaluate progress every 1.2 s (or immediately if facing wrong way).
                        if wrong_way or t - at >= 1.2:
                            prog = self.track.progress(self.pos[0], self.pos[1], idx)  # current track progress
                            moved = (prog - ap + 0.5 * self.track.length) % self.track.length - 0.5 * self.track.length  # signed delta around lap wrap
                            car_block = ((plan["obstacle"].get("ahead_r") is not None and
                                          plan["obstacle"]["ahead_r"] < 10.0) or self._spotter_vcap is not None)  # don't recover if queued behind traffic
                            stalled = abs(moved) < 1.5 and abs(self.v_fwd) < 4.0 and plan["v_target"] > 4.0  # stuck despite wanting to move
                            # Enter REVERSE or ALIGN if stuck/wrong-way and not blocked by caution or another car.
                            if (wrong_way or stalled) and not yellow and not car_block:
                                self._rec_state = "REVERSE" if (abs(lat) > hw - 2.5 or abs(self.v_fwd) < 2.5) else "ALIGN"  # reverse if near wall or stopped
                                self._rec_t = 0.0  # reset recovery timer
                                self._rec_anchor = None  # clear stall anchor
                            else:
                                self._prog_anchor = (prog, t)  # advance progress window
            # Update boost state machine (disallowed under yellow flag or braking).
            boost_on = self.boost.update(self.dt, boost_want and not yellow)
            if brk > 0.02:
                boost_on = False  # cancel boost if brakes are applied

        # steering with rate limit
        rate = 2.2 if (self.is_hero and not self.autopilot) else 1.8  # faster steering slew for manual hero
        steer = clamp(steer, -0.5, 0.5)  # cap steering command at +/-0.5 rad
        self.delta += clamp(steer - self.delta, -rate * self.dt, rate * self.dt)  # slew-limit steering angle
        self.drive.set_steer(self.delta)  # send Ackermann steering to front wheels
        tq_scale = math.sqrt(self.tires.factor) * min(1.0, self._grip_scale() + 0.3)  # scale torque gently with grip
        reverse = (self.is_hero and not self.autopilot and getattr(self, "_reverse", False)) or (
            phase != "countdown" and reverse_ai)  # allow reverse in manual or AI recovery (never during countdown)
        self.drive.apply(thr, brk, self.speed, abs_on=self.pers["abs"], tcs_on=True, torque_scale=tq_scale,
                         boost=boost_on, reverse=reverse)  # command wheel motors
        self.last = {"throttle": thr, "brake": brk, "steer": self.delta}  # store last applied commands

        # status to the director (10 Hz) and HUD (15 Hz, focused car only)
        if t - self.t_last_tx >= 0.1:
            self.t_last_tx = t  # update last-sent timestamp
            import json  # local import for status serialization
            self.tx.send(json.dumps({
                "n": self.number,
                "boost": bool(boost_on),
                "mode": self.mode,
                "abs": self.drive.abs_active,
                "arch": self.arch_name,
                "replan_ms": round(self.arch_replan_ms, 4),
            }).encode("utf-8"))  # send car status to director
        if self.step_n % 8 == 0 and self.race.get("focus", 1) == self.number:
            self.hud.render(self._telemetry(boost_on), self.race)  # redraw HUD when this car is focused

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
