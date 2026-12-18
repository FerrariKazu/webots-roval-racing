"""Path planning for the Roval AI drivers.

* Track          - loads worlds/track_waypoints.json (centre line + optimal racing line)
* speed_profile  - curvature / banking / downforce / friction-circle speed planner
* PurePursuit, Stanley - steering laws
* LidarProcessor - turns a 180 degree range image into on-track detections
* ObstacleLogic  - LiDAR overtaking / drafting / evasion decisions
* PathPlanner    - glue: steering, target speed, lateral offset

Pure python (no numpy) so it runs in any Webots Python install.
Frame convention (Webots ENU): x forward, y left, z up, yaw CCW positive.
"""
import json
import math
import os

# Single source of truth for the vehicle model. The track generator imports this
# and writes it into track_waypoints.json; the director applies the same aero.
VEHICLE_MODEL = {
    "g": 9.81,
    "mass": 800.0,            # kg (760 chassis + 4 x 10 wheels)
    "wheelbase": 3.0,         # m
    "track_width": 1.9,       # m
    "wheel_radius": 0.33,     # m
    "mu_dry": 1.6,            # coulomb friction tyre/dry_asphalt
    "mu_wet": 0.8,            # tyre/wet_asphalt
    "mu_oil": 0.08,           # tyre/oil_slick
    "grip_safety": 0.85,      # fraction of the friction limit the AI plans to use
    "air_density": 1.2,
    "cl_a": 3.0,              # downforce area  (m^2)
    "cd_a": 0.85,             # drag area       (m^2)
    "drive_force": 3394.0,    # N  (2 rear wheels x 560 Nm / 0.33 m)
    "brake_torque": 1400.0,   # Nm per wheel at full brake pedal
    "vmax": 80.0,             # m/s (288 km/h) wheel-motor speed cap
}
VEHICLE_MODEL["k_df"] = 0.5 * VEHICLE_MODEL["air_density"] * VEHICLE_MODEL["cl_a"] / VEHICLE_MODEL["mass"]
VEHICLE_MODEL["drag_coeff"] = 0.5 * VEHICLE_MODEL["air_density"] * VEHICLE_MODEL["cd_a"]


def wrap_angle(a):
    """Wrap any angle in radians into [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v, lo, hi):
    """Clamp scalar `v` between `lo` and `hi`."""
    return lo if v < lo else hi if v > hi else v


def smooth_series(vals, half_window, closed=True, passes=1):
    """Box-filter `vals` with window `2*half_window + 1`, wrapping around on closed loops."""
    n = len(vals)
    out = list(vals)
    for _ in range(passes):
        src = out
        out = []
        for i in range(n):
            acc, cnt = 0.0, 0
            for k in range(-half_window, half_window + 1):
                j = i + k
                if closed:
                    j %= n
                elif j < 0 or j >= n:
                    continue
                acc += src[j]
                cnt += 1
            out.append(acc / cnt)
    return out


def speed_profile(kappa, bank, ds, model, mu, brake_scale=1.0, accel_scale=1.0, vmax=None):
    """Feasible speed (m/s) at every sample of a closed path.

    Lateral limit includes banking and downforce:
        v^2 (|k| - mu*kdf) = g (mu cos b +/- sin b)
    followed by forward (traction/drive/drag) and backward (braking) passes that
    respect the friction circle. `brake_scale` > 1 means the driver believes it can
    brake later (late braker uses 1/0.85).
    """
    n = len(kappa)
    g, k = model["g"], model["k_df"]
    mu_u = mu * model["grip_safety"]
    vcap = vmax if vmax else model["vmax"]
    ds_l = list(ds) if isinstance(ds, (list, tuple)) else [ds] * n
    force, cd, m = model["drive_force"], model["drag_coeff"], model["mass"]

    # Step 1: steady-state cornering speed at each sample (balanced against banking + downforce).
    v = [vcap] * n
    for i in range(n):
        ka = abs(kappa[i])
        sgn = 1.0 if kappa[i] >= 0 else -1.0
        num = g * (mu_u * math.cos(bank[i]) + sgn * math.sin(bank[i]))
        den = ka - mu_u * k
        if num <= 0:
            v[i] = min(vcap, 6.0)
        elif den > 1e-9:
            v[i] = min(vcap, math.sqrt(num / den))

    def avail(vi, i):
        """Remaining longitudinal acceleration budget (m/s^2) after lateral load on the friction circle."""
        grip = mu_u * (g + k * vi * vi)
        al = vi * vi * abs(kappa[i])
        return math.sqrt(max(0.0, grip * grip - al * al))

    # Step 2: two forward (acceleration) + backward (braking) passes around the closed loop.
    for _ in range(2):
        for j in range(2 * n):
            i, nx = j % n, (j + 1) % n
            vi = v[i]
            a = min(avail(vi, i), max(0.0, (force - cd * vi * vi) / m) * accel_scale)
            v2 = vi * vi + 2.0 * a * ds_l[i]
            if v2 < v[nx] * v[nx]:
                v[nx] = math.sqrt(v2)
        for j in range(2 * n, 0, -1):
            nx, i = j % n, (j - 1) % n
            vn = v[nx]
            a = avail(vn, nx) * brake_scale + cd * vn * vn / m
            v2 = vn * vn + 2.0 * a * ds_l[i]
            if v2 < v[i] * v[i]:
                v[i] = math.sqrt(v2)
    return v


class PID:
    """Discrete PID controller with anti-windup integral clamp and low-pass filtered derivative."""

    def __init__(self, kp, ki, kd, imax=3.0, dfilt=0.3):
        self.kp, self.ki, self.kd, self.imax, self.dfilt = kp, ki, kd, imax, dfilt
        self.reset()

    def reset(self):
        """Zero out integral and derivative history on race reset or recovery exit."""
        self.i = 0.0
        self.prev = None
        self.d = 0.0

    def step(self, err, dt):
        """Advance one control tick and return the raw longitudinal acceleration command."""
        self.i = clamp(self.i + err * dt, -self.imax, self.imax)
        if self.prev is not None and dt > 0:
            raw = (err - self.prev) / dt
            self.d += self.dfilt * (raw - self.d)
        self.prev = err
        return self.kp * err + self.ki * self.i + self.kd * self.d


class Track:
    """In-memory map of the Roval loaded from `worlds/track_waypoints.json`."""

    def __init__(self, data):
        cl, rl = data["centerline"], data["racing_line"]
        self.data = data
        self.model = data["vehicle_model"]
        self.length = data["meta"]["length_m"]
        self.n = len(cl["s"])
        self.ds = self.length / self.n
        self.cl_s, self.cl_x, self.cl_y, self.cl_z = cl["s"], cl["x"], cl["y"], cl["z"]
        self.cl_h, self.cl_k, self.cl_w = cl["heading"], cl["curvature"], cl["width"]
        self.cl_bank = cl["bank_deg"]
        self.cl_nx, self.cl_ny = cl["nx"], cl["ny"]
        self.rl_x, self.rl_y, self.rl_z = rl["x"], rl["y"], rl["z"]
        self.rl_e, self.rl_k, self.rl_v, self.rl_h = rl["offset"], rl["curvature"], rl["v_target"], rl["heading"]
        self.rl_ds = rl["ds"]
        self.gates = data["sector_gates"]
        self.grid = data["grid"]
        self.zones = data.get("zones", {})
        self.cameras = data.get("tv_cameras", [])
        self.bank_rad = [math.radians(b) for b in self.cl_bank]

    @classmethod
    def load(cls, path=None):
        """Load the default `worlds/track_waypoints.json` (or a custom path)."""
        if path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            path = os.path.join(here, "..", "..", "worlds", "track_waypoints.json")
        with open(path, "r") as fh:
            return cls(json.load(fh))

    def nearest(self, x, y, hint=None, back=30, fwd=90, centre=False):
        """Find the closest waypoint index, scanning locally around `hint` first and falling back globally if > 60 m away."""
        xs, ys = (self.cl_x, self.cl_y) if centre else (self.rl_x, self.rl_y)
        n = self.n
        rng = range(n) if hint is None else range(hint - back, hint + fwd)
        best, bi = 1e18, 0
        for j in rng:
            i = j % n
            d = (xs[i] - x) ** 2 + (ys[i] - y) ** 2
            if d < best:
                best, bi = d, i
        if hint is not None and best > 60.0 ** 2:      # lost (teleport / big crash)
            return self.nearest(x, y, None, centre=centre)
        return bi

    def ahead(self, idx, dist):
        """Return the wrapped waypoint index `dist` metres forward from `idx`."""
        return (idx + int(round(dist / self.ds))) % self.n

    def progress(self, x, y, idx):
        """Arc length s along the centre line (m) of the point (x, y)."""
        h = self.cl_h[idx]
        proj = (x - self.cl_x[idx]) * math.cos(h) + (y - self.cl_y[idx]) * math.sin(h)
        return (self.cl_s[idx] + proj) % self.length

    def lateral(self, x, y, idx):
        """Signed offset from the centre line (left positive)."""
        return (x - self.cl_x[idx]) * self.cl_nx[idx] + (y - self.cl_y[idx]) * self.cl_ny[idx]

    def point_at(self, s, lateral=0.0):
        """World position and surface info at arc length s and lateral offset (left +)."""
        i = int(round((s % self.length) / self.ds)) % self.n
        b = self.bank_rad[i]
        w = self.cl_w[i]
        x = self.cl_x[i] + lateral * math.cos(b) * self.cl_nx[i]
        y = self.cl_y[i] + lateral * math.cos(b) * self.cl_ny[i]
        z = (w / 2.0 - lateral) * math.sin(b)
        return x, y, z, self.cl_h[i], b, i


class LidarProcessor:
    """Converts a range image into clustered, on-track detections.

    LIDAR_INDEX0_IS_LEFT: Webots returns the first ray on the left (+fov/2).
    If cars dodge the wrong way in your Webots build flip this constant.
    """
    LIDAR_INDEX0_IS_LEFT = True

    def __init__(self, fov, resolution, max_range, sensor_x=2.8):
        self.fov, self.n, self.max_range, self.sx = fov, resolution, max_range, sensor_x

    def bearing(self, i):
        """Angle (rad) of LiDAR ray `i` in the car frame (positive = left)."""
        f = i / max(1, self.n - 1)
        return (self.fov / 2 - f * self.fov) if self.LIDAR_INDEX0_IS_LEFT else (-self.fov / 2 + f * self.fov)

    def detections(self, ranges, pose, track, idx):
        """Project valid range hits into world coordinates, drop off-track wall hits, and cluster adjacent rays."""
        x, y, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        hits = []
        for i, r in enumerate(ranges):
            if r != r or r >= self.max_range * 0.97 or r < 0.3:
                continue
            b = self.bearing(i)
            lx, ly = self.sx + r * math.cos(b), r * math.sin(b)
            wx, wy = x + lx * cy - ly * sy, y + lx * sy + ly * cy
            j = track.nearest(wx, wy, hint=(idx + int(lx / track.ds)) % track.n, back=14, fwd=14, centre=True)
            lat = track.lateral(wx, wy, j)
            if abs(lat) > track.cl_w[j] / 2.0 + 0.3:       # walls, grandstands, infield: ignore
                continue
            hits.append({"r": r, "lx": lx, "ly": ly, "lat": lat, "x": wx, "y": wy, "j": j})
        clusters, cur = [], []
        for h in hits:
            if cur and abs(h["r"] - cur[-1]["r"]) > 2.5:
                clusters.append(cur)
                cur = []
            cur.append(h)
        if cur:
            clusters.append(cur)
        return [min(c, key=lambda h: h["r"]) for c in clusters]


class ObstacleLogic:
    """Decides lateral offset (relative to the racing line) and a speed limit from detections."""

    def __init__(self, style="clean", aggr=1.0, side_gap=3.2, jitter=0.0):
        self.style, self.aggr, self.side_gap, self.jitter = style, aggr, side_gap, jitter   # style: clean|draft|dive
        self.reset()

    def reset(self):
        """Clear closing-rate estimator, pass hold timer, and cached speed limit."""
        self.prev_r = None
        self.closing = 0.0
        self.hold = 0.0
        self.target_lat = None
        self.ahead = None
        self.lunge = False
        self.lost = 9.0
        self.last_limit = None

    def update(self, dt, dets, speed, hw, rl_lat, straight, slip_active, allow_pass=True,
               track=None, idx=0, offset=0.0):
        """Pick an evasion/passing lane and a safe follow speed from LiDAR clusters `dets`."""
        out = {"lat": None, "v_limit": None, "ahead_r": None, "active": False, "boost": False}
        ahead = None
        # Find the closest obstacle sitting inside our current path corridor.
        for d in dets:
            if track is not None:       # path-aware corridor: works around corners, not just straight ahead
                n = track.n
                d["along"] = (((d["j"] - idx + n // 2) % n) - n // 2) * track.ds
                d["dev"] = d["lat"] - (track.rl_e[d["j"]] + offset)
                inside = 2.0 < d["along"] < 80.0 and abs(d["dev"]) < 2.3 and d["lx"] > 0.0
            else:
                d["along"] = d["lx"]
                inside = d["lx"] > 2.0 and abs(d["ly"]) < 2.3 + 0.04 * d["lx"]
            if inside and (ahead is None or d["along"] < ahead["along"]):
                ahead = d
        self.ahead = ahead
        if ahead is not None:
            r = ahead["along"]
            if self.prev_r is not None and abs(self.prev_r - r) < 6.0 and dt > 0:
                self.closing += 0.5 * (((self.prev_r - r) / dt) - self.closing)
            self.prev_r = r
            v_obs = max(0.0, speed - self.closing)
            r_pred = max(0.0, r - max(0.0, self.closing) * 0.45)
            static = v_obs < 3.0
            allow_pass = allow_pass or static            # hazards must always be dodged
            out["ahead_r"] = r
            need = r_pred < (14.0 + 1.3 * max(0.0, speed - v_obs)) * self.aggr
            if self.style == "draft" and not static and allow_pass:
                if slip_active and straight and r < 14.0:
                    self.lunge = True
                if not self.lunge:                           # tuck into the wake
                    out["v_limit"] = v_obs + clamp(0.8 * (r - 8.0), -6.0, 9.0) + 3.0
                    self.hold = 0.0
                    self.target_lat = None
                    return out
                need = True
                out["boost"] = True
            if need and allow_pass:
                tgt = self._choose(ahead, dets, hw)
                if tgt is not None:
                    self.hold = 1.3
                    self.target_lat = tgt
                    out["active"] = True
                else:
                    out["v_limit"] = v_obs + math.sqrt(2.0 * 6.0 * max(0.0, r_pred - 12.0))
            elif not allow_pass:
                out["v_limit"] = v_obs + math.sqrt(2.0 * 6.0 * max(0.0, r_pred - 12.0))
            sep = abs(ahead["dev"]) if track is not None else abs(ahead["ly"])
            if (self.target_lat is None or sep < 1.9) and r < 75.0:
                # kinematic follow limit using predicted gap + closing rate
                margin = 9.9 + 0.48 * max(0.0, self.closing)
                v_follow = v_obs + math.sqrt(2.0 * 6.0 * max(0.0, r_pred - margin))
                out["v_limit"] = min(out["v_limit"] or 1e9, v_follow)
        else:
            self.prev_r = None
            self.closing = 0.0
            self.lost += dt
            if self.lost < 0.4 and self.last_limit is not None:     # bridge 20 Hz LiDAR dropouts
                out["v_limit"] = self.last_limit
            self.hold -= dt
            if self.hold <= 0:
                self.target_lat = None
                self.lunge = False
        if ahead is not None:
            self.lost = 0.0
            self.last_limit = out["v_limit"]
        out["lat"] = self.target_lat
        return out

    def _choose(self, ahead, dets, hw):
        """Pick left or right passing offset only if both beside (0-14 m) and beyond (14-30 m) are clear."""
        lat_c = ahead["lat"]
        gap = self.side_gap + (0.4 * self.jitter)
        lim = hw - 1.6
        cands = []
        for sgn in (1.0, -1.0):
            tgt = lat_c + sgn * gap
            beside_blocked = any(0.0 < d["lx"] < 14.0 and d is not ahead and 1.0 < sgn * d["ly"] < 4.2 for d in dets)
            beyond_blocked = any(14.0 <= d["lx"] < 30.0 and d is not ahead and abs(d["lat"] - tgt) < 2.2 for d in dets)
            if abs(tgt) <= lim and not beside_blocked and not beyond_blocked:
                cands.append((lim - abs(tgt), tgt))
        if cands:
            return max(cands)[1]
        if lim < 1.0:
            return None
        return clamp(lat_c - math.copysign(gap, lat_c if lat_c else 1.0), -lim, lim)


class PathPlanner:
    """Combines speed profiles, LiDAR obstacle logic, and steering laws into one per-tick command."""
    DEFAULTS = {
        "steer": "stanley", "k_stanley": 2.6, "ks": 4.0, "ld_gain": 0.45, "ld_min": 7.0, "ld_max": 48.0,
        "speed_factor": 1.0, "brake_scale": 1.0, "accel_scale": 1.0, "wide": 0.0,
        "style": "clean", "aggr": 1.0, "side_gap": 3.2, "jitter": 0.0, "lead_time": 0.22,
    }

    def __init__(self, track, params=None):
        self.t = track
        self.p = dict(self.DEFAULTS)
        self.p.update(params or {})
        self.L = track.model["wheelbase"]
        self.idx = None
        self.offset = 0.0
        self._profiles = {}
        self.obst = ObstacleLogic(self.p["style"], self.p["aggr"], self.p["side_gap"], self.p["jitter"])
        self.last = {}

    def reset(self):
        """Reset waypoint hint, lateral offset, and obstacle state."""
        self.idx = None
        self.offset = 0.0
        self.obst.reset()

    def profile(self, grip_scale, brake_scale=None):
        """Return a cached speed profile, quantizing `grip_scale` to 2.5% bands to avoid per-tick rebuilds."""
        bs = self.p["brake_scale"] if brake_scale is None else brake_scale
        gs = round(grip_scale / 0.025) * 0.025
        key = (round(gs, 3), round(bs, 3))
        if key not in self._profiles:
            if len(self._profiles) > 12:
                self._profiles.clear()
            mu = max(0.12, self.t.model["mu_dry"] * gs)
            self._profiles[key] = speed_profile(self.t.rl_k, self.t.bank_rad, self.t.rl_ds, self.t.model,
                                                mu, bs, self.p["accel_scale"])
        return self._profiles[key]

    def steer_pure_pursuit(self, x, y, yaw, v, idx, offset):
        """Pure Pursuit steering from the rear axle toward a speed-scaled lookahead point."""
        t, L = self.t, self.L
        rx, ry = x - 0.5 * L * math.cos(yaw), y - 0.5 * L * math.sin(yaw)
        ld = clamp(self.p["ld_min"] + self.p["ld_gain"] * v, self.p["ld_min"], self.p["ld_max"])
        j = t.ahead(idx, ld)
        tx = t.rl_x[j] - math.sin(t.rl_h[j]) * offset
        ty = t.rl_y[j] + math.cos(t.rl_h[j]) * offset
        alpha = wrap_angle(math.atan2(ty - ry, tx - rx) - yaw)
        return math.atan2(2.0 * L * math.sin(alpha), max(ld, 1.0))

    def steer_stanley(self, x, y, yaw, v, idx, offset):
        """Stanley front-axle steering with curvature feed-forward blended 0.25 s ahead."""
        t, L = self.t, self.L
        fx, fy = x + 0.5 * L * math.cos(yaw), y + 0.5 * L * math.sin(yaw)
        fi = t.nearest(fx, fy, hint=idx, back=10, fwd=30)
        h = t.rl_h[fi]
        nx, ny = -math.sin(h), math.cos(h)
        cross = offset + (t.rl_x[fi] - fx) * nx + (t.rl_y[fi] - fy) * ny
        psi = wrap_angle(h - yaw)
        k_preview = 0.4 * t.rl_k[fi] + 0.6 * t.rl_k[t.ahead(fi, 0.25 * v)]
        ff = math.atan(L * k_preview)
        return ff + psi + math.atan2(self.p["k_stanley"] * cross, v + self.p["ks"])

    def plan(self, x, y, yaw, v, dt, dets=None, grip_scale=1.0, yellow=False, slip_active=False,
             ahead_gap=None, ahead_speed=None, speed_cap=None, brake_scale=None, side_push=0.0):
        """Compute steering, target speed, feed-forward decel, and boost/obstacle flags for this tick."""
        t = self.t
        self.idx = t.nearest(x, y, self.idx)
        idx = self.idx
        hw = t.cl_w[idx] / 2.0
        rl_lat = t.rl_e[idx]
        straight = abs(t.rl_k[t.ahead(idx, 40)]) < 0.004 and abs(t.rl_k[idx]) < 0.004

        prof = self.profile(grip_scale, brake_scale)
        j = t.ahead(idx, max(0.0, v) * self.p["lead_time"])
        # boost / clean passing only when the profile needs no braking within the stopping distance
        reach = int((v * v / 16.0 + 50.0) / t.ds) + 1
        boost_ok = min(prof[(j + q) % t.n] for q in range(0, reach, 3)) > 1.12 * max(v, 20.0)

        ob = {"lat": None, "v_limit": None, "ahead_r": None, "active": False, "boost": False}
        if dets is not None:
            can_pass = (not yellow) and (boost_ok or self.p["style"] == "dive")
            ob = self.obst.update(dt, dets, v, hw, rl_lat, straight, slip_active, allow_pass=can_pass,
                                  track=t, idx=idx, offset=self.offset)

        # lateral offset target relative to racing line
        tgt = 0.0
        if ob["lat"] is not None:
            tgt = ob["lat"] - rl_lat
        else:
            if self.p["wide"]:
                kk = t.rl_k[t.ahead(idx, 35)]
                tgt = -math.copysign(self.p["wide"], kk) * clamp(abs(kk) * 45.0, 0.0, 1.0)
            tgt = clamp(tgt + side_push, -(hw - 1.4) - rl_lat, (hw - 1.4) - rl_lat)
        tgt = clamp(tgt, -(hw - 1.4) - rl_lat, (hw - 1.4) - rl_lat)
        step = (3.0 + 0.05 * v) * dt                      # lateral slew grows with speed
        self.offset += clamp(tgt - self.offset, -step, step)

        if self.p["steer"] == "pure_pursuit":
            steer = self.steer_pure_pursuit(x, y, yaw, v, idx, self.offset)
        else:
            steer = self.steer_stanley(x, y, yaw, v, idx, self.offset)

        # Braking-distance planning over the upcoming speed profile
        mu_eff = max(0.12, t.model["mu_dry"] * grip_scale)
        a_brk = clamp(0.85 * mu_eff * (t.model["g"] + t.model["k_df"] * 0.5 * v * v), 5.0, 14.0)
        d_stop = max(12.0, (v * v) / (2.0 * a_brk) + 6.0)
        n_ahead = max(2, int(d_stop / t.ds))
        v_plan = prof[j]
        react_d = 0.15 * max(0.0, v)
        for q in range(1, n_ahead + 1, 2):
            d_m = q * t.ds
            vk = prof[(idx + q) % t.n]
            if vk < v_plan:
                v_allow = math.sqrt(vk * vk + 2.0 * a_brk * max(0.0, d_m - react_d))
                if v_allow < v_plan:
                    v_plan = v_allow
        v_t = v_plan * self.p["speed_factor"]
        if abs(wrap_angle(t.rl_h[idx] - yaw)) > 1.2:
            v_t = min(v_t, 8.0)
        if ob["v_limit"] is not None:
            v_t = min(v_t, ob["v_limit"])
        if yellow:
            v_t = min(v_t, 0.6 * prof[j])
            if ahead_gap is not None and ahead_speed is not None:
                v_t = min(v_t, ahead_speed + 0.5 * (ahead_gap - 25.0))
        if speed_cap is not None:
            v_t = min(v_t, speed_cap)
        v_t = max(0.0, v_t)
        # feed-forward deceleration demanded by the speed profile ~one second ahead (m/s^2, negative = brake)
        k = max(2, int(0.6 * max(v, 15.0) / t.ds))
        jj = t.ahead(idx, 0.0)
        a_ref = (prof[(jj + k) % t.n] ** 2 - prof[jj] ** 2) * self.p["speed_factor"] ** 2 / (2.0 * k * t.ds)
        a_ref = min(0.0, a_ref)
        self.last = {"idx": idx, "offset": self.offset, "v_target": v_t, "obstacle": ob, "straight": straight}
        return {"steer": clamp(steer, -0.5, 0.5), "v_target": v_t, "idx": idx, "obstacle": ob,
                "straight": straight, "boost_ok": boost_ok, "a_ref": a_ref, "lat": t.lateral(x, y, idx), "hw": hw}
