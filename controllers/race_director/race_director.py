"""Race Director supervisor - god-mode controls for the Roval Raceway.

Hotkeys (printed to the console on launch, also in README.md):
  [1]-[5]  camera focus on car #1..#5          [C]  cycle Chase / Hood / Helicopter / TV Broadcast
  [Y]      Safety Car / Yellow Flag            [Shift+W] or [T]  Dry <-> Wet (see README: plain W is hero throttle)
  [O]      oil slick 35 m ahead of the leader  [B]  foam-cone debris chicane on the racing line
  [R]      reset race + 3-2-1-GO countdown

Responsibilities: race state machine, 3-sector timing, lap counting, live gaps, aero (downforce / drag),
slipstream (addForce), dynamic friction (ContactProperties / contactMaterial), hazards, cameras,
and a 20 Hz JSON broadcast to every car (HUD + AI) on emitter channel 1.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "race_driver"))
from path_planner import Track, clamp, wrap_angle  # noqa: E402

KEY_MASK, SHIFT_FLAG = 0xFFFF, 65536
CAR_NAMES = {1: "HERO", 2: "APEX PURIST", 3: "DRAFTER", 4: "LATE BRAKER", 5: "ROOKIE"}
LAPS = 5
SLIP_RANGE, SLIP_MIN_SPEED, SLIP_FORCE, SLIP_LATERAL = 14.0, 80.0 / 3.6, 2600.0, 2.2
OIL_RADIUS, OIL_AHEAD, DEBRIS_AHEAD, MAX_HAZARDS = 4.5, 35.0, 55.0, 8
CHECKPOINT_M = 40.0
WET_FRICTION, DRY_FRICTION = 0.8, 1.6
CAM_MODES = ("CHASE", "HOOD", "HELICOPTER", "TV BROADCAST")

HELP = """
================= RACE DIRECTOR - HOTKEYS =================
 [1]-[5]  Snap camera to car #1..#5 (HERO, APEX, DRAFTER, LATE BRAKER, ROOKIE)
 [C]      Cycle camera: Chase -> Hood -> Helicopter -> Trackside TV
 [Y]      Safety Car / Yellow flag (AI cap 60 %, no overtaking, single file)
 [Shift+W] / [T]  Toggle Dry / Wet (live friction + weather broadcast)
 [O]      Drop oil slick 35 m ahead of the leader
 [B]      Drop foam-cone debris chicane on the racing line
 [R]      Reset race: teleport to grid, clear hazards, 3-2-1-GO
 Hero car: W/S/A/D or arrows, SPACE = DRS/boost, P = autopilot
===========================================================
"""


# ----------------------------------------------------------------------------- vector helpers
def vsub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def vadd(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def vmul(a, k): return [a[0] * k, a[1] * k, a[2] * k]
def vdot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def vcross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def vlen(a): return math.sqrt(vdot(a, a))
def vnorm(a):
    n = vlen(a)
    return [a[0] / n, a[1] / n, a[2] / n] if n > 1e-9 else [1.0, 0.0, 0.0]


def frame_to_axis_angle(f, l, u):
    """Rotation matrix with columns f, l, u -> Webots axis-angle (x, y, z, angle)."""
    m = ((f[0], l[0], u[0]), (f[1], l[1], u[1]), (f[2], l[2], u[2]))
    tr = m[0][0] + m[1][1] + m[2][2]
    ang = math.acos(clamp((tr - 1.0) / 2.0, -1.0, 1.0))
    if ang < 1e-6:
        return [0.0, 0.0, 1.0, 0.0]
    if abs(ang - math.pi) < 1e-4:                       # 180 degrees: axis from the symmetric part
        ax = [math.sqrt(max(0.0, (m[i][i] + 1.0) / 2.0)) for i in range(3)]
        i = max(range(3), key=lambda k: ax[k])
        for j in range(3):
            if j != i:
                ax[j] = math.copysign(ax[j], m[i][j] + m[j][i]) if ax[j] > 1e-9 else 0.0
        return vnorm(ax) + [ang]
    ax = vnorm([m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]])
    return ax + [ang]


def look_at(pos, target, up=(0.0, 0.0, 1.0)):
    """Viewpoint orientation (Webots FLU camera: looks along +x, up +z)."""
    f = vnorm(vsub(target, pos))
    l = vcross(up, f)
    if vlen(l) < 1e-6:
        l = [0.0, 1.0, 0.0]
    l = vnorm(l)
    u = vcross(f, l)
    return frame_to_axis_angle(f, l, u)


class Spring3:
    """Critically damped spring follower (smooth chase camera)."""

    def __init__(self, omega):
        self.w, self.p, self.v = omega, None, [0.0, 0.0, 0.0]

    def snap(self, p):
        """Teleport the spring position to `p` and zero velocity (used on camera switches)."""
        self.p, self.v = list(p), [0.0, 0.0, 0.0]

    def step(self, target, dt):
        """Integrate one critically damped step toward `target`."""
        if self.p is None:
            self.snap(target)
        for i in range(3):
            a = self.w * self.w * (target[i] - self.p[i]) - 2.0 * self.w * self.v[i]
            self.v[i] += a * dt
            self.p[i] += self.v[i] * dt
        return list(self.p)


def fmt_time(t):
    """Format seconds as M:SS.mmm, or '-:--.---' if None."""
    if t is None:
        return "-:--.---"
    return "%d:%06.3f" % (int(t // 60), t - 60 * int(t // 60))


# ----------------------------------------------------------------------------- per-car record
class CarRec:
    """Live telemetry, lap/sector timing, and physics state for one car."""

    def __init__(self, n, node):
        self.n, self.node, self.name = n, node, CAR_NAMES.get(n, "CAR %d" % n)
        self.pos, self.vel, self.R = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1, 0, 0, 0, 1, 0, 0, 0, 1]
        self.speed, self.idx, self.s, self.lat = 0.0, None, 0.0, 0.0
        self.boost, self.mode, self.slip, self.slip_t, self.surf = False, "", False, 0.0, "dry"
        self.reset_timing()

    def reset_timing(self):
        """Clear lap counters, sector splits, and personal bests on race reset."""
        self.prev_s = None
        self.laps_crossed = 0
        self.prog = 0.0
        self.started = False
        self.laps_done = 0
        self.lap_start = self.sector_start = None
        self.next_gate = 1
        self.sectors = [None, None, None]
        self.flags = ["", "", ""]
        self.pb_sectors = [1e9, 1e9, 1e9]
        self.last_lap = self.best_lap = None
        self.cp = {}
        self.finished, self.finish_time = False, None
        self.gap = None
        self.ahead_n, self.gap_ahead_m = None, None


# ----------------------------------------------------------------------------- the director
class RaceDirector:
    """Supervisor controller managing race state, aero/slipstream forces, weather, hazards, and cameras."""

    def __init__(self, robot):
        self.robot = robot
        self.ts = int(robot.getBasicTimeStep())
        self.dt = self.ts / 1000.0
        self.track = Track.load()
        self.model = self.track.model
        self.tx = robot.getDevice("director_tx"); self.tx.setChannel(1)
        self.rx = robot.getDevice("director_rx"); self.rx.enable(self.ts); self.rx.setChannel(2)
        self.kb = robot.getKeyboard(); self.kb.enable(self.ts)
        self.prev_keys = set()
        self.cars = {n: CarRec(n, robot.getFromDef("CAR%d" % n)) for n in range(1, 6)}
        self.vp = robot.getFromDef("VIEWPOINT")
        self.track_node = robot.getFromDef("TRACK")
        self.sky, self.sun, self.road = (robot.getFromDef("SKY"), robot.getFromDef("SUN"), robot.getFromDef("ROAD_APP"))
        self.world_info = robot.getFromDef("WORLDINFO")
        self.order = list(self.cars.values())
        # state
        self.phase, self.epoch = "countdown", 0
        self.t_count0 = 2.0
        self.countdown = None
        self.t_green = None
        self.yellow = self.wet = False
        self.focus = 1
        self.cam_mode = 0
        self.hazards = []
        self.session_best = [1e9, 1e9, 1e9]
        self.session_best_lap = None
        self.finish_order = []
        self.last_tx = -1.0
        self.last_print = 0.0
        self.friction_mode = "unknown"
        self.chase, self.chase_look, self.heli, self.tv_look = Spring3(6.0), Spring3(9.0), Spring3(1.6), Spring3(5.0)
        self.tv_idx = None
        self.cam_fov = 0.9
        self.gates = self.track.gates
        print(HELP)
        self._set_weather(False, announce=False)

    # ------------------------------------------------------------------ input
    def _keys(self):
        """Poll supervisor keyboard for rising-edge hotkeys (1-5, C, Y, Shift+W/T, O, B, R)."""
        cur, raw = set(), self.kb.getKey()
        while raw != -1:
            cur.add((raw & KEY_MASK, bool(raw & SHIFT_FLAG)))
            raw = self.kb.getKey()
        for code, shift in cur - self.prev_keys:
            if 49 <= code <= 53:
                self.focus = code - 48
                self.chase.snap(self.cars[self.focus].pos)
                print("[CAM] focus -> car #%d %s" % (self.focus, CAR_NAMES[self.focus]))
            elif code == ord("C"):
                self.cam_mode = (self.cam_mode + 1) % len(CAM_MODES)
                print("[CAM] %s" % CAM_MODES[self.cam_mode])
            elif code == ord("Y"):
                self.yellow = not self.yellow
                print("[FLAG] %s" % ("YELLOW FLAG - Safety Car deployed: AI speed cap 60%, no overtaking" if self.yellow
                                     else "GREEN FLAG - racing resumes"))
            elif (code == ord("W") and shift) or code == ord("T"):
                self._set_weather(not self.wet)
            elif code == ord("O"):
                self._spawn_hazard("oil_slick")
            elif code == ord("B"):
                self._spawn_hazard("debris")
            elif code == ord("R"):
                self._reset_race()
        self.prev_keys = cur

    # ------------------------------------------------------------------ weather / friction
    def _set_weather(self, wet, announce=True):
        """Switch dry/wet road contact material (with live coulombFriction fallback) and update lighting."""
        self.wet = wet
        mat = "wet_asphalt" if wet else "dry_asphalt"
        mode = "software-only"
        try:
            f = self.track_node.getField("contactMaterial")
            f.setSFString(mat)
            if f.getSFString() == mat:
                mode = "ContactProperties pair switched (contactMaterial=%s)" % mat
        except Exception:
            pass
        if mode == "software-only":                       # fallback: edit the dry pair's coulombFriction directly
            try:
                cps = self.world_info.getField("contactProperties")
                for i in range(cps.getCount()):
                    node = cps.getMFNode(i)
                    if node.getField("material1").getSFString() == "dry_asphalt":
                        node.getField("coulombFriction").setMFFloat(0, WET_FRICTION if wet else DRY_FRICTION)
                        mode = "coulombFriction edited live"
            except Exception:
                pass
        self.friction_mode = mode
        try:                                              # visuals: darker, glossier road and sky
            if self.road:
                self.road.getField("baseColor").setSFColor([0.06, 0.06, 0.07] if wet else [0.16, 0.16, 0.17])
                self.road.getField("roughness").setSFFloat(0.18 if wet else 0.85)
            if self.sky:
                self.sky.getField("skyColor").setMFColor(0, [0.35, 0.38, 0.45] if wet else [0.45, 0.62, 0.90])
            if self.sun:
                self.sun.getField("intensity").setSFFloat(0.7 if wet else 1.4)
        except Exception:
            pass
        if announce:
            print("[WEATHER] %s - friction: %s" % ("WET (grip x0.5, cars drift)" if wet else "DRY", mode))

    # ------------------------------------------------------------------ hazards
    def _surface_frame(self, idx, lat):
        """Orthonormal (forward, left, up) surface basis at waypoint `idx`, tilted by track banking."""
        t = self.track
        b = t.bank_rad[idx]
        h = t.cl_h[idx]
        f = [math.cos(h), math.sin(h), 0.0]
        l = [t.cl_nx[idx] * math.cos(b), t.cl_ny[idx] * math.cos(b), -math.sin(b)]
        return vnorm(f), vnorm(l), vnorm(vcross(f, l))

    def _spawn_hazard(self, kind):
        """Import a `TrackHazard` (oil slick or foam-cone chicane) ahead of the race leader."""
        leader = self.order[0]
        if leader.idx is None:
            return
        t = self.track
        ahead = OIL_AHEAD if kind == "oil_slick" else DEBRIS_AHEAD
        s = leader.s + ahead
        i0 = int(round((s % t.length) / t.ds)) % t.n
        hw = t.cl_w[i0] / 2.0
        lat = clamp(leader.lat if kind == "oil_slick" else t.rl_e[i0], -(hw - 2.0), hw - 2.0)
        x, y, z, h, b, i = t.point_at(s, lat)
        f, l, u = self._surface_frame(i, lat)
        rot = frame_to_axis_angle(f, l, u)
        extra = ' radius %.2f' % OIL_RADIUS if kind == "oil_slick" else ' coneCount 5 coneSpacing 1.5'
        text = 'TrackHazard { translation %.3f %.3f %.3f rotation %.5f %.5f %.5f %.5f hazardType "%s"%s }' % (
            x, y, z + 0.01, rot[0], rot[1], rot[2], rot[3], kind, extra)
        node = None
        try:
            ch = self.robot.getRoot().getField("children")
            ch.importMFNodeFromString(-1, text)
            node = ch.getMFNode(ch.getCount() - 1)
        except Exception as exc:
            print("[HAZARD] could not spawn: %s" % exc)
        self.hazards.append({"type": kind, "x": x, "y": y, "z": z, "radius": OIL_RADIUS if kind == "oil_slick" else 3.5,
                             "node": node})
        if len(self.hazards) > MAX_HAZARDS:
            old = self.hazards.pop(0)
            if old["node"] is not None:
                old["node"].remove()
        print("[HAZARD] %s dropped %.0f m ahead of leader #%d (%s)" % (
            "OIL SLICK" if kind == "oil_slick" else "DEBRIS CHICANE", ahead, leader.n, leader.name))

    def _clear_hazards(self):
        """Remove all spawned hazard nodes from the Webots scene tree."""
        for hz in self.hazards:
            if hz["node"] is not None:
                try:
                    hz["node"].remove()
                except Exception:
                    pass
        self.hazards = []

    # ------------------------------------------------------------------ race flow
    def _reset_race(self):
        """Teleport all cars to the starting grid, clear hazards/timers, and restart the 3-2-1-GO countdown."""
        now = self.robot.getTime()
        self._clear_hazards()
        for g, rec in zip(self.track.grid, self.cars.values()):
            rec.node.getField("translation").setSFVec3f([g["x"], g["y"], g["z"]])
            rec.node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, g["yaw"]])
            rec.node.resetPhysics()
            rec.reset_timing()
            rec.idx = None
        self.session_best, self.session_best_lap, self.finish_order = [1e9] * 3, None, []
        self.yellow = False
        self.epoch += 1
        self.phase, self.countdown, self.t_green = "countdown", None, None
        self.t_count0 = now + 0.5
        print("[RACE] RESET - cars teleported to the grid")

    def _update_phase(self, now):
        """Advance countdown -> green -> finished state transitions."""
        if self.phase == "countdown":
            e = now - self.t_count0
            if e < 0:
                self.countdown = None
                return
            n = 3 - int(e)
            if n != self.countdown:
                self.countdown = max(n, 0)
                print("[START] %s" % ("GO! GO! GO!" if n <= 0 else str(n)))
            if e >= 3.0:
                self.phase, self.t_green = "green", now
        elif self.phase == "green" and all(c.finished for c in self.cars.values()):
            self.phase = "finished"
            self._print_results()

    def _print_results(self):
        """Print the final classification table once all cars finish."""
        print("\n================ FINAL CLASSIFICATION ================")
        for pos, rec in enumerate(self.order, 1):
            print(" P%d  #%d %-12s  best %s  total %s" % (pos, rec.n, rec.name, fmt_time(rec.best_lap), fmt_time(rec.finish_time)))
        print("======================================================\n")

    # ------------------------------------------------------------------ per-car tracking
    def _update_cars(self, now):
        """Read each car's world pose/velocity, detect surface type, and check sector/finish crossings."""
        t = self.track
        L = t.length
        racing = self.phase in ("green", "finished")
        for rec in self.cars.values():
            node = rec.node
            rec.pos = node.getPosition()
            rec.R = node.getOrientation()
            vel = node.getVelocity()
            rec.vel = [vel[0], vel[1], vel[2]]
            rec.speed = math.hypot(vel[0], vel[1])
            rec.idx = t.nearest(rec.pos[0], rec.pos[1], rec.idx, back=30, fwd=90, centre=True)
            rec.s = t.progress(rec.pos[0], rec.pos[1], rec.idx)
            rec.lat = t.lateral(rec.pos[0], rec.pos[1], rec.idx)
            self._surface(rec)
            if rec.prev_s is not None:
                d = rec.s - rec.prev_s
                if d < -L / 2.0:
                    rec.laps_crossed += 1
                    if racing and not rec.finished:
                        self._finish_line(rec, now)
                elif d > L / 2.0:
                    rec.laps_crossed -= 1
                elif racing and not rec.finished and rec.started and d > 0:
                    g = self.gates[rec.next_gate]["s"] if rec.next_gate in (1, 2) else None
                    if g is not None and rec.prev_s < g <= rec.s:
                        self._sector_done(rec, now, rec.next_gate - 1)
                        rec.next_gate += 1
            rec.prev_s = rec.s
            rec.prog = rec.laps_crossed * L + rec.s
            if racing and rec.started and not rec.finished:
                k = int(rec.prog // CHECKPOINT_M)
                if k not in rec.cp:
                    rec.cp[k] = now

    def _surface(self, rec):
        """Determine the surface under `rec` ('dry', 'wet', 'curb', 'grass', or 'oil')."""
        t = self.track
        hw = t.cl_w[rec.idx] / 2.0
        surf = "wet" if self.wet else "dry"
        a = abs(rec.lat)
        if a > hw + 1.3:
            surf = "grass"
        elif a > hw:
            surf = "curb" if hw < 7.0 else "grass"
        for hz in self.hazards:
            if hz["type"] == "oil_slick" and math.hypot(rec.pos[0] - hz["x"], rec.pos[1] - hz["y"]) < hz["radius"] + 0.3:
                surf = "oil"
        rec.surf = surf

    def _sector_done(self, rec, now, k):
        """Record sector `k` (0..2) split and assign F1 colour flag ('P' purple, 'G' green, 'Y' yellow)."""
        tsec = now - rec.sector_start
        rec.sector_start = now
        rec.sectors[k] = tsec
        if k == 0:
            rec.sectors[1] = rec.sectors[2] = None
            rec.flags[1] = rec.flags[2] = ""
        if tsec < self.session_best[k]:
            self.session_best[k] = tsec
            rec.flags[k] = "P"
        elif tsec < rec.pb_sectors[k]:
            rec.flags[k] = "G"
        else:
            rec.flags[k] = "Y"
        rec.pb_sectors[k] = min(rec.pb_sectors[k], tsec)

    def _finish_line(self, rec, now):
        """Validate all 3 sector gates were hit, log the lap time, and check for the 5-lap chequered flag."""
        if not rec.started:                                # first crossing: the flying lap begins
            rec.started, rec.lap_start, rec.sector_start, rec.next_gate = True, now, now, 1
            return
        if rec.next_gate != 3:                              # missed a gate (cut the infield): no valid lap
            rec.lap_start = rec.sector_start = now
            rec.next_gate = 1
            return
        self._sector_done(rec, now, 2)
        lap = now - rec.lap_start
        rec.last_lap, rec.lap_start, rec.next_gate = lap, now, 1
        rec.laps_done += 1
        if rec.best_lap is None or lap < rec.best_lap:
            rec.best_lap = lap
        tag = ""
        if self.session_best_lap is None or lap < self.session_best_lap:
            self.session_best_lap, tag = lap, "  ** FASTEST LAP **"
        print("[LAP] #%d %-12s lap %d/%d  %s%s" % (rec.n, rec.name, rec.laps_done, LAPS, fmt_time(lap), tag))
        if rec.laps_done >= LAPS:
            rec.finished, rec.finish_time = True, now
            self.finish_order.append(rec.n)
            print("[FINISH] #%d %s takes the chequered flag (P%d)" % (rec.n, rec.name, len(self.finish_order)))

    def _rank(self):
        """Sort standings by finish time or total progress and compute live gaps via 40 m checkpoints."""
        self.order = sorted(self.cars.values(),
                            key=lambda r: (0, r.finish_time) if r.finished else (1, -r.prog))
        leader = self.order[0]
        for pos, rec in enumerate(self.order):
            if pos == 0:
                rec.gap, rec.ahead_n, rec.gap_ahead_m = None, None, None
                continue
            k = int(rec.prog // CHECKPOINT_M)
            tl, tc = leader.cp.get(k), rec.cp.get(k)
            if tl is not None and tc is not None:
                rec.gap = max(0.0, tc - tl)
            else:
                rec.gap = max(0.0, leader.prog - rec.prog) / max(rec.speed, 25.0)
            front = self.order[pos - 1]
            rec.ahead_n = front.n
            rec.gap_ahead_m = max(0.0, front.prog - rec.prog)

    # ------------------------------------------------------------------ physics: aero + slipstream
    def _aero(self, now):
        """Apply downforce, aerodynamic drag (with DRS/boost reduction), and slipstream pull via addForce."""
        m = self.model
        rho = m["air_density"]
        slip_force = {}
        recs = list(self.cars.values())
        for a in recs:                                    # a = trailing candidate
            f = vnorm([a.R[0], a.R[3], a.R[6]])
            is_slip = False
            if a.speed > SLIP_MIN_SPEED:
                for b in recs:
                    if b is a:
                        continue
                    d = vsub(b.pos, a.pos)
                    along = d[0] * f[0] + d[1] * f[1]
                    side = abs(-d[0] * f[1] + d[1] * f[0])
                    if 1.0 < along <= SLIP_RANGE and side < SLIP_LATERAL:
                        mag = SLIP_FORCE * (1.0 - along / SLIP_RANGE) ** 0.7 * min(1.0, a.speed / 40.0)
                        slip_force[a.n] = max(slip_force.get(a.n, 0.0), mag)
                        is_slip = True
            if is_slip:
                a.slip_t = 0.3
            else:
                a.slip_t = max(0.0, a.slip_t - self.dt)
            a.slip = a.slip_t > 0.0
        for a in recs:
            v = a.speed
            df = 0.5 * rho * m["cl_a"] * v * v
            dragk = 0.5 * rho * m["cd_a"] * (0.7 if a.boost else 1.0) * v
            f = vnorm([a.R[0], a.R[3], a.R[6]])
            sl = slip_force.get(a.n, 0.0)
            force = [-dragk * a.vel[0] + sl * f[0], -dragk * a.vel[1] + sl * f[1], -df]
            try:
                a.node.addForce(force, False)
            except Exception:
                pass

    # ------------------------------------------------------------------ cameras
    def _battle_target(self):
        """Pick the midpoint of the closest < 2 s battle for the TV camera, or the leader otherwise."""
        best, pair = 1e9, None
        for k in range(1, len(self.order)):
            a, b = self.order[k - 1], self.order[k]
            gap = (a.prog - b.prog) / max(b.speed, 20.0)
            if gap < best:
                best, pair = gap, (a, b)
        if pair and best < 2.0:
            return vmul(vadd(pair[0].pos, pair[1].pos), 0.5), "battle #%d/#%d" % (pair[0].n, pair[1].n)
        return list(self.order[0].pos), "leader #%d" % self.order[0].n

    def _camera(self, dt):
        """Update the Webots Viewpoint according to Chase, Hood, Helicopter, or Trackside TV mode."""
        if self.vp is None:
            return
        car = self.cars[self.focus]
        pos = car.pos
        f = vnorm([car.R[0], car.R[3], car.R[6]])
        up = vnorm([car.R[2], car.R[5], car.R[8]])
        mode = CAM_MODES[self.cam_mode]
        fov = 0.9
        if mode == "CHASE":
            want = vadd(vadd(pos, vmul(f, -9.5)), [0.0, 0.0, 3.4])
            cp = self.chase.step(want, dt)
            look = self.chase_look.step(vadd(vadd(pos, vmul(f, 14.0)), [0.0, 0.0, 0.8]), dt)
            rot = look_at(cp, look)
            fov = 0.95 + min(0.3, car.speed / 300.0)           # speed = wider view
        elif mode == "HOOD":
            cp = vadd(vadd(pos, vmul(f, 0.9)), vmul(up, 0.62))
            rot = look_at(cp, vadd(cp, vmul(f, 40.0)), up)
            fov = 1.25
            self.chase.snap(cp)
        elif mode == "HELICOPTER":
            want = vadd(vadd(pos, vmul(f, -26.0)), [0.0, 0.0, 58.0])
            cp = self.heli.step(want, dt)
            rot = look_at(cp, pos)
            fov = 0.85
        else:                                              # trackside TV broadcast
            focus, _ = self._battle_target()
            cams = self.track.cameras
            if cams:
                dist = lambda c: math.hypot(c["position"][0] - focus[0], c["position"][1] - focus[1])
                best = min(range(len(cams)), key=lambda i: dist(cams[i]))
                if self.tv_idx is None or dist(cams[best]) < 0.7 * dist(cams[self.tv_idx]):   # hysteresis
                    self.tv_idx = best
                    self.tv_look.snap(focus)
                cp = list(cams[self.tv_idx]["position"])
                look = self.tv_look.step(focus, dt)                      # pan
                rot = look_at(cp, look)
                d = max(8.0, vlen(vsub(look, cp)))
                fov = clamp(2.0 * math.atan(14.0 / d), 0.10, 0.9)       # zoom
            else:
                cp, rot = vadd(pos, [0, 0, 30]), look_at(vadd(pos, [0, 0, 30]), pos)
        self.cam_fov += 0.15 * (fov - self.cam_fov)
        try:
            self.vp.getField("position").setSFVec3f(cp)
            self.vp.getField("orientation").setSFRotation(rot)
            self.vp.getField("fieldOfView").setSFFloat(self.cam_fov)
        except Exception:
            pass

    # ------------------------------------------------------------------ comms
    def _receive(self):
        """Read car boost/mode heartbeats from channel 2."""
        while self.rx.getQueueLength() > 0:
            try:
                msg = self.rx.getString()
            except Exception:
                msg = bytes(self.rx.getBytes()).decode("utf-8")
            self.rx.nextPacket()
            try:
                d = json.loads(msg)
                rec = self.cars.get(int(d["n"]))
                if rec:
                    rec.boost, rec.mode = bool(d.get("boost")), d.get("mode", "")
            except (ValueError, KeyError):
                pass

    def _broadcast(self, now):
        """Send the 20 Hz race-state JSON snapshot to all cars on channel 1."""
        cars = {}
        for rec in self.cars.values():
            cars[str(rec.n)] = {
                "x": round(rec.pos[0], 2), "y": round(rec.pos[1], 2), "z": round(rec.pos[2], 2), "s": round(rec.s, 1),
                "v": round(rec.speed, 2), "name": rec.name, "gap": None if rec.gap is None else round(rec.gap, 2),
                "gap_ahead_m": None if rec.gap_ahead_m is None else round(rec.gap_ahead_m, 1), "ahead_n": rec.ahead_n,
                "laps_done": rec.laps_done,
                "lap_time": round(now - rec.lap_start, 3) if (rec.started and not rec.finished and rec.lap_start is not None) else rec.last_lap,
                "best_lap": rec.best_lap, "sectors": [None if v is None else round(v, 3) for v in rec.sectors],
                "sector_flags": rec.flags, "slip": rec.slip, "surf": rec.surf, "finished": rec.finished,
            }
        msg = {"type": "state", "t": round(now, 3), "phase": self.phase, "countdown": self.countdown, "epoch": self.epoch,
               "yellow": self.yellow, "wet": self.wet, "focus": self.focus, "laps_total": LAPS,
               "t_green": round(now - self.t_green, 2) if self.t_green is not None else 99,
               "order": [r.n for r in self.order], "cars": cars,
               "hazards": [{"type": h["type"], "x": round(h["x"], 1), "y": round(h["y"], 1)} for h in self.hazards]}
        self.tx.send(json.dumps(msg, separators=(",", ":")).encode("utf-8"))

    # ------------------------------------------------------------------ main step
    def update(self):
        """Advance one supervisor tick: input, telemetry, timing, aero/slipstream, camera, broadcast."""
        now = self.robot.getTime()
        self._keys()
        self._receive()
        self._update_phase(now)
        self._update_cars(now)
        self._rank()
        self._aero(now)
        self._camera(self.dt)
        if now - self.last_tx >= 0.05:
            self.last_tx = now
            self._broadcast(now)
        if self.phase == "green" and now - self.last_print >= 20.0:
            self.last_print = now
            print("[STANDINGS] " + "  ".join("P%d #%d(%s)" % (i + 1, r.n, "L" if r.gap is None else "+%.1fs" % r.gap)
                                              for i, r in enumerate(self.order)))


def main():
    """Entry point called by Webots when launching the `race_director` supervisor."""
    from controller import Supervisor
    sup = Supervisor()
    director = RaceDirector(sup)
    while sup.step(director.ts) != -1:
        director.update()


if __name__ == "__main__":
    main()
