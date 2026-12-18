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
def vsub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]  # component-wise 3D vector subtraction
def vadd(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]  # component-wise 3D vector addition
def vmul(a, k): return [a[0] * k, a[1] * k, a[2] * k]  # scale 3D vector by scalar k
def vdot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]  # 3D dot product
def vcross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]  # 3D cross product
def vlen(a): return math.sqrt(vdot(a, a))  # Euclidean norm of a 3D vector
def vnorm(a):
    n = vlen(a)  # compute vector length
    return [a[0] / n, a[1] / n, a[2] / n] if n > 1e-9 else [1.0, 0.0, 0.0]  # unit vector, or +x fallback if near zero


def frame_to_axis_angle(f, l, u):
    """Rotation matrix with columns f, l, u -> Webots axis-angle (x, y, z, angle)."""
    m = ((f[0], l[0], u[0]), (f[1], l[1], u[1]), (f[2], l[2], u[2]))  # build 3x3 rotation matrix from basis columns
    tr = m[0][0] + m[1][1] + m[2][2]  # matrix trace for angle extraction
    ang = math.acos(clamp((tr - 1.0) / 2.0, -1.0, 1.0))  # rotation angle clamped to valid acos range
    if ang < 1e-6:  # near-identity rotation
        return [0.0, 0.0, 1.0, 0.0]  # zero-angle rotation around +z
    if abs(ang - math.pi) < 1e-4:                       # 180 degrees: axis from the symmetric part
        ax = [math.sqrt(max(0.0, (m[i][i] + 1.0) / 2.0)) for i in range(3)]  # diagonal gives axis magnitudes
        i = max(range(3), key=lambda k: ax[k])  # pick largest component to avoid division by zero
        for j in range(3):  # fix signs of the remaining axis components
            if j != i:  # skip the reference dominant axis
                ax[j] = math.copysign(ax[j], m[i][j] + m[j][i]) if ax[j] > 1e-9 else 0.0  # copy sign from off-diagonal sum
        return vnorm(ax) + [ang]  # return normalized axis with 180-deg angle
    ax = vnorm([m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]])  # skew-symmetric part gives rotation axis
    return ax + [ang]  # pack axis and angle for Webots SFRotation


def look_at(pos, target, up=(0.0, 0.0, 1.0)):
    """Viewpoint orientation (Webots FLU camera: looks along +x, up +z)."""
    f = vnorm(vsub(target, pos))  # forward vector pointing from camera to target
    l = vcross(up, f)  # left vector orthogonal to up and forward
    if vlen(l) < 1e-6:  # camera looking straight up or down
        l = [0.0, 1.0, 0.0]  # fallback left vector along +y
    l = vnorm(l)  # normalize left vector
    u = vcross(f, l)  # recompute true orthogonal up vector
    return frame_to_axis_angle(f, l, u)  # convert FLU basis to Webots axis-angle


class Spring3:
    """Critically damped spring follower (smooth chase camera)."""

    def __init__(self, omega):
        self.w, self.p, self.v = omega, None, [0.0, 0.0, 0.0]  # natural frequency, position (lazy-init), and velocity

    def snap(self, p):
        """Teleport the spring position to `p` and zero velocity (used on camera switches)."""
        self.p, self.v = list(p), [0.0, 0.0, 0.0]  # copy target position and clear momentum

    def step(self, target, dt):
        """Integrate one critically damped step toward `target`."""
        if self.p is None:  # initialize at target on first update
            self.snap(target)  # avoid jumping from origin
        for i in range(3):  # integrate x, y, z independently
            a = self.w * self.w * (target[i] - self.p[i]) - 2.0 * self.w * self.v[i]  # critically damped spring acceleration
            self.v[i] += a * dt  # semi-implicit Euler velocity update
            self.p[i] += self.v[i] * dt  # update position with new velocity
        return list(self.p)  # return a copy of current position


def fmt_time(t):
    """Format seconds as M:SS.mmm, or '-:--.---' if None."""
    if t is None:  # no valid lap or finish time yet
        return "-:--.---"  # placeholder string for HUD/console
    return "%d:%06.3f" % (int(t // 60), t - 60 * int(t // 60))  # split into minutes and zero-padded seconds


# ----------------------------------------------------------------------------- per-car record
class CarRec:
    """Live telemetry, lap/sector timing, and physics state for one car."""

    def __init__(self, n, node):
        self.n, self.node, self.name = n, node, CAR_NAMES.get(n, "CAR %d" % n)  # car number, Webots node, and display name
        self.pos, self.vel, self.R = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1, 0, 0, 0, 1, 0, 0, 0, 1]  # pose, velocity, 3x3 orientation
        self.speed, self.idx, self.s, self.lat = 0.0, None, 0.0, 0.0  # planar speed, waypoint index, arc length, lateral offset
        self.boost, self.mode, self.slip, self.slip_t, self.surf = False, "", False, 0.0, "dry"  # DRS, AI mode, slipstream timer, surface
        self.reset_timing()  # initialize all race/lap counters

    def reset_timing(self):
        """Clear lap counters, sector splits, and personal bests on race reset."""
        self.prev_s = None  # previous tick arc-length for line-crossing checks
        self.laps_crossed = 0  # net start/finish crossings (can go negative if reversed)
        self.prog = 0.0  # continuous total distance along track
        self.started = False  # true after crossing start line once in green phase
        self.laps_done = 0  # completed valid laps
        self.lap_start = self.sector_start = None  # timestamps for current lap and current sector
        self.next_gate = 1  # next expected sector gate (1, 2, then 3=finish)
        self.sectors = [None, None, None]  # latest sector durations (S1, S2, S3)
        self.flags = ["", "", ""]  # F1 timing colors ("P", "G", "Y") per sector
        self.pb_sectors = [1e9, 1e9, 1e9]  # personal best time for each sector
        self.last_lap = self.best_lap = None  # most recent and fastest valid lap times
        self.cp = {}  # checkpoint index -> timestamp map for live gap calculation
        self.finished, self.finish_time = False, None  # chequered flag state and finish timestamp
        self.gap = None  # time gap to leader in seconds
        self.ahead_n, self.gap_ahead_m = None, None  # car number immediately ahead and distance in metres


# ----------------------------------------------------------------------------- the director
class RaceDirector:
    """Supervisor controller managing race state, aero/slipstream forces, weather, hazards, and cameras."""

    def __init__(self, robot):
        self.robot = robot  # Webots Supervisor instance
        self.ts = int(robot.getBasicTimeStep())  # simulation step in milliseconds
        self.dt = self.ts / 1000.0  # step size in seconds
        self.track = Track.load()  # load track geometry and waypoints
        self.model = self.track.model  # shared vehicle/aero parameters
        self.tx = robot.getDevice("director_tx"); self.tx.setChannel(1)  # emitter broadcasting race state on channel 1
        self.rx = robot.getDevice("director_rx"); self.rx.enable(self.ts); self.rx.setChannel(2)  # receiver listening to cars on channel 2
        self.kb = robot.getKeyboard(); self.kb.enable(self.ts)  # enable supervisor keyboard polling
        self.prev_keys = set()  # keys held on previous tick for rising-edge detection
        self.cars = {n: CarRec(n, robot.getFromDef("CAR%d" % n)) for n in range(1, 6)}  # map car #1..#5 to records
        self.vp = robot.getFromDef("VIEWPOINT")  # main Webots Viewpoint node
        self.track_node = robot.getFromDef("TRACK")  # asphalt Solid node for contactMaterial switching
        self.sky, self.sun, self.road = (robot.getFromDef("SKY"), robot.getFromDef("SUN"), robot.getFromDef("ROAD_APP"))  # scene lighting/material nodes
        self.world_info = robot.getFromDef("WORLDINFO")  # WorldInfo node holding ContactProperties
        self.order = list(self.cars.values())  # current standings list
        # state
        self.phase, self.epoch = "countdown", 0  # race phase and reset counter
        self.t_count0 = 2.0  # sim time when 3-2-1 countdown starts
        self.countdown = None  # current integer countdown value (3..0)
        self.t_green = None  # timestamp when green flag dropped
        self.yellow = self.wet = False  # safety car and wet-track flags
        self.focus = 1  # car number currently targeted by camera
        self.cam_mode = 0  # index into CAM_MODES
        self.hazards = []  # active spawned oil/debris hazards
        self.session_best = [1e9, 1e9, 1e9]  # overall fastest sector times
        self.session_best_lap = None  # overall fastest lap time
        self.finish_order = []  # car numbers in order of finishing
        self.last_tx = -1.0  # timestamp of last state broadcast
        self.last_print = 0.0  # timestamp of last periodic standings log
        self.friction_mode = "unknown"  # active friction-switching mechanism description
        self.chase, self.chase_look, self.heli, self.tv_look = Spring3(6.0), Spring3(9.0), Spring3(1.6), Spring3(5.0)  # camera smoothing springs
        self.tv_idx = None  # active trackside TV camera index
        self.cam_fov = 0.9  # smoothed camera field of view
        self.gates = self.track.gates  # sector gate definitions from track data
        print(HELP)  # print hotkey legend to Webots console
        self._set_weather(False, announce=False)  # start in dry conditions quietly

    # ------------------------------------------------------------------ input
    def _keys(self):
        """Poll supervisor keyboard for rising-edge hotkeys (1-5, C, Y, Shift+W/T, O, B, R)."""
        cur, raw = set(), self.kb.getKey()  # drain all currently pressed keys
        while raw != -1:  # -1 marks end of keyboard queue
            cur.add((raw & KEY_MASK, bool(raw & SHIFT_FLAG)))  # separate keycode from Shift modifier
            raw = self.kb.getKey()  # read next key
        for code, shift in cur - self.prev_keys:  # handle newly pressed keys only
            if 49 <= code <= 53:  # keys '1'..'5'
                self.focus = code - 48  # select car #1..#5
                self.chase.snap(self.cars[self.focus].pos)  # snap chase spring so camera doesn't fly across map
                print("[CAM] focus -> car #%d %s" % (self.focus, CAR_NAMES[self.focus]))  # log focus change
            elif code == ord("C"):  # cycle camera mode
                self.cam_mode = (self.cam_mode + 1) % len(CAM_MODES)  # wrap around CAM_MODES
                print("[CAM] %s" % CAM_MODES[self.cam_mode])  # log new camera mode
            elif code == ord("Y"):  # toggle safety car / yellow flag
                self.yellow = not self.yellow  # flip yellow flag state
                print("[FLAG] %s" % ("YELLOW FLAG - Safety Car deployed: AI speed cap 60%, no overtaking" if self.yellow  # log flag state
                                     else "GREEN FLAG - racing resumes"))
            elif (code == ord("W") and shift) or code == ord("T"):  # Shift+W or T toggles weather
                self._set_weather(not self.wet)  # flip dry <-> wet
            elif code == ord("O"):  # drop oil slick
                self._spawn_hazard("oil_slick")  # spawn oil ahead of leader
            elif code == ord("B"):  # drop debris chicane
                self._spawn_hazard("debris")  # spawn foam cones ahead of leader
            elif code == ord("R"):  # reset race
                self._reset_race()  # teleport cars and restart countdown
        self.prev_keys = cur  # save key set for next tick's edge detection

    # ------------------------------------------------------------------ weather / friction
    def _set_weather(self, wet, announce=True):
        """Switch dry/wet road contact material (with live coulombFriction fallback) and update lighting."""
        self.wet = wet  # store weather state
        mat = "wet_asphalt" if wet else "dry_asphalt"  # target Webots contactMaterial name
        mode = "software-only"  # default if Webots fields fail
        try:
            f = self.track_node.getField("contactMaterial")  # grab track's contactMaterial field
            f.setSFString(mat)  # switch material string
            if f.getSFString() == mat:  # verify Webots accepted the change
                mode = "ContactProperties pair switched (contactMaterial=%s)" % mat  # record active method
        except Exception:  # ignore if track node or field is unavailable
            pass
        if mode == "software-only":                       # fallback: edit the dry pair's coulombFriction directly
            try:
                cps = self.world_info.getField("contactProperties")  # list of ContactProperties nodes
                for i in range(cps.getCount()):  # scan all contact pairs
                    node = cps.getMFNode(i)  # get i-th ContactProperties
                    if node.getField("material1").getSFString() == "dry_asphalt":  # match the asphalt/tire pair
                        node.getField("coulombFriction").setMFFloat(0, WET_FRICTION if wet else DRY_FRICTION)  # overwrite friction coefficient
                        mode = "coulombFriction edited live"  # record fallback method
            except Exception:  # ignore if WorldInfo edit fails
                pass
        self.friction_mode = mode  # save for diagnostics
        try:                                              # visuals: darker, glossier road and sky
            if self.road:  # road appearance node present
                self.road.getField("baseColor").setSFColor([0.06, 0.06, 0.07] if wet else [0.16, 0.16, 0.17])  # wet asphalt looks darker
                self.road.getField("roughness").setSFFloat(0.18 if wet else 0.85)  # wet asphalt is glossier
            if self.sky:  # background sky node present
                self.sky.getField("skyColor").setMFColor(0, [0.35, 0.38, 0.45] if wet else [0.45, 0.62, 0.90])  # overcast vs clear sky
            if self.sun:  # directional sun light present
                self.sun.getField("intensity").setSFFloat(0.7 if wet else 1.4)  # dim sunlight in rain
        except Exception:  # ignore missing visual fields
            pass
        if announce:  # print message on user toggle
            print("[WEATHER] %s - friction: %s" % ("WET (grip x0.5, cars drift)" if wet else "DRY", mode))  # log weather + friction mode

    # ------------------------------------------------------------------ hazards
    def _surface_frame(self, idx, lat):
        """Orthonormal (forward, left, up) surface basis at waypoint `idx`, tilted by track banking."""
        t = self.track  # shorthand for track object
        b = t.bank_rad[idx]  # banking angle in radians at this station
        h = t.cl_h[idx]  # track heading in radians
        f = [math.cos(h), math.sin(h), 0.0]  # horizontal tangent along centerline
        l = [t.cl_nx[idx] * math.cos(b), t.cl_ny[idx] * math.cos(b), -math.sin(b)]  # cross-track left tilted by banking
        return vnorm(f), vnorm(l), vnorm(vcross(f, l))  # return orthonormal (forward, left, up)

    def _spawn_hazard(self, kind):
        """Import a `TrackHazard` (oil slick or foam-cone chicane) ahead of the race leader."""
        leader = self.order[0]  # current race leader
        if leader.idx is None:  # leader pose not sampled yet
            return  # wait until first car update
        t = self.track  # shorthand for track object
        ahead = OIL_AHEAD if kind == "oil_slick" else DEBRIS_AHEAD  # placement distance ahead of leader
        s = leader.s + ahead  # target arc-length along track
        i0 = int(round((s % t.length) / t.ds)) % t.n  # nearest waypoint index at target s
        hw = t.cl_w[i0] / 2.0  # half-width of road at target station
        lat = clamp(leader.lat if kind == "oil_slick" else t.rl_e[i0], -(hw - 2.0), hw - 2.0)  # oil on leader's line, debris on racing line
        x, y, z, h, b, i = t.point_at(s, lat)  # 3D world point on banked road surface
        f, l, u = self._surface_frame(i, lat)  # local surface orientation basis
        rot = frame_to_axis_angle(f, l, u)  # Webots axis-angle rotation
        extra = ' radius %.2f' % OIL_RADIUS if kind == "oil_slick" else ' coneCount 5 coneSpacing 1.5'  # proto fields specific to hazard type
        text = 'TrackHazard { translation %.3f %.3f %.3f rotation %.5f %.5f %.5f %.5f hazardType "%s"%s }' % (  # VRML node string
            x, y, z + 0.01, rot[0], rot[1], rot[2], rot[3], kind, extra)
        node = None  # holds imported Webots node if successful
        try:
            ch = self.robot.getRoot().getField("children")  # root scene children list
            ch.importMFNodeFromString(-1, text)  # append hazard node to scene
            node = ch.getMFNode(ch.getCount() - 1)  # grab handle to newly spawned node
        except Exception as exc:  # log if Webots refuses import
            print("[HAZARD] could not spawn: %s" % exc)
        self.hazards.append({"type": kind, "x": x, "y": y, "z": z, "radius": OIL_RADIUS if kind == "oil_slick" else 3.5,  # track active hazard
                             "node": node})
        if len(self.hazards) > MAX_HAZARDS:  # cap total hazards in world
            old = self.hazards.pop(0)  # drop oldest hazard
            if old["node"] is not None:  # remove its node from scene tree
                old["node"].remove()
        print("[HAZARD] %s dropped %.0f m ahead of leader #%d (%s)" % (  # announce hazard in console
            "OIL SLICK" if kind == "oil_slick" else "DEBRIS CHICANE", ahead, leader.n, leader.name))

    def _clear_hazards(self):
        """Remove all spawned hazard nodes from the Webots scene tree."""
        for hz in self.hazards:  # iterate over active hazards
            if hz["node"] is not None:  # check if Webots node exists
                try:
                    hz["node"].remove()  # delete node from scene
                except Exception:  # ignore if already removed
                    pass
        self.hazards = []  # empty the hazard list

    # ------------------------------------------------------------------ race flow
    def _reset_race(self):
        """Teleport all cars to the starting grid, clear hazards/timers, and restart the 3-2-1-GO countdown."""
        now = self.robot.getTime()  # current simulation time
        self._clear_hazards()  # remove all oil slicks and cones
        for g, rec in zip(self.track.grid, self.cars.values()):  # pair each grid slot with car #1..#5
            rec.node.getField("translation").setSFVec3f([g["x"], g["y"], g["z"]])  # move car to grid coordinates
            rec.node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, g["yaw"]])  # align car with track heading
            rec.node.resetPhysics()  # zero linear/angular velocities
            rec.reset_timing()  # clear laps, sectors, and checkpoints
            rec.idx = None  # force full nearest-waypoint search
        self.session_best, self.session_best_lap, self.finish_order = [1e9] * 3, None, []  # reset session records
        self.yellow = False  # clear any active yellow flag
        self.epoch += 1  # increment epoch so cars know a reset happened
        self.phase, self.countdown, self.t_green = "countdown", None, None  # return to pre-start countdown
        self.t_count0 = now + 0.5  # brief 0.5 s pause before "3" appears
        print("[RACE] RESET - cars teleported to the grid")  # log reset

    def _update_phase(self, now):
        """Advance countdown -> green -> finished state transitions."""
        if self.phase == "countdown":  # waiting for race start
            e = now - self.t_count0  # elapsed time since countdown began
            if e < 0:  # still in pre-countdown pause
                self.countdown = None  # keep countdown hidden
                return  # nothing else to do yet
            n = 3 - int(e)  # 3, 2, 1, then 0 ("GO")
            if n != self.countdown:  # print only when integer changes
                self.countdown = max(n, 0)  # clamp at 0
                print("[START] %s" % ("GO! GO! GO!" if n <= 0 else str(n)))  # log countdown tick
            if e >= 3.0:  # 3 seconds elapsed
                self.phase, self.t_green = "green", now  # drop green flag
        elif self.phase == "green" and all(c.finished for c in self.cars.values()):  # every car finished all laps
            self.phase = "finished"  # transition to finished state
            self._print_results()  # print final classification table

    def _print_results(self):
        """Print the final classification table once all cars finish."""
        print("\n================ FINAL CLASSIFICATION ================")  # table header
        for pos, rec in enumerate(self.order, 1):  # iterate in finish order
            print(" P%d  #%d %-12s  best %s  total %s" % (pos, rec.n, rec.name, fmt_time(rec.best_lap), fmt_time(rec.finish_time)))  # print car row
        print("======================================================\n")  # table footer

    # ------------------------------------------------------------------ per-car tracking
    def _update_cars(self, now):
        """Read each car's world pose/velocity, detect surface type, and check sector/finish crossings."""
        t = self.track  # shorthand for track
        L = t.length  # total track length in metres
        racing = self.phase in ("green", "finished")  # only count laps/sectors once green flag drops
        for rec in self.cars.values():  # update each car
            node = rec.node  # Webots Solid/Robot node
            rec.pos = node.getPosition()  # world [x, y, z]
            rec.R = node.getOrientation()  # 3x3 rotation matrix (row-major flat list)
            vel = node.getVelocity()  # 6-element [vx, vy, vz, wx, wy, wz]
            rec.vel = [vel[0], vel[1], vel[2]]  # store linear velocity
            rec.speed = math.hypot(vel[0], vel[1])  # horizontal speed in m/s
            rec.idx = t.nearest(rec.pos[0], rec.pos[1], rec.idx, back=30, fwd=90, centre=True)  # local search around last waypoint
            rec.s = t.progress(rec.pos[0], rec.pos[1], rec.idx)  # arc-length along centerline
            rec.lat = t.lateral(rec.pos[0], rec.pos[1], rec.idx)  # signed lateral offset from centerline
            self._surface(rec)  # classify road/curb/grass/oil under car
            if rec.prev_s is not None:  # skip crossing logic on very first sample
                d = rec.s - rec.prev_s  # forward progress since last tick
                if d < -L / 2.0:  # wrapped past s=L back to s=0 (crossed start/finish forward)
                    rec.laps_crossed += 1  # increment lap crossing count
                    if racing and not rec.finished:  # active race car
                        self._finish_line(rec, now)  # validate sectors and log lap
                elif d > L / 2.0:  # wrapped backward across start/finish
                    rec.laps_crossed -= 1  # decrement lap crossing count
                elif racing and not rec.finished and rec.started and d > 0:  # moving forward mid-lap
                    g = self.gates[rec.next_gate]["s"] if rec.next_gate in (1, 2) else None  # arc-length of next sector gate
                    if g is not None and rec.prev_s < g <= rec.s:  # crossed sector gate
                        self._sector_done(rec, now, rec.next_gate - 1)  # record sector split
                        rec.next_gate += 1  # advance to next gate
            rec.prev_s = rec.s  # save s for next tick
            rec.prog = rec.laps_crossed * L + rec.s  # continuous race distance
            if racing and rec.started and not rec.finished:  # log 40 m checkpoints for gap timing
                k = int(rec.prog // CHECKPOINT_M)  # current checkpoint bucket
                if k not in rec.cp:  # first time reaching this bucket
                    rec.cp[k] = now  # record timestamp

    def _surface(self, rec):
        """Determine the surface under `rec` ('dry', 'wet', 'curb', 'grass', or 'oil')."""
        t = self.track  # shorthand for track
        hw = t.cl_w[rec.idx] / 2.0  # road half-width at car's station
        surf = "wet" if self.wet else "dry"  # default asphalt surface
        a = abs(rec.lat)  # distance from centerline
        if a > hw + 1.3:  # outside road + curb strip
            surf = "grass"  # off-track grass
        elif a > hw:  # just outside asphalt edge
            surf = "curb" if hw < 7.0 else "grass"  # curbs exist only on narrow infield corners
        for hz in self.hazards:  # check proximity to active oil slicks
            if hz["type"] == "oil_slick" and math.hypot(rec.pos[0] - hz["x"], rec.pos[1] - hz["y"]) < hz["radius"] + 0.3:  # inside oil radius
                surf = "oil"  # override surface to oil
        rec.surf = surf  # store detected surface

    def _sector_done(self, rec, now, k):
        """Record sector `k` (0..2) split and assign F1 colour flag ('P' purple, 'G' green, 'Y' yellow)."""
        tsec = now - rec.sector_start  # duration of completed sector
        rec.sector_start = now  # start clock for next sector
        rec.sectors[k] = tsec  # store sector time
        if k == 0:  # starting a new lap
            rec.sectors[1] = rec.sectors[2] = None  # clear previous lap's S2 and S3
            rec.flags[1] = rec.flags[2] = ""  # clear previous lap's S2 and S3 flags
        if tsec < self.session_best[k]:  # faster than anyone this session
            self.session_best[k] = tsec  # update session best
            rec.flags[k] = "P"  # purple flag
        elif tsec < rec.pb_sectors[k]:  # faster than driver's own best
            rec.flags[k] = "G"  # green flag
        else:  # slower than personal best
            rec.flags[k] = "Y"  # yellow flag
        rec.pb_sectors[k] = min(rec.pb_sectors[k], tsec)  # update personal best

    def _finish_line(self, rec, now):
        """Validate all 3 sector gates were hit, log the lap time, and check for the 5-lap chequered flag."""
        if not rec.started:                                # first crossing: the flying lap begins
            rec.started, rec.lap_start, rec.sector_start, rec.next_gate = True, now, now, 1  # start lap 1 timers
            return  # nothing to score on grid-to-line run
        if rec.next_gate != 3:                              # missed a gate (cut the infield): no valid lap
            rec.lap_start = rec.sector_start = now  # reset lap/sector clocks
            rec.next_gate = 1  # wait for gate 1 again
            return  # skip lap credit
        self._sector_done(rec, now, 2)  # close out sector 3
        lap = now - rec.lap_start  # total lap duration
        rec.last_lap, rec.lap_start, rec.next_gate = lap, now, 1  # record lap and reset for next lap
        rec.laps_done += 1  # increment completed lap count
        if rec.best_lap is None or lap < rec.best_lap:  # new personal best lap
            rec.best_lap = lap  # store personal best
        tag = ""  # optional fastest-lap banner
        if self.session_best_lap is None or lap < self.session_best_lap:  # new overall fastest lap
            self.session_best_lap, tag = lap, "  ** FASTEST LAP **"  # update session record and tag
        print("[LAP] #%d %-12s lap %d/%d  %s%s" % (rec.n, rec.name, rec.laps_done, LAPS, fmt_time(lap), tag))  # log lap time
        if rec.laps_done >= LAPS:  # reached race distance
            rec.finished, rec.finish_time = True, now  # mark car finished
            self.finish_order.append(rec.n)  # append to finish list
            print("[FINISH] #%d %s takes the chequered flag (P%d)" % (rec.n, rec.name, len(self.finish_order)))  # announce finish

    def _rank(self):
        """Sort standings by finish time or total progress and compute live gaps via 40 m checkpoints."""
        self.order = sorted(self.cars.values(),  # finished cars first by time, then running cars by distance
                            key=lambda r: (0, r.finish_time) if r.finished else (1, -r.prog))
        leader = self.order[0]  # P1 car
        for pos, rec in enumerate(self.order):  # compute gaps for P1..P5
            if pos == 0:  # leader has no gap ahead
                rec.gap, rec.ahead_n, rec.gap_ahead_m = None, None, None  # clear gap fields
                continue  # move to P2
            k = int(rec.prog // CHECKPOINT_M)  # trailing car's latest 40 m checkpoint
            tl, tc = leader.cp.get(k), rec.cp.get(k)  # timestamps when leader and car hit checkpoint k
            if tl is not None and tc is not None:  # both cars have crossed checkpoint k
                rec.gap = max(0.0, tc - tl)  # time gap at same track point
            else:  # fallback before checkpoint data exists
                rec.gap = max(0.0, leader.prog - rec.prog) / max(rec.speed, 25.0)  # estimate time from distance / speed
            front = self.order[pos - 1]  # car immediately ahead in standings
            rec.ahead_n = front.n  # store car number ahead
            rec.gap_ahead_m = max(0.0, front.prog - rec.prog)  # distance gap to car ahead

    # ------------------------------------------------------------------ physics: aero + slipstream
    def _aero(self, now):
        """Apply downforce, aerodynamic drag (with DRS/boost reduction), and slipstream pull via addForce."""
        m = self.model  # vehicle aero constants
        rho = m["air_density"]  # air density (kg/m^3)
        slip_force = {}  # car number -> forward slipstream force (N)
        recs = list(self.cars.values())  # snapshot of all car records
        for a in recs:                                    # a = trailing candidate
            f = vnorm([a.R[0], a.R[3], a.R[6]])  # car's forward unit vector
            is_slip = False  # whether car is currently in a tow
            if a.speed > SLIP_MIN_SPEED:  # slipstream only kicks in above min speed
                for b in recs:  # check every other car as potential lead car
                    if b is a:  # skip self
                        continue
                    d = vsub(b.pos, a.pos)  # vector from trailing car a to lead car b
                    along = d[0] * f[0] + d[1] * f[1]  # longitudinal distance ahead
                    side = abs(-d[0] * f[1] + d[1] * f[0])  # lateral offset from car a's centerline
                    if 1.0 < along <= SLIP_RANGE and side < SLIP_LATERAL:  # inside wake cone
                        mag = SLIP_FORCE * (1.0 - along / SLIP_RANGE) ** 0.7 * min(1.0, a.speed / 40.0)  # stronger when closer and faster
                        slip_force[a.n] = max(slip_force.get(a.n, 0.0), mag)  # take strongest tow if multiple cars ahead
                        is_slip = True  # flag active slipstream
            if is_slip:  # hold slipstream flag briefly to avoid flicker
                a.slip_t = 0.3  # reset 0.3 s hold timer
            else:  # decay hold timer when out of wake
                a.slip_t = max(0.0, a.slip_t - self.dt)  # clamp at zero
            a.slip = a.slip_t > 0.0  # boolean exposed in telemetry
        for a in recs:  # apply total aero forces to each car
            v = a.speed  # current speed in m/s
            df = 0.5 * rho * m["cl_a"] * v * v  # vertical downforce magnitude
            dragk = 0.5 * rho * m["cd_a"] * (0.7 if a.boost else 1.0) * v  # drag factor (30% less drag with DRS/boost)
            f = vnorm([a.R[0], a.R[3], a.R[6]])  # car forward unit vector
            sl = slip_force.get(a.n, 0.0)  # forward slipstream pull (N)
            force = [-dragk * a.vel[0] + sl * f[0], -dragk * a.vel[1] + sl * f[1], -df]  # net world-frame force vector
            try:
                a.node.addForce(force, False)  # apply force at center of mass in world coords
            except Exception:  # ignore if node isn't dynamic
                pass

    # ------------------------------------------------------------------ cameras
    def _battle_target(self):
        """Pick the midpoint of the closest < 2 s battle for the TV camera, or the leader otherwise."""
        best, pair = 1e9, None  # smallest time gap and corresponding car pair
        for k in range(1, len(self.order)):  # check adjacent pairs in standings
            a, b = self.order[k - 1], self.order[k]  # car ahead and car behind
            gap = (a.prog - b.prog) / max(b.speed, 20.0)  # approximate time gap in seconds
            if gap < best:  # found a closer battle
                best, pair = gap, (a, b)  # update best pair
        if pair and best < 2.0:  # cars are within 2 seconds
            return vmul(vadd(pair[0].pos, pair[1].pos), 0.5), "battle #%d/#%d" % (pair[0].n, pair[1].n)  # aim at midpoint
        return list(self.order[0].pos), "leader #%d" % self.order[0].n  # otherwise follow the race leader

    def _camera(self, dt):
        """Update the Webots Viewpoint according to Chase, Hood, Helicopter, or Trackside TV mode."""
        if self.vp is None:  # no Viewpoint node in world
            return  # nothing to move
        car = self.cars[self.focus]  # focused car record
        pos = car.pos  # car world position
        f = vnorm([car.R[0], car.R[3], car.R[6]])  # car forward vector
        up = vnorm([car.R[2], car.R[5], car.R[8]])  # car local up vector
        mode = CAM_MODES[self.cam_mode]  # active camera mode name
        fov = 0.9  # default field of view
        if mode == "CHASE":  # smooth trailing chase cam
            want = vadd(vadd(pos, vmul(f, -9.5)), [0.0, 0.0, 3.4])  # 9.5 m behind and 3.4 m above car
            cp = self.chase.step(want, dt)  # advance camera position spring
            look = self.chase_look.step(vadd(vadd(pos, vmul(f, 14.0)), [0.0, 0.0, 0.8]), dt)  # look slightly ahead of car
            rot = look_at(cp, look)  # compute camera orientation
            fov = 0.95 + min(0.3, car.speed / 300.0)           # speed = wider view
        elif mode == "HOOD":  # rigid cockpit/hood view
            cp = vadd(vadd(pos, vmul(f, 0.9)), vmul(up, 0.62))  # mount on nose above chassis
            rot = look_at(cp, vadd(cp, vmul(f, 40.0)), up)  # look straight ahead with car's up vector
            fov = 1.25  # wide FOV for speed sensation
            self.chase.snap(cp)  # keep chase spring nearby for smooth switch back
        elif mode == "HELICOPTER":  # high overhead tracking cam
            want = vadd(vadd(pos, vmul(f, -26.0)), [0.0, 0.0, 58.0])  # high above and behind car
            cp = self.heli.step(want, dt)  # sluggish spring for helicopter inertia
            rot = look_at(cp, pos)  # look down at car
            fov = 0.85  # slightly narrower FOV
        else:                                              # trackside TV broadcast
            focus, _ = self._battle_target()  # pick closest battle or leader
            cams = self.track.cameras  # precomputed trackside camera towers
            if cams:  # track has TV camera positions
                dist = lambda c: math.hypot(c["position"][0] - focus[0], c["position"][1] - focus[1])  # 2D distance to target
                best = min(range(len(cams)), key=lambda i: dist(cams[i]))  # closest tower to action
                if self.tv_idx is None or dist(cams[best]) < 0.7 * dist(cams[self.tv_idx]):   # hysteresis
                    self.tv_idx = best  # switch to closer tower
                    self.tv_look.snap(focus)  # snap pan spring on cut
                cp = list(cams[self.tv_idx]["position"])  # fixed tower position
                look = self.tv_look.step(focus, dt)                      # pan
                rot = look_at(cp, look)  # aim tower camera at smoothed target
                d = max(8.0, vlen(vsub(look, cp)))  # distance from tower to target
                fov = clamp(2.0 * math.atan(14.0 / d), 0.10, 0.9)       # zoom
            else:  # fallback if no trackside cameras defined
                cp, rot = vadd(pos, [0, 0, 30]), look_at(vadd(pos, [0, 0, 30]), pos)  # overhead fallback
        self.cam_fov += 0.15 * (fov - self.cam_fov)  # exponential FOV smoothing
        try:
            self.vp.getField("position").setSFVec3f(cp)  # apply camera position
            self.vp.getField("orientation").setSFRotation(rot)  # apply camera rotation
            self.vp.getField("fieldOfView").setSFFloat(self.cam_fov)  # apply smoothed FOV
        except Exception:  # ignore if Viewpoint isn't writable
            pass

    # ------------------------------------------------------------------ comms
    def _receive(self):
        """Read car boost/mode heartbeats from channel 2."""
        while self.rx.getQueueLength() > 0:  # drain all queued packets
            try:
                msg = self.rx.getString()  # Webots R2023b+ string packet
            except Exception:
                msg = bytes(self.rx.getBytes()).decode("utf-8")  # fallback for raw byte packets
            self.rx.nextPacket()  # advance receiver queue
            try:
                d = json.loads(msg)  # parse JSON heartbeat
                rec = self.cars.get(int(d["n"]))  # look up sender car record
                if rec:  # valid car number
                    rec.boost, rec.mode = bool(d.get("boost")), d.get("mode", "")  # update boost and AI mode
            except (ValueError, KeyError):  # ignore malformed packets
                pass

    def _broadcast(self, now):
        """Send the 20 Hz race-state JSON snapshot to all cars on channel 1."""
        cars = {}  # per-car telemetry dictionary
        for rec in self.cars.values():  # serialize each car's state
            cars[str(rec.n)] = {
                "x": round(rec.pos[0], 2), "y": round(rec.pos[1], 2), "z": round(rec.pos[2], 2), "s": round(rec.s, 1),  # position and track progress
                "v": round(rec.speed, 2), "name": rec.name, "gap": None if rec.gap is None else round(rec.gap, 2),  # speed, name, gap to leader
                "gap_ahead_m": None if rec.gap_ahead_m is None else round(rec.gap_ahead_m, 1), "ahead_n": rec.ahead_n,  # distance and ID of car ahead
                "laps_done": rec.laps_done,  # completed laps
                "lap_time": round(now - rec.lap_start, 3) if (rec.started and not rec.finished and rec.lap_start is not None) else rec.last_lap,  # live or last lap time
                "best_lap": rec.best_lap, "sectors": [None if v is None else round(v, 3) for v in rec.sectors],  # best lap and sector splits
                "sector_flags": rec.flags, "slip": rec.slip, "surf": rec.surf, "finished": rec.finished,  # F1 flags, tow, surface, finish state
            }
        msg = {"type": "state", "t": round(now, 3), "phase": self.phase, "countdown": self.countdown, "epoch": self.epoch,  # top-level race state
               "yellow": self.yellow, "wet": self.wet, "focus": self.focus, "laps_total": LAPS,  # flags, camera focus, total laps
               "t_green": round(now - self.t_green, 2) if self.t_green is not None else 99,  # seconds since green flag
               "order": [r.n for r in self.order], "cars": cars,  # sorted standings and car map
               "hazards": [{"type": h["type"], "x": round(h["x"], 1), "y": round(h["y"], 1)} for h in self.hazards]}  # active hazard positions
        self.tx.send(json.dumps(msg, separators=(",", ":")).encode("utf-8"))  # send compact JSON over emitter

    # ------------------------------------------------------------------ main step
    def update(self):
        """Advance one supervisor tick: input, telemetry, timing, aero/slipstream, camera, broadcast."""
        now = self.robot.getTime()  # current simulation clock
        self._keys()  # process hotkeys
        self._receive()  # read car heartbeats
        self._update_phase(now)  # advance countdown/green/finished
        self._update_cars(now)  # sample poses and sector/lap crossings
        self._rank()  # sort standings and compute gaps
        self._aero(now)  # apply downforce, drag, and slipstream
        self._camera(self.dt)  # move Webots Viewpoint
        if now - self.last_tx >= 0.05:  # throttle broadcast to 20 Hz
            self.last_tx = now  # record broadcast timestamp
            self._broadcast(now)  # emit JSON state
        if self.phase == "green" and now - self.last_print >= 20.0:  # periodic console standings every 20 s
            self.last_print = now  # record print timestamp
            print("[STANDINGS] " + "  ".join("P%d #%d(%s)" % (i + 1, r.n, "L" if r.gap is None else "+%.1fs" % r.gap)  # print formatted order
                                              for i, r in enumerate(self.order)))


def main():
    """Entry point called by Webots when launching the `race_director` supervisor."""
    from controller import Supervisor  # import Webots Supervisor API
    sup = Supervisor()  # instantiate supervisor robot
    director = RaceDirector(sup)  # create race director controller
    while sup.step(director.ts) != -1:  # step simulation until Webots exits
        director.update()  # run one director tick


if __name__ == "__main__":
    main()  # run supervisor when executed directly
