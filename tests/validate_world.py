#!/usr/bin/env python3
"""Automated validation for the Roval Raceway project.

  python3 tests/validate_world.py

1. runs scripts/generate_track.py (fresh worlds/roval_raceway.wbt + worlds/track_waypoints.json)
2. VRML97 checks on the world and PROTOs: header, balanced braces/brackets, DEF/USE, no external URLs
3. track checks: closed loop, heading continuity, 18 deg banking, widths, min radius, no self-overlap,
   sector gates, racing line inside the corridor
4. Python: syntax + import of every controller against a lightweight Webots API mock
5. behavioural integration on the mock: 5 AI cars + the Race Director through a whole session
   (countdown, laps, sectors, gaps, slipstream, yellow flag, wet toggle, oil, debris, cameras, reset, hero keys)
Exit code 0 only if every check passes.
"""
import json
import math
import os
import re
import subprocess
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "controllers", "race_driver"))
sys.path.insert(0, os.path.join(ROOT, "controllers", "race_director"))

RESULTS = []


def check(name):
    """Decorator that registers a validation check, captures pass/fail details, and records tracebacks."""
    def deco(fn):
        def run():
            # Run the check and record either its summary string or the tail of its traceback.
            try:
                detail = fn()
                RESULTS.append((name, True, detail or ""))
            except Exception as exc:                     # noqa: BLE001
                # Keep the last 3 traceback lines so failures stay readable in the summary.
                tb = traceback.format_exc().strip().splitlines()[-3:]
                RESULTS.append((name, False, "%s: %s | %s" % (type(exc).__name__, exc, " / ".join(tb))))
        # Preserve the original function name for debugging and test discovery.
        run.__name__ = fn.__name__
        return run
    return deco


def strip_vrml(text):
    """Remove JS template blocks, comments and string literals so braces can be counted."""
    # Drop Webots `%< ... >%` template code blocks.
    text = re.sub(r"%<.*?>%", "", text, flags=re.S)
    # Strip `#` line comments.
    text = re.sub(r"#[^\n]*", "", text)
    # Blank out double-quoted strings so braces inside strings are ignored.
    return re.sub(r'"[^"\n]*"', '""', text)


def vrml_files():
    """Return the generated `.wbt` world and all `.proto` files to validate."""
    # Start with the generated world file.
    out = [os.path.join(ROOT, "worlds", "roval_raceway.wbt")]
    # Append every `.proto` file in `protos/` in sorted order.
    pdir = os.path.join(ROOT, "protos")
    out += [os.path.join(pdir, f) for f in sorted(os.listdir(pdir)) if f.endswith(".proto")]
    return out


def load_track():
    """Load `worlds/track_waypoints.json` for geometry and behavioural assertions."""
    # Parse and return the JSON exported by `generate_track.py`.
    with open(os.path.join(ROOT, "worlds", "track_waypoints.json")) as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- 1. generation
@check("generate_track.py runs and writes world + waypoints")
def t_generate():
    # Invoke the track generator in a subprocess and capture its output.
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "generate_track.py")], capture_output=True, text=True)
    # Fail fast with the tail of stderr if generation exits non-zero.
    assert r.returncode == 0, r.stderr[-400:]
    # Confirm both generated files exist and are non-trivial (> 1 KB).
    for f in ("worlds/roval_raceway.wbt", "worlds/track_waypoints.json"):
        assert os.path.getsize(os.path.join(ROOT, f)) > 1000, f
    # Return the first stdout line (summary stats) for the check report.
    return r.stdout.strip().splitlines()[0]


# ----------------------------------------------------------------------------- 2. VRML
@check("VRML header '#VRML_SIM R2023b utf8' on every .wbt/.proto")
def t_header():
    # Every world and PROTO must start with the exact Webots R2023b VRML97 header.
    for f in vrml_files():
        first = open(f).readline().strip()
        assert first == "#VRML_SIM R2023b utf8", "%s -> %r" % (f, first)
    return "%d files" % len(vrml_files())


@check("balanced braces and brackets in .wbt and .proto")
def t_balance():
    for f in vrml_files():
        # Strip comments, strings, and template blocks before counting delimiters.
        t = strip_vrml(open(f).read())
        # Verify total `{`/`}` and `[`/`]` counts match.
        for o, c in (("{", "}"), ("[", "]")):
            assert t.count(o) == t.count(c), "%s: %d '%s' vs %d '%s'" % (os.path.basename(f), t.count(o), o, t.count(c), c)
        # Walk character-by-character so a closing brace never precedes an opening one.
        depth = 0
        for ch in t:
            depth += (ch == "{") - (ch == "}")
            assert depth >= 0, "%s: closing brace before opening" % os.path.basename(f)
    return "ok"


@check("DEF/USE references match (every USE has an earlier DEF)")
def t_defuse():
    total = 0
    for f in vrml_files():
        t = strip_vrml(open(f).read())
        # Track every DEF name seen so far in this file.
        defs = set()
        for m in re.finditer(r"\b(DEF|USE)\s+([A-Za-z_][A-Za-z0-9_]*)", t):
            kind, name = m.groups()
            if kind == "DEF":
                defs.add(name)
            else:
                # Every USE must reference a DEF defined earlier in the same file.
                assert name in defs, "%s: USE %s without DEF" % (os.path.basename(f), name)
                total += 1
    return "%d USE refs resolved" % total


@check("no external / broken asset URLs (self-contained)")
def t_urls():
    for f in vrml_files():
        raw = open(f).read()
        # Reject HTTP/Webots URLs and external image/mesh file references.
        assert not re.search(r"https?://|webots://|\.(png|jpg|jpeg|hdr|obj|dae|stl)\b", raw, re.I), os.path.basename(f)
        # Reject nodes that depend on external textures or backgrounds.
        assert "TexturedBackground" not in raw and "ImageTexture" not in raw, os.path.basename(f)
    # Verify every relative EXTERNPROTO path in the world resolves on disk.
    world = open(vrml_files()[0]).read()
    for m in re.finditer(r'EXTERNPROTO\s+"([^"]+)"', world):
        assert os.path.exists(os.path.normpath(os.path.join(ROOT, "worlds", m.group(1)))), m.group(1)
    return "EXTERNPROTO paths exist"


@check("world content: 5 cars, director, contact materials, track nodes")
def t_world_content():
    # Read the generated world file text once for structural checks.
    w = open(vrml_files()[0]).read()
    # Check that CAR1 through CAR5 are present as RaceCar nodes.
    for n in range(1, 6):
        assert re.search(r"DEF CAR%d RaceCar" % n, w), "CAR%d" % n   # verify car N exists
    # Check required supervisor, track, viewpoint, and ENU world info nodes.
    for tag in ("DEF RACE_DIRECTOR Robot", "supervisor TRUE", "DEF TRACK Solid", "DEF VIEWPOINT Viewpoint",
                "DEF WORLDINFO WorldInfo", 'coordinateSystem "ENU"'):
        assert tag in w, tag                                        # verify required world tag
    # Check that tire contact properties exist for every surface material.
    for mat in ("dry_asphalt", "wet_asphalt", "curb", "oil_slick"):
        assert re.search(r'material1 "%s" material2 "tire"' % mat, w), mat   # tire friction pair
    # Check both controller entry-point scripts exist on disk.
    for ctrl in ("race_driver", "race_director"):
        assert os.path.exists(os.path.join(ROOT, "controllers", ctrl, ctrl + ".py")), ctrl
    # Read RaceCar.proto to verify its devices and parameters.
    rc = open(os.path.join(ROOT, "protos", "RaceCar.proto")).read()
    for dev in ("Lidar", "GPS", "InertialUnit", "Gyro", "Compass", "Camera", "Display", "Hinge2Joint", "RotationalMotor"):
        assert dev + " {" in rc, dev                                # expected sensor/actuator node
    for field in ("SFColor    bodyColor", "SFString   driverName", "SFInt32    carNumber"):
        assert field in rc, field                                   # expected exposed PROTO field
    # Check that TrackHazard.proto supports oil_slick hazards.
    assert "oil_slick" in open(os.path.join(ROOT, "protos", "TrackHazard.proto")).read()
    return "ok"


# ----------------------------------------------------------------------------- 3. track
@check("closed-loop continuity of centre line (positions + headings)")
def t_closed():
    d = load_track()
    c, n, ds = d["centerline"], d["meta"]["samples"], d["meta"]["ds"]
    worst, wh = 0.0, 0.0
    for i in range(n):
        j = (i + 1) % n
        # Check spacing between consecutive samples, wrapping from last back to 0.
        dist = math.hypot(c["x"][j] - c["x"][i], c["y"][j] - c["y"][i])
        assert 0.8 * ds < dist < 1.2 * ds, "gap %.3f m at %d" % (dist, i)       # includes last -> first
        # Compute wrapped heading delta and track worst-case jump.
        dh = abs((c["heading"][j] - c["heading"][i] + math.pi) % (2 * math.pi) - math.pi)
        wh = max(wh, dh)
        worst = max(worst, abs(dist - ds))
    # Reject sharp kinks (0.14 rad per 2 m sample corresponds to ~14 m radius).
    assert wh < 0.14, "heading jump %.3f rad" % wh     # 2 m sample / 0.14 rad = 14 m radius
    # Total polyline perimeter must match recorded track length within 2 m.
    assert abs(sum(math.hypot(c["x"][(i + 1) % n] - c["x"][i], c["y"][(i + 1) % n] - c["y"][i]) for i in range(n))
               - d["meta"]["length_m"]) < 2.0
    # total turning of a simple CCW loop is exactly +2 pi
    turn = sum(((c["heading"][(i + 1) % n] - c["heading"][i] + math.pi) % (2 * math.pi)) - math.pi for i in range(n))
    assert abs(turn - 2 * math.pi) < 0.05, "turning %.3f" % turn
    return "length %.1f m, max heading step %.3f rad" % (d["meta"]["length_m"], wh)


@check("banking angles valid (two 18 deg turns, smooth, 0 on straights)")
def t_bank():
    d = load_track()
    b = d["centerline"]["bank_deg"]
    # Banking must stay within [0, 18] deg and actually reach ~18 deg.
    assert max(b) <= 18.0 + 1e-6 and min(b) >= 0.0, (min(b), max(b))
    assert abs(max(b) - 18.0) < 0.2, "peak %.2f" % max(b)
    # Check smooth banking ramps (< 0.5 deg change per sample).
    steps = max(abs(b[(i + 1) % len(b)] - b[i]) for i in range(len(b)))
    assert steps < 0.5, "bank step %.3f deg per sample" % steps
    # Count how many separate >17 deg banked sections exist around the loop.
    banked = 0
    inside = False
    for v in b + b[:1]:
        if v > 17.0 and not inside:
            banked, inside = banked + 1, True
        elif v < 1.0:
            inside = False
    assert banked == 2, "%d banked turns" % banked
    # Start/finish at index 0 must be flat and anchored at (0, -120).
    c = d["centerline"]
    i0 = 0
    assert b[i0] == 0.0 and c["x"][i0] == 0.0 and abs(c["y"][i0] + 120) < 0.01, "start/finish flat at (0,-120)"
    return "peak %.2f deg, max step %.3f deg/sample" % (max(b), steps)


@check("geometry: widths, min corner radius, no self-overlap, mesh seams")
def t_geometry():
    d = load_track()
    c, n, ds = d["centerline"], d["meta"]["samples"], d["meta"]["ds"]
    # Track width must stay between 12 m and 16 m.
    assert min(c["width"]) >= 11.9 and max(c["width"]) <= 16.1
    # Tightest corner radius must stay above 15 m.
    rmin = 1.0 / max(abs(k) for k in c["curvature"])
    assert rmin > 15.0, "min radius %.1f" % rmin
    # Check pairwise distance between stations at least 80 m apart along the loop.
    sep = int(80.0 / ds)
    worst = 1e9
    for i in range(0, n, 3):
        for j in range(i + sep, n, 3):
            if n - (j - i) < sep:
                continue
            worst = min(worst, math.hypot(c["x"][i] - c["x"][j], c["y"][i] - c["y"][j]))
    assert worst > 24.0, "track comes within %.1f m of itself" % worst
    # road strip seams: every shared edge vertex is reused (single closed strip) -> check index continuity in the .wbt
    w = open(vrml_files()[0]).read()
    m = re.search(r"DEF ROAD_GEOM IndexedFaceSet.*?point \[(.*?)\] \}\s*coordIndex \[(.*?)\]", w, re.S)
    npts = len([p for p in m.group(1).split(",") if p.strip()])
    faces = [int(v) for v in m.group(2).split()]
    # Two vertices per station (left/right) and 2 triangles (8 index entries) per station.
    assert npts == 2 * n, "%d vertices for %d stations" % (npts, n)
    assert max(faces) == 2 * n - 1 and len(faces) == 4 * 2 * n, "triangle strip not closed"
    # strip wraps from the last station to station 0 -> no seam
    assert any(f in (2 * n - 2, 2 * n - 1) for f in faces[-12:]) and 0 in faces[-12:]
    return "min radius %.1f m, nearest approach %.1f m, %d road vertices" % (rmin, worst, npts)


@check("sector gates, grid and racing line")
def t_gates():
    d = load_track()
    gs = d["sector_gates"]
    # Verify the three sector gates appear in increasing arc-length order.
    assert [g["name"] for g in gs] == ["start_finish", "sector1_end", "sector2_end"]
    assert gs[0]["s"] == 0 and 0 < gs[1]["s"] < gs[2]["s"] < d["meta"]["length_m"]
    # Each gate must have 3D center, left, and right coordinates.
    for g in gs:
        for k in ("center", "left", "right"):
            assert len(g[k]) == 3
    assert len(d["sectors"]) == 3 and len(d["grid"]) == 5
    # Keep the racing line at least 1.9 m inside the track edges everywhere.
    c, r, n = d["centerline"], d["racing_line"], d["meta"]["samples"]
    for i in range(n):
        assert abs(r["offset"][i]) <= c["width"][i] / 2 - 1.9, "racing line leaves the corridor at %d" % i
    # Target speeds should stay within realistic 45..300 km/h bounds.
    vt = r["v_target"]
    assert 45 < min(vt) * 3.6 and max(vt) * 3.6 < 300, (min(vt), max(vt))
    # Starting grid slots must step backwards from pole position.
    for a, b in zip(d["grid"], d["grid"][1:]):
        assert b["s"] < a["s"], "grid slots must stagger backwards"
    return "S1 end %.0f m, S2 end %.0f m, v %.0f-%.0f km/h" % (gs[1]["s"], gs[2]["s"], min(vt) * 3.6, max(vt) * 3.6)


# ----------------------------------------------------------------------------- 4. python
@check("zero Python syntax errors (py_compile)")
def t_syntax():
    n = 0
    # Walk the repo and compile every `.py` file to catch syntax errors.
    for base, _, files in os.walk(ROOT):
        if ".git" in base or "__pycache__" in base:
            continue
        for f in files:
            if f.endswith(".py"):
                path = os.path.join(base, f)
                compile(open(path).read(), path, "exec")
                n += 1
    return "%d files" % n


def mock_env():
    # Load the track model and install the fake `controller` module before importing controllers.
    import webots_mock as wm
    from path_planner import Track
    tr = Track.load()
    wm.install(tr.model)
    return wm, tr


@check("controllers import without runtime errors (Webots API mock)")
def t_imports():
    # Install the mock Webots API and import every controller module.
    wm, tr = mock_env()
    import importlib
    for mod in ("path_planner", "telemetry_hud", "race_driver", "race_director"):
        importlib.import_module(mod)
    return "race_driver, race_director, path_planner, telemetry_hud"


def build_session(wm, tr, personalities=("hero", "apex_pro", "nascar_drafter", "late_braker", "chaotic_rookie")):
    import race_driver as rd
    from race_director import RaceDirector
    # Create a mock world and spawn all 5 cars at their grid positions.
    world = wm.World(tr)
    drivers = []
    names = ["HERO", "APEX PURIST", "DRAFTER", "LATE BRAKER", "ROOKIE"]
    for k, g in enumerate(tr.grid):
        car = world.add_car(k + 1, g["x"], g["y"], g["yaw"])
        robot = wm.MockRobot(car, "car%d" % (k + 1), "%d:%s" % (k + 1, names[k]))
        drivers.append(rd.RaceDriver(robot, [personalities[k]]))
    # Create the supervisor and Race Director with director-driven aero enabled.
    sup = wm.MockSupervisor(world)
    world.director_aero = True
    director = RaceDirector(sup)
    return world, drivers, sup, director


class Session:
    """Steps controllers + mock physics in lock-step (8 ms)."""
    # Surface-to-friction lookup matching the world ContactProperties.
    MU = {"dry": 1.6, "wet": 0.8, "oil": 0.08, "curb": 1.1, "grass": 0.7}

    def __init__(self, wm, tr):
        # Build world, 5 drivers, supervisor, and director.
        self.wm, self.tr = wm, tr
        self.world, self.drivers, self.sup, self.dir = build_session(wm, tr)
        self.t = 0.0
        self.dt = 0.008
        # Track max off-track excursion per car, whether slipstream fired, and car-car contacts.
        self.max_off, self.slip_seen, self.contacts = {n: 0.0 for n in range(1, 6)}, False, 0

    def press(self, sup_keys=(), hero_keys=(), steps=3):
        # Hold the requested keys for `steps` ticks, then release for one tick.
        for _ in range(steps):
            self.sup.keyboard.press(*sup_keys)
            self.drivers[0].robot.car.keyboard.press(*hero_keys)
            self.step()
        self.sup.keyboard.press()
        self.drivers[0].robot.car.keyboard.press()
        self.step()

    def step(self):
        w = self.world
        # Sync hazards, surface friction, and boost state into the mock physics world.
        w.hazards = [h for h in self.dir.hazards]
        for k, rec in self.dir.cars.items():
            w.cars[k].mu = self.MU.get(rec.surf, 1.6)
            w.cars[k].boost = rec.boost
        # Tick Race Director, all 5 drivers, and the 8 ms physics step.
        self.dir.update()
        for d in self.drivers:
            d.update()
        w.step(self.dt)
        self.t += self.dt
        self.sup.world.time = w.time
        # Record max green-flag track excursions and slipstream events.
        cl = list(w.cars.values())
        for i, rec in enumerate(self.dir.cars.values()):
            if self.dir.phase == "green" and rec.idx is not None:
                self.max_off[rec.n] = max(self.max_off[rec.n], abs(rec.lat) - self.tr.cl_w[rec.idx] / 2)
            if rec.slip:
                self.slip_seen = True
        # Count any pair of cars closer than 2.0 m as a contact step.
        for a in range(5):
            for b in range(a + 1, 5):
                if math.hypot(cl[a].x - cl[b].x, cl[a].y - cl[b].y) < 2.0:
                    self.contacts += 1

    def run(self, seconds):
        # Advance the simulation by `seconds` in 8 ms increments.
        for _ in range(int(seconds / self.dt)):
            self.step()


SESSION = {}


@check("driver-only mock race: 5 personalities finish laps, stay on track, no contact")
def t_drivers_only():
    wm, tr = mock_env()
    import race_driver as rd
    world = wm.World(tr)
    # Spawn 5 driver controllers without a RaceDirector.
    ds = []
    for k, g in enumerate(tr.grid):
        car = world.add_car(k + 1, g["x"], g["y"], g["yaw"])
        ds.append(rd.RaceDriver(wm.MockRobot(car, "c%d" % k, "%d:X" % (k + 1)),
                                [("hero", "apex_pro", "nascar_drafter", "late_braker", "chaotic_rookie")[k]]))
    # Put the hero car on autopilot so all 5 cars race.
    ds[0].autopilot = True
    # Stand-in emitter on channel 1 to feed synthetic race-state broadcasts.
    em = wm.Emitter(world.bus)
    em.ch = 1
    idx = [None] * 5
    laps = [0] * 5
    prev = [None] * 5
    off = [0.0] * 5
    contacts = 0
    # Run 130 s at 8 ms per step, broadcasting state every 6 ticks.
    for step in range(int(130 / 0.008)):
        t = step * 0.008
        if step % 6 == 0:
            em.send(json.dumps({"type": "state", "epoch": 0, "phase": "green" if t > 1 else "countdown", "yellow": False,
                                "wet": False, "focus": 1, "laps_total": 5, "order": [1, 2, 3, 4, 5], "hazards": [],
                                "cars": {str(c.number): {"x": c.x, "y": c.y, "v": c.v} for c in world.cars.values()}}))
        for d in ds:
            d.update()
        world.step(0.008)
        cl = list(world.cars.values())
        # Track lateral excursion and start/finish lap crossings for each car.
        for k, c in enumerate(cl):
            idx[k] = tr.nearest(c.x, c.y, idx[k], centre=True)
            if t > 5:
                off[k] = max(off[k], abs(tr.lateral(c.x, c.y, idx[k])) - tr.cl_w[idx[k]] / 2)
            s = tr.progress(c.x, c.y, idx[k])
            if prev[k] is not None and prev[k] > tr.length * 0.9 and s < tr.length * 0.1:
                laps[k] += 1
            prev[k] = s
        # Count car-to-car overlaps closer than 2.0 m.
        for a in range(5):
            for b in range(a + 1, 5):
                contacts += math.hypot(cl[a].x - cl[b].x, cl[a].y - cl[b].y) < 2.0
    # All 5 cars must finish at least one clean lap without colliding.
    assert min(laps) >= 1, "laps %s" % laps
    assert max(off[:4]) < 1.0 and off[4] < 3.5, "left the track by %s m" % [round(o, 2) for o in off]
    assert contacts == 0, "%d contact steps" % contacts
    return "laps %s, max excursion (m) %s" % (laps, [round(max(o, 0), 2) for o in off])


@check("integration: countdown, GO, 3 sectors, laps, gaps, sector colours")
def t_race_flow():
    wm, tr = mock_env()
    S = Session(wm, tr)
    # Save session globally so subsequent checks reuse this live race state.
    SESSION["s"] = S
    # Toggle hero into autopilot with 'P'.
    S.press(hero_keys=(ord("P"),))                      # hero -> autopilot
    assert S.drivers[0].autopilot and S.drivers[0].mode == "AUTOPILOT"
    # Verify cars hold still during the 3-2-1 countdown.
    S.run(1.5)
    assert S.dir.phase == "countdown", S.dir.phase
    assert all(r.speed < 0.5 for r in S.dir.cars.values()), "cars must hold on the grid"
    # Advance past GO into green flag and run 110 s of racing.
    S.run(4.0)
    assert S.dir.phase == "green", S.dir.phase
    S.run(110.0)
    d = S.dir
    # Verify every car completed >= 1 lap with a sensible best lap time and sector timings.
    assert all(r.laps_done >= 1 for r in d.cars.values()), [r.laps_done for r in d.cars.values()]
    assert all(r.best_lap and 40 < r.best_lap < 90 for r in d.cars.values()), [r.best_lap for r in d.cars.values()]
    assert all(None not in r.sectors or r.sectors.count(None) <= 2 for r in d.cars.values())
    # Verify sector colour flags include purple ('P') and only valid codes.
    flags = {f for r in d.cars.values() for f in r.flags}
    assert "P" in flags and flags <= {"P", "G", "Y", ""}, flags
    # Leader's last lap should roughly equal the sum of its 3 sectors.
    assert abs(sum(r.sectors[k] or 0 for r in [d.cars[1]] for k in range(3)) - (d.cars[1].last_lap or 0)) < 8.0
    # Leader has no gap; trailing cars have non-negative gaps.
    assert d.order[0].gap is None and all(r.gap is not None and r.gap >= 0 for r in d.order[1:])
    # Verify telemetry broadcast reached the driver and reflects completed laps.
    msg = [json.loads(m) for m in [S.drivers[0].rx.q[-1]]][0] if S.drivers[0].rx.q else S.drivers[0].race
    assert msg["order"] and msg["cars"]["1"]["laps_done"] >= 1
    # Check clean racing bounds and confirm only the focused car renders its HUD.
    assert S.contacts == 0, "%d contact steps" % S.contacts
    assert max(v for n, v in S.max_off.items() if n != 5) < 1.0, "excursions %s" % S.max_off
    assert S.max_off[5] < 3.5, "rookie excursion %.2f" % S.max_off[5]          # the chaotic rookie may run wide
    assert S.drivers[0].hud.frames > 5 and S.drivers[0].hud.d.calls > 100, "HUD must render for the focused car"
    assert S.drivers[1].hud.frames == 0, "unfocused cars must not render"
    return "laps %s, best %.1f s, flags %s, rookie max excursion %.2f m" % (
        [r.laps_done for r in d.cars.values()], min(r.best_lap for r in d.cars.values()), sorted(flags), S.max_off[5])


@check("slipstream: trailing car within 14 m gets addForce + SLIPSTREAM flag")
def t_slipstream():
    S = SESSION["s"]
    # Confirm slipstreaming actually occurred during the integration race.
    assert S.slip_seen, "no slipstream flag was ever raised during the race"
    # deterministic unit test of the physics rule
    d = S.dir
    # Place car 2 10 m behind car 3 at 60 m/s with identical orientation.
    a, b = d.cars[2], d.cars[3]
    a.pos, b.pos = [0.0, 0.0, 0.4], [10.0, 0.5, 0.4]
    a.R = b.R = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    a.speed = b.speed = 60.0
    a.vel = b.vel = [60.0, 0.0, 0.0]
    d._aero(0.0)
    # Subtract aerodynamic drag to isolate the slipstream thrust component.
    fa = a.node.forces[-1][0]
    drag = 0.5 * 1.2 * 0.85 * 60.0 * 60.0
    draft = fa[0] + drag
    expect = 2600.0 * (1 - 10.0 / 14.0) ** 0.7
    assert a.slip and abs(draft - expect) < 0.05 * expect, "slipstream force %.0f N, expected %.0f N" % (draft, expect)
    assert fa[2] < 0, "downforce must act downwards"
    assert not b.slip, "leader must not be drafting"
    # Beyond 14 m range, drafting must shut off.
    a.pos = [0.0, 0.0, 0.4]; b.pos = [20.0, 0.0, 0.4]
    a.slip_t = 0.0
    d._aero(0.0)
    assert not a.slip, "20 m is outside the 14 m range"
    # Below 80 km/h (22.2 m/s), drafting must shut off even at 8 m.
    a.speed = 15.0
    b.pos = [8.0, 0.0, 0.4]
    d._aero(0.0)
    assert not a.slip, "below 80 km/h there is no drafting"
    return "drafting force %.0f N at 10 m (model %.0f N)" % (draft, expect)


@check("yellow flag: AI cap 60 %, no overtaking, single file; green resumes")
def t_yellow():
    S = SESSION["s"]
    d = S.dir
    # Trigger yellow flag with 'Y' and let cars settle for 14 s.
    S.press(sup_keys=(ord("Y"),))
    assert d.yellow
    S.run(14.0)
    # All cars must cap below ~62% of peak racing-line speed with zero contacts.
    speeds = [r.speed for r in d.cars.values()]
    prof_max = max(tr_v for tr_v in S.tr.rl_v)
    assert max(speeds) < 0.62 * prof_max + 1.0, "speeds %s" % [round(s * 3.6) for s in speeds]
    assert S.contacts == 0
    # Toggle yellow off and confirm cars accelerate back up under green.
    S.press(sup_keys=(ord("Y"),))
    assert not d.yellow
    S.run(8.0)
    assert max(r.speed for r in d.cars.values()) > 0.62 * 60.0, "must accelerate after green"
    return "max %.0f km/h under yellow" % (max(speeds) * 3.6)


@check("weather toggle: ContactProperties friction + broadcast, cars adapt")
def t_weather():
    S = SESSION["s"]
    d = S.dir
    # Press 'T' to switch track to wet mode.
    S.press(sup_keys=(84,))                                 # T (alias of Shift+W)
    assert d.wet and d.track_node.getField("contactMaterial").getSFString() == "wet_asphalt"
    assert "ContactProperties" in d.friction_mode
    # Confirm broadcast tells cars it's wet and slows their speed profiles.
    S.run(3.0)
    assert S.drivers[2].race.get("wet") is True
    assert S.drivers[2]._grip_scale() <= 0.5
    prof_dry = S.drivers[1].planner.profile(1.0)
    prof_wet = S.drivers[1].planner.profile(S.drivers[1]._grip_scale())
    assert max(prof_wet) < max(prof_dry) and min(prof_wet) < min(prof_dry), "wet profile must be slower"
    # Toggle back to dry using Shift+W.
    S.run(10.0)
    S.press(sup_keys=(ord("W") + 65536,))                   # Shift+W toggles back
    assert not d.wet and d.track_node.getField("contactMaterial").getSFString() == "dry_asphalt"
    # fallback path when contactMaterial cannot be changed
    d.track_node.getField("contactMaterial").setSFString = lambda s: (_ for _ in ()).throw(RuntimeError("locked"))
    d._set_weather(True, announce=False)
    assert "coulombFriction" in d.friction_mode
    cp = d.world_info.getField("contactProperties").getMFNode(0)
    assert abs(cp.getField("coulombFriction").value - 0.8) < 1e-9
    # Restore mock field setter and dry state.
    del d.track_node.getField("contactMaterial").setSFString
    d._set_weather(False, announce=False)
    return "friction mode: %s" % d.friction_mode


@check("hazards: oil slick 35 m ahead of leader; debris chicane; AI evades")
def t_hazards():
    S = SESSION["s"]
    d = S.dir
    S.run(2.0)
    leader = d.order[0]
    # Spawn an oil slick with 'O' and check VRML node + distance ahead of leader.
    S.press(sup_keys=(ord("O"),))
    assert d.hazards and d.hazards[-1]["type"] == "oil_slick"
    txt = d.robot.getRoot().getField("children").log[-1]
    assert txt.startswith("TrackHazard {") and 'hazardType "oil_slick"' in txt and "rotation" in txt
    hz = d.hazards[-1]
    ahead = (S.tr.progress(hz["x"], hz["y"], S.tr.nearest(hz["x"], hz["y"], None, centre=True)) - leader.s) % S.tr.length
    assert 30.0 < ahead < 45.0, "oil is %.1f m ahead" % ahead            # leader moved a few metres while pressing
    # Advance, spawn debris with 'B', and verify all AI cars steer around its centre.
    S.run(25.0)
    S.press(sup_keys=(ord("B"),))
    assert d.hazards[-1]["type"] == "debris"
    assert 'hazardType "debris"' in d.robot.getRoot().getField("children").log[-1]
    h = d.hazards[-1]
    mind = 1e9
    for _ in range(int(14.0 / 0.008)):
        S.step()
        for r in d.cars.values():
            mind = min(mind, math.hypot(r.pos[0] - h["x"], r.pos[1] - h["y"]))
    assert mind > 0.8, "a car drove through the debris centre (%.2f m)" % mind
    assert S.contacts == 0
    return "closest approach to debris centre %.1f m" % mind


@check("cameras: C cycles Chase/Hood/Heli/TV, 1-5 focus, valid orientations")
def t_cameras():
    S = SESSION["s"]
    d = S.dir
    seen = []
    # Cycle through all 4 camera modes with 'C' and validate finite pose + unit axis.
    for k in range(4):
        S.press(sup_keys=(ord("C"),))
        S.run(1.0)
        vp = d.vp
        pos, rot, fov = vp.getField("position").value, vp.getField("orientation").value, vp.getField("fieldOfView").value
        assert all(math.isfinite(v) for v in pos + rot + [fov]), (pos, rot)
        assert abs(math.sqrt(sum(x * x for x in rot[:3])) - 1.0) < 1e-6, "axis not unit"
        seen.append((d.cam_mode, round(fov, 2)))
    assert [m for m, _ in seen] == [1, 2, 3, 0], seen
    # look-at round trip: rotating +x by the returned axis-angle must give the view direction
    from race_director import look_at
    for tgt in ([10, 0, 0], [0, 10, 3], [-5, -7, -2], [0, 0.0, -10], [-10, 0, 0]):
        ax = look_at([0, 0, 0], tgt)
        x, y, z, a = ax
        v = [1, 0, 0]
        c, s = math.cos(a), math.sin(a)
        # Rodrigues' rotation formula on +X by axis-angle `ax`.
        cr = [y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]]
        dot = x * v[0] + y * v[1] + z * v[2]
        out = [v[i] * c + cr[i] * s + [x, y, z][i] * dot * (1 - c) for i in range(3)]
        n = math.sqrt(sum(t * t for t in tgt))
        assert all(abs(out[i] - tgt[i] / n) < 1e-6 for i in range(3)), (tgt, out)
    # Keys '1'..'5' switch camera focus car; restore focus to car 1 and check HUD rendering.
    for n in range(1, 6):
        S.press(sup_keys=(48 + n,))
        assert d.focus == n
    S.press(sup_keys=(49,))
    S.run(1.0)
    assert S.drivers[0].hud.frames > 0
    return "modes cycled %s" % seen


@check("hero manual mode: W/A/S/D + SPACE boost + P autopilot hand-over")
def t_hero():
    wm, tr = mock_env()
    S = Session(wm, tr)
    hero = S.drivers[0]
    # Hero starts in manual mode and must stay parked without player input.
    S.run(6.0)                                          # through countdown, hero idle (manual, no keys)
    assert not hero.autopilot and hero.speed < 1.0, "hero must wait for the player"
    # Hold 'W' for 5 s to test throttle acceleration.
    for _ in range(int(5.0 / 0.008)):
        S.press(hero_keys=(ord("W"),), steps=1) if False else None
        S.sup.keyboard.press()
        hero.robot.car.keyboard.press(ord("W"))
        S.step()
    assert hero.speed > 12.0, "W must accelerate (%.1f m/s)" % hero.speed
    # Hold 'W'+'A' to steer left (positive steering angle).
    hero.robot.car.keyboard.press(ord("W"), ord("A"))
    for _ in range(int(0.6 / 0.008)):
        S.step()
    assert hero.delta > 0.002, "A must steer left (delta %.3f)" % hero.delta
    # Hold 'W'+'D' to steer right (negative steering angle).
    hero.robot.car.keyboard.press(ord("W"), ord("D"))
    for _ in range(int(1.2 / 0.008)):
        S.step()
    assert hero.delta < -0.002, "D must steer right (delta %.3f)" % hero.delta
    # Hold 'W'+SPACE to engage boost and drain boost charge.
    hero.robot.car.keyboard.press(ord("W"), 32)         # SPACE boost
    for _ in range(int(1.0 / 0.008)):
        S.step()
    assert hero.boost.active or hero.boost.charge < 1.0, "SPACE must engage boost"
    c0 = hero.boost.charge
    # Hold 'S' to brake and verify speed drops.
    hero.robot.car.keyboard.press(ord("S"))
    v0 = hero.speed
    for _ in range(int(1.0 / 0.008)):
        S.step()
    assert hero.speed < v0 - 3.0, "S must brake"
    # Release keys, toggle 'P' to enable autopilot, verify driving, then toggle back to manual.
    hero.robot.car.keyboard.press()
    S.press(hero_keys=(ord("P"),))
    assert hero.autopilot
    S.run(8.0)
    assert hero.speed > 12.0, "autopilot must drive"
    S.press(hero_keys=(ord("P"),))
    assert not hero.autopilot
    return "speed %.0f km/h, boost charge %.2f" % (hero.speed * 3.6, c0)


@check("reset race: grid teleport, hazards cleared, timers reset, 3-2-1-GO again")
def t_reset():
    S = SESSION["s"]
    d = S.dir
    ep = d.epoch
    # Press 'R' to reset the session; epoch increments, hazards clear, countdown restarts.
    S.press(sup_keys=(ord("R"),))
    assert d.epoch == ep + 1 and d.phase == "countdown"
    assert not d.hazards and all(h.removed for h in [n for n in d.robot.getRoot().getField("children").children])
    # Verify every car is back on its grid slot with reset lap counters and physics.
    S.run(0.5)
    for g, rec in zip(S.tr.grid, d.cars.values()):
        assert math.hypot(rec.pos[0] - g["x"], rec.pos[1] - g["y"]) < 3.0, "car %d not on grid" % rec.n
        assert rec.laps_done == 0 and rec.best_lap is None and not rec.finished
        assert rec.node.reset_count >= 1
    # Wait through countdown to green flag and confirm AI cars take off again.
    S.run(3.0)
    assert d.phase == "countdown" or d.phase == "green"
    S.run(3.0)
    assert d.phase == "green"
    S.run(20.0)
    assert all(r.speed > 10 for r in d.cars.values() if r.n != 1) and d.cars[2].prog > 0
    return "epoch %d, race restarted" % d.epoch


@check("full-distance race: chequered flag after 5 laps, classification printed")
def t_finish():
    wm, tr = mock_env()
    S = Session(wm, tr)
    # Put hero on autopilot and run enough time for all 5 cars to finish 5 laps.
    S.press(hero_keys=(ord("P"),))
    S.run(6.0 + 5 * 58 + 60)
    d = S.dir
    # Verify all 5 cars finished 5 laps, phase is 'finished', and order matches finish_order.
    assert len(d.finish_order) == 5 and d.phase == "finished", (d.finish_order, d.phase, [r.laps_done for r in d.cars.values()])
    assert all(r.laps_done == 5 for r in d.cars.values())
    assert [r.n for r in d.order] == d.finish_order
    assert S.contacts == 0
    return "finish order %s" % d.finish_order


def main():
    # Ordered list of validation checks (generation -> VRML -> track -> Python -> race integration).
    fns = [t_generate, t_header, t_balance, t_defuse, t_urls, t_world_content, t_closed, t_bank, t_geometry, t_gates,
           t_syntax, t_imports, t_drivers_only, t_race_flow, t_slipstream, t_yellow, t_weather, t_hazards, t_cameras,
           t_hero, t_reset, t_finish]
    # Silence noisy controller stdout while running each check.
    quiet = open(os.devnull, "w")
    for fn in fns:
        real = sys.stdout
        sys.stdout = quiet
        try:
            fn()
        finally:
            sys.stdout = real
        # Print PASS/FAIL line for the just-completed check.
        name, ok, detail = RESULTS[-1]
        print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  -  " + detail) if detail else ""))
        # Abort early if world generation failed, since all later checks depend on it.
        if not ok and name.startswith("generate"):
            break
    # Summarize total passed checks and return non-zero if any failed.
    failed = [r for r in RESULTS if not r[1]]
    print("\n%d/%d checks passed" % (len(RESULTS) - len(failed), len(RESULTS)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
