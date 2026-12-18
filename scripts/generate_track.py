#!/usr/bin/env python3
"""Procedural Roval track generator.

Writes
  worlds/track_waypoints.json   centre line, racing line, speed targets, sector gates, grid, cameras
  worlds/roval_raceway.wbt      complete self-contained Webots world (track mesh, walls, curbs,
                                grandstands, lighting, contact properties, 5 cars, race director)

Layout (counter-clockwise, ENU, metres): a 400 m main straight at y=-120 (start/finish at x=0),
two 18 degree banked semicircular turns (R=120) at x=+-200, and an F1-style infield cut-through
off the back straight (T2 -> heavy-braking hairpin -> fast chicane -> S-curves -> rejoin).
The road is ONE closed triangle strip generated from a closed centripetal Catmull-Rom spline,
so there are no seams or wheel-snagging edges.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "controllers", "race_driver"))
from path_planner import VEHICLE_MODEL, speed_profile, wrap_angle, smooth_series, clamp  # noqa: E402

DS = 2.0               # resampling step (m)
W_OVAL, W_INF = 16.0, 12.0
BANK_MAX = 18.0
MAX_TRACK_LAPS = 5


# --------------------------------------------------------------------------- control points
def build_control_points():
    """Define the closed-loop control polygon `(x, y, width, bank_deg)` for the oval + infield Roval."""
    c = []

    def P(x, y, w=W_OVAL, b=0.0):
        c.append((x, y, w, b))

    # main straight, start/finish at (0, -120)
    P(0, -120); P(100, -120); P(200, -120)
    # banked turn 1 (east): semicircle R=120 about (200, 0)
    for a in (-80, -60, -40, -20, 0, 20, 40, 60, 80):
        bank = BANK_MAX * clamp((90 - abs(a)) / 45.0, 0.0, 1.0)
        P(200 + 120 * math.cos(math.radians(a)), 120 * math.sin(math.radians(a)), W_OVAL, bank)
    # back straight, then infield cut-through
    P(200, 120); P(150, 120); P(120, 120, 14.0)
    P(95, 120, W_INF)
    # T2: left 90 into the infield, R=35 about (95, 85)
    for a in (112.5, 135, 157.5):
        P(95 + 35 * math.cos(math.radians(a)), 85 + 35 * math.sin(math.radians(a)), W_INF)
    P(60, 85, W_INF)
    P(60, 50, W_INF); P(60, 10, W_INF); P(60, -30, W_INF)
    # T3: heavy-braking hairpin (right 180, R=20) about (40, -60)
    for a in range(0, -181, -30):
        P(40 + 20 * math.cos(math.radians(a)), -60 + 20 * math.sin(math.radians(a)), W_INF)
    # fast chicane on the north leg
    P(20, -45, W_INF); P(24, -22, W_INF); P(16, 2, W_INF); P(20, 24, W_INF)
    # sweeping S-curves and rejoin of the back straight
    P(17, 38, W_INF); P(8, 52, W_INF); P(-10, 62, W_INF); P(-32, 66, W_INF)
    P(-55, 72, W_INF); P(-72, 90, W_INF); P(-82, 108, W_INF)
    P(-98, 117, W_INF); P(-120, 120, 14.0); P(-145, 120)
    P(-200, 120)
    # banked turn 2 / final turn (west): semicircle R=120 about (-200, 0)
    for a in (100, 120, 140, 160, 180, 200, 220, 240, 260):
        bank = BANK_MAX * clamp((90 - abs(a - 180)) / 45.0, 0.0, 1.0)
        P(-200 + 120 * math.cos(math.radians(a)), 120 * math.sin(math.radians(a)), W_OVAL, bank)
    P(-200, -120); P(-100, -120)
    return c


def smoothstep(u):
    """Cubic Hermite blend `3u^2 - 2u^3` used to transition road width and banking smoothly."""
    return u * u * (3.0 - 2.0 * u)


def catmull_dense(ctrl, step=0.5, alpha=0.5):
    """Closed centripetal Catmull-Rom; width/bank are blended with smoothstep per segment."""
    n = len(ctrl)
    dense = []
    d = lambda a, b: max(math.hypot(a[0] - b[0], a[1] - b[1]), 1e-6)
    for i in range(n):
        p0, p1, p2, p3 = ctrl[(i - 1) % n], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        t0 = 0.0
        t1 = t0 + d(p0, p1) ** alpha
        t2 = t1 + d(p1, p2) ** alpha
        t3 = t2 + d(p2, p3) ** alpha
        m = max(8, int(d(p1, p2) / step))
        for k in range(m):
            u = k / m
            t = t1 + (t2 - t1) * u

            def mix(a, b, ta, tb):
                f = (t - ta) / (tb - ta)
                return ((1 - f) * a[0] + f * b[0], (1 - f) * a[1] + f * b[1])
            a1, a2, a3 = mix(p0, p1, t0, t1), mix(p1, p2, t1, t2), mix(p2, p3, t2, t3)
            b1, b2 = mix(a1, a2, t0, t2), mix(a2, a3, t1, t3)
            f = (t - t1) / (t2 - t1)
            cx, cy = (1 - f) * b1[0] + f * b2[0], (1 - f) * b1[1] + f * b2[1]
            s = smoothstep(u)
            dense.append((cx, cy, p1[2] + (p2[2] - p1[2]) * s, p1[3] + (p2[3] - p1[3]) * s))
    return dense


def resample(dense, ds):
    """Resample the dense polyline at uniform arc-length intervals `~ds` metres around the closed loop."""
    n = len(dense)
    cum = [0.0]
    for i in range(1, n + 1):
        a, b = dense[i - 1], dense[i % n]
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    N = int(round(total / ds))
    step = total / N
    out, j = [], 0
    for k in range(N):
        target = k * step
        while cum[j + 1] < target:
            j += 1
        a, b = dense[j % n], dense[(j + 1) % n]
        f = (target - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
        out.append(tuple(a[q] + (b[q] - a[q]) * f for q in range(4)))
    return out, total, step


def headings_curvature(xs, ys, smooth=5):
    """Compute tangent headings (rad) and smoothed signed curvature (1/m) around a closed loop."""
    n = len(xs)
    h = [math.atan2(ys[(i + 1) % n] - ys[i - 1], xs[(i + 1) % n] - xs[i - 1]) for i in range(n)]
    k = []
    for i in range(n):
        dist = math.hypot(xs[(i + 1) % n] - xs[i], ys[(i + 1) % n] - ys[i]) + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        k.append(wrap_angle(h[(i + 1) % n] - h[i - 1]) / dist)
    return h, smooth_series(k, smooth, True, 3)


def relax_racing_line(cx, cy, nx, ny, w, iters=600, k=5, alpha=0.45, margin=2.2):
    """Relax a minimum-curvature racing line inside the track corridor (`+- (width/2 - margin)`)."""
    n = len(cx)
    lim = [max(0.0, w[i] / 2.0 - margin) for i in range(n)]
    px, py = cx[:], cy[:]
    e = [0.0] * n
    for _ in range(iters):
        qx, qy = px[:], py[:]
        for i in range(n):
            ax = 0.5 * (px[(i - k) % n] + px[(i + k) % n])
            ay = 0.5 * (py[(i - k) % n] + py[(i + k) % n])
            tx, ty = px[i] + alpha * (ax - px[i]), py[i] + alpha * (ay - py[i])
            dd = clamp((tx - cx[i]) * nx[i] + (ty - cy[i]) * ny[i], -lim[i], lim[i])
            qx[i], qy[i], e[i] = cx[i] + dd * nx[i], cy[i] + dd * ny[i], dd
        px, py = qx, qy
    return smooth_series(e, 6, True, 2)


def nearest_index(xs, ys, x, y):
    """Return the index of the closest `(xs[i], ys[i])` sample to `(x, y)`."""
    return min(range(len(xs)), key=lambda i: (xs[i] - x) ** 2 + (ys[i] - y) ** 2)


# --------------------------------------------------------------------------- build the data
def build_track():
    """Generate the full Roval geometry, racing line, speed profile, sector gates, grid, and TV cameras."""
    ctrl = build_control_points()
    dense = catmull_dense(ctrl)
    samples, total, ds = resample(dense, DS)
    n = len(samples)
    cx = [s[0] for s in samples]
    cy = [s[1] for s in samples]
    w = smooth_series([s[2] for s in samples], 8, True, 2)
    bank = smooth_series([s[3] for s in samples], 6, True, 2)
    bank = [clamp(b, 0.0, BANK_MAX) for b in bank]
    h, kap = headings_curvature(cx, cy)
    nx = [-math.sin(a) for a in h]
    ny = [math.cos(a) for a in h]
    brad = [math.radians(b) for b in bank]
    cz = [(w[i] / 2.0) * math.sin(brad[i]) for i in range(n)]
    s_arr = [i * ds for i in range(n)]

    # optimal racing line (min-curvature relaxation inside the corridor)
    e = relax_racing_line(cx, cy, nx, ny, w)
    rx = [cx[i] + e[i] * math.cos(brad[i]) * nx[i] for i in range(n)]
    ry = [cy[i] + e[i] * math.cos(brad[i]) * ny[i] for i in range(n)]
    rz = [(w[i] / 2.0 - e[i]) * math.sin(brad[i]) for i in range(n)]
    rh, rk = headings_curvature(rx, ry)
    rds = [math.hypot(rx[(i + 1) % n] - rx[i], ry[(i + 1) % n] - ry[i]) for i in range(n)]
    vt = speed_profile(rk, brad, rds, VEHICLE_MODEL, VEHICLE_MODEL["mu_dry"])

    # zones (indices on the shared sample grid)
    def zone(px, py, before_m, after_m):
        a = nearest_index(cx, cy, px, py)
        return {"apex": a, "start": (a - int(before_m / ds)) % n, "end": (a + int(after_m / ds)) % n}
    zones = {
        "turn1": zone(320, 0, 160, 160), "hairpin": zone(40, -80, 140, 20),
        "chicane": zone(18, -10, 45, 35), "turn4": zone(-320, 0, 160, 160),
        "infield": {"start": nearest_index(cx, cy, 95, 120), "end": nearest_index(cx, cy, -120, 120)},
    }

    def gate(gid, name, idx):
        b = brad[idx]
        half = w[idx] / 2.0

        def pt(off):
            return [round(cx[idx] + off * math.cos(b) * nx[idx], 3), round(cy[idx] + off * math.cos(b) * ny[idx], 3),
                    round((half - off) * math.sin(b), 3)]
        return {"id": gid, "name": name, "index": idx, "s": round(s_arr[idx], 3),
                "center": [round(cx[idx], 3), round(cy[idx], 3), round(cz[idx], 3)], "left": pt(half), "right": pt(-half)}
    g1 = nearest_index(cx, cy, 150, 120)
    g2 = nearest_index(cx, cy, -150, 120)
    gates = [gate(0, "start_finish", 0), gate(1, "sector1_end", g1), gate(2, "sector2_end", g2)]
    sectors = [
        {"id": 1, "name": "Sector 1: main straight + turn 1", "from_gate": 0, "to_gate": 1},
        {"id": 2, "name": "Sector 2: technical F1 infield", "from_gate": 1, "to_gate": 2},
        {"id": 3, "name": "Sector 3: final banked turn to the line", "from_gate": 2, "to_gate": 0},
    ]

    # staggered 2x2 grid behind the line (slot 1 = pole, left lane)
    grid = []
    for k in range(5):
        i = (n - int(round((8 + 6 * k) / ds))) % n
        lat = 3.4 if k % 2 == 0 else -3.4
        grid.append({"slot": k + 1, "car": k + 1, "index": i, "x": round(cx[i] + lat * nx[i], 3),
                     "y": round(cy[i] + lat * ny[i], 3), "z": 0.42, "yaw": round(h[i], 5), "s": round(s_arr[i], 3)})

    # trackside TV cameras (outside of the corner at key points)
    def cam(name, px, py, height):
        i = nearest_index(cx, cy, px, py)
        off = -math.copysign(w[i] / 2.0 + 10.0, kap[i] if abs(kap[i]) > 1e-4 else 1.0)
        return {"name": name, "index": i, "s": round(s_arr[i], 2),
                "position": [round(cx[i] + off * nx[i], 2), round(cy[i] + off * ny[i], 2), round(height + cz[i], 2)]}
    cams = [cam("start_finish", 0, -120, 7), cam("turn1", 320, 0, 8), cam("backstraight", 150, 120, 6),
            cam("hairpin", 40, -80, 6), cam("chicane", 18, -10, 6), cam("sscurves", -50, 66, 6),
            cam("turn4", -320, 0, 8)]

    data = {
        "meta": {"name": "Roval Raceway", "length_m": round(total, 3), "ds": round(ds, 5), "samples": n,
                 "coordinate_system": "ENU", "direction": "counter-clockwise", "laps": MAX_TRACK_LAPS,
                 "bank_max_deg": BANK_MAX, "generated_by": "scripts/generate_track.py"},
        "vehicle_model": VEHICLE_MODEL,
        "centerline": {"s": [round(v, 3) for v in s_arr], "x": [round(v, 3) for v in cx], "y": [round(v, 3) for v in cy],
                       "z": [round(v, 3) for v in cz], "heading": [round(v, 5) for v in h],
                       "curvature": [round(v, 6) for v in kap], "width": [round(v, 3) for v in w],
                       "bank_deg": [round(v, 3) for v in bank], "nx": [round(v, 5) for v in nx],
                       "ny": [round(v, 5) for v in ny]},
        "racing_line": {"x": [round(v, 3) for v in rx], "y": [round(v, 3) for v in ry], "z": [round(v, 3) for v in rz],
                        "offset": [round(v, 3) for v in e], "curvature": [round(v, 6) for v in rk],
                        "heading": [round(v, 5) for v in rh], "ds": [round(v, 4) for v in rds],
                        "v_target": [round(v, 3) for v in vt]},
        "sector_gates": gates, "sectors": sectors, "grid": grid, "zones": zones, "tv_cameras": cams,
    }
    return data


# --------------------------------------------------------------------------- world writer
def f3(v):
    """Format a float to 3 decimal places for compact VRML output."""
    return "%.3f" % v


def pbr(rgb, rough=0.8, metal=0.0):
    """Emit a Webots `PBRAppearance` node string."""
    return "PBRAppearance { baseColor %s %s %s roughness %s metalness %s }" % (f3(rgb[0]), f3(rgb[1]), f3(rgb[2]), rough, metal)


def ifs(points, tris, crease=0.8, def_name=None):
    """Emit a Webots `IndexedFaceSet` geometry string from vertex list `points` and flat `tris` indices."""
    pts = ",\n        ".join("%s %s %s" % (f3(p[0]), f3(p[1]), f3(p[2])) for p in points)
    idx = []
    for i in range(0, len(tris), 4):
        idx.append(" ".join(str(v) for v in tris[i:i + 4]))
    idx_s = "\n        ".join(idx)
    d = ("DEF %s " % def_name) if def_name else ""
    return ("geometry %sIndexedFaceSet {\n      coord Coordinate { point [\n        %s\n      ] }\n"
            "      coordIndex [\n        %s\n      ]\n      creaseAngle %s\n    }") % (d, pts, idx_s, crease)


class Mesh:
    """Simple triangle-soup builder for procedural VRML `IndexedFaceSet` meshes."""

    def __init__(self):
        self.p, self.t = [], []

    def add_pt(self, p):
        """Append a 3D vertex and return its index."""
        self.p.append(p)
        return len(self.p) - 1

    def tri(self, a, b, c, both=False):
        """Add triangle `(a, b, c)` (and its reversed winding if `both=True`)."""
        self.t += [a, b, c, -1]
        if both:
            self.t += [a, c, b, -1]

    def quad(self, a, b, c, d, both=False):
        """Split quad `(a, b, c, d)` into two triangles."""
        self.tri(a, b, c, both)
        self.tri(a, c, d, both)


def build_world(data):
    """Emit the complete `roval_raceway.wbt` scene (road, walls, curbs, stands, cars, director)."""
    cl = data["centerline"]
    n = data["meta"]["samples"]
    cx, cy, w, nx, ny = cl["x"], cl["y"], cl["width"], cl["nx"], cl["ny"]
    bank = [math.radians(b) for b in cl["bank_deg"]]
    kap = cl["curvature"]

    def surf(i, e, dz=0.0):
        b = bank[i]
        return (cx[i] + e * math.cos(b) * nx[i], cy[i] + e * math.cos(b) * ny[i], (w[i] / 2.0 - e) * math.sin(b) + dz)

    # --- road: one closed strip. L=2i, R=2i+1. faces up (CCW seen from +z).
    road = Mesh()
    for i in range(n):
        road.add_pt(surf(i, w[i] / 2.0))
        road.add_pt(surf(i, -w[i] / 2.0))
    for i in range(n):
        j = (i + 1) % n
        road.tri(2 * i, 2 * i + 1, 2 * j + 1)
        road.tri(2 * i, 2 * j + 1, 2 * j)

    # --- painted lines (visual only)
    white, edge_lines = Mesh(), None
    for side in (1, -1):
        base = len(white.p)
        for i in range(n):
            e_out = side * (w[i] / 2.0 - 0.25)
            e_in = side * (w[i] / 2.0 - 0.60)
            white.add_pt(surf(i, e_out, 0.03))
            white.add_pt(surf(i, e_in, 0.03))
        for i in range(n):
            j = (i + 1) % n
            a, b, c, d = base + 2 * i, base + 2 * i + 1, base + 2 * j + 1, base + 2 * j
            if side == 1:
                white.quad(a, b, c, d)
            else:
                white.quad(b, a, d, c)
            # note: both orientations face up once the winding matches the side
    # checker start/finish line over the first station (x=0 is flat and 16 m wide)
    chk_b, chk_w = Mesh(), Mesh()
    cells_y, cells_x = 16, 2
    for r in range(cells_x):
        for q in range(cells_y):
            m = chk_b if (r + q) % 2 == 0 else chk_w
            e0, e1 = w[0] / 2.0 - q * w[0] / cells_y, w[0] / 2.0 - (q + 1) * w[0] / cells_y
            x0, x1 = cx[0] - 1.0 + r, cx[0] + r
            ys0, ys1 = cy[0] + e0, cy[0] + e1
            a = m.add_pt((x0, ys0, 0.04)); b = m.add_pt((x0, ys1, 0.04))
            c = m.add_pt((x1, ys1, 0.04)); d = m.add_pt((x1, ys0, 0.04))
            m.quad(a, b, c, d)
    # sector gate lines
    gate_meshes = []
    for g, col in zip(data["sector_gates"][1:], ((1.0, 0.85, 0.0), (0.9, 0.1, 0.9))):
        m = Mesh()
        i0 = g["index"]
        for k in range(2):
            i = (i0 + k) % n
            m.add_pt(surf(i, w[i] / 2.0, 0.04))
            m.add_pt(surf(i, -w[i] / 2.0, 0.04))
        m.quad(0, 1, 3, 2)
        gate_meshes.append((m, col))

    # --- curbs on the inside of tight infield corners (flush with the road: no step)
    curb_r, curb_w, curb_all = Mesh(), Mesh(), Mesh()
    infield = [i for i in range(n) if w[i] < 13.0]
    runs, cur = [], []
    for i in range(n):
        if w[i] < 13.0 and abs(kap[i]) > 0.014:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for run in runs:
        if len(run) < 4:
            continue
        side = 1.0 if kap[run[len(run) // 2]] > 0 else -1.0
        idxs = list(range(run[0] - 4, run[-1] + 6))
        pts = []
        for i in idxs:
            i %= n
            pts.append((surf(i, side * w[i] / 2.0), surf(i, side * (w[i] / 2.0 + 1.3))))
        for q in range(len(pts) - 1):
            target = curb_r if (q // 2) % 2 == 0 else curb_w
            for m in (target, curb_all):
                a = m.add_pt(pts[q][0]); b = m.add_pt(pts[q][1])
                c = m.add_pt(pts[q + 1][1]); d = m.add_pt(pts[q + 1][0])
                if side > 0:
                    m.quad(a, d, c, b)
                else:
                    m.quad(a, b, c, d)

    # --- walls (double sided so wheels/bodies collide from either face)
    def wall(side):
        m = Mesh()
        for i in range(n):
            blend = clamp((W_OVAL - w[i]) / 4.0, 0.0, 1.0)
            off = 5.0 * blend
            ex = cx[i] + side * (w[i] / 2.0 * math.cos(bank[i]) + off) * nx[i]
            ey = cy[i] + side * (w[i] / 2.0 * math.cos(bank[i]) + off) * ny[i]
            ez = surf(i, side * w[i] / 2.0)[2]
            m.add_pt((ex, ey, -0.05))
            m.add_pt((ex, ey, ez + 1.1))
        for i in range(n):
            j = (i + 1) % n
            m.quad(2 * i, 2 * j, 2 * j + 1, 2 * i + 1, both=True)
        return m
    wall_l, wall_r = wall(1), wall(-1)

    out = []
    A = out.append
    A("#VRML_SIM R2023b utf8")
    A("# Generated by scripts/generate_track.py - do not edit by hand (re-run the script).")
    A('EXTERNPROTO "../protos/RaceCar.proto"')
    A('EXTERNPROTO "../protos/TrackHazard.proto"')
    A("")
    A(WORLD_HEAD)
    A("DEF SKY Background { skyColor [ 0.45 0.62 0.90 ] luminosity 1.0 }")
    A("DEF SUN DirectionalLight { ambientIntensity 0.55 color 1.0 0.97 0.90 direction -0.4 0.3 -1.0 intensity 1.4 castShadows FALSE }")
    A("")
    A("# ---- infield / run-off grass (static, friction pair grass/tire)")
    A("Solid {\n  translation 0 0 -0.55\n  name \"grass\"\n  contactMaterial \"grass\"\n  children [ Shape { appearance %s geometry DEF GRASS_BOX Box { size 1100 700 1 } } ]\n  boundingObject Box { size 1100 700 1 }\n}" % pbr((0.18, 0.42, 0.14), 1.0))
    A("")
    A("# ---- the asphalt: ONE closed strip, DEF TRACK so the director can switch its contactMaterial")
    road_geo = ifs(road.p, road.t, 0.3, "ROAD_GEOM")
    A("DEF TRACK Solid {\n  name \"track\"\n  contactMaterial \"dry_asphalt\"\n  children [\n    Shape { appearance DEF ROAD_APP PBRAppearance { baseColor 0.16 0.16 0.17 roughness 0.85 metalness 0.0 }\n    %s }\n  ]\n  boundingObject Shape { geometry USE ROAD_GEOM }\n}" % road_geo)
    A("")
    A("# ---- painted lines, checker line, sector gates (visual only)")
    A("Solid {\n  name \"markings\"\n  children [\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }" % (
        pbr((0.95, 0.95, 0.95), 0.6), ifs(white.p, white.t), pbr((0.02, 0.02, 0.02), 0.6), ifs(chk_b.p, chk_b.t),
        pbr((0.98, 0.98, 0.98), 0.6), ifs(chk_w.p, chk_w.t)))
    for m, col in gate_meshes:
        A("    Shape { appearance %s %s }" % (pbr(col, 0.5), ifs(m.p, m.t)))
    A("  ]\n}")
    if curb_all.p:
        A("")
        A("# ---- red/white apex curbs")
        A("Solid {\n  name \"curbs\"\n  contactMaterial \"curb\"\n  children [\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }\n  ]\n  boundingObject Shape { %s }\n}" % (
            pbr((0.85, 0.05, 0.05), 0.7), ifs(curb_r.p, curb_r.t), pbr((0.95, 0.95, 0.95), 0.7), ifs(curb_w.p, curb_w.t),
            ifs(curb_all.p, curb_all.t)))
    A("")
    A("# ---- walls (left = infield / pit wall side, right = outside)")
    for nm, wm, col in (("wall_left", wall_l, (0.75, 0.75, 0.78)), ("wall_right", wall_r, (0.85, 0.85, 0.88))):
        gname = "WALL_L_GEOM" if nm == "wall_left" else "WALL_R_GEOM"
        A("Solid {\n  name \"%s\"\n  contactMaterial \"wall\"\n  children [ Shape { appearance %s %s } ]\n  boundingObject Shape { geometry USE %s }\n}" % (
            nm, pbr(col, 0.9), ifs(wm.p, wm.t, 0.3, gname), gname))
    A("")
    A(PROPS)
    A("")
    A("# ---- race director supervisor (keyboard hotkeys, cameras, weather, hazards, timing)")
    A("""DEF RACE_DIRECTOR Robot {
  translation 0 0 30
  name "race_director"
  controller "race_director"
  supervisor TRUE
  children [
    Emitter { name "director_tx" channel 1 }
    Receiver { name "director_rx" channel 2 }
  ]
}""")
    A("")
    A("# ---- the 5-car staggered grid")
    cars = [
        (1, "hero", (0.85, 0.05, 0.08), (1, 1, 1), "HERO"),
        (2, "apex_pro", (0.62, 0.66, 0.70), (0.0, 0.65, 0.65), "APEX PURIST"),
        (3, "nascar_drafter", (0.05, 0.25, 0.85), (1.0, 0.85, 0.0), "DRAFTER"),
        (4, "late_braker", (1.0, 0.50, 0.05), (0.1, 0.1, 0.1), "LATE BRAKER"),
        (5, "chaotic_rookie", (0.15, 1.0, 0.1), (0.05, 0.05, 0.05), "ROOKIE"),
    ]
    for (num, pers, body, acc, name), slot in zip(cars, data["grid"]):
        A("DEF CAR%d RaceCar {\n  translation %s %s %s\n  rotation 0 0 1 %s\n  name \"car%d\"\n  controllerArgs [ \"%s\" ]\n"
          "  bodyColor %s %s %s\n  accentColor %s %s %s\n  driverName \"%s\"\n  carNumber %d\n}" % (
              num, f3(slot["x"]), f3(slot["y"]), f3(slot["z"]), "%.5f" % slot["yaw"], num, pers,
              body[0], body[1], body[2], acc[0], acc[1], acc[2], name, num))
    return "\n".join(out) + "\n"


WORLD_HEAD = '''DEF WORLDINFO WorldInfo {
  title "Roval Raceway - F1 precision meets NASCAR chaos"
  info [
    "Hybrid F1 + NASCAR Roval. Hotkeys are printed in the console and documented in README.md."
    "Overlays > car1 > hud shows the telemetry HUD."
  ]
  basicTimeStep 8
  FPS 60
  coordinateSystem "ENU"
  contactProperties [
    ContactProperties { material1 "dry_asphalt" material2 "tire" coulombFriction [ 1.6 ] bounce 0 softCFM 0.00003 }
    ContactProperties { material1 "wet_asphalt" material2 "tire" coulombFriction [ 0.8 ] bounce 0 softCFM 0.00003 }
    ContactProperties { material1 "curb" material2 "tire" coulombFriction [ 1.1 ] bounce 0 softCFM 0.00003 }
    ContactProperties { material1 "oil_slick" material2 "tire" coulombFriction [ 0.08 ] bounce 0 softCFM 0.00003 }
    ContactProperties { material1 "grass" material2 "tire" coulombFriction [ 0.7 ] bounce 0 softCFM 0.00003 }
    ContactProperties { material1 "foam" material2 "tire" coulombFriction [ 0.8 ] bounce 0.05 bounceVelocity 0.5 }
    ContactProperties { material1 "foam" material2 "body" coulombFriction [ 0.5 ] bounce 0.05 bounceVelocity 0.5 }
    ContactProperties { material1 "wall" material2 "body" coulombFriction [ 0.4 ] bounce 0.1 bounceVelocity 2 }
    ContactProperties { material1 "wall" material2 "tire" coulombFriction [ 0.6 ] bounce 0.05 bounceVelocity 2 }
  ]
}
DEF VIEWPOINT Viewpoint {
  orientation 0 1 0 0.25
  position -36 -128 7
  fieldOfView 0.9
  near 0.2
}'''

PROPS = '''# ---- start/finish gantry
Solid {
  name "gantry"
  children [
    Pose { translation 0 -111.5 4.2 children [ Shape { appearance PBRAppearance { baseColor 0.1 0.1 0.12 roughness 0.5 } geometry Box { size 0.8 0.8 8.4 } } ] }
    Pose { translation 0 -128.5 4.2 children [ Shape { appearance PBRAppearance { baseColor 0.1 0.1 0.12 roughness 0.5 } geometry Box { size 0.8 0.8 8.4 } } ] }
    Pose { translation 0 -120 8.6 children [ Shape { appearance PBRAppearance { baseColor 0.85 0.05 0.08 roughness 0.4 } geometry Box { size 1.2 18 1.2 } } ] }
    Pose { translation -0.65 -120 8.6 children [ Shape { appearance PBRAppearance { baseColor 1 1 1 roughness 0.4 emissiveColor 0.3 0.3 0.3 } geometry Box { size 0.1 14 0.7 } } ] }
  ]
}
# ---- main grandstands (outside of the main straight)
Solid {
  name "grandstands"
  children [
    Pose { translation 0 -140 2 children [ Shape { appearance PBRAppearance { baseColor 0.55 0.55 0.58 roughness 0.9 } geometry Box { size 240 8 4 } } ] }
    Pose { translation 0 -146 4 children [ Shape { appearance PBRAppearance { baseColor 0.80 0.10 0.10 roughness 0.9 } geometry Box { size 240 8 8 } } ] }
    Pose { translation 0 -152 6 children [ Shape { appearance PBRAppearance { baseColor 0.95 0.95 0.95 roughness 0.9 } geometry Box { size 240 8 12 } } ] }
    Pose { translation 0 -158 8 children [ Shape { appearance PBRAppearance { baseColor 0.10 0.20 0.70 roughness 0.9 } geometry Box { size 240 8 16 } } ] }
    Pose { translation 0 -150 18 children [ Shape { appearance PBRAppearance { baseColor 0.2 0.2 0.22 roughness 0.6 } geometry Box { size 240 24 0.6 } } ] }
  ]
}
# ---- pit garages along the pit wall (inside of the main straight)
Solid {
  name "pit_garages"
  children [
    Pose { translation -120 -96 2.5 children [ Shape { appearance PBRAppearance { baseColor 0.85 0.05 0.08 roughness 0.7 } geometry Box { size 20 10 5 } } ] }
    Pose { translation -90 -96 2.5 children [ Shape { appearance PBRAppearance { baseColor 0.6 0.65 0.7 roughness 0.7 } geometry Box { size 20 10 5 } } ] }
    Pose { translation -60 -96 2.5 children [ Shape { appearance PBRAppearance { baseColor 0.05 0.25 0.85 roughness 0.7 } geometry Box { size 20 10 5 } } ] }
    Pose { translation -30 -96 2.5 children [ Shape { appearance PBRAppearance { baseColor 1.0 0.5 0.05 roughness 0.7 } geometry Box { size 20 10 5 } } ] }
    Pose { translation 0 -96 2.5 children [ Shape { appearance PBRAppearance { baseColor 0.15 0.9 0.1 roughness 0.7 } geometry Box { size 20 10 5 } } ] }
    Pose { translation 40 -96 3 children [ Shape { appearance PBRAppearance { baseColor 0.9 0.9 0.9 roughness 0.7 } geometry Box { size 40 10 6 } } ] }
  ]
}'''


def main():
    data = build_track()
    wdir = os.path.join(ROOT, "worlds")
    os.makedirs(wdir, exist_ok=True)
    with open(os.path.join(wdir, "track_waypoints.json"), "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    with open(os.path.join(wdir, "roval_raceway.wbt"), "w") as fh:
        fh.write(build_world(data))
    m = data["meta"]
    vt = data["racing_line"]["v_target"]
    print("track length %.1f m, %d samples, top speed %.0f km/h, min %.0f km/h" % (
        m["length_m"], m["samples"], max(vt) * 3.6, min(vt) * 3.6))
    print("wrote worlds/track_waypoints.json and worlds/roval_raceway.wbt")


if __name__ == "__main__":
    main()
