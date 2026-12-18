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
    c = []  # control point list

    def P(x, y, w=W_OVAL, b=0.0):
        c.append((x, y, w, b))  # append (x, y, road width, bank angle)

    # main straight, start/finish at (0, -120)
    P(0, -120); P(100, -120); P(200, -120)  # flat main straight heading east
    # banked turn 1 (east): semicircle R=120 about (200, 0)
    for a in (-80, -60, -40, -20, 0, 20, 40, 60, 80):  # sweep east oval turn every 20 deg
        bank = BANK_MAX * clamp((90 - abs(a)) / 45.0, 0.0, 1.0)  # ramp banking up to 18 deg in the middle
        P(200 + 120 * math.cos(math.radians(a)), 120 * math.sin(math.radians(a)), W_OVAL, bank)  # point on R=120 arc
    # back straight, then infield cut-through
    P(200, 120); P(150, 120); P(120, 120, 14.0)  # exit T1 and taper width toward infield entry
    P(95, 120, W_INF)  # infield turn-in point
    # T2: left 90 into the infield, R=35 about (95, 85)
    for a in (112.5, 135, 157.5):  # 90-deg left arc into infield
        P(95 + 35 * math.cos(math.radians(a)), 85 + 35 * math.sin(math.radians(a)), W_INF)  # R=35 arc point
    P(60, 85, W_INF)  # exit of T2
    P(60, 50, W_INF); P(60, 10, W_INF); P(60, -30, W_INF)  # southbound straight into hairpin
    # T3: heavy-braking hairpin (right 180, R=20) about (40, -60)
    for a in range(0, -181, -30):  # 180-deg clockwise hairpin
        P(40 + 20 * math.cos(math.radians(a)), -60 + 20 * math.sin(math.radians(a)), W_INF)  # R=20 hairpin point
    # fast chicane on the north leg
    P(20, -45, W_INF); P(24, -22, W_INF); P(16, 2, W_INF); P(20, 24, W_INF)  # left-right-left chicane kink
    # sweeping S-curves and rejoin of the back straight
    P(17, 38, W_INF); P(8, 52, W_INF); P(-10, 62, W_INF); P(-32, 66, W_INF)  # fast flowing S-bend west
    P(-55, 72, W_INF); P(-72, 90, W_INF); P(-82, 108, W_INF)  # curve back north toward back straight
    P(-98, 117, W_INF); P(-120, 120, 14.0); P(-145, 120)  # widen back to oval width on rejoin
    P(-200, 120)  # entry to west banked turn
    # banked turn 2 / final turn (west): semicircle R=120 about (-200, 0)
    for a in (100, 120, 140, 160, 180, 200, 220, 240, 260):  # sweep west oval turn every 20 deg
        bank = BANK_MAX * clamp((90 - abs(a - 180)) / 45.0, 0.0, 1.0)  # ramp banking up to 18 deg at apex
        P(-200 + 120 * math.cos(math.radians(a)), 120 * math.sin(math.radians(a)), W_OVAL, bank)  # point on R=120 arc
    P(-200, -120); P(-100, -120)  # exit final turn onto main straight
    return c  # closed control polygon


def smoothstep(u):
    """Cubic Hermite blend `3u^2 - 2u^3` used to transition road width and banking smoothly."""
    return u * u * (3.0 - 2.0 * u)  # C1-smooth 0..1 interpolation


def catmull_dense(ctrl, step=0.5, alpha=0.5):
    """Closed centripetal Catmull-Rom; width/bank are blended with smoothstep per segment."""
    n = len(ctrl)  # number of control points
    dense = []  # output dense polyline
    d = lambda a, b: max(math.hypot(a[0] - b[0], a[1] - b[1]), 1e-6)  # safe Euclidean distance
    for i in range(n):  # iterate over each control segment
        p0, p1, p2, p3 = ctrl[(i - 1) % n], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]  # 4-point stencil wrapping around loop
        t0 = 0.0  # knot 0
        t1 = t0 + d(p0, p1) ** alpha  # centripetal knot 1
        t2 = t1 + d(p1, p2) ** alpha  # centripetal knot 2
        t3 = t2 + d(p2, p3) ** alpha  # centripetal knot 3
        m = max(8, int(d(p1, p2) / step))  # subdivisions for this segment
        for k in range(m):  # sample along [t1, t2)
            u = k / m  # normalized segment parameter
            t = t1 + (t2 - t1) * u  # knot parameter

            def mix(a, b, ta, tb):
                f = (t - ta) / (tb - ta)  # linear blend factor between knots
                return ((1 - f) * a[0] + f * b[0], (1 - f) * a[1] + f * b[1])  # interpolated 2D point
            a1, a2, a3 = mix(p0, p1, t0, t1), mix(p1, p2, t1, t2), mix(p2, p3, t2, t3)  # Barry-Goldman pyramid level 1
            b1, b2 = mix(a1, a2, t0, t2), mix(a2, a3, t1, t3)  # pyramid level 2
            f = (t - t1) / (t2 - t1)  # final blend factor
            cx, cy = (1 - f) * b1[0] + f * b2[0], (1 - f) * b1[1] + f * b2[1]  # evaluated spline point
            s = smoothstep(u)  # smooth blend for width and bank
            dense.append((cx, cy, p1[2] + (p2[2] - p1[2]) * s, p1[3] + (p2[3] - p1[3]) * s))  # append (x, y, width, bank)
    return dense  # return dense closed polyline


def resample(dense, ds):
    """Resample the dense polyline at uniform arc-length intervals `~ds` metres around the closed loop."""
    n = len(dense)  # number of dense points
    cum = [0.0]  # cumulative arc-length table
    for i in range(1, n + 1):  # include closing segment back to index 0
        a, b = dense[i - 1], dense[i % n]  # adjacent dense points
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))  # accumulate chord length
    total = cum[-1]  # total closed-loop length in metres
    N = int(round(total / ds))  # integer sample count closest to ds
    step = total / N  # exact uniform spacing
    out, j = [], 0  # resampled output and walking index
    for k in range(N):  # emit N uniform samples
        target = k * step  # target arc-length
        while cum[j + 1] < target:  # advance until target lies in [cum[j], cum[j+1]]
            j += 1
        a, b = dense[j % n], dense[(j + 1) % n]  # bracketing dense points
        f = (target - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)  # fraction along segment
        out.append(tuple(a[q] + (b[q] - a[q]) * f for q in range(4)))  # linearly interpolate (x, y, w, bank)
    return out, total, step  # return uniform samples, total length, and step


def headings_curvature(xs, ys, smooth=5):
    """Compute tangent headings (rad) and smoothed signed curvature (1/m) around a closed loop."""
    n = len(xs)  # sample count
    h = [math.atan2(ys[(i + 1) % n] - ys[i - 1], xs[(i + 1) % n] - xs[i - 1]) for i in range(n)]  # central-difference heading
    k = []  # raw signed curvature
    for i in range(n):  # compute d(heading)/ds at each sample
        dist = math.hypot(xs[(i + 1) % n] - xs[i], ys[(i + 1) % n] - ys[i]) + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])  # two-step arc length
        k.append(wrap_angle(h[(i + 1) % n] - h[i - 1]) / dist)  # wrapped heading change per metre
    return h, smooth_series(k, smooth, True, 3)  # smooth curvature periodically


def relax_racing_line(cx, cy, nx, ny, w, iters=600, k=5, alpha=0.45, margin=2.2):
    """Relax a minimum-curvature racing line inside the track corridor (`+- (width/2 - margin)`)."""
    n = len(cx)  # sample count
    lim = [max(0.0, w[i] / 2.0 - margin) for i in range(n)]  # max lateral offset keeping car inside road edges
    px, py = cx[:], cy[:]  # start relaxation on centerline
    e = [0.0] * n  # lateral offsets from centerline
    for _ in range(iters):  # iterative elastic-band smoothing
        qx, qy = px[:], py[:]  # next iteration buffer
        for i in range(n):  # pull each point toward chord midpoint of neighbors +-k
            ax = 0.5 * (px[(i - k) % n] + px[(i + k) % n])  # neighbor midpoint x
            ay = 0.5 * (py[(i - k) % n] + py[(i + k) % n])  # neighbor midpoint y
            tx, ty = px[i] + alpha * (ax - px[i]), py[i] + alpha * (ay - py[i])  # relaxed target position
            dd = clamp((tx - cx[i]) * nx[i] + (ty - cy[i]) * ny[i], -lim[i], lim[i])  # project onto normal and clamp to corridor
            qx[i], qy[i], e[i] = cx[i] + dd * nx[i], cy[i] + dd * ny[i], dd  # update point and offset
        px, py = qx, qy  # commit iteration
    return smooth_series(e, 6, True, 2)  # smooth final lateral offset profile


def nearest_index(xs, ys, x, y):
    """Return the index of the closest `(xs[i], ys[i])` sample to `(x, y)`."""
    return min(range(len(xs)), key=lambda i: (xs[i] - x) ** 2 + (ys[i] - y) ** 2)  # squared-distance argmin


# --------------------------------------------------------------------------- build the data
def build_track():
    """Generate the full Roval geometry, racing line, speed profile, sector gates, grid, and TV cameras."""
    ctrl = build_control_points()  # build control polygon
    dense = catmull_dense(ctrl)  # evaluate centripetal Catmull-Rom spline
    samples, total, ds = resample(dense, DS)  # resample at uniform arc length
    n = len(samples)  # total sample count
    cx = [s[0] for s in samples]  # centerline x
    cy = [s[1] for s in samples]  # centerline y
    w = smooth_series([s[2] for s in samples], 8, True, 2)  # smoothed road width
    bank = smooth_series([s[3] for s in samples], 6, True, 2)  # smoothed banking in degrees
    bank = [clamp(b, 0.0, BANK_MAX) for b in bank]  # clamp any smoothing overshoot
    h, kap = headings_curvature(cx, cy)  # centerline heading and curvature
    nx = [-math.sin(a) for a in h]  # unit left normal x
    ny = [math.cos(a) for a in h]  # unit left normal y
    brad = [math.radians(b) for b in bank]  # banking in radians
    cz = [(w[i] / 2.0) * math.sin(brad[i]) for i in range(n)]  # centerline z-height when outer edge is banked up
    s_arr = [i * ds for i in range(n)]  # cumulative arc-length array

    # optimal racing line (min-curvature relaxation inside the corridor)
    e = relax_racing_line(cx, cy, nx, ny, w)  # optimal lateral offset
    rx = [cx[i] + e[i] * math.cos(brad[i]) * nx[i] for i in range(n)]  # racing-line 3D x
    ry = [cy[i] + e[i] * math.cos(brad[i]) * ny[i] for i in range(n)]  # racing-line 3D y
    rz = [(w[i] / 2.0 - e[i]) * math.sin(brad[i]) for i in range(n)]  # racing-line 3D z on banked surface
    rh, rk = headings_curvature(rx, ry)  # racing-line heading and curvature
    rds = [math.hypot(rx[(i + 1) % n] - rx[i], ry[(i + 1) % n] - ry[i]) for i in range(n)]  # racing-line segment lengths
    vt = speed_profile(rk, brad, rds, VEHICLE_MODEL, VEHICLE_MODEL["mu_dry"])  # dry speed profile along racing line

    # zones (indices on the shared sample grid)
    def zone(px, py, before_m, after_m):
        a = nearest_index(cx, cy, px, py)  # apex sample index
        return {"apex": a, "start": (a - int(before_m / ds)) % n, "end": (a + int(after_m / ds)) % n}  # window around apex
    zones = {  # named track zones for AI/telemetry
        "turn1": zone(320, 0, 160, 160), "hairpin": zone(40, -80, 140, 20),
        "chicane": zone(18, -10, 45, 35), "turn4": zone(-320, 0, 160, 160),
        "infield": {"start": nearest_index(cx, cy, 95, 120), "end": nearest_index(cx, cy, -120, 120)},
    }

    def gate(gid, name, idx):
        b = brad[idx]  # banking at gate
        half = w[idx] / 2.0  # road half-width

        def pt(off):
            return [round(cx[idx] + off * math.cos(b) * nx[idx], 3), round(cy[idx] + off * math.cos(b) * ny[idx], 3),  # 3D point on banked cross-section
                    round((half - off) * math.sin(b), 3)]
        return {"id": gid, "name": name, "index": idx, "s": round(s_arr[idx], 3),  # gate metadata + left/right endpoints
                "center": [round(cx[idx], 3), round(cy[idx], 3), round(cz[idx], 3)], "left": pt(half), "right": pt(-half)}
    g1 = nearest_index(cx, cy, 150, 120)  # sector 1 end on back straight
    g2 = nearest_index(cx, cy, -150, 120)  # sector 2 end at infield exit
    gates = [gate(0, "start_finish", 0), gate(1, "sector1_end", g1), gate(2, "sector2_end", g2)]  # 3 sector timing gates
    sectors = [  # human-readable sector definitions
        {"id": 1, "name": "Sector 1: main straight + turn 1", "from_gate": 0, "to_gate": 1},
        {"id": 2, "name": "Sector 2: technical F1 infield", "from_gate": 1, "to_gate": 2},
        {"id": 3, "name": "Sector 3: final banked turn to the line", "from_gate": 2, "to_gate": 0},
    ]

    # staggered 2x2 grid behind the line (slot 1 = pole, left lane)
    grid = []  # 5-car starting grid
    for k in range(5):  # place cars 8 m, 14 m, 20 m, ... behind start line
        i = (n - int(round((8 + 6 * k) / ds))) % n  # sample index behind finish line
        lat = 3.4 if k % 2 == 0 else -3.4  # alternate left/right grid boxes
        grid.append({"slot": k + 1, "car": k + 1, "index": i, "x": round(cx[i] + lat * nx[i], 3),  # spawn pose on grid
                     "y": round(cy[i] + lat * ny[i], 3), "z": 0.42, "yaw": round(h[i], 5), "s": round(s_arr[i], 3)})

    # trackside TV cameras (outside of the corner at key points)
    def cam(name, px, py, height):
        i = nearest_index(cx, cy, px, py)  # nearest track station
        off = -math.copysign(w[i] / 2.0 + 10.0, kap[i] if abs(kap[i]) > 1e-4 else 1.0)  # place 10 m outside corner apex
        return {"name": name, "index": i, "s": round(s_arr[i], 2),  # camera tower metadata and 3D position
                "position": [round(cx[i] + off * nx[i], 2), round(cy[i] + off * ny[i], 2), round(height + cz[i], 2)]}
    cams = [cam("start_finish", 0, -120, 7), cam("turn1", 320, 0, 8), cam("backstraight", 150, 120, 6),  # 7 trackside TV cameras
            cam("hairpin", 40, -80, 6), cam("chicane", 18, -10, 6), cam("sscurves", -50, 66, 6),
            cam("turn4", -320, 0, 8)]

    data = {  # assemble JSON-serializable track bundle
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
    return data  # return complete track dictionary


# --------------------------------------------------------------------------- world writer
def f3(v):
    """Format a float to 3 decimal places for compact VRML output."""
    return "%.3f" % v  # fixed 3-decimal string


def pbr(rgb, rough=0.8, metal=0.0):
    """Emit a Webots `PBRAppearance` node string."""
    return "PBRAppearance { baseColor %s %s %s roughness %s metalness %s }" % (f3(rgb[0]), f3(rgb[1]), f3(rgb[2]), rough, metal)  # format PBR node


def ifs(points, tris, crease=0.8, def_name=None):
    """Emit a Webots `IndexedFaceSet` geometry string from vertex list `points` and flat `tris` indices."""
    pts = ",\n        ".join("%s %s %s" % (f3(p[0]), f3(p[1]), f3(p[2])) for p in points)  # format vertex coordinates
    idx = []  # formatted triangle index lines
    for i in range(0, len(tris), 4):  # group flat [a, b, c, -1, ...] into 4-int lines
        idx.append(" ".join(str(v) for v in tris[i:i + 4]))  # one triangle per line
    idx_s = "\n        ".join(idx)  # join index lines
    d = ("DEF %s " % def_name) if def_name else ""  # optional VRML DEF name
    return ("geometry %sIndexedFaceSet {\n      coord Coordinate { point [\n        %s\n      ] }\n"  # assemble VRML geometry block
            "      coordIndex [\n        %s\n      ]\n      creaseAngle %s\n    }") % (d, pts, idx_s, crease)


class Mesh:
    """Simple triangle-soup builder for procedural VRML `IndexedFaceSet` meshes."""

    def __init__(self):
        self.p, self.t = [], []  # vertex list and flat coordIndex list

    def add_pt(self, p):
        """Append a 3D vertex and return its index."""
        self.p.append(p)  # store vertex tuple
        return len(self.p) - 1  # return zero-based index

    def tri(self, a, b, c, both=False):
        """Add triangle `(a, b, c)` (and its reversed winding if `both=True`)."""
        self.t += [a, b, c, -1]  # front face ending with -1 sentinel
        if both:  # optionally add back face
            self.t += [a, c, b, -1]  # reversed winding

    def quad(self, a, b, c, d, both=False):
        """Split quad `(a, b, c, d)` into two triangles."""
        self.tri(a, b, c, both)  # first half
        self.tri(a, c, d, both)  # second half


def build_world(data):
    """Emit the complete `roval_raceway.wbt` scene (road, walls, curbs, stands, cars, director)."""
    cl = data["centerline"]  # centerline dictionary
    n = data["meta"]["samples"]  # number of track stations
    cx, cy, w, nx, ny = cl["x"], cl["y"], cl["width"], cl["nx"], cl["ny"]  # unpack centerline arrays
    bank = [math.radians(b) for b in cl["bank_deg"]]  # convert banking to radians
    kap = cl["curvature"]  # signed curvature array

    def surf(i, e, dz=0.0):
        b = bank[i]  # local bank angle
        return (cx[i] + e * math.cos(b) * nx[i], cy[i] + e * math.cos(b) * ny[i], (w[i] / 2.0 - e) * math.sin(b) + dz)  # 3D point on banked road

    # --- road: one closed strip. L=2i, R=2i+1. faces up (CCW seen from +z).
    road = Mesh()  # single watertight road mesh
    for i in range(n):  # add left and right edge vertices at each station
        road.add_pt(surf(i, w[i] / 2.0))  # left edge (vertex 2i)
        road.add_pt(surf(i, -w[i] / 2.0))  # right edge (vertex 2i+1)
    for i in range(n):  # stitch consecutive stations into quads
        j = (i + 1) % n  # wrap around to station 0
        road.tri(2 * i, 2 * i + 1, 2 * j + 1)  # first triangle facing +z
        road.tri(2 * i, 2 * j + 1, 2 * j)  # second triangle facing +z

    # --- painted lines (visual only)
    white, edge_lines = Mesh(), None  # white track edge stripe mesh
    for side in (1, -1):  # left (+1) and right (-1) edge lines
        base = len(white.p)  # starting vertex index for this side
        for i in range(n):  # add outer and inner stripe vertices
            e_out = side * (w[i] / 2.0 - 0.25)  # 25 cm inside road edge
            e_in = side * (w[i] / 2.0 - 0.60)  # 35 cm stripe width
            white.add_pt(surf(i, e_out, 0.03))  # lift 3 cm above road to avoid z-fighting
            white.add_pt(surf(i, e_in, 0.03))  # inner stripe vertex
        for i in range(n):  # connect stripe quads
            j = (i + 1) % n  # next station
            a, b, c, d = base + 2 * i, base + 2 * i + 1, base + 2 * j + 1, base + 2 * j  # quad corners
            if side == 1:  # left side winding
                white.quad(a, b, c, d)  # face +z
            else:  # right side winding
                white.quad(b, a, d, c)  # flip order so normal still faces +z
            # note: both orientations face up once the winding matches the side
    # checker start/finish line over the first station (x=0 is flat and 16 m wide)
    chk_b, chk_w = Mesh(), Mesh()  # black and white checker square meshes
    cells_y, cells_x = 16, 2  # 16 across track, 2 along track
    for r in range(cells_x):  # row along x
        for q in range(cells_y):  # column across y
            m = chk_b if (r + q) % 2 == 0 else chk_w  # alternate black/white
            e0, e1 = w[0] / 2.0 - q * w[0] / cells_y, w[0] / 2.0 - (q + 1) * w[0] / cells_y  # cell lateral bounds
            x0, x1 = cx[0] - 1.0 + r, cx[0] + r  # 1 m cell length along x
            ys0, ys1 = cy[0] + e0, cy[0] + e1  # cell y coordinates
            a = m.add_pt((x0, ys0, 0.04)); b = m.add_pt((x0, ys1, 0.04))  # front edge vertices
            c = m.add_pt((x1, ys1, 0.04)); d = m.add_pt((x1, ys0, 0.04))  # back edge vertices
            m.quad(a, b, c, d)  # emit checker square
    # sector gate lines
    gate_meshes = []  # painted lines for sector 1 and sector 2 gates
    for g, col in zip(data["sector_gates"][1:], ((1.0, 0.85, 0.0), (0.9, 0.1, 0.9))):  # yellow S1 line, magenta S2 line
        m = Mesh()  # gate stripe mesh
        i0 = g["index"]  # gate station index
        for k in range(2):  # 2-station strip across road
            i = (i0 + k) % n  # station index
            m.add_pt(surf(i, w[i] / 2.0, 0.04))  # left endpoint
            m.add_pt(surf(i, -w[i] / 2.0, 0.04))  # right endpoint
        m.quad(0, 1, 3, 2)  # single quad across track
        gate_meshes.append((m, col))  # store mesh with its color

    # --- curbs on the inside of tight infield corners (flush with the road: no step)
    curb_r, curb_w, curb_all = Mesh(), Mesh(), Mesh()  # red visual, white visual, and combined collision mesh
    infield = [i for i in range(n) if w[i] < 13.0]  # infield sample indices
    runs, cur = [], []  # contiguous runs of tight infield curvature
    for i in range(n):  # scan track for tight infield corners
        if w[i] < 13.0 and abs(kap[i]) > 0.014:  # narrow track and R < ~71 m
            cur.append(i)  # extend current corner run
        elif cur:  # run ended
            runs.append(cur)  # save run
            cur = []  # reset accumulator
    if cur:  # save trailing run if active at wrap
        runs.append(cur)
    for run in runs:  # build red/white curbs along each tight corner
        if len(run) < 4:  # skip tiny noise runs
            continue
        side = 1.0 if kap[run[len(run) // 2]] > 0 else -1.0  # inside of turn (+1 left, -1 right)
        idxs = list(range(run[0] - 4, run[-1] + 6))  # pad curb slightly past entry/exit
        pts = []  # inner/outer edge pairs
        for i in idxs:  # sample curb strip
            i %= n  # wrap index
            pts.append((surf(i, side * w[i] / 2.0), surf(i, side * (w[i] / 2.0 + 1.3))))  # 1.3 m wide flush curb
        for q in range(len(pts) - 1):  # alternate red/white every 2 segments
            target = curb_r if (q // 2) % 2 == 0 else curb_w  # pick color mesh
            for m in (target, curb_all):  # add to both visual mesh and collision mesh
                a = m.add_pt(pts[q][0]); b = m.add_pt(pts[q][1])  # start edge
                c = m.add_pt(pts[q + 1][1]); d = m.add_pt(pts[q + 1][0])  # end edge
                if side > 0:  # left-side winding
                    m.quad(a, d, c, b)
                else:  # right-side winding
                    m.quad(a, b, c, d)

    # --- walls (double sided so wheels/bodies collide from either face)
    def wall(side):
        m = Mesh()  # barrier wall mesh for one side
        for i in range(n):  # extrude wall vertices along track
            blend = clamp((W_OVAL - w[i]) / 4.0, 0.0, 1.0)  # 0 on oval, 1 in infield
            off = 5.0 * blend  # push infield walls 5 m back for run-off
            ex = cx[i] + side * (w[i] / 2.0 * math.cos(bank[i]) + off) * nx[i]  # wall base x
            ey = cy[i] + side * (w[i] / 2.0 * math.cos(bank[i]) + off) * ny[i]  # wall base y
            ez = surf(i, side * w[i] / 2.0)[2]  # road edge height
            m.add_pt((ex, ey, -0.05))  # bottom vertex slightly below ground
            m.add_pt((ex, ey, ez + 1.1))  # top vertex 1.1 m above road edge
        for i in range(n):  # connect wall panels around loop
            j = (i + 1) % n  # next station
            m.quad(2 * i, 2 * j, 2 * j + 1, 2 * i + 1, both=True)  # double-sided quad
        return m  # return wall mesh
    wall_l, wall_r = wall(1), wall(-1)  # build left and right barrier walls

    out = []  # VRML output lines
    A = out.append  # shorthand append helper
    A("#VRML_SIM R2023b utf8")  # Webots world header
    A("# Generated by scripts/generate_track.py - do not edit by hand (re-run the script).")  # auto-gen notice
    A('EXTERNPROTO "../protos/RaceCar.proto"')  # import car proto
    A('EXTERNPROTO "../protos/TrackHazard.proto"')  # import oil/debris hazard proto
    A("")  # blank separator line
    A(WORLD_HEAD)  # WorldInfo, contactProperties, and initial Viewpoint
    A("DEF SKY Background { skyColor [ 0.45 0.62 0.90 ] luminosity 1.0 }")  # clear sky background
    A("DEF SUN DirectionalLight { ambientIntensity 0.55 color 1.0 0.97 0.90 direction -0.4 0.3 -1.0 intensity 1.4 castShadows FALSE }")  # sun light
    A("")  # blank separator line
    A("# ---- infield / run-off grass (static, friction pair grass/tire)")  # grass section comment
    A("Solid {\n  translation 0 0 -0.55\n  name \"grass\"\n  contactMaterial \"grass\"\n  children [ Shape { appearance %s geometry DEF GRASS_BOX Box { size 1100 700 1 } } ]\n  boundingObject Box { size 1100 700 1 }\n}" % pbr((0.18, 0.42, 0.14), 1.0))  # flat grass ground plane
    A("")  # blank separator line
    A("# ---- the asphalt: ONE closed strip, DEF TRACK so the director can switch its contactMaterial")  # track section comment
    road_geo = ifs(road.p, road.t, 0.3, "ROAD_GEOM")  # serialize road IndexedFaceSet
    A("DEF TRACK Solid {\n  name \"track\"\n  contactMaterial \"dry_asphalt\"\n  children [\n    Shape { appearance DEF ROAD_APP PBRAppearance { baseColor 0.16 0.16 0.17 roughness 0.85 metalness 0.0 }\n    %s }\n  ]\n  boundingObject Shape { geometry USE ROAD_GEOM }\n}" % road_geo)  # track Solid with shared geometry
    A("")  # blank separator line
    A("# ---- painted lines, checker line, sector gates (visual only)")  # markings section comment
    A("Solid {\n  name \"markings\"\n  children [\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }" % (  # edge lines + checker squares
        pbr((0.95, 0.95, 0.95), 0.6), ifs(white.p, white.t), pbr((0.02, 0.02, 0.02), 0.6), ifs(chk_b.p, chk_b.t),
        pbr((0.98, 0.98, 0.98), 0.6), ifs(chk_w.p, chk_w.t)))
    for m, col in gate_meshes:  # append sector gate shapes
        A("    Shape { appearance %s %s }" % (pbr(col, 0.5), ifs(m.p, m.t)))  # colored gate strip
    A("  ]\n}")  # close markings Solid
    if curb_all.p:  # emit curbs only if curb geometry exists
        A("")  # blank separator line
        A("# ---- red/white apex curbs")  # curbs section comment
        A("Solid {\n  name \"curbs\"\n  contactMaterial \"curb\"\n  children [\n    Shape { appearance %s %s }\n    Shape { appearance %s %s }\n  ]\n  boundingObject Shape { %s }\n}" % (  # red/white visuals + combined collider
            pbr((0.85, 0.05, 0.05), 0.7), ifs(curb_r.p, curb_r.t), pbr((0.95, 0.95, 0.95), 0.7), ifs(curb_w.p, curb_w.t),
            ifs(curb_all.p, curb_all.t)))
    A("")  # blank separator line
    A("# ---- walls (left = infield / pit wall side, right = outside)")  # walls section comment
    for nm, wm, col in (("wall_left", wall_l, (0.75, 0.75, 0.78)), ("wall_right", wall_r, (0.85, 0.85, 0.88))):  # emit both barrier walls
        gname = "WALL_L_GEOM" if nm == "wall_left" else "WALL_R_GEOM"  # DEF name for boundingObject reuse
        A("Solid {\n  name \"%s\"\n  contactMaterial \"wall\"\n  children [ Shape { appearance %s %s } ]\n  boundingObject Shape { geometry USE %s }\n}" % (  # wall Solid
            nm, pbr(col, 0.9), ifs(wm.p, wm.t, 0.3, gname), gname))
    A("")  # blank separator line
    A(PROPS)  # gantry, grandstands, and pit garages
    A("")  # blank separator line
    A("# ---- race director supervisor (keyboard hotkeys, cameras, weather, hazards, timing)")  # supervisor section comment
    # emit Race Director supervisor robot with emitter/receiver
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
    A("")  # blank separator line
    A("# ---- the 5-car staggered grid")  # grid section comment
    cars = [  # car definitions: (number, AI personality, body RGB, accent RGB, display name)
        (1, "hero", (0.85, 0.05, 0.08), (1, 1, 1), "HERO"),
        (2, "apex_pro", (0.62, 0.66, 0.70), (0.0, 0.65, 0.65), "APEX PURIST"),
        (3, "nascar_drafter", (0.05, 0.25, 0.85), (1.0, 0.85, 0.0), "DRAFTER"),
        (4, "late_braker", (1.0, 0.50, 0.05), (0.1, 0.1, 0.1), "LATE BRAKER"),
        (5, "chaotic_rookie", (0.15, 1.0, 0.1), (0.05, 0.05, 0.05), "ROOKIE"),
    ]
    for (num, pers, body, acc, name), slot in zip(cars, data["grid"]):  # place each car on its grid slot
        A("DEF CAR%d RaceCar {\n  translation %s %s %s\n  rotation 0 0 1 %s\n  name \"car%d\"\n  controllerArgs [ \"%s\" ]\n"  # emit RaceCar proto node
          "  bodyColor %s %s %s\n  accentColor %s %s %s\n  driverName \"%s\"\n  carNumber %d\n}" % (
              num, f3(slot["x"]), f3(slot["y"]), f3(slot["z"]), "%.5f" % slot["yaw"], num, pers,
              body[0], body[1], body[2], acc[0], acc[1], acc[2], name, num))
    return "\n".join(out) + "\n"  # join all VRML lines with trailing newline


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
    data = build_track()  # generate track waypoints, racing line, and grid
    wdir = os.path.join(ROOT, "worlds")  # target worlds directory
    os.makedirs(wdir, exist_ok=True)  # ensure worlds directory exists
    with open(os.path.join(wdir, "track_waypoints.json"), "w") as fh:  # write compact JSON waypoints
        json.dump(data, fh, separators=(",", ":"))
    with open(os.path.join(wdir, "roval_raceway.wbt"), "w") as fh:  # write Webots world file
        fh.write(build_world(data))
    m = data["meta"]  # track metadata for summary
    vt = data["racing_line"]["v_target"]  # target speed array (m/s)
    print("track length %.1f m, %d samples, top speed %.0f km/h, min %.0f km/h" % (  # log track summary
        m["length_m"], m["samples"], max(vt) * 3.6, min(vt) * 3.6))
    print("wrote worlds/track_waypoints.json and worlds/roval_raceway.wbt")  # confirm output paths


if __name__ == "__main__":
    main()  # run generator when executed directly
