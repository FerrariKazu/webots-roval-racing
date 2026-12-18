"""F1-style telemetry overlay drawn on a car's Webots Display device

Panels: live leaderboard, lap + 3-sector timing, digital speedometer / gear, tyre grip %,
DRS / boost charge bar, status badges and a live radar mini-map of the Roval.
Only the *focused* car renders (the director broadcasts `focus`), the others skip drawing.
Enable it in Webots with  Overlays > <car> > hud.
"""
import math

try:
    from controller import Display
    _BGRA = Display.BGRA
except Exception:                     # mock / documentation builds
    _BGRA = 4

WHITE, BLACK, GREY = 0xFFFFFF, 0x000000, 0x9AA0A6
PANEL, RED, YELLOW, GREEN, PURPLE, CYAN, ORANGE = 0x10131A, 0xE10600, 0xFFD400, 0x22D060, 0xB04CFF, 0x19D3F2, 0xFF8700
CAR_COLORS = {1: 0xE10600, 2: 0xC0C8D0, 3: 0x2060FF, 4: 0xFF8700, 5: 0x30FF30}
SECTOR_COLORS = {"P": PURPLE, "G": GREEN, "Y": YELLOW, "": 0x404650}


def fmt_time(t):
    """Format seconds as M:SS.mmm, or '--:--.---' when no time is recorded yet."""
    if t is None:
        return "--:--.---"
    m = int(t // 60)
    return "%d:%06.3f" % (m, t - 60 * m)


def fmt_gap(g, leader):
    """Format gap-to-leader string ('LEADER', '+X.XXs', or '--')."""
    if leader:
        return "LEADER"
    return "--" if g is None else "+%.2fs" % g


class TelemetryHUD:
    """Draws the 960x540 F1-style broadcast overlay onto a Webots Display."""

    def __init__(self, display, track=None):
        """Cache Display dimensions, allocate a blank clear buffer, and pre-project the minimap."""
        self.d = display
        self.w = display.getWidth()
        self.h = display.getHeight()
        self.blank = None
        try:
            # Pre-allocate an all-zero BGRA image so _clear() is one fast paste instead of fillRectangle.
            self.blank = display.imageNew(bytes(self.w * self.h * 4), _BGRA, self.w, self.h)
        except Exception:
            self.blank = None
        self.outline = []
        self.bounds = None
        if track is not None:
            self._build_minimap(track)
        self.frames = 0

    # ------------------------------------------------------------------ helpers
    def _build_minimap(self, track, box=(700, 14, 246, 150)):
        """Downsample the track centre line and fit it cleanly inside the top-right radar box."""
        xs, ys = track.cl_x, track.cl_y
        step = 6
        pts = [(xs[i], ys[i]) for i in range(0, track.n, step)]
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        pad = 10
        # Uniform scale preserves the true aspect ratio of the oval + infield.
        sc = min((box[2] - 2 * pad) / (maxx - minx), (box[3] - 2 * pad) / (maxy - miny))
        ox = box[0] + (box[2] - sc * (maxx - minx)) / 2
        oy = box[1] + (box[3] - sc * (maxy - miny)) / 2
        self.bounds = (minx, maxy, sc, ox, oy)
        self.box = box
        self.outline = [self.to_map(x, y) for x, y in pts]

    def to_map(self, x, y):
        """Convert world (x, y) metres into pixel (px, py) coordinates (Y flipped for screen space)."""
        minx, maxy, sc, ox, oy = self.bounds
        return int(ox + (x - minx) * sc), int(oy + (maxy - y) * sc)

    def _clear(self):
        """Wipe the previous frame using the cached blank image (or solid black fallback)."""
        d = self.d
        if self.blank is not None:
            d.imagePaste(self.blank, 0, 0, False)
        else:
            d.setAlpha(1.0)
            d.setColor(BLACK)
            d.fillRectangle(0, 0, self.w, self.h)

    def _panel(self, x, y, w, h, alpha=0.62):
        """Draw a translucent dark card with a 4 px red accent bar on its left edge."""
        d = self.d
        d.setAlpha(alpha)
        d.setColor(PANEL)
        d.fillRectangle(x, y, w, h)
        d.setAlpha(1.0)
        d.setColor(RED)
        d.fillRectangle(x, y, 4, h)

    def _text(self, s, x, y, color=WHITE, size=16):
        """Draw bold Arial text at (x, y)."""
        d = self.d
        d.setFont("Arial", size, True)
        d.setColor(color)
        d.drawText(s, x, y)

    def _bar(self, x, y, w, h, frac, color, label):
        """Draw a horizontal progress bar (0..1) with an overlaid label."""
        d = self.d
        d.setAlpha(0.8)
        d.setColor(0x2A2F3A)
        d.fillRectangle(x, y, w, h)
        d.setAlpha(1.0)
        d.setColor(color)
        d.fillRectangle(x, y, int(w * max(0.0, min(1.0, frac))), h)
        self._text(label, x + 4, y - 1, WHITE, 12)

    # ------------------------------------------------------------------ main entry
    def render(self, tel, race):
        """Redraw all HUD panels from the car's telemetry dict (`tel`) and director broadcast (`race`)."""
        self.frames += 1
        d = self.d
        self._clear()
        cars = race.get("cars", {})
        order = race.get("order", [])
        me = cars.get(str(tel["number"]), {})
        total = race.get("laps_total", 5)

        # ---- leaderboard (top-left)
        self._panel(12, 12, 292, 28 + 26 * max(1, len(order)))
        self._text("POS  CAR  DRIVER          GAP", 24, 16, GREY, 13)
        for row, n in enumerate(order):
            c = cars.get(str(n), {})
            y = 42 + 26 * row
            if n == tel["number"]:
                d.setAlpha(0.35)
                d.setColor(WHITE)
                d.fillRectangle(14, y - 2, 288, 24)
                d.setAlpha(1.0)
            d.setColor(CAR_COLORS.get(n, WHITE))
            d.fillRectangle(20, y, 5, 20)
            self._text("P%d" % (row + 1), 30, y, WHITE, 16)
            self._text("#%d" % n, 70, y, WHITE, 16)
            self._text(str(c.get("name", ""))[:12], 108, y, WHITE, 16)
            self._text(fmt_gap(c.get("gap"), row == 0), 228, y, YELLOW if row else CYAN, 16)

        # ---- lap + sector timing (top-centre)
        self._panel(318, 12, 366, 118)
        lap = min(total, me.get("laps_done", 0) + 1)
        self._text("LAP %d / %d" % (lap, total), 332, 16, WHITE, 24)
        self._text("TIME %s" % fmt_time(me.get("lap_time")), 332, 48, WHITE, 16)
        self._text("BEST %s" % fmt_time(me.get("best_lap")), 332, 70, PURPLE if me.get("best_lap") else GREY, 16)
        sec = me.get("sectors", [None, None, None])
        flags = me.get("sector_flags", ["", "", ""])
        for k in range(3):
            x = 332 + k * 114
            d.setColor(SECTOR_COLORS.get(flags[k], SECTOR_COLORS[""]))
            d.fillRectangle(x, 96, 104, 26)
            self._text("S%d %s" % (k + 1, ("%.2f" % sec[k]) if sec[k] is not None else "--"), x + 6, 99, BLACK, 15)

        # ---- mini-map (top-right)
        bx, by, bw, bh = self.box if self.outline else (700, 14, 246, 150)
        self._panel(bx - 4, by - 2, bw + 8, bh + 4)
        if self.outline:
            d.setColor(0x7A828C)
            pts = self.outline
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]
                d.drawLine(a[0], a[1], b[0], b[1])
            for hz in race.get("hazards", []):
                px, py = self.to_map(hz["x"], hz["y"])
                d.setColor(0x202020 if hz["type"] == "oil_slick" else ORANGE)
                d.fillOval(px - 4, py - 4, 8, 8)
            for n, c in cars.items():
                px, py = self.to_map(c["x"], c["y"])
                r = 5 if int(n) == tel["number"] else 3
                d.setColor(CAR_COLORS.get(int(n), WHITE))
                d.fillOval(px - r, py - r, 2 * r, 2 * r)
                if int(n) == tel["number"]:
                    d.setColor(WHITE)
                    d.drawOval(px - r - 2, py - r - 2, 2 * r + 4, 2 * r + 4)

        # ---- speedo / gear (bottom-centre)
        sx, sy = 330, 380
        self._panel(sx, sy, 300, 140)
        self._text("%3d" % round(tel["speed_kmh"]), sx + 18, sy + 8, WHITE, 64)
        self._text("km/h", sx + 190, sy + 56, GREY, 18)
        self._text("GEAR", sx + 200, sy + 14, GREY, 14)
        self._text(str(tel["gear"]), sx + 252, sy + 4, ORANGE, 40)
        self._text("%s  #%d %s" % (tel.get("mode", ""), tel["number"], tel.get("name", "")), sx + 18, sy + 112, GREY, 14)

        # ---- tyre grip + boost (bottom-left)
        px, py = 12, 430
        self._panel(px, py, 290, 90)
        g = tel["grip_pct"]
        self._bar(px + 14, py + 14, 262, 20, g / 100.0, GREEN if g > 70 else YELLOW if g > 40 else RED, "TIRE GRIP %3d%%" % round(g))
        bc = tel["boost_charge"]
        self._bar(px + 14, py + 52, 262, 20, bc, CYAN if tel["boost_active"] else ORANGE,
                  "DRS / BOOST %3d%%" % round(bc * 100))

        # ---- status badges (bottom-right)
        badges = []
        if tel["boost_active"]:
            badges.append(("DRS ACTIVE", CYAN))
        if tel.get("slipstream"):
            badges.append(("SLIPSTREAM ACTIVE", GREEN))
        if race.get("yellow"):
            badges.append(("YELLOW FLAG", YELLOW))
        if race.get("wet"):
            badges.append(("WET TRACK", 0x4A90FF))
        if tel.get("on_oil"):
            badges.append(("OIL!", RED))
        if me.get("finished"):
            badges.append(("CHEQUERED FLAG", WHITE))
        for k, (txt, col) in enumerate(badges):
            y = 520 - 32 * (k + 1)
            d.setAlpha(0.85)
            d.setColor(col)
            d.fillRectangle(660, y, 288, 28)
            d.setAlpha(1.0)
            self._text(txt, 672, y + 3, BLACK, 18)

        # ---- countdown / banners (centre)
        cd = race.get("countdown")
        if race.get("phase") == "countdown" and cd is not None:
            self._text("GO!" if cd <= 0 else str(cd), 440, 190, RED if cd > 0 else GREEN, 110)
        elif race.get("phase") == "green" and race.get("t_green", 99) < 1.5:
            self._text("GO!", 440, 190, GREEN, 110)
        if race.get("yellow"):
            d.setAlpha(0.8)
            d.setColor(YELLOW)
            d.fillRectangle(318, 140, 366, 30)
            d.setAlpha(1.0)
            self._text("SAFETY CAR - NO OVERTAKING", 340, 144, BLACK, 18)
        if race.get("phase") == "finished":
            self._text("CHEQUERED FLAG", 300, 240, WHITE, 56)
