"""F1-style telemetry overlay drawn on a car's Webots Display device

Panels: live leaderboard, lap + 3-sector timing, digital speedometer / gear, tyre grip %,
DRS / boost charge bar, status badges and a live radar mini-map of the Roval.
Only the *focused* car renders (the director broadcasts `focus`), the others skip drawing.
Enable it in Webots with  Overlays > <car> > hud.
"""
# Standard library math (not strictly needed at module level, kept for consistency)
import math

try:
    from controller import Display
    # Webots BGRA pixel format constant (4) used by Display.imageNew
    _BGRA = Display.BGRA
except Exception:                     # mock / documentation builds
    # Fallback integer value when running under the headless mock
    _BGRA = 4

# Base HUD palette (24-bit RGB hex colours)
WHITE, BLACK, GREY = 0xFFFFFF, 0x000000, 0x9AA0A6
PANEL, RED, YELLOW, GREEN, PURPLE, CYAN, ORANGE = 0x10131A, 0xE10600, 0xFFD400, 0x22D060, 0xB04CFF, 0x19D3F2, 0xFF8700
# Per-car livery accent colours for leaderboard bars and minimap dots
CAR_COLORS = {1: 0xE10600, 2: 0xC0C8D0, 3: 0x2060FF, 4: 0xFF8700, 5: 0x30FF30}
# F1-style sector timing colours: Purple = session best, Green = personal best, Yellow = slower
SECTOR_COLORS = {"P": PURPLE, "G": GREEN, "Y": YELLOW, "": 0x404650}


def fmt_time(t):
    """Format seconds as M:SS.mmm, or '--:--.---' when no time is recorded yet."""
    if t is None:
        # Placeholder before the first sector or lap completes
        return "--:--.---"
    # Whole minutes
    m = int(t // 60)
    # Remaining seconds with millisecond precision
    return "%d:%06.3f" % (m, t - 60 * m)


def fmt_gap(g, leader):
    """Format gap-to-leader string ('LEADER', '+X.XXs', or '--')."""
    if leader:
        # P1 displays LEADER instead of a zero gap
        return "LEADER"
    # Cars without a checkpoint gap yet show '--'
    return "--" if g is None else "+%.2fs" % g


class TelemetryHUD:
    """Draws the 960x540 F1-style broadcast overlay onto a Webots Display."""

    def __init__(self, display, track=None):
        """Cache Display dimensions, allocate a blank clear buffer, and pre-project the minimap."""
        self.d = display                      # Webots Display device handle
        self.w = display.getWidth()           # display width in pixels
        self.h = display.getHeight()          # display height in pixels
        self.blank = None                     # cached transparent clear image
        try:
            # Pre-allocate an all-zero BGRA image so _clear() is one fast paste instead of fillRectangle.
            self.blank = display.imageNew(bytes(self.w * self.h * 4), _BGRA, self.w, self.h)
        except Exception:
            # Mock Display or headless mode falls back to fillRectangle
            self.blank = None
        self.outline = []                     # pre-projected (px, py) minimap loop points
        self.bounds = None                    # world-to-minimap transform tuple
        if track is not None:
            # Pre-compute the minimap outline once at startup
            self._build_minimap(track)
        self.frames = 0                       # rendered frame counter (checked by tests)

    # ------------------------------------------------------------------ helpers
    def _build_minimap(self, track, box=(700, 14, 246, 150)):
        """Downsample the track centre line and fit it cleanly inside the top-right radar box."""
        xs, ys = track.cl_x, track.cl_y       # centre-line X/Y arrays in world metres
        step = 6                              # sample every 6th waypoint (~12 m) for a clean outline
        pts = [(xs[i], ys[i]) for i in range(0, track.n, step)]
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)   # world X span
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)   # world Y span
        pad = 10                              # inner margin inside the minimap panel (px)
        # Uniform scale preserves the true aspect ratio of the oval + infield.
        sc = min((box[2] - 2 * pad) / (maxx - minx), (box[3] - 2 * pad) / (maxy - miny))
        ox = box[0] + (box[2] - sc * (maxx - minx)) / 2   # centred X origin in pixels
        oy = box[1] + (box[3] - sc * (maxy - miny)) / 2   # centred Y origin in pixels
        self.bounds = (minx, maxy, sc, ox, oy)            # stash transform for car/hazard dots
        self.box = box                                    # remember box geometry for panel draw
        self.outline = [self.to_map(x, y) for x, y in pts]  # convert track loop to pixel coords

    def to_map(self, x, y):
        """Convert world (x, y) metres into pixel (px, py) coordinates (Y flipped for screen space)."""
        minx, maxy, sc, ox, oy = self.bounds
        return int(ox + (x - minx) * sc), int(oy + (maxy - y) * sc)

    def _clear(self):
        """Wipe the previous frame using the cached blank image (or solid black fallback)."""
        d = self.d
        if self.blank is not None:
            # Fast clear with transparent BGRA image
            d.imagePaste(self.blank, 0, 0, False)
        else:
            # Fallback solid black fill when imageNew is unavailable
            d.setAlpha(1.0)
            d.setColor(BLACK)
            d.fillRectangle(0, 0, self.w, self.h)

    def _panel(self, x, y, w, h, alpha=0.62):
        """Draw a translucent dark card with a 4 px red accent bar on its left edge."""
        d = self.d
        d.setAlpha(alpha)                     # translucent background
        d.setColor(PANEL)
        d.fillRectangle(x, y, w, h)
        d.setAlpha(1.0)                       # opaque left accent stripe
        d.setColor(RED)
        d.fillRectangle(x, y, 4, h)

    def _text(self, s, x, y, color=WHITE, size=16):
        """Draw bold Arial text at (x, y)."""
        d = self.d
        d.setFont("Arial", size, True)        # bold Arial at requested pixel size
        d.setColor(color)                     # text colour
        d.drawText(s, x, y)                   # blit string

    def _bar(self, x, y, w, h, frac, color, label):
        """Draw a horizontal progress bar (0..1) with an overlaid label."""
        d = self.d
        d.setAlpha(0.8)                       # dark trough behind the bar
        d.setColor(0x2A2F3A)
        d.fillRectangle(x, y, w, h)
        d.setAlpha(1.0)                       # solid fill proportional to frac
        d.setColor(color)
        d.fillRectangle(x, y, int(w * max(0.0, min(1.0, frac))), h)
        self._text(label, x + 4, y - 1, WHITE, 12)   # left-aligned label inside the bar

    # ------------------------------------------------------------------ main entry
    def render(self, tel, race):
        """Redraw all HUD panels from the car's telemetry dict (`tel`) and director broadcast (`race`)."""
        self.frames += 1                      # count rendered frames
        d = self.d
        self._clear()                         # wipe previous overlay
        cars = race.get("cars", {})           # live car telemetry map keyed by str(number)
        order = race.get("order", [])         # sorted car numbers from P1 to P5
        me = cars.get(str(tel["number"]), {}) # director record for the focused car
        total = race.get("laps_total", 5)     # total race distance in laps

        # ---- leaderboard (top-left)
        self._panel(12, 12, 292, 28 + 26 * max(1, len(order)))
        self._text("POS  CAR  DRIVER          GAP", 24, 16, GREY, 13)
        for row, n in enumerate(order):
            c = cars.get(str(n), {})          # row car record
            y = 42 + 26 * row                 # row vertical pixel offset
            if n == tel["number"]:
                # Highlight the focused car's row
                d.setAlpha(0.35)
                d.setColor(WHITE)
                d.fillRectangle(14, y - 2, 288, 24)
                d.setAlpha(1.0)
            d.setColor(CAR_COLORS.get(n, WHITE))   # livery colour swatch
            d.fillRectangle(20, y, 5, 20)
            self._text("P%d" % (row + 1), 30, y, WHITE, 16)       # race position
            self._text("#%d" % n, 70, y, WHITE, 16)               # car number
            self._text(str(c.get("name", ""))[:12], 108, y, WHITE, 16)   # short driver name
            self._text(fmt_gap(c.get("gap"), row == 0), 228, y, YELLOW if row else CYAN, 16)   # gap to P1

        # ---- lap + sector timing (top-centre)
        self._panel(318, 12, 366, 118)
        lap = min(total, me.get("laps_done", 0) + 1)   # clamp display to final lap
        self._text("LAP %d / %d" % (lap, total), 332, 16, WHITE, 24)
        self._text("TIME %s" % fmt_time(me.get("lap_time")), 332, 48, WHITE, 16)
        self._text("BEST %s" % fmt_time(me.get("best_lap")), 332, 70, PURPLE if me.get("best_lap") else GREY, 16)
        sec = me.get("sectors", [None, None, None])        # S1/S2/S3 split times
        flags = me.get("sector_flags", ["", "", ""])       # S1/S2/S3 colour codes (P/G/Y)
        for k in range(3):
            x = 332 + k * 114                 # horizontal slot for sector k+1
            d.setColor(SECTOR_COLORS.get(flags[k], SECTOR_COLORS[""]))   # colour-coded pill
            d.fillRectangle(x, 96, 104, 26)
            self._text("S%d %s" % (k + 1, ("%.2f" % sec[k]) if sec[k] is not None else "--"), x + 6, 99, BLACK, 15)

        # ---- mini-map (top-right)
        bx, by, bw, bh = self.box if self.outline else (700, 14, 246, 150)
        self._panel(bx - 4, by - 2, bw + 8, bh + 4)
        if self.outline:
            d.setColor(0x7A828C)              # neutral grey track outline
            pts = self.outline
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]   # connect consecutive track points
                d.drawLine(a[0], a[1], b[0], b[1])
            for hz in race.get("hazards", []):
                # Plot live oil slicks (dark) and debris chicanes (orange)
                px, py = self.to_map(hz["x"], hz["y"])
                d.setColor(0x202020 if hz["type"] == "oil_slick" else ORANGE)
                d.fillOval(px - 4, py - 4, 8, 8)
            for n, c in cars.items():
                # Plot each car's dot; focused car is larger with a white ring
                px, py = self.to_map(c["x"], c["y"])
                r = 5 if int(n) == tel["number"] else 3
                d.setColor(CAR_COLORS.get(int(n), WHITE))
                d.fillOval(px - r, py - r, 2 * r, 2 * r)
                if int(n) == tel["number"]:
                    d.setColor(WHITE)
                    d.drawOval(px - r - 2, py - r - 2, 2 * r + 4, 2 * r + 4)

        # ---- speedo / gear (bottom-centre)
        sx, sy = 330, 380                     # bottom-centre card origin
        self._panel(sx, sy, 300, 140)
        self._text("%3d" % round(tel["speed_kmh"]), sx + 18, sy + 8, WHITE, 64)   # digital km/h
        self._text("km/h", sx + 190, sy + 56, GREY, 18)
        self._text("GEAR", sx + 200, sy + 14, GREY, 14)
        self._text(str(tel["gear"]), sx + 252, sy + 4, ORANGE, 40)                # 1..7 gear indicator
        self._text("%s  #%d %s" % (tel.get("mode", ""), tel["number"], tel.get("name", "")), sx + 18, sy + 112, GREY, 14)

        # ---- tyre grip + boost (bottom-left)
        px, py = 12, 430                      # bottom-left card origin
        self._panel(px, py, 290, 90)
        g = tel["grip_pct"]                   # combined tyre wear + surface grip %
        self._bar(px + 14, py + 14, 262, 20, g / 100.0, GREEN if g > 70 else YELLOW if g > 40 else RED, "TIRE GRIP %3d%%" % round(g))
        bc = tel["boost_charge"]              # 0..1 DRS / push-to-pass charge
        self._bar(px + 14, py + 52, 262, 20, bc, CYAN if tel["boost_active"] else ORANGE,
                  "DRS / BOOST %3d%%" % round(bc * 100))

        # ---- status badges (bottom-right)
        badges = []                           # stack active warning/status pills from bottom up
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
            y = 520 - 32 * (k + 1)            # stack upward above bottom edge
            d.setAlpha(0.85)
            d.setColor(col)
            d.fillRectangle(660, y, 288, 28)
            d.setAlpha(1.0)
            self._text(txt, 672, y + 3, BLACK, 18)

        # ---- countdown / banners (centre)
        cd = race.get("countdown")
        if race.get("phase") == "countdown" and cd is not None:
            # Big 3-2-1-GO lights in the centre of the screen
            self._text("GO!" if cd <= 0 else str(cd), 440, 190, RED if cd > 0 else GREEN, 110)
        elif race.get("phase") == "green" and race.get("t_green", 99) < 1.5:
            # Keep "GO!" visible for 1.5 s after the green light
            self._text("GO!", 440, 190, GREEN, 110)
        if race.get("yellow"):
            # Safety car banner under the sector timer
            d.setAlpha(0.8)
            d.setColor(YELLOW)
            d.fillRectangle(318, 140, 366, 30)
            d.setAlpha(1.0)
            self._text("SAFETY CAR - NO OVERTAKING", 340, 144, BLACK, 18)
        if race.get("phase") == "finished":
            # Race-over banner when all cars have taken the chequered flag
            self._text("CHEQUERED FLAG", 300, 240, WHITE, 56)
