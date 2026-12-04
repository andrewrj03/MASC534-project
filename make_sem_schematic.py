"""Draw the original SEM column schematic used in tab ① and write the hotspot positions.

    python app/assets/make_sem_schematic.py
Outputs: app/assets/sem_column.png (W x H px) and app/assets/sem_column_hotspots.json
Coordinates below are in image pixels (origin top-left), so hotspots match the drawing exactly.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch, Circle, Arc
import numpy as np

W, H = 900, 1080
HERE = os.path.dirname(os.path.abspath(__file__))
AX = 450  # optic axis x

STEEL, STEEL_D, STEEL_L = "#9aa3ad", "#6b7480", "#d5dae0"
COPPER, COPPER_D = "#d08a3a", "#9c5e1f"
BEAM = "#35b6ff"
INK = "#1d2430"

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
fig.patch.set_facecolor("white")

hot = {}


def rect(x, y, w, h, fc, ec=INK, lw=1.0, z=2, **k):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, **k))


def label(text, xy_from, xy_text, ha="left"):
    ax.annotate(text, xy=xy_from, xytext=xy_text, fontsize=11, color=INK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#555", lw=0.8), zorder=10, fontweight="normal")


# ------------------------------------------------------------------ column body (cut-away)
ax.add_patch(FancyBboxPatch((300, 30), 300, 700, boxstyle="round,pad=0,rounding_size=18",
                            fc="#eef1f4", ec=STEEL_D, lw=2, zorder=0))
rect(300, 30, 18, 700, STEEL, lw=0, z=1)
rect(582, 30, 18, 700, STEEL, lw=0, z=1)

# ------------------------------------------------------------------ chamber
ax.add_patch(Polygon([[150, 730], [750, 730], [750, 1040], [150, 1040]], closed=True,
                     fc="#f3f5f7", ec=STEEL_D, lw=2, zorder=0))
rect(150, 1040, 600, 14, STEEL, lw=0, z=1)

# ------------------------------------------------------------------ beam envelope
ys = [100, 150, 270, 330, 375, 425, 455, 600, 665, 880]
hw = [2, 10, 26, 3, 20, 3, 9, 13, 14, 0.8]
xs_l = [AX - w for w in hw]
xs_r = [AX + w for w in hw]
ax.add_patch(Polygon(list(zip(xs_l, ys)) + list(zip(xs_r, ys))[::-1], closed=True, fc=BEAM, ec="none",
                     alpha=0.55, zorder=3))
ax.plot([AX, AX], [90, 880], color="#1580c8", lw=0.6, ls=(0, (6, 4)), zorder=3)

# ------------------------------------------------------------------ 1. electron gun
rect(395, 52, 110, 16, STEEL_D, z=4)                     # gun base/insulator
ax.plot([430, 450, 470], [70, 100, 70], color="#c43", lw=2.5, zorder=6)   # hairpin filament
ax.add_patch(Polygon([[405, 75], [495, 75], [495, 118], [462, 118], [458, 110], [442, 110], [438, 118],
                      [405, 118]], closed=True, fc=STEEL_L, ec=INK, lw=1, zorder=5))   # Wehnelt cap
hot["Electron gun"] = (420, 100)
label("Electron gun\n(filament + Wehnelt)", (505, 92), (640, 80))

# ------------------------------------------------------------------ 2. anode
rect(360, 168, 82, 10, STEEL_D, z=5)
rect(458, 168, 82, 10, STEEL_D, z=5)
hot["Anode (accelerator)"] = (395, 173)
label("Anode", (540, 173), (640, 160))


# ------------------------------------------------------------------ magnetic lens helper
def mag_lens(yc, half_h, outer, inner, gap, name, label_xy, label_txt):
    for s in (-1, 1):
        x_in = AX + s * inner
        x_out = AX + s * outer
        xo, xi = min(x_in, x_out), max(x_in, x_out)
        # iron yoke (C-shape opening toward the axis)
        rect(xo, yc - half_h, xi - xo, half_h * 2, STEEL, z=5)
        # copper winding window
        cw = (xi - xo) * 0.55
        cx = xo + (xi - xo - cw) / 2 + s * 4
        rect(cx, yc - half_h * 0.62, cw, half_h * 1.24, COPPER, ec=COPPER_D, z=6, hatch="////")
        # pole-piece gap facing the axis
        gx = AX + s * inner
        rect(min(gx, gx - s * 10), yc - gap / 2, 10, gap, "#eef1f4", ec="none", z=7)
    hot[name] = (AX - outer + (outer - inner) * 0.18, yc)
    label(label_txt, (AX + outer, yc), label_xy)


mag_lens(290, 30, 125, 32, 12, "Condenser lens 1", (640, 255), "Condenser lens 1 (C1)")
mag_lens(390, 28, 118, 30, 12, "Condenser lens 2", (640, 375), "Condenser lens 2 (C2)")

# ------------------------------------------------------------------ 5. aperture
rect(340, 451, 105, 6, "#555", z=6)
rect(455, 451, 105, 6, "#555", z=6)
rect(560, 448, 22, 12, STEEL_D, z=6)  # aperture rod
hot["Beam-limiting aperture"] = (385, 454)
label("Beam-limiting aperture", (582, 454), (640, 450))

# ------------------------------------------------------------------ 6. stigmator (octupole)
for k in range(8):
    th = 2 * np.pi * k / 8
    x = AX + 42 * np.cos(th)
    y = 505 + 9 * np.sin(th)
    rect(x - 6, y - 5, 12, 10, COPPER, ec=COPPER_D, z=6 if np.sin(th) >= 0 else 4)
hot["Stigmator"] = (395, 505)
label("Stigmator (octupole)", (495, 505), (640, 505))

# ------------------------------------------------------------------ 7. scan coils (double deflection)
for yc in (555, 590):
    for s in (-1, 1):
        rect(AX + s * 40 - 9, yc - 11, 18, 22, COPPER, ec=COPPER_D, z=6)
ax.plot([AX, AX + 10, AX + 4], [545, 575, 610], color="#1580c8", lw=1.2, zorder=7)  # deflected ray
hot["Scan coils"] = (AX - 40, 572)
label("Scan coils (double deflection)", (500, 572), (640, 565))

# ------------------------------------------------------------------ 8. objective lens (conical pinhole lens)
for s in (-1, 1):
    poly = [[AX + s * 150, 630], [AX + s * 150, 715], [AX + s * 26, 725], [AX + s * 18, 712],
            [AX + s * 38, 630]]
    ax.add_patch(Polygon(poly, closed=True, fc=STEEL, ec=INK, lw=1, zorder=5))
    rect(min(AX + s * 120, AX + s * 60), 645, 60, 50, COPPER, ec=COPPER_D, z=6, hatch="////")
hot["Objective lens"] = (AX - 125, 668)
label("Objective lens", (600, 668), (640, 640))

# ------------------------------------------------------------------ 9. in-lens SE detector
for s in (-1, 1):
    rect(min(AX + s * 22, AX + s * 34), 640, 12, 18, "#7bc67b", ec="#2f7d32", z=7)
hot["In-lens detectors (T1/T2/T3)"] = (AX + 28, 649)
label("In-lens detectors (T1/T2/T3)", (AX + 34, 649), (640, 690))

# ------------------------------------------------------------------ 10. BSE detector (annular diode)
for s in (-1, 1):
    rect(min(AX + s * 12, AX + s * 95), 742, 83, 9, "#4a5fd0", ec="#26338a", z=7)
hot["BSE detector"] = (AX + 70, 747)
label("BSE detector (annular diode)", (AX + 95, 747), (640, 760))

# ------------------------------------------------------------------ sample + stage
rect(395, 880, 110, 14, "#c9a23c", ec=INK, z=6)                 # specimen
rect(375, 894, 150, 16, STEEL_L, z=6)                           # stub/holder
ax.add_patch(Polygon([[340, 910], [560, 910], [590, 990], [310, 990]], closed=True, fc=STEEL, ec=INK,
                     lw=1, zorder=5))                            # stage
rect(430, 990, 40, 50, STEEL_D, z=5)
hot["Sample & stage"] = (AX - 60, 950)
label("Sample & 5-axis stage", (560, 940), (640, 930))

# ------------------------------------------------------------------ signals: SE paths to ETD, BSE paths up
for k, (cx, cy) in enumerate([(330, 820), (300, 840), (360, 800)]):
    t = np.linspace(0, 1, 30)
    x = AX + (cx - AX) * t - 25 * np.sin(np.pi * t) * (1 + k * 0.4)
    y = 880 + (cy - 880) * t - 30 * np.sin(np.pi * t)
    ax.plot(x, y, color="#2e9d4f", lw=1, ls=(0, (3, 2)), zorder=4)
for dx in (-55, 62, 80):
    ax.annotate("", xy=(AX + dx, 752), xytext=(AX, 878),
                arrowprops=dict(arrowstyle="->", color="#4a5fd0", lw=1), zorder=4)

# ------------------------------------------------------------------ 11. ETD (Faraday cage + scintillator + light pipe)
ang = np.radians(-25)
cxy = np.array([255, 815])
def rot(pts):
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return (np.array(pts) @ R.T) + cxy
ax.add_patch(Polygon(rot([[-110, -16], [10, -16], [10, 16], [-110, 16]]), closed=True, fc="#cfe8ff",
                     ec=INK, lw=1, zorder=6))                            # light pipe
ax.add_patch(Polygon(rot([[10, -20], [22, -20], [22, 20], [10, 20]]), closed=True, fc="#ffe066",
                     ec=INK, lw=1, zorder=6))                            # scintillator
grid = rot([[22, -26], [52, -26], [52, 26], [22, 26]])
ax.add_patch(Polygon(grid, closed=True, fc="none", ec="#555", lw=1.2, ls=(0, (2, 2)), zorder=6))  # cage
hot["ETD (Everhart–Thornley)"] = tuple(np.round(rot([[-40, 0]])[0]).astype(int))
label("Everhart–Thornley detector\n(cage + scintillator + PMT)", tuple(rot([[-110, 0]])[0]), (40, 700), ha="left")

# ------------------------------------------------------------------ 12. vacuum system
rect(660, 990, 80, 46, STEEL_D, z=5)                       # turbo pump
for k in range(4):
    ax.plot([668, 732], [998 + 10 * k, 1004 + 10 * k], color="#ddd", lw=1, zorder=6)
rect(232, 60, 50, 60, STEEL_D, z=5)                        # ion getter pump on gun
ax.plot([282, 300], [90, 90], color=STEEL_D, lw=6, zorder=4)
ax.text(257, 132, "ion pump", ha="center", fontsize=8, color="#555")
hot["Vacuum system"] = (700, 1013)
label("Vacuum system\n(turbo + ion pump)", (740, 1000), (762, 985), ha="left")

ax.text(AX, 18, "Scanning electron microscope — schematic (not to scale)", ha="center", fontsize=12,
        color=INK, fontweight="bold")
ax.text(160, 1068, "Beam (blue) · SE paths (green, dashed) · BSE paths (indigo)", fontsize=9, color="#555")

SCALE = 2   # render at 2x (1800 x 2160 px) so the picture and markers stay sharp on high-DPI screens
fig.savefig(os.path.join(HERE, "sem_column.png"), dpi=100 * SCALE, facecolor="white")
order = ["Electron gun", "Anode (accelerator)", "Condenser lens 1", "Condenser lens 2",
         "Beam-limiting aperture", "Stigmator", "Scan coils", "Objective lens", "In-lens detectors (T1/T2/T3)",
         "ETD (Everhart–Thornley)", "BSE detector", "Sample & stage", "Vacuum system"]
with open(os.path.join(HERE, "sem_column_hotspots.json"), "w") as f:
    json.dump({"size": [W * SCALE, H * SCALE],
               "hotspots": {k: [int(hot[k][0] * SCALE), int(hot[k][1] * SCALE)] for k in order}}, f, indent=1)
print("wrote sem_column.png and hotspots")
