"""Success and failure of every trial over the position error, like figure 4 of the FORGE paper.

First run benchmark.py with --save DIR/NAME.csv for each task (names: see TASKS), then:
    python scripts/plot_circles.py DIR OUTPUT_WITHOUT_ENDING
"""
import csv, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
D, out = sys.argv[1], sys.argv[2]
INK, SUB, BG, GOOD, BAD = "#16181d", "#5c6370", "#ffffff", "#0a7a5a", "#d1242f"
TASKS = (("peg", "Peg insertion", "8 mm peg"), ("gear", "Gear meshing", "medium gear"), ("nut", "Nut threading", "M16"),
         ("ring", "Gearbox: ring", "over three bolts"), ("small_gear", "Gearbox: small gear", "teeth in the ring"), ("center_gear", "Gearbox: large gear", "between three gears"))
LEVELS = (("low", 0, 1), ("medium", 1, 2.5), ("high", 2.5, 5))
cmap = LinearSegmentedColormap.from_list("s", ["#ffffff", "#dbe8f8", "#a9c9ee"]); norm = Normalize(0.5, 1.0)
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "svg.fonttype": "path"})
fig, axes = plt.subplots(2, 3, figsize=(12, 9.6), facecolor=BG)
fig.subplots_adjust(left=.02, right=.98, top=.83, bottom=.12, wspace=.02, hspace=.22)
for ax, (key, name, sub) in zip(axes.flat, TASKS):
    rows = list(csv.DictReader(open(f"{D}/{key}.csv")))
    ok = np.array([int(r["success"]) for r in rows], bool); xy = np.array([[float(r["error_x_mm"]), float(r["error_y_mm"])] for r in rows]); lev = np.array([r["level"] for r in rows])
    ax.set_aspect("equal"); ax.set_xlim(-5.6, 7.0); ax.set_ylim(-5.4, 5.4); ax.axis("off")
    for lab, a, b in reversed(LEVELS):
        rate = ok[lev == lab].mean(); ax.add_patch(plt.Circle((0, 0), b, fc=cmap(norm(max(rate, .5))), ec="#7d8797", lw=1, zorder=1))
    ax.scatter(*xy[ok].T, s=26, c=GOOD, ec="white", lw=.7, zorder=3)
    ax.scatter(*xy[~ok].T, s=46, c=BAD, marker="X", ec="white", lw=.7, zorder=4)
    for (lab, a, b), y in zip(reversed(LEVELS), (3.6, 2.2, .8)):
        m = lev == lab
        ax.plot([np.sqrt(b * b - y * y), 5.35], [y, y], c="#7d8797", lw=.8, zorder=5)
        ax.text(5.5, y, f"{100*ok[m].mean():.0f}%", fontsize=13, weight="bold", va="center", zorder=6)
    ax.text(0, 6.35, name, ha="center", fontsize=14, weight="bold", clip_on=False)
    ax.text(0, 5.6, f"{sub}  ·  {ok.sum()} of {len(ok)} trials", ha="center", fontsize=10.5, color=SUB, clip_on=False)
fig.text(.03, .955, "Success over position error, per trial", fontsize=19, weight="bold")
fig.text(.03, .922, "How far the robot's estimate of the goal was off sideways when each trial started. Percentages: success in each ring.", fontsize=11.5, color=SUB)
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=7, c=GOOD, label="Success"), Line2D([], [], marker="X", ls="", ms=9, c=BAD, label="Failure")], loc="lower left", bbox_to_anchor=(.025, .035), ncol=2, frameon=False, fontsize=12)
fig.text(.27, .057, "Rings, by total error in 3D:  0 to 1 mm,  1 to 2.5 mm,  2.5 to 5 mm.", fontsize=11, color=SUB)
fig.text(.27, .032, "Height error is not drawn, so a dot can lie inside a smaller ring.  Simulation.", fontsize=11, color=SUB)
cax = fig.add_axes([.80, .058, .16, .018]); cax.imshow(np.linspace(.5, 1, 128)[None], aspect="auto", cmap=cmap, norm=norm, extent=(50, 100, 0, 1)); cax.set_yticks([]); cax.set_xticks([50, 75, 100], ["≤50%", "75%", "100%"], fontsize=9.5, color=SUB); cax.tick_params(length=0)
cax.set_title("Ring shade: success", fontsize=10, color=SUB, loc="left", pad=4)
for s in cax.spines.values(): s.set_color("#c3c8d0")
fig.savefig(out + ".png", dpi=170); fig.savefig(out + ".svg")
