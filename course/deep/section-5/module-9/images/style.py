"""Shared look for every graph in the course. Run any graph file from inside this folder."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, INK, GREY, PALE = "#2F5BD3", "#D55E00", "#1B8A5A", "#1A1A1A", "#6B7280", "#E8F1FD"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "svg.fonttype": "path", "svg.hashsalt": "course"})
def save(fig, name):
    fig.savefig(name, bbox_inches="tight", facecolor="white", metadata={"Date": None}); plt.close(fig)
