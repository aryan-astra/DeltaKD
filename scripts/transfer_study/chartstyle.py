"""Common typographic and uncertainty conventions for the study figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd

DEST = Path("charts")
DEST.mkdir(exist_ok=True)
INK, QUIET, RULE = "#132A3B", "#465C70", "#D8E2E8"
BLUE, TEAL, ORANGE, PLUM, MUTED = "#135BBA", "#007464", "#B54D10", "#784896", "#8295A7"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11.5, "text.color":INK,
    "axes.labelcolor":QUIET, "axes.labelpad":8, "axes.edgecolor":RULE, "axes.titlesize":13.5,
    "xtick.color":QUIET, "ytick.color":INK, "axes.spines.top": False,
    "axes.spines.right":False,"axes.spines.left":False, "xtick.major.size":0,
    "ytick.major.size":0, "svg.fonttype":"none", "svg.hashsalt":"delta-transfer-2026",
    "legend.frameon":False,"axes.grid":False,"axes.titleweight":"bold","axes.titlecolor":INK})


def sheet(tag, headline, note, size=(13.1, 7.3)):
    fig = plt.figure(figsize=size)
    fig.text(.05,.952, "DELTAKD    /    "+tag.upper(), color=BLUE, size=10.5, weight="bold")
    fig.text(.05,.884, headline, size=20.2, weight="bold")
    fig.text(.05,.834, note, size=11.3, color=QUIET)
    return fig


def axis(ax, name="", direction="x", label="", percent=False):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=RULE, linewidth=.8)
    ax.tick_params(axis="both", pad=6)
    ax.spines["bottom"].set_visible(direction=="y")
    if name:
        ax.set_title(name, loc="left", pad=13)
    target = ax.xaxis if direction=="x" else ax.yaxis
    if percent:
        target.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    if label:
        target.set_label_text(label)
    return ax


def finish(fig, tag, line, extra=None):
    fig.add_artist(plt.Line2D([.05,.95],[.112,.112],color=RULE,linewidth=.9,
                              transform=fig.transFigure))
    fig.text(.05,.070,line,size=10.3,color=QUIET)
    if extra:
        fig.text(.05,.034,extra,size=10.3,color=QUIET)
    fig.savefig(DEST/(tag+".png"), dpi=170, facecolor="white")
    fig.savefig(DEST/(tag+".svg"), metadata={"Date":None}, facecolor="white")
    plt.close(fig)


def bars(ax, y, x, lo, hi, color, label=""):
    ax.hlines(y,lo,hi,color=color,lw=2.2)
    ax.scatter([x],[y],s=65,edgecolors="white",lw=.95,c=color,zorder=3, label=label)


def point(dx):
    return f"{dx:+.2f}".replace("-", "−")
