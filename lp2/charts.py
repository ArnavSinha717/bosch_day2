"""Static charts for the study notes (PNG, light mode). Data tables for every chart are in docs/RESULTS.md.

    python -m lp2.charts

Palette (validated with the dataviz validator, light surface #ffffff): model #257de0 (blue), baseline #f47230
(orange, contrast 2.88:1 -> every bar carries a direct label), neutral ink for annotations.
"""
from __future__ import annotations

import json

import numpy as np

from . import common as C

IMG = C.REPO / "day2" / "docs" / "img"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def replay_chart(system: str, label: str, H: int = 120, model: str = "M5s_lgbm_US"):
    import matplotlib.pyplot as plt
    r = json.loads((C.REPORTS / f"replay_{system}_H{H}.json").read_text(encoding="utf-8"))
    d = json.loads((C.REPORTS / "demo_cases.json").read_text(encoding="utf-8"))
    case = next((c for c in d[system]["cases"] if c["kind"] == "warned" and c["incident"]["label"] == label), None)
    if case is None:
        return None
    o = case["incident"]["onset"]
    e = np.array(r["e"])
    w = (e >= o - 6 * 3600) & (e <= o + 3600)
    x = (e[w] - o) / 60
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    for name, col, lab in ((model, BLUE, "universal + semantic model (M5s)"), ("B2_novelty", ORANGE, "novelty rule (B2)")):
        p = np.array(r["prob"][name])[w]
        a = np.array(r["alarm_at_1_per_day"][name])[w].astype(bool)
        gap = np.flatnonzero(np.diff(x) > 10) + 1        # no samples during incidents / silent periods: break the line
        ax.plot(np.insert(x, gap, np.nan), np.insert(p, gap, np.nan), color=col, linewidth=2, label=lab,
                solid_capstyle="round")
        ax.scatter(x[a], p[a], s=28, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        short = "M5s" if name == model else "B2"
        ax.annotate(short, (x[-1], p[-1]), xytext=(5, 0), textcoords="offset points", color=INK, fontsize=8, va="center")
    ax.axvline(0, color=INK, linewidth=1)
    ax.axvspan(-H, 0, color="#257de0", alpha=0.06, linewidth=0)
    tr = ax.get_xaxis_transform()            # x in data units, y in axes fraction
    ax.text(3, 1.01, f"{label} incident starts", fontsize=8, color=INK, transform=tr, va="bottom")
    ax.text(-H + 3, 1.01, f"{H}-min warning window", fontsize=8, color=INK2, transform=tr, va="bottom")
    ax.set_xlim(-6 * 60, 90)
    _style(ax)
    ax.set_xlabel("minutes relative to incident start", color=INK2, fontsize=9)
    ax.set_ylabel("predicted risk (probability)", color=INK2, fontsize=9)
    ax.set_title(f"{system}: risk before a {label} incident (out-of-sample, dots = alarms at 1 false alarm/day)",
                 fontsize=10, color=INK, loc="left", pad=16)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    path = IMG / f"replay_{system}_{label}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def bytype_chart(H: str = "120", model: str = "N1_gru_stat", base: str = "B2_novelty"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for ax, system in zip(axes, C.SYSTEMS):
        bt = json.loads((C.REPORTS / f"bytype_{system}.json").read_text(encoding="utf-8"))
        rows = bt["horizons"][H]
        types = [t for t, n in sorted(bt["incidents_by_type"].items(), key=lambda kv: -kv[1]) if n >= 3]
        y = np.arange(len(types))
        h = 0.38
        for k, (name, col, lab) in enumerate(((model, BLUE, "GRU (N1)"), (base, ORANGE, "novelty rule (B2)"))):
            vals = [rows[name][t]["detected"] / rows[name][t]["incidents"] for t in types]
            bars = ax.barh(y + (k - 0.5) * (h + 0.02), vals, height=h, color=col, label=lab)
            for b, t in zip(bars, types):
                ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2,
                        f"{rows[name][t]['detected']}/{rows[name][t]['incidents']}", va="center", fontsize=7, color=INK)
        ax.set_yticks(y, types)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{system}", fontsize=10, color=INK, loc="left")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Share of incidents warned in the {H} min before they started, by type (1 false alarm/day)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = IMG / "recall_by_type.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def skill_chart():
    """Best model AP vs base rate per horizon (dot plot), both systems."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150, sharey=False)
    for ax, system in zip(axes, C.SYSTEMS):
        r = json.loads((C.REPORTS / f"pred_rolling_{system}.json").read_text(encoding="utf-8"))
        ens = C.REPORTS / f"pred_rolling_ens_{system}.json"
        e = json.loads(ens.read_text(encoding="utf-8")) if ens.exists() else {"horizons": {}}
        Hs = list(r["horizons"])
        for i, H in enumerate(Hs):
            rows = e["horizons"].get(H) or r["horizons"][H]
            base = next(iter(rows.values()))["ranking"]["base_rate"]
            best_name, best = max(rows.items(), key=lambda kv: kv[1]["ranking"]["ap"] or 0)
            bb = rows.get("B2_novelty", {}).get("ranking", {}).get("ap")
            ax.plot([i, i], [base, best["ranking"]["ap"]], color="#bbbbbb", linewidth=2)
            ax.scatter([i], [base], s=40, color="#999999", zorder=3)
            ax.scatter([i], [bb], s=40, color=ORANGE, zorder=3)
            ax.scatter([i], [best["ranking"]["ap"]], s=48, color=BLUE, zorder=3)
            ax.annotate(f"{best_name.split('_')[0]} {best['ranking']['ap']:.3f}", (i, best["ranking"]["ap"]),
                        xytext=(6, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
        ax.set_xticks(range(len(Hs)), [f"{H} min" for H in Hs])
        _style(ax)
        ax.set_title(system, fontsize=10, color=INK, loc="left")
        ax.set_ylabel("average precision", color=INK2, fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
               (("#999999", "base rate (no skill)"), (ORANGE, "novelty rule (B2)"), (BLUE, "best of all models (incl. rules)"))]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Prediction skill by horizon: best model vs no-skill line (rolling origin, out-of-sample)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = IMG / "skill_by_horizon.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    out = [skill_chart(), bytype_chart(), replay_chart("thunderbird", "CPU"), replay_chart("thunderbird", "VAPI")]
    C.log(f"charts: {[str(p) for p in out if p]}")


if __name__ == "__main__":
    main()
