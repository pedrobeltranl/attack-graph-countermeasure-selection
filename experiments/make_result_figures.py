"""
Result figures for article 2, built from the final campaign data so they match the
paper tables exactly (same loading and per-instance medians as campaign/analyze.py).

  fig_multipath.pdf   E10: optimizing the simulated multi-path risk vs the exact
                      best-path (MILP) optimum, per instance and per strategy
  fig_complexity.pdf  E1: mean gap to the certified bound vs compositional
                      complexity, AIS-GA+ against the other metaheuristics
  fig_front.pdf       E12: risk-cost front (MILP vs ILS vs AIS-GA+ front);
                      E14: AIS-GA+ front vs ILS per budget level, at equal
                      evaluations and at equal wall-clock time
  fig_lab.pdf         real-lab cube: hosts compromised vs budget, per topology
                      and attacker profile, with the no-defense baseline

Colors follow the entity across all figures (MILP blue, ILS orange, AIS-GA+ aqua,
the article-1 Hybrid AIS-GA violet, everything else gray), validated for color-vision
deficiency. AIS-GA+ is always also named in a legend or label (its aqua is below
3:1 contrast on white, so color alone is never the only cue).

    python -m experiments.make_result_figures
"""

import json
import sys
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campaign.analyze import load, organise  # noqa: E402

OUT = ROOT / "figures"
PREVIEW = None          # set by --preview DIR to also write PNGs there
CUBE = ROOT / "testbed" / "runs_cube"

# -- style --------------------------------------------------------------------
C_MILP, C_ILS, C_AIS, C_HYB = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
C_GRAY, C_NONE = "#8a8986", "#b5b4ae"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
WIDTH = 6.5             # inches, single-column text width
RNG = np.random.default_rng(0)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.edgecolor": C_GRAY, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


def boot_ci(x, n=5000, stat=np.mean):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(stat(x)), float(stat(x))
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    s = stat(x[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


# -- data ---------------------------------------------------------------------
def campaign():
    return organise(load("full"))


def per_instance(exp, methods):
    """iid -> {method: median objective over runs} (the analyze.py convention)."""
    out = {}
    for iid, node in exp.items():
        vals = {m: median(node["methods"][m]) for m in methods if node["methods"].get(m)}
        if len(vals) == len(methods):
            out[iid] = vals
    return out


# -- E10: multi-path vs best-path ----------------------------------------------
def fig_multipath(data):
    methods = ["MILP (best-path)", "Greedy+LS", "Standard GA", "ILS", "Hybrid AIS-GA+"]
    inst = per_instance(data["E10"], methods)
    milp = np.array([v["MILP (best-path)"] for v in inst.values()])
    ais = np.array([v["Hybrid AIS-GA+"] for v in inst.values()])
    n, below = len(milp), int(np.sum(ais < milp))

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) per instance: AIS-GA+ (multi-path optimized) vs the MILP best-path optimum
    lo, hi = 0.8 * min(milp.min(), ais.min()), 1.25 * max(milp.max(), ais.max())
    grid = np.array([lo, hi])
    a.plot(grid, grid, color=C_GRAY, lw=0.8, zorder=1, label="same compromise")
    a.plot(grid, 0.5 * grid, color=C_GRAY, lw=0.8, ls=(0, (4, 3)), zorder=1, label="half")
    a.scatter(milp, ais, s=16, color=C_AIS, edgecolor="white", linewidth=0.6, zorder=3,
              label="AIS-GA+ (multi-path)")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    ticks = [t for t in (0.2, 0.5, 1, 2, 5) if lo <= t <= hi]
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("compromise, best-path optimum (MILP)")
    a.set_ylabel("compromise, multi-path optimized")
    a.grid(True, which="major", axis="both", color=GRID, lw=0.5)
    a.set_title("(a) Per instance")
    a.text(0.04, 0.96, f"{below}/{n} instances below the diagonal", transform=a.transAxes,
           color=INK, fontsize=7.5, va="top")
    # the area above the diagonal is empty (every instance falls below it)
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), handletextpad=0.4, handlelength=1.8)

    # (b) reduction of compromise vs the MILP optimum, every multi-path method
    order = [("Greedy+LS", C_GRAY), ("Standard GA", C_GRAY), ("ILS", C_ILS), ("Hybrid AIS-GA+", C_AIS)]
    names = {"Hybrid AIS-GA+": "AIS-GA+", "Standard GA": "Standard GA", "Greedy+LS": "Greedy+LS", "ILS": "ILS"}
    for i, (m, col) in enumerate(order):
        red = 100 * (1 - np.array([v[m] for v in inst.values()]) / milp)
        jit = RNG.uniform(-0.17, 0.17, size=len(red))
        b.scatter(i + jit, red, s=9, color=col, alpha=0.55, edgecolor="none", zorder=2)
        mu, (cl, ch) = red.mean(), boot_ci(red)
        b.errorbar(i, mu, yerr=[[mu - cl], [ch - mu]], fmt="none", ecolor=INK, elinewidth=1.0,
                   capsize=3, zorder=4)
        b.plot([i - 0.26, i + 0.26], [mu, mu], color=INK, lw=1.6, zorder=4)
        b.text(i + 0.3, mu, f"{mu:.0f}%", color=INK, fontsize=7.5, va="center")
    b.axhline(0, color=C_GRAY, lw=0.8)
    b.set_xticks(range(len(order)))
    b.set_xticklabels([names[m] for m, _ in order])
    b.set_xlim(-0.5, len(order) - 0.3)
    b.set_ylabel("reduction vs MILP optimum (%)")
    b.set_title("(b) Reduction, per strategy")
    b.text(0.99, 0.03, "bar = mean, whiskers = 95% CI", transform=b.transAxes, color=INK2,
           fontsize=7, ha="right", va="bottom")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_multipath")
    return {"n": n, "below": below,
            "mean_red_ais": float(np.mean(100 * (1 - ais / milp)))}


# -- E1: gap to the certified bound vs complexity ------------------------------
def fig_complexity(data):
    series = [("Greedy+LS", C_GRAY, "v", (0, (1, 1.5))),
              ("Standard GA", C_GRAY, "s", (0, (4, 2))),
              ("Standard AIS", C_GRAY, "^", (0, (6, 2, 1, 2))),
              ("GA (equal evals)", C_GRAY, "D", "-"),
              ("Hybrid AIS-GA", C_HYB, "o", "-"),
              ("Hybrid AIS-GA+", C_AIS, "o", "-")]
    label = {"Hybrid AIS-GA": "Hybrid AIS-GA (previous work)", "Hybrid AIS-GA+": "AIS-GA+ (this work)",
             "GA (equal evals)": "GA, equal evaluations"}
    by_level = {}
    for iid, node in data["E1"].items():
        lb = (node.get("reference") or {}).get("lb")
        if lb is None or lb <= 1e-9:
            continue
        lv = node["meta"]["level"]
        for m, *_ in series:
            if node["methods"].get(m):
                by_level.setdefault(lv, {}).setdefault(m, []).append(
                    100 * max(0.0, (median(node["methods"][m]) - lb) / lb))
    levels = sorted(by_level)
    floor = 1e-3   # % ; a mean below this is drawn at the floor (log axis)

    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    for m, col, mk, ls in series:
        mu = np.array([np.mean(by_level[l][m]) for l in levels])
        ci = np.array([boot_ci(by_level[l][m]) for l in levels])
        mu_p = np.maximum(mu, floor)
        main = m in ("Hybrid AIS-GA+", "Hybrid AIS-GA")
        ax.plot(levels, mu_p, color=col, marker=mk, ls=ls, lw=1.8 if main else 1.1,
                ms=5 if main else 4, mfc=col if main else "white", mec=col, zorder=4 if main else 3,
                label=label.get(m, m))
        if main:
            ax.fill_between(levels, np.maximum(ci[:, 0], floor), np.maximum(ci[:, 1], floor),
                            color=col, alpha=0.12, lw=0, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(5e-3, None)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{l:g}" for l in levels])
    ax.set_xlabel("compositional complexity level (0 = simple, 1 = hardest)")
    ax.set_ylabel("mean gap to certified bound (%)")
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, columnspacing=1.4,
              handlelength=2.6)
    ax.text(0.99, 0.03, "shaded = 95% CI; log scale", transform=ax.transAxes, color=INK2,
            fontsize=7, ha="right", va="bottom")
    fig.tight_layout()
    save(fig, "fig_complexity")
    return {l: {m: float(np.mean(by_level[l][m])) for m, *_ in series} for l in levels}


# -- E12 + E14: the risk-cost front ------------------------------------------
def held_by_level(exp, method):
    out = {}
    for iid, node in exp.items():
        runs = node["runs"].get(method)
        if runs and "held" in runs[0]:
            out[iid] = np.median(np.array([r["held"] for r in runs]), axis=0)
    return out


def fig_front(data):
    levels = None
    for node in data["E12"].values():
        for runs in node["runs"].values():
            if runs and "levels" in runs[0]:
                levels = runs[0]["levels"]; break
        if levels:
            break
    pct = 100 * np.array(levels)

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.8))

    # (a) E12 front: mean held-out compromise per budget level
    for m, col, mk, lab in [("MILP (best-path)", C_MILP, "s", "MILP (best-path optimum)"),
                            ("ILS front", C_ILS, "^", "ILS per level"),
                            ("AIS-GA+ front", C_AIS, "o", "AIS-GA+ front")]:
        # means only: a CI band here would show how different the instances are,
        # not a difference between methods (that is panel b)
        h = held_by_level(data["E12"], m)
        M = np.array(list(h.values()))
        mu = M.mean(axis=0)
        a.plot(pct, mu, color=col, marker=mk, label=lab, lw=1.6, ms=4.5,
               mec="white", mew=0.6)
    a.set_xlabel("budget (% of total countermeasure cost)")
    a.set_ylabel("mean compromise (held-out)")
    a.set_title("(a) Risk-cost front")
    a.legend(loc="upper right")
    a.set_ylim(0, None)
    a.annotate("ILS and AIS-GA+\nnearly overlap here", xy=(pct[4], 0.95), xytext=(pct[3] + 1.5, 2.6),
               color=INK2, fontsize=7, arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6))

    # (b) E14: AIS-GA+ front (no clone screening) vs ILS, relative difference per level
    rel_eval, rel_time = [], []
    for iid, node in data["E14"].items():
        ra = node["runs"].get("AIS-GA+ front -screening")
        ri = node["runs"].get("ILS front")
        if not ra or not ri:
            continue
        ais = np.array(ra[0]["held"])
        ils = np.array(ri[0]["held"])
        eqt = np.array(ra[0]["companion_detail"]["ILS front (equal time)"]["held"])
        rel_eval.append(100 * (ais - ils) / ils)
        rel_time.append(100 * (ais - eqt) / eqt)
    rel_eval, rel_time = np.array(rel_eval), np.array(rel_time)
    off = 0.35
    for R, dx, lab, mfc, ls in [(rel_eval, -off, "same evaluations", C_AIS, "-"),
                                (rel_time, off, "same time", "white", (0, (4, 2)))]:
        mu = R.mean(axis=0)
        ci = np.array([boot_ci(R[:, j]) for j in range(R.shape[1])])
        b.errorbar(pct + dx, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=C_AIS, ls=ls,
                   marker="o", mfc=mfc, mec=C_AIS, ms=4.5, lw=1.4, elinewidth=0.9, capsize=2,
                   label=f"AIS-GA+ vs ILS, {lab}")
    b.axhline(0, color=C_GRAY, lw=0.8)
    b.set_xlabel("budget (% of total countermeasure cost)")
    b.set_ylabel("difference vs ILS (%), lower = better")
    b.set_title("(b) AIS-GA+ front vs ILS per level (additional instances)")
    b.legend(loc="lower left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_front")
    return {"n_e14": len(rel_eval), "mean_eval": float(rel_eval.mean()),
            "mean_time": float(rel_time.mean())}


# -- real-lab cube -------------------------------------------------------------
def fig_lab():
    topos = [("small", "8 hosts"), ("medium", "11 hosts"), ("large", "20 hosts"), ("xlarge", "42 hosts")]
    atks = [("aggressive", "o", "-"), ("standard", "s", (0, (4, 2))), ("stealthy", "^", (0, (1, 1.5)))]
    # 2x2: the 42-host lab compromises ~4x more hosts, so the y axes are not shared
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.4))
    axes = axes.ravel()
    summary = {}
    for ax, (topo, hosts) in zip(axes, topos):
        for k, (atk, mk, ls) in enumerate(atks):
            f = CUBE / topo / f"outcomes_{atk}.jsonl"
            cell = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    # small/medium/large also hold the MILP comparison runs; plot AIS-GA+ only
                    if r["method"] not in ("none", "ais"):
                        continue
                    lv = 0.0 if r["method"] == "none" else float(r["budget_frac"])
                    cell.setdefault(lv, []).append(len(r["compromised"]))
            lv = sorted(cell)
            x = 100 * np.array(lv) + (k - 1) * 0.45
            mu = np.array([np.mean(cell[v]) for v in lv])
            ci = np.array([boot_ci(cell[v]) for v in lv])
            ax.errorbar(x, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=C_AIS, ls=ls, marker=mk,
                        mfc="white" if atk != "aggressive" else C_AIS, mec=C_AIS, ms=4.5, lw=1.3,
                        elinewidth=0.9, capsize=2, label=atk)
            summary[(topo, atk)] = dict(zip(lv, mu.round(2)))
        if topo in ("large", "xlarge"):
            # the residual at 10-20% is the exposed DMZ (zero business value in the model)
            n_dmz = 5 if topo == "large" else 10
            ax.axhline(n_dmz, color=INK2, lw=0.8, ls=":", zorder=0)
            ax.text(21.5, n_dmz * 1.08, f"{n_dmz} DMZ entry hosts\n(no business value)", ha="right",
                    va="bottom", color=INK2, fontsize=6.5)
        name = "X-large" if topo == "xlarge" else topo.capitalize()
        ax.set_title(f"{name} ({hosts})", fontweight="bold")
        ax.set_ylim(-0.3, None)
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xticklabels(["None", "5%", "10%", "20%"])
        ax.set_xlim(-2, 22)
        if topo in ("large", "xlarge"):
            ax.set_xlabel("budget")
    for i in (0, 2):
        axes[i].set_ylabel("hosts compromised (mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"{l} attacker" for l in labels], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.02, "AIS-GA+ portfolio deployed in the testbed; 'None' = no defense; "
             "10 runs per cell; whiskers = 95% CI", ha="center", color=INK2, fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_lab")
    return summary


def main():
    global PREVIEW
    if "--preview" in sys.argv:
        PREVIEW = sys.argv[sys.argv.index("--preview") + 1]
    style()
    data = campaign()
    print("E10:", fig_multipath(data))
    print("E1 :", fig_complexity(data))
    print("E12/E14:", fig_front(data))
    print("lab:", fig_lab())


if __name__ == "__main__":
    main()
