"""Figures and summary tables from the experiment CSV files.

    python make_figures.py results figures

Plain matplotlib (no extra dependency). Every statistic is mean +/- 95 %
Student-t confidence interval over seeds (the unit of replication is one
independent simulation run = one seed).
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

FOCAL = "#C2410C"      # TATOSM
GREY = "#8C8C8C"
ABL = "#6B6B6B"
PAGE_W, COL_W = 7.2, 3.5

SCEN_TITLES = {
    "fixed_blackhole": "Black-hole (20 %)",
    "mixed_bh_onoff": "Black-hole 20 % + on-off 20 %",
    "mixed_collusion": "Mixed + 30 % colluding recommenders",
    "greyhole": "Grey-hole (30 %)",
}
COMPARE = ["TATOSM", "Kong TWK-means", "Subjective logic", "Beta reputation",
           "UCB bandit", "Trust threshold", "Min-cost (no trust)", "Nearest",
           "Max-CPU", "Random"]
ABLATIONS = ["TATOSM", "TATOSM w/o TWIK", "TATOSM w/o mobility",
             "TATOSM w/o credibility", "TATOSM w/o decay", "TATOSM w/o asym. penalty"]
KEY = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic",
       "Beta reputation", "UCB bandit", "Min-cost (no trust)"]
MARKERS = dict(zip(KEY, ["o", "s", "^", "D", "v", "P", "X"]))
KEY_COLORS = dict(zip(KEY, [FOCAL, "#1F4E79", "#2E7D32", "#6A1B9A", "#00838F", "#8D6E63", GREY]))


def apply_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarise(df, by, metrics):
    g = df.groupby(by)
    out = g[metrics].mean().add_suffix("_mean")
    out = out.join(g[metrics].agg(ci95).add_suffix("_ci95"))
    out["n_seeds"] = g.size()
    return out.reset_index()


# ---------------------------------------------------------------- figures
def fig_dotplot(df, metric, xlabel, methods, path, better="higher"):
    """One panel per scenario (2 x 2 grid): mean +/- CI per method, raw seeds behind."""
    scen = [s for s in SCEN_TITLES if s in df.scenario.unique()]
    nrow = 1 if len(scen) <= 2 else 2
    ncol = int(np.ceil(len(scen) / nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=(PAGE_W, 2.6 * nrow), sharey=True, squeeze=False)
    order = methods[::-1]
    for k, (ax, s) in enumerate(zip(axes.ravel(), scen)):
        d = df[df.scenario == s]
        for yi, m in enumerate(order):
            v = d.loc[d.method == m, metric].to_numpy()
            if len(v) == 0:
                continue
            c = FOCAL if m == "TATOSM" else (ABL if m.startswith("TATOSM") else GREY)
            ax.scatter(v, np.full(len(v), yi) + np.random.default_rng(yi).uniform(-0.15, 0.15, len(v)),
                       s=5, color=c, alpha=0.35, lw=0, zorder=1)
            ax.errorbar(v.mean(), yi, xerr=ci95(v), fmt="o" if m == "TATOSM" else "s",
                        ms=4.5 if m == "TATOSM" else 3.5, color=c, ecolor=c, elinewidth=1,
                        capsize=0, zorder=3)
        ax.set_title(SCEN_TITLES[s], fontsize=8)
        if k // ncol == nrow - 1:
            ax.set_xlabel(xlabel)
        ax.margins(x=0.08, y=0.04)
    for ax in axes.ravel()[len(scen):]:
        ax.set_visible(False)
    for r in range(nrow):
        a0 = axes[r, 0]
        a0.set_yticks(range(len(order)))
        a0.set_yticklabels(order)
        for t in a0.get_yticklabels():
            if t.get_text() == "TATOSM":
                t.set_color(FOCAL); t.set_fontweight("bold")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    fig.savefig(path)
    return fig


def fig_sweep(sw, metric, ylabel, path):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.7), sharey=True)
    for ax, tag, xl in zip(axes, ["sweep_malicious", "sweep_badmouth"],
                           ["Malicious service vehicles (fraction)",
                            "Dishonest recommenders (fraction)"]):
        d = sw[sw.scenario == tag]
        for m in KEY:
            dm = d[d.method == m].groupby("x")[metric]
            mu, ci = dm.mean(), dm.agg(ci95)
            ax.errorbar(mu.index, mu.values, yerr=ci.values, marker=MARKERS[m], ms=3.5,
                        lw=1.8 if m == "TATOSM" else 1.0, color=KEY_COLORS[m], capsize=0,
                        label=m, zorder=3 if m == "TATOSM" else 2)
        ax.set_xlabel(xl)
        ax.margins(0.04)
    axes[0].set_ylabel(ylabel)
    axes[0].set_title("Honest feedback", fontsize=8)
    axes[1].set_title("40 % malicious servers, colluding feedback", fontsize=8)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_scaling(sc, path):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.6))
    for m, c, mk in [("TATOSM", FOCAL, "o"), ("TATOSM w/o TWIK", GREY, "s")]:
        d = sc[sc.method == m].groupby("x")
        lab = "TWIK + exact assignment" if m == "TATOSM" else "Exact assignment, all servers"
        axes[0].errorbar(d["cand_per_rsu"].mean().index, d["cand_per_rsu"].mean(),
                         yerr=d["cand_per_rsu"].agg(ci95), marker=mk, ms=3.5, color=c, capsize=0, label=lab)
        axes[1].errorbar(d["success_rate"].mean().index, d["success_rate"].mean(),
                         yerr=d["success_rate"].agg(ci95), marker=mk, ms=3.5, color=c, capsize=0, label=lab)
    axes[0].set_xlabel("Service vehicles in the network")
    axes[0].set_ylabel("Servers in the assignment\nproblem per RSU decision")
    axes[0].set_title("TWIK shrinks the assignment problem", fontsize=8)
    axes[1].set_xlabel("Service vehicles in the network")
    axes[1].set_ylabel("Task success rate")
    axes[1].set_title("at equal success rate", fontsize=8)
    axes[0].legend(loc="upper left", fontsize=7)
    for ax in axes:
        ax.margins(0.05)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_trust_separation(df, path, scenario="mixed_collusion"):
    d = df[(df.scenario == scenario) & df.trust_honest.notna()]
    models = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic", "Beta reputation"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for i, m in enumerate(models):
        dm = d[d.method == m]
        for k, (col, mk, lab) in enumerate([("trust_honest", "o", "honest servers"),
                                            ("trust_malicious", "x", "malicious servers")]):
            v = dm[col].to_numpy()
            c = FOCAL if m == "TATOSM" else "#3A3A3A"
            ax.errorbar(i + (k - 0.5) * 0.3, v.mean(), yerr=ci95(v), fmt=mk, ms=4,
                        color=c, capsize=0, label=lab if i == 0 else None,
                        mfc=c if mk == "o" else None)
    ax.axhline(0.4, color="#6B6B6B", lw=0.8, ls=":")
    ax.text(len(models) - 0.5, 0.41, "exclusion threshold", fontsize=7, color="#6B6B6B", ha="right", va="bottom")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(["TATOSM", "w/o cred.", "Kong", "Subj. logic", "BRS"], rotation=0)
    ax.set_ylabel("Final broker trust")
    ax.set_title("Credibility keeps honest and malicious apart", fontsize=8)
    ax.legend(loc="upper right", fontsize=7)
    ax.margins(0.06)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def tables(df, outdir, name):
    metrics = ["success_rate", "malicious_failure_rate", "deadline_failure_rate",
               "unserved_rate", "avg_delay", "avg_energy", "avg_cost",
               "malicious_selection_rate", "precision", "recall"]
    metrics = [m for m in metrics if m in df.columns]
    s = summarise(df, ["scenario", "method"], metrics)
    s.to_csv(os.path.join(outdir, f"{name}_summary.csv"), index=False)
    # LaTeX: success / malicious failure / delay / energy per scenario
    lines = []
    for sc_name, d in s.groupby("scenario"):
        lines.append(f"% scenario: {sc_name}")
        lines.append("\\begin{tabular}{lcccc}\\toprule")
        lines.append("Method & Success (\\%) & Malicious failures (\\%) & Delay (s) & Energy (J)\\\\\\midrule")
        for _, r in d.sort_values("success_rate_mean", ascending=False).iterrows():
            lines.append(f"{r.method} & {100*r.success_rate_mean:.1f} $\\pm$ {100*r.success_rate_ci95:.1f} & "
                         f"{100*r.malicious_failure_rate_mean:.1f} $\\pm$ {100*r.malicious_failure_rate_ci95:.1f} & "
                         f"{r.avg_delay_mean:.3f} & {r.avg_energy_mean:.3f}\\\\")
        lines.append("\\bottomrule\\end{tabular}\n")
    open(os.path.join(outdir, f"{name}_tables.tex"), "w").write("\n".join(lines))
    return s


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    apply_style()
    main = pd.read_csv(os.path.join(res, "main.csv"))
    tables(main, out, "main")
    fig_dotplot(main, "success_rate", "Task success rate", COMPARE, os.path.join(out, "fig_success.png"))
    fig_dotplot(main, "malicious_failure_rate", "Tasks lost to malicious servers", COMPARE, os.path.join(out, "fig_malicious_failures.png"))
    fig_dotplot(main, "avg_delay", "Mean delay of successful tasks (s)", COMPARE, os.path.join(out, "fig_delay.png"))
    fig_dotplot(main, "avg_energy", "Mean energy per offloaded task (J)", COMPARE, os.path.join(out, "fig_energy.png"))
    fig_dotplot(main, "success_rate", "Task success rate", ABLATIONS, os.path.join(out, "fig_ablation.png"))
    fig_trust_separation(main, os.path.join(out, "fig_trust_separation.png"))
    if os.path.exists(os.path.join(res, "sweep.csv")):
        fig_sweep(pd.read_csv(os.path.join(res, "sweep.csv")), "success_rate", "Task success rate", os.path.join(out, "fig_robustness.png"))
    if os.path.exists(os.path.join(res, "scaling.csv")):
        fig_scaling(pd.read_csv(os.path.join(res, "scaling.csv")), os.path.join(out, "fig_scaling.png"))
    for kind in ["fcd", "ngsim"]:
        p = os.path.join(res, f"trace_{kind}.csv")
        if os.path.exists(p):
            tr = pd.read_csv(p)
            tr["scenario"] = tr.scenario.str.replace(f"{kind}_", "", regex=False)
            tables(tr, out, f"trace_{kind}")
            fig_dotplot(tr, "success_rate", "Task success rate", COMPARE, os.path.join(out, f"fig_trace_{kind}.png"))
