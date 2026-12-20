"""Statistics, LaTeX tables and figures added during the revision.

Reads the CSV / NPZ files written by ``experiments.py`` and
``experiments_revision.py`` and writes the paper's revision tables and figures.

    python reproduce_revision.py --results results --out paper_out

Outputs (in ``--out``):
  paper_tables/tab_paired.tex          paired tests vs published trust models (Table V)
  paper_tables/tab_collusion_variants.tex  camouflaged / targeted collusion (Table VI)
  paper_tables/tab_most.tex            MoST trace with 95 % CIs (Table VIII)
  paper_tables/tab_reported.tex        direct trust from reported outcomes (Table IX)
  paper_tables/tab_wang.tex            baselines of the family of Wang et al. 2026 (Table X)
  paper_tables/tab_breakdown.tex       breakdown on independent validation seeds (Table XI)
  stats/*.csv                          calibration, TOST/Holm, breakdown details
  figures/fig_calibration.png, fig_noise.png, fig_sensitivity.png, fig_robustness.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402

TRUST6 = ["Kong TWK-means", "Subjective logic", "Beta reputation",
          "Global MFT [33]-style + exact assignment", "Trust-MAB [33]-style", "TATOSM w/o credibility"]
WANG = "\\cite{wang2026rsu}"


# ----------------------------------------------------------------- helpers
def ci95(x):
    return mf.ci95(x)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * ps[i])
        adj[i] = min(running, 1.0)
    return adj


def pfmt(p, nd=3):
    return "$<$0.001" if p < 0.001 else f"{p:.{nd}f}"


def cell(x):
    return f"{100 * x.mean():.1f}\\,$\\pm$\\,{100 * ci95(x):.1f}"


def paired(df, a, b, col="success_rate"):
    p = df.pivot(index="seed", columns="method", values=col)
    return p[a], p[b]


def ece(arr, bins=10):
    r = arr[:, 0]
    f = 1 - arr[:, 1]
    b = np.clip((r * bins).astype(int), 0, bins - 1)
    return sum((b == k).mean() * abs(r[b == k].mean() - f[b == k].mean()) for k in range(bins) if (b == k).any())


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


# ----------------------------------------------------------------- tables
def table_paired(R, out):
    """Table V: TATOSM minus each baseline, paired t-test, Holm over 5 baselines per scenario."""
    main = pd.read_csv(f"{R}/main.csv")
    SC = {"fixed_blackhole": "BH", "mixed_bh_onoff": "BH+OO", "mixed_collusion": "BH+OO+Coll.", "greyhole": "GH"}
    BL = ["Kong TWK-means", "Subjective logic", "Beta reputation", "UCB bandit", "Min-cost (no trust)"]
    SHOW = {"Kong TWK-means": "Kong \\emph{et al.}", "Subjective logic": "Subj. logic", "Beta reputation": "Beta rep."}
    rows = []
    for sc in SC:
        g = main[main.scenario == sc]
        recs = []
        for b in BL:
            a, c = paired(g, "TATOSM", b)
            d = 100 * (a - c)
            recs.append(dict(scenario=sc, baseline=b, diff=d.mean(), ci=ci95(d), p=stats.ttest_rel(a, c).pvalue,
                             p_wilcoxon=stats.wilcoxon(a, c).pvalue, dz=d.mean() / d.std(ddof=1)))
        for r, ph in zip(recs, holm([r["p"] for r in recs])):
            r["p_holm"] = ph
        rows += recs
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/stats/paired_tests.csv", index=False)
    L = ["\\begin{tabular}{llccc}\\toprule",
         "Scenario & Baseline & $\\Delta$ (pts) [95\\,\\% CI] & $p_{\\mathrm{Holm}}$ & $d_z$\\\\\\midrule"]
    for sc, lab in SC.items():
        for _, r in T[(T.scenario == sc) & T.baseline.isin(SHOW)].iterrows():
            L.append(f"{lab} & {SHOW[r.baseline]} & {r['diff']:+.2f} [{r['diff'] - r.ci:+.2f}, {r['diff'] + r.ci:+.2f}] "
                     f"& {pfmt(r.p_holm)} & {r.dz:+.1f}\\\\")
        L.append("\\addlinespace")
    L[-1] = "\\bottomrule\\end{tabular}"
    write(f"{out}/paper_tables/tab_paired.tex", L)


def table_collusion_variants(R, out):
    co = pd.read_csv(f"{R}/rev_collusion.csv")
    v = co[co.scenario != "sweep_badmouth"]
    order = ["full", "camouflaged_p0.5", "camouflaged_p0.25", "partial_30pct_targets"]
    meth = ["TATOSM", "TATOSM pair-credibility", "TATOSM w/o credibility", "Kong TWK-means",
            "Subjective logic", "Beta reputation", "Min-cost (no trust)"]
    name = {"Kong TWK-means": "Kong \\emph{et al.}~\\cite{kong2022reliable}", "TATOSM pair-credibility": "TATOSM, per-pair cred.",
            "TATOSM w/o credibility": "TATOSM w/o cred.", "Beta reputation": "Beta reputation~\\cite{josang2002beta}"}
    best = {s: v[v.scenario == s].groupby("method").success_rate.mean().max() for s in order}
    L = ["\\begin{tabular}{lcccc}\\toprule",
         "Method & Full & 50\\,\\% of reports & 25\\,\\% of reports & 30\\,\\% of servers\\\\\\midrule"]
    for m in meth:
        cells = []
        for s in order:
            x = v[(v.scenario == s) & (v.method == m)].success_rate
            t = cell(x)
            cells.append(f"\\textbf{{{t}}}" if abs(x.mean() - best[s]) < 1e-12 else t)
        L.append(" & ".join([name.get(m, m)] + cells) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    write(f"{out}/paper_tables/tab_collusion_variants.tex", L)


def table_most(R, out, margin=1.0):
    """Table VIII with 95 % CIs; paired tests, 90 % CIs, minimal equivalence margin and Holm (Section VII-K)."""
    tr = pd.read_csv(f"{R}/trace_fcd.csv")
    tr["sgs"] = tr.success_rate / (1 - tr.unserved_rate)
    order = ["TATOSM", "Kong TWK-means", "Subjective logic", "Beta reputation", "UCB bandit", "Trust threshold",
             "Min-cost (no trust)", "Nearest", "Max-CPU", "Random"]
    name = {"Kong TWK-means": "Kong \\emph{et al.}~\\cite{kong2022reliable}", "Beta reputation": "Beta reputation~\\cite{josang2002beta}"}
    L = ["\\begin{tabular}{lccccc}\\toprule",
         " & & \\multicolumn{2}{c}{All generated tasks} & \\multicolumn{2}{c}{Served tasks only}\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Method & Unserved & BH+OO & +Coll. & BH+OO & +Coll.\\\\\\midrule"]
    for m in order:
        a = tr[(tr.scenario == "fcd_mixed_bh_onoff") & (tr.method == m)]
        b = tr[(tr.scenario == "fcd_mixed_collusion") & (tr.method == m)]
        L.append(f"{name.get(m, m)} & {100 * a.unserved_rate.mean():.1f} & {cell(a.success_rate)} & {cell(b.success_rate)} "
                 f"& {cell(a.sgs)} & {cell(b.sgs)}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    write(f"{out}/paper_tables/tab_most.tex", L)
    rows = []
    for sc in ["fcd_mixed_bh_onoff", "fcd_mixed_collusion"]:
        g = tr[tr.scenario == sc]
        recs = []
        for bl in ["Kong TWK-means", "Subjective logic", "Beta reputation"]:
            a, c = paired(g, "TATOSM", bl)
            d = 100 * (a - c)
            n = len(d)
            se = d.std(ddof=1) / np.sqrt(n)
            t90 = stats.t.ppf(0.95, n - 1)
            lo, hi = d.mean() - t90 * se, d.mean() + t90 * se
            recs.append(dict(scenario=sc, baseline=bl, diff_pts=d.mean(), ci90_lo=lo, ci90_hi=hi,
                             p=stats.ttest_rel(a, c).pvalue, delta_min=max(abs(lo), abs(hi)),
                             equivalent_at_margin=(lo > -margin) and (hi < margin)))
        for r, ph in zip(recs, holm([r["p"] for r in recs])):
            r["p_holm"] = ph
        rows += recs
    pd.DataFrame(rows).to_csv(f"{out}/stats/most_tost_holm.csv", index=False)


def table_reported(R, out):
    rd = pd.read_csv(f"{R}/rev_reported_direct.csv")
    rd[["variant", "direct"]] = rd.scenario.str.split("|", expand=True)
    g = rd[rd.variant == "full"]
    meth = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic", "Beta reputation"]
    name = {"Kong TWK-means": "Kong \\emph{et al.}~\\cite{kong2022reliable}", "TATOSM w/o credibility": "TATOSM w/o cred.",
            "Beta reputation": "Beta reputation~\\cite{josang2002beta}"}
    L = ["\\begin{tabular}{lcccc}\\toprule",
         " & \\multicolumn{2}{c}{All tasks} & \\multicolumn{2}{c}{Honest requesters' tasks}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "Method & True $D$ & Reported $D$ & True $D$ & Reported $D$\\\\\\midrule"]
    for m in meth:
        c = [cell(g[(g.method == m) & (g.direct == d)][col])
             for col in ["success_rate", "success_honest_req"] for d in ["true", "reported"]]
        L.append(" & ".join([name.get(m, m)] + c) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    write(f"{out}/paper_tables/tab_reported.tex", L)


def table_wang(R, out):
    W = pd.read_csv(f"{R}/rev_wang_main.csv")
    SC = [("fixed_blackhole", "BH"), ("mixed_bh_onoff", "BH+OO"), ("greyhole", "GH"), ("mixed_collusion", "BH+OO+Coll."),
          ("full|reported", "+Coll., reported $D$"), ("camouflaged_p0.5", "+Coll., lies 50\\,\\%"),
          ("camouflaged_p0.25", "+Coll., lies 25\\,\\%"), ("partial_30pct_targets", "+Coll., 30\\,\\% targets")]
    L = ["\\begin{tabular}{lccccc}\\toprule",
         "Scenario & TATOSM & Trust-MAB & Global MFT & $\\Delta$ vs MAB & $\\Delta$ vs MFT\\\\",
         f" & & ({WANG}-style) & + exact assign. & (pts, $p$) & (pts, $p$)\\\\\\midrule"]
    for sc, lab in SC:
        p = W[W.scenario == sc].pivot(index="seed", columns="method", values="success_rate")
        a, b, c = p["TATOSM"], p["Trust-MAB [33]-style"], p["Global MFT [33]-style + exact assignment"]
        L.append(f"{lab} & {cell(a)} & {cell(b)} & {cell(c)} & {100 * (a - b).mean():+.1f} ({pfmt(stats.ttest_rel(a, b).pvalue)}) "
                 f"& {100 * (a - c).mean():+.2f} ({pfmt(stats.ttest_rel(a, c).pvalue)})\\\\")
    L.append("\\bottomrule\\end{tabular}")
    write(f"{out}/paper_tables/tab_wang.tex", L)


def _crossover(P, grid, idx):
    diffs = np.array([min((P[x]["TATOSM"].iloc[idx] - P[x][b].iloc[idx]).mean() for b in TRUST6) for x in grid])
    for k in range(1, len(grid)):
        if grid[k] >= 0.2 and diffs[k - 1] > 0 and diffs[k] <= 0:
            return grid[k - 1] + (grid[k] - grid[k - 1]) * diffs[k - 1] / (diffs[k - 1] - diffs[k])
    return np.nan


def table_breakdown(R, out, n_boot=2000):
    """Table XI: reference model chosen on seeds 0-9, tested on independent seeds 10-19."""
    D = pd.read_csv(f"{R}/rev_sweep10_badmouth.csv")
    V = pd.read_csv(f"{R}/rev_sweep10_badmouth_seeds10.csv")
    grid = sorted(D.x.unique())
    rows = []
    for x in grid:
        pdisc = D[D.x == x].pivot(index="seed", columns="method", values="success_rate")
        pval = V[V.x == x].pivot(index="seed", columns="method", values="success_rate")
        ref = pdisc[TRUST6].mean().idxmax()
        d = pval["TATOSM"] - pval[ref]
        ps = {b: stats.ttest_rel(pval["TATOSM"], pval[b]).pvalue for b in TRUST6}
        dif = {b: (pval["TATOSM"] - pval[b]).mean() for b in TRUST6}
        iut = all(dif[b] > 0 and ps[b] < 0.05 for b in TRUST6)          # intersection-union test
        ph = dict(zip(TRUST6, holm([ps[b] for b in TRUST6])))
        nworse = sum(1 for b in TRUST6 if dif[b] < 0 and ph[b] < 0.05)
        rows.append(dict(x=x, tatosm=pval["TATOSM"].mean(), reference=ref, reference_mean=pval[ref].mean(),
                         diff_pts=100 * d.mean(), ci_pts=100 * ci95(d), p=stats.ttest_rel(pval["TATOSM"], pval[ref]).pvalue,
                         better_than_all=iut, worse_than_n=nworse))
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/stats/breakdown_validation.csv", index=False)
    rng = np.random.default_rng(2)
    with open(f"{out}/stats/breakdown_crossover.txt", "w") as fh:
        for label, df in [("validation seeds 10-19", V), ("all 20 seeds", pd.concat([D, V]))]:
            P = {x: df[df.x == x].pivot(index="seed", columns="method", values="success_rate") for x in grid}
            n = len(P[grid[0]])
            x0 = _crossover(P, grid, np.arange(n))
            bs = np.array([_crossover(P, grid, rng.integers(0, n, n)) for _ in range(n_boot)])
            fh.write(f"{label}: crossover {x0:.3f}, 95% percentile bootstrap {np.nanpercentile(bs, 2.5):.3f}-"
                     f"{np.nanpercentile(bs, 97.5):.3f}\n")
    nm = {"Global MFT [33]-style + exact assignment": f"Global MFT ({WANG}-style)", "Kong TWK-means": "Kong \\emph{et al.}"}
    L = ["\\begin{tabular}{cccccc}\\toprule",
         "Colluders & TATOSM & Reference model & Its success & $\\Delta$ (pts) & Better than \\\\",
         " & & (chosen on seeds 0--9) & & $\\pm$ 95\\,\\% CI half-width & all six models\\\\\\midrule"]
    for _, r in T.iterrows():
        mark = "yes" if r.better_than_all else (f"worse than {int(r.worse_than_n)}" if r.worse_than_n else "no")
        L.append(f"{100 * r.x:.0f}\\,\\% & {100 * r.tatosm:.1f} & {nm.get(r.reference, r.reference)} & {100 * r.reference_mean:.1f} "
                 f"& {r.diff_pts:+.1f}\\,$\\pm$\\,{r.ci_pts:.1f} & {mark}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    write(f"{out}/paper_tables/tab_breakdown.tex", L)


def calibration_stats(R, out, n_boot=300):
    cal = np.load(f"{R}/rev_calibration10.npz")
    M = ["TATOSM", "Kong TWK-means", "Subjective logic", "Beta reputation"]
    rng = np.random.default_rng(0)
    rows = []
    for sc in ["mixed_bh_onoff", "mixed_collusion"]:
        per = {m: [cal[f"{sc}|{m}|{s}"] for s in range(10)] for m in M}
        seed_ece = {m: [ece(a) for a in per[m]] for m in M}
        for m in M:
            pooled = ece(np.concatenate(per[m]))
            boots = [ece(np.concatenate([per[m][i] for i in rng.integers(0, 10, 10)])) for _ in range(n_boot)]
            rows.append(dict(scenario=sc, method=m, ece_pooled=pooled, lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                             ece_seed_mean=np.mean(seed_ece[m]),
                             p_vs_tatosm=(np.nan if m == "TATOSM" else stats.ttest_rel(seed_ece[m], seed_ece["TATOSM"]).pvalue),
                             spearman=np.mean([stats.spearmanr(a[:, 0], 1 - a[:, 1]).correlation for a in per[m]])))
    S = pd.DataFrame(rows)
    S.to_csv(f"{out}/stats/calibration10_summary.csv", index=False)
    return cal, S


# ----------------------------------------------------------------- figures
def figures(R, out, cal, S):
    mf.apply_style()
    os.makedirs(f"{out}/figures", exist_ok=True)
    col = {"TATOSM": mf.FOCAL, "Kong TWK-means": "#2E7D32", "Subjective logic": "#6A1B9A", "Beta reputation": "#00838F"}
    mk = {"TATOSM": "o", "Kong TWK-means": "^", "Subjective logic": "D", "Beta reputation": "v"}
    lbl = {"Kong TWK-means": "Kong et al."}
    S = S.set_index(["scenario", "method"])

    # calibration (Fig. 5)
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, ls="--", zorder=0)
    for m in col:
        a = np.concatenate([cal[f"mixed_collusion|{m}|{s}"] for s in range(10)])
        r, f = a[:, 0], 1 - a[:, 1]
        b = np.clip((r * 10).astype(int), 0, 9)
        ks = [k for k in range(10) if (b == k).sum() >= 200]
        e = S.loc[("mixed_collusion", m)]
        ax.plot([r[b == k].mean() for k in ks], [f[b == k].mean() for k in ks], marker=mk[m], ms=3.5, color=col[m],
                lw=1.6 if m == "TATOSM" else 1.0, label=f"{lbl.get(m, m)}: ECE {e.ece_pooled:.3f} [{e.lo:.3f}, {e.hi:.3f}]")
    ax.set_xlabel("Predicted risk $1-\\Gamma$")
    ax.set_ylabel("Observed failure share")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/fig_calibration.png")
    plt.close(fig)

    # mobility-report noise (Fig. 9)
    nz = pd.read_csv(f"{R}/rev_noise.csv")
    nm = ["TATOSM", "TATOSM w/o TWIK", "TATOSM w/o mobility", "Kong TWK-means", "Min-cost (no trust)", "Nearest"]
    nc = {"TATOSM": mf.FOCAL, "TATOSM w/o TWIK": "#B08968", "TATOSM w/o mobility": "#7F7F7F", "Kong TWK-means": "#2E7D32",
          "Min-cost (no trust)": mf.GREY, "Nearest": "#4F4F4F"}
    nmk = {"TATOSM": "o", "TATOSM w/o TWIK": "s", "TATOSM w/o mobility": "D", "Kong TWK-means": "^", "Min-cost (no trust)": "X", "Nearest": "v"}
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    for m in nm:
        g = nz[nz.method == m].groupby("x").success_rate
        ax.errorbar(g.mean().index, g.mean().values, yerr=g.agg(ci95).values, marker=nmk[m], ms=3.5, color=nc[m],
                    lw=1.8 if m == "TATOSM" else 1.0, capsize=0, label=lbl.get(m, m))
    ax.set_xlabel("Position error std (m); velocity error = x/10 m/s")
    ax.set_ylabel("Task success rate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=7, ncol=2)
    ax.margins(0.05)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/fig_noise.png")
    plt.close(fig)

    # sensitivity (Fig. 7)
    se = pd.read_csv(f"{R}/rev_sensitivity.csv")
    short = {"cred_kappa": "Credibility $\\beta$", "rho_fail": "Failure wt. $\\rho$", "beta_decay": "Decay $\\lambda$",
             "alpha_theta": "Midpoint $n_0$", "trust_threshold": "Threshold $\\Gamma_{\\mathrm{th}}$", "w_fail": "Risk wt. $w_F$"}
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 3.0), sharey=True)
    for ax, p in zip(axes.ravel(), short):
        g = se[se.param == p].groupby("x").success_rate
        ax.errorbar(g.mean().index, g.mean().values, yerr=g.agg(ci95).values, marker="o", ms=2.5, color=mf.FOCAL, capsize=0, lw=1)
        ax.set_xlabel(short[p], fontsize=7)
        ax.margins(0.1)
        if p == "cred_kappa":
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 4, 16])
            ax.set_xticklabels(["1", "4", "16"])
            ax.minorticks_off()
    for a in axes[:, 0]:
        a.set_ylabel("Success rate")
    fig.tight_layout(w_pad=0.3, h_pad=0.6)
    fig.savefig(f"{out}/figures/fig_sensitivity.png")
    plt.close(fig)

    # robustness / breakdown (Fig. 6), seeds 0-9
    sw = pd.concat([pd.read_csv(f"{R}/rev_sweep10_badmouth.csv"), pd.read_csv(f"{R}/rev_sweep10_malicious.csv")], ignore_index=True)
    show = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic", "Beta reputation",
            "Global MFT [33]-style + exact assignment", "Trust-MAB [33]-style", "Min-cost (no trust)"]
    cols = dict(mf.KEY_COLORS)
    cols.update({"Global MFT [33]-style + exact assignment": "#B8860B", "Trust-MAB [33]-style": "#C71585"})
    mks = dict(mf.MARKERS)
    mks.update({"Global MFT [33]-style + exact assignment": "<", "Trust-MAB [33]-style": ">"})
    lab = {"Kong TWK-means": "Kong et al.", "Global MFT [33]-style + exact assignment": "Global MFT ([33]-style) + exact assign.",
           "Trust-MAB [33]-style": "Trust-MAB ([33]-style)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, tag, xl, ttl in zip(axes, ["sweep_malicious", "sweep_badmouth"],
                                ["Share of malicious servers", "Share of colluding recommenders"],
                                ["Honest feedback", "40 % malicious servers, colluding feedback"]):
        d = sw[sw.scenario == tag]
        for m in show:
            g = d[d.method == m].groupby("x").success_rate
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.agg(ci95).values, marker=mks[m], ms=3.2,
                        lw=1.8 if m == "TATOSM" else 0.9, color=cols[m], capsize=0, label=lab.get(m, m),
                        zorder=3 if m == "TATOSM" else 2)
        ax.set_xlabel(xl)
        ax.set_title(ttl, fontsize=8)
        ax.margins(0.04)
    axes[0].set_ylabel("Task success rate")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/fig_robustness.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/stats", exist_ok=True)
    table_paired(a.results, a.out)
    table_collusion_variants(a.results, a.out)
    table_most(a.results, a.out)
    table_reported(a.results, a.out)
    table_wang(a.results, a.out)
    table_breakdown(a.results, a.out)
    cal, S = calibration_stats(a.results, a.out)
    figures(a.results, a.out, cal, S)
    print("written to", a.out)


if __name__ == "__main__":
    main()
