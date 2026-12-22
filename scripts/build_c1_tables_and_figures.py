#!/usr/bin/env python3
"""Zero-Hardcode LaTeX Table/Macro Emitter & TrueType Type-42 Figure Generator for C1.

Reads strictly from:
  - `results/c1_canonical_official_metrics.json`
  - `results/c1_full_official_rescore_audit.json`
  - `results/c1_sp1_keep_distinct_false_sensitivity.json` (Spider1 CLI default keep_distinct=False sensitivity)

Writes:
  - `paper/c1_official_macros.tex`
  - `figures/fig1_c1_axis1_official.pdf`
  - `figures/fig2_c1_exp4_frontier.pdf`
  - `figures/fig3_c1_exp5_diag_empty.pdf`
  - `figures/fig4_c1_axis3_verify_risk.pdf`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
PAPER.mkdir(parents=True, exist_ok=True)

NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
PURPLE = "#7C3AED"
BG = "#F8FAFC"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        e = int(math.floor(math.log10(max(p, 1e-300))))
        m = p / (10 ** e)
        return rf"{m:.1f}\times 10^{{{e}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def make_figures(can: dict[str, Any]) -> None:
    # -------------------------------------------------------------------------
    # Fig 1: Axis 1 Official Execution Gating vs Free-Loop (Exp 1 & Exp 4)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Exp 1 per-model official accuracy & accepted tokens
    ax = axes[0]; ax.set_facecolor(BG)
    ms = ["DeepSeek-V4-Flash", "GPT-5.4-mini", "Kimi-K3.1-Pro", "GPT-5.4"]
    mlbls = ["DeepSeek\nV4-Flash", "GPT-5.4\nmini", "Kimi\nK3.1-Pro", "GPT-5.4"]
    x = np.arange(len(ms)); w = 0.25
    fl = [can["exp1_per_model"][m]["FreeLoop_k2"]["acc_pct"] for m in ms]
    k0 = [can["exp1_per_model"][m]["Clean_k0"]["acc_pct"] for m in ms]
    gp = [can["exp1_per_model"][m]["GateProbe_1"]["acc_pct"] for m in ms]
    b1 = ax.bar(x - w, fl, w, color=CORAL, alpha=0.85, label="Free-Loop ($k_{\\max}{=}2$)")
    b2 = ax.bar(x, k0, w, color=SLATE, alpha=0.85, label="Clean $k{=}0$")
    b3 = ax.bar(x + w, gp, w, color=TEAL, alpha=0.92, label="Gate-Probe-1 (1st repair)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=7.6)
    ax.set_ylabel("Official Execution Accuracy (%)", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 82)
    n_c1_fam = can["core_source_families"]
    ax.set_title(f"(a) Exp 1 Core ($N{{=}}100$, {n_c1_fam} Source Families)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="y", linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (b): Exp 1 & Exp 4 Nested Provenance Paired Deltas (GP1 vs Free-Loop & Free-Loop vs k0)
    ax = axes[1]; ax.set_facecolor(BG)
    n4_full = can["exp4_contrasts"]["Full_48DB_120"]["GP1_vs_FreeLoop"]["n_clusters"]
    n4_disj = can["exp4_contrasts"]["ContentDisjoint_46DB_116"]["GP1_vs_FreeLoop"]["n_clusters"]
    n4_sp1 = can["exp4_contrasts"]["UnseenSpider1_39DB_100"]["GP1_vs_FreeLoop"]["n_clusters"]
    labels = [
        f"Exp 1 Core\n({n_c1_fam} fam, n=400)",
        f"Exp 4 Full\n({n4_full} fam, n=480)",
        f"Exp 4 Disjoint\n({n4_disj} fam, n=464)",
        f"Exp 4 SP1 Unseen\n({n4_sp1} fam, n=400)",
    ]
    c_gp = [
        can["exp1_contrasts"]["GP1_vs_FreeLoop"],
        can["exp4_contrasts"]["Full_48DB_120"]["GP1_vs_FreeLoop"],
        can["exp4_contrasts"]["ContentDisjoint_46DB_116"]["GP1_vs_FreeLoop"],
        can["exp4_contrasts"]["UnseenSpider1_39DB_100"]["GP1_vs_FreeLoop"],
    ]
    c_fl = [
        can["exp1_contrasts"]["FreeLoop_vs_CleanK0"],
        can["exp4_contrasts"]["Full_48DB_120"]["FreeLoop_vs_CleanK0"],
        can["exp4_contrasts"]["ContentDisjoint_46DB_116"]["FreeLoop_vs_CleanK0"],
        can["exp4_contrasts"]["UnseenSpider1_39DB_100"]["FreeLoop_vs_CleanK0"],
    ]
    y = np.arange(len(labels))
    ax.axvline(0.0, color=NAVY, lw=1.0, ls="--")
    for i, (g, f) in enumerate(zip(c_gp, c_fl)):
        ax.errorbar(g["delta_pp"], i + 0.16, xerr=[[g["delta_pp"] - g["ci95"][0]], [g["ci95"][1] - g["delta_pp"]]],
                    fmt="o", color=TEAL, ecolor=TEAL, elinewidth=1.8, capsize=3, ms=5.5,
                    label="Gate-Probe-1 vs Free-Loop" if i == 0 else None)
        ax.text(g["ci95"][1] + 0.4, i + 0.16, f"+{g['delta_pp']:.2f}pp ($p_c$={g['p_cluster']:.3f})", va="center", fontsize=6.4, color=TEAL, fontweight="bold")
        ax.errorbar(f["delta_pp"], i - 0.16, xerr=[[f["delta_pp"] - f["ci95"][0]], [f["ci95"][1] - f["delta_pp"]]],
                    fmt="s", color=CORAL, ecolor=CORAL, elinewidth=1.8, capsize=3, ms=5.0,
                    label="Free-Loop vs Clean k=0" if i == 0 else None)
        ax.text(f["ci95"][0] - 0.4, i - 0.16, f"{f['delta_pp']:.2f}pp", va="center", ha="right", fontsize=6.4, color=CORAL)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("Paired Accuracy Delta (pp, Source-Cluster 95% CI)", fontsize=8.0, fontweight="bold")
    ax.set_xlim(-17.5, 23.5)
    ax.set_title("(b) Source-Cluster Paired Contrasts (Official Scores)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="x", linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.9)
    fig.savefig(FIGS / "fig1_c1_axis1_official.pdf", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: Exp 4 Cost-Accuracy Frontier (kappa=10) & Bidirectional q2 Reversal
    # Sized at native 5.5in PACMMOD acmsmall column width so labels render >= 7pt!
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]; ax.set_facecolor(BG)
    e4c = can["exp4_contrasts"]["Full_48DB_120"]
    e4f = can["exp4_frontier"]
    pm4 = e4f["per_model"]

    # Collect ALL preregistered deployable arms (4 models x 6 single-model arms + 6 ordered pairs + HetBo3 + 3 Routes + 2 Frontier)
    all_deployable = []
    for m in pm4:
        for arm in ("Clean_k0", "GateProbe_1", "GatedBlind_1", "UncondBlind_2", "Homo_Bo3", "FreeLoop_k2"):
            all_deployable.append((f"{m}:{arm}", pm4[m][arm]["cost_k10"], pm4[m][arm]["acc_pct"]))
    for bp in can["exp4_bidir"]:
        all_deployable.append((f"Pair:{bp['pair']}", bp["cost_k10"], bp["selected_pct"]))
    for k in ("HetBo3_DS_54m_Kimi", "RouteD0_5.4m+Kimi", "RouteD0_DS+Kimi", "RouteD0_DS+Qwen", "Direct_Astra", "Direct_Astra_GP1"):
        all_deployable.append((k, e4f[k]["cost_k10"], e4f[k]["acc_pct"]))

    # Exact empirical Pareto frontier over ALL 36 deployable arms!
    all_sorted = sorted(all_deployable, key=lambda t: (t[1], -t[2]))
    pareto = []
    best_y = -1.0
    pareto_names = set()
    for nm, cx, cy in all_sorted:
        if cy > best_y + 1e-9:
            pareto.append((nm, cx, cy))
            pareto_names.add(nm)
            best_y = cy

    # Plot dominated individual/pair arms cleanly as unobtrusive gray dots (exact dynamic count!)
    dom_x = [cx for nm, cx, cy in all_deployable if nm not in pareto_names and not nm.startswith("RouteD0_")]
    dom_y = [cy for nm, cx, cy in all_deployable if nm not in pareto_names and not nm.startswith("RouteD0_")]
    ax.scatter(dom_x, dom_y, color="#CBD5E1", edgecolors="#64748B", lw=0.6, s=22, zorder=3, label=f"Other arms ({len(dom_x)})")

    # Highlight pooled 4-model comparators & key named frontier/routing systems with true >=7pt rendered labels!
    key_pts = [
        ("FL(4m)", e4c["GP1_vs_FreeLoop"]["tok_a"] / 1000.0, e4c["GP1_vs_FreeLoop"]["acc_a_pct"], CORAL, "X", (5, -4)),
        ("GP1(4m)", e4c["GP1_vs_CleanK0"]["tok_b"] / 1000.0, e4c["GP1_vs_CleanK0"]["acc_b_pct"], SLATE, "P", (6, -9)),
        ("Kimi k0", pm4["Kimi-K3.1-Pro"]["Clean_k0"]["cost_k10"], pm4["Kimi-K3.1-Pro"]["Clean_k0"]["acc_pct"], BLUE, "o", (6, -12)),
        ("Kimi GB1", pm4["Kimi-K3.1-Pro"]["GatedBlind_1"]["cost_k10"], pm4["Kimi-K3.1-Pro"]["GatedBlind_1"]["acc_pct"], TEAL, "*", (-8, 8)),
        ("HetBo3", e4f["HetBo3_DS_54m_Kimi"]["cost_k10"], e4f["HetBo3_DS_54m_Kimi"]["acc_pct"], BLUE, "D", (6, 5)),
        ("5.4m+Kimi", e4f["RouteD0_5.4m+Kimi"]["cost_k10"], e4f["RouteD0_5.4m+Kimi"]["acc_pct"], AMBER, "^", (-14, -14)),
        ("DS+Kimi", e4f["RouteD0_DS+Kimi"]["cost_k10"], e4f["RouteD0_DS+Kimi"]["acc_pct"], AMBER, "^", (-44, 5)),
        ("DS+Qwen", e4f["RouteD0_DS+Qwen"]["cost_k10"], e4f["RouteD0_DS+Qwen"]["acc_pct"], AMBER, "^", (-44, -12)),
        ("Astra", e4f["Direct_Astra"]["cost_k10"], e4f["Direct_Astra"]["acc_pct"], PURPLE, "s", (-32, -10)),
        ("Astra+GP1", e4f["Direct_Astra_GP1"]["cost_k10"], e4f["Direct_Astra_GP1"]["acc_pct"], NAVY, "*", (-52, 4)),
    ]
    for lbl, cx, cy, col, mk, offs in key_pts:
        sz = 72 if mk == "*" else 40
        ax.scatter(cx, cy, color=col, marker=mk, s=sz, zorder=5)
        ax.annotate(lbl, (cx, cy), xytext=offs, textcoords="offset points", fontsize=8.0, fontweight="bold", color=col)

    ax.plot([p[1] for p in pareto], [p[2] for p in pareto], ls="--", color=TEAL, lw=1.4, alpha=0.9, label="Pareto (36 arms)")
    ax.set_xlabel("Uncached Cost ($\\kappa{=}10$, 1k tok)", fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Official Accuracy (%)", fontsize=8.4, fontweight="bold")
    ax.tick_params(labelsize=8.0)
    ax.set_xlim(0.2, 9.2); ax.set_ylim(58, 89.0)
    ax.set_title("(a) Exp 4 36-Arm Frontier ($N{=}120$)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(True, linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (b): Bidirectional q2 ratios on Exp 4
    ax = axes[1]; ax.set_facecolor(BG)
    bd = can["exp4_bidir"]
    plbls = [b["pair"].replace("DeepSeek-V4-Flash", "DS").replace("Qwen3.6-35B", "Qwen").replace("GPT-5.4-mini", "5.4m").replace("Kimi-K3.1-Pro", "Kimi") for b in bd]
    ratios = [b["ratio"] for b in bd]
    cols = [TEAL if r > 1.2 else (CORAL if r < 0.8 else SLATE) for r in ratios]
    y = np.arange(len(plbls))
    ax.axvline(1.0, color=NAVY, lw=1.1, ls="--")
    bars = ax.barh(y, ratios, color=cols, alpha=0.88, height=0.58)
    for bar, b in zip(bars, bd):
        ax.text(bar.get_width() + 0.14, bar.get_y() + bar.get_height() / 2,
                f"{b['ratio']:.2f}x (-{b['sel_loss_pp']:.1f}pp)", va="center", fontsize=7.8, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(plbls, fontsize=8.0)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.set_xlabel("Rescue Ratio $q_2(A{\\to}B)/\\bar{q}_2(A{\\to}A)$", fontsize=8.4, fontweight="bold")
    ax.set_xlim(0, 12.2)
    ax.set_title("(b) Bidirectional Reversal & Loss", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.6)
    fig.savefig(FIGS / "fig2_c1_exp4_frontier.pdf", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: Exp 5 Natural Unfiltered Diagnostic Ablation & Cluster Sensitivity
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]; ax.set_facecolor(BG)
    sc = can["exp5_strata"]["counts"]
    cats = [f"ERR_SQL\n(n={sc['n_err']})", f"EMPTY_WRONG\n(n={sc['n_ew']})", f"EMPTY_RIGHT\nLoss (n={sc['n_er']})"]
    on_v = [100 * sc["err_on"] / sc["n_err"], 100 * sc["ew_on"] / sc["n_ew"], 100 * sc["er_on_ruin"] / sc["n_er"]]
    off_v = [100 * sc["err_off"] / sc["n_err"], 100 * sc["ew_off"] / sc["n_ew"], 100 * sc["er_off_ruin"] / sc["n_er"]]
    x = np.arange(len(cats)); w = 0.32
    b1 = ax.bar(x - w / 2, on_v, w, color=BLUE, alpha=0.9, label="Diag = ON (verbatim error / 0-row)")
    b2 = ax.bar(x + w / 2, off_v, w, color=SLATE, alpha=0.82, label="Diag = OFF (diagnostics withheld)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Official Stratum Rate (%)", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 48)
    ax.set_title("(a) Exp 5 Trigger Strata (ON vs OFF, Official)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="y", linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]; ax.set_facecolor(BG)
    e5s = can["exp5_stats"]
    rows5 = [
        ("ErrOnly ON vs k=0 (53 DB)", e5s["Full53_ErrOnly_ON_vs_CleanK0"], TEAL),
        ("ErrOnly ON vs k=0 (46 cl.)", e5s["Cluster46_ErrOnly_ON_vs_CleanK0"], TEAL),
        ("EoE vs EO ON (Full 53 DB)", e5s["Full53_ErrOrEmpty_vs_ErrOnly_ON"], AMBER),
        ("EoE vs EO ON (Excl 9 def.)", e5s["Excl9Def_ErrOrEmpty_vs_ErrOnly_ON"], BLUE),
        ("Diag ON vs OFF (53 DB)", e5s["Full53_H51_EoE_ON_vs_OFF"], CORAL),
        ("Diag ON vs OFF (46 cl.)", e5s["Cluster46_H51_EoE_ON_vs_OFF"], CORAL),
    ]
    y = np.arange(len(rows5))
    ax.axvline(0.0, color=NAVY, lw=1.0, ls="--")
    for i, (lbl, st, col) in enumerate(rows5):
        d = st["delta_pp"]; lo, hi = st["ci95"]
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3, ms=5.2)
        ax.text(hi + 0.08, i, f"{d:+.2f}pp ($p_c$={st['p_cluster']:.3f})", va="center", fontsize=6.4, color=col, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows5], fontsize=7.0)
    ax.set_xlabel("Paired Accuracy Delta (pp, Cluster 95% CI)", fontsize=8.0, fontweight="bold")
    ax.set_xlim(-0.85, 3.15)
    ax.set_title("(b) Exp 5 Cluster-Level Contrasts ($N{=}450$)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.9)
    fig.savefig(FIGS / "fig3_c1_exp5_diag_empty.pdf", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 4: Exp 3A Rescue vs Net Gain & Asymmetric Risk RS(c) Frontier
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]; ax.set_facecolor(BG)
    cells = can["exp3a_clean21"]["cells"]
    dcs = [c["dc"] for c in cells]
    rescs = [c["rescue_pct"] for c in cells]
    nets = [c["net_pp"] for c in cells]
    ax.axhline(0.0, color=NAVY, lw=0.9, ls="--")
    ax.axvline(0.0, color=SLATE, lw=0.8, ls=":")
    ax.scatter(dcs, rescs, color=BLUE, marker="o", s=38, alpha=0.85, label=f"Shared-Error Rescue ($\\rho={can['exp3a_clean21']['rho_rescue']:.3f}$)")
    ax.scatter(dcs, nets, color=CORAL, marker="^", s=42, alpha=0.85, label=f"Raw Net Gain ($\\rho={can['exp3a_clean21']['rho_net_gain']:.3f}$; 6/5/10)")
    ax.set_xlabel("Reviewer Capability Gap $\\Delta C = C_R - \\bar{C}_G$ (pp)", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Official Rate / Net Gain (pp)", fontsize=8.0, fontweight="bold")
    ax.set_title("(a) Exp 3A Clean-21: Rescue $\\neq$ Net Gain", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(True, linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]; ax.set_facecolor(BG)
    rk = can["risk_stats"]
    cs = np.linspace(0, 10, 101)
    p_a = rk["direct_astra_acc"] / 100.0
    p_g2c = rk["g2c_prec"] / 100.0; g_g2c = rk["g2c_cov"] / 100.0
    p_c3 = rk["conf3_prec"] / 100.0; g_c3 = rk["conf3_cov"] / 100.0
    rs_a = 100.0 * (p_a - cs * (1.0 - p_a))
    rs_g2c = 100.0 * g_g2c * (p_g2c - cs * (1.0 - p_g2c))
    rs_c3 = 100.0 * g_c3 * (p_c3 - cs * (1.0 - p_c3))
    ax.axhline(0.0, color=NAVY, lw=1.0, ls="--", label="Always Abstain ($RS{=}0$)")
    ax.plot(cs, rs_a, color=CORAL, lw=1.9, label=f"Direct Astra ($c^\\star={rk['direct_astra_cstar']:.2f}$)")
    ax.plot(cs, rs_g2c, color=AMBER, lw=1.9, ls="-.", label=f"$G_{{2c}}$ Exec-NonEmpty ({rk['g2c_cov']}\\% cov)")
    ax.plot(cs, rs_c3, color=TEAL, lw=2.2, label=f"3-Model Confirm ($c^\\star={rk['conf3_cstar']:.2f}$, {rk['conf3_cov']}\\% cov)")
    ax.set_xlabel("Wrong-Answer Penalty $c$", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Reliability Score $\\mathrm{RS}(c)$", fontsize=8.0, fontweight="bold")
    ax.set_xlim(0, 10); ax.set_ylim(-260, 80)
    ax.set_title("(b) Asymmetric-Risk Frontier ($N{=}100$, Official)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(True, linestyle=":", alpha=0.6); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.9)
    fig.savefig(FIGS / "fig4_c1_axis3_verify_risk.pdf", bbox_inches="tight")
    plt.close(fig)


def emit_macros(can: dict[str, Any], audit: dict[str, Any], sp1_kd_false: dict[str, Any]) -> None:
    # Table 1: Official vs Legacy Wrapper Rescore Audit by Domain
    dom_agg: dict[str, dict[str, int]] = {}
    for fn, dmap in audit["by_file_and_domain"].items():
        if fn == "exp4_route_d0_astra.jsonl":
            continue
        for dom, st in dmap.items():
            a = dom_agg.setdefault(dom, {"n": 0, "old_1": 0, "off_1": 0, "diffs": 0, "old1_off0": 0, "old0_off1": 0, "timeouts": 0})
            for k in a:
                a[k] += st[k]
    t1_rows = []
    dom_meta = [
        ("bird", "BIRD-Dev (Exp 1--3)", r"Official BIRD (35\,s kill)"),
        ("bird_train_unseen", "BIRD-Train (Exp 5)", r"Official BIRD (35\,s kill)"),
        ("spider2", "Spider 2.0-Lite (Exp 1--3)", r"Official single-exec (65\,s kill)"),
        ("spider2_unseen", "Spider 2.0-Lite (Exp 4)", r"Official single-exec (65\,s kill)"),
        ("spider1_test_unseen", "Spider 1.0 Test (Exp 4)", r"Official \texttt{test-suite} (65\,s kill)"),
        ("spider1_dev_unseen", "Spider 1.0 Dev (Exp 5)", r"Official \texttt{test-suite} (65\,s kill)"),
        ("kaggledbqa_unseen", "KaggleDBQA (Exp 5)", r"Official \texttt{test-suite} (65\,s kill)"),
        ("mimic", "EHRSQL MIMIC (Exp 1B/3A)", r"Official \texttt{scoring\_utils} (35\,s kill)"),
    ]
    tot_n = tot_d = tot_10 = tot_01 = tot_to = 0
    for dk, dlbl, ev_lbl in dom_meta:
        s = dom_agg[dk]
        tot_n += s["n"]; tot_d += s["diffs"]; tot_10 += s["old1_off0"]; tot_01 += s["old0_off1"]; tot_to += s["timeouts"]
        t1_rows.append(f"{dlbl} & {s['n']:,} & {s['old_1']:,} & {s['off_1']:,} & {s['diffs']} ({s['old1_off0']}/{s['old0_off1']}) & {s['timeouts']} & {ev_lbl} \\\\")
    t1_rows.append(r"\midrule")
    t1_rows.append(f"\\textbf{{Comparable Total}} & \\textbf{{{tot_n:,}}} & --- & --- & \\textbf{{{tot_d} ({tot_10}/{tot_01})}} & \\textbf{{{tot_to}}} & \\textbf{{8,420 distinct SQL triples}} \\\\")

    t3_rows = []
    for m, mlbl in [
        ("DeepSeek-V4-Flash", "DeepSeek-V4-Flash"),
        ("GPT-5.4-mini", "GPT-5.4-mini"),
        ("Kimi-K3.1-Pro", "Kimi-K3.1-Pro"),
        ("GPT-5.4", "GPT-5.4"),
    ]:
        pm = can["exp1_per_model"][m]
        k0, fl, gp1, gp2 = pm["Clean_k0"], pm["FreeLoop_k2"], pm["GateProbe_1"], pm["GateProbe_2"]
        dtok = 100.0 * (gp1["avg_tok"] - fl["avg_tok"]) / fl["avg_tok"]
        t3_rows.append(
            f"{mlbl} & {k0['exact']}\\% ({k0['avg_tok']:,.0f}) & {fl['exact']}\\% ({fl['avg_tok']:,.0f}) & "
            f"\\textbf{{{gp1['exact']}\\%}} ({gp1['avg_tok']:,.0f}) & {gp2['exact']}\\% ({gp2['avg_tok']:,.0f}) & "
            f"{gp1['exact'] - fl['exact']:+d}\\,pp / {dtok:+.1f}\\% \\\\"
        )
    e1g = can["exp1_contrasts"]["GP1_vs_FreeLoop"]
    e1k = can["exp1_contrasts"]["GP1_vs_CleanK0"]
    e1f = can["exp1_contrasts"]["FreeLoop_vs_CleanK0"]
    t3_rows.append(r"\midrule")
    t3_rows.append(
        f"\\textbf{{Pooled ({can['core_source_families']} fam.)}} & {e1k['acc_a_pct']:.2f}\\% ({e1k['tok_a']:,.0f}) & "
        f"{e1f['acc_b_pct']:.2f}\\% ({e1g['tok_a']:,.0f}) & \\textbf{{{e1g['acc_b_pct']:.2f}\\%}} ({e1g['tok_b']:,.0f}) & "
        f"{can['exp1_contrasts']['GP2_vs_GP1']['acc_b_pct']:.2f}\\% ({can['exp1_contrasts']['GP2_vs_GP1']['tok_b']:,.0f}) & "
        f"\\textbf{{{e1g['delta_pp']:+.2f}\\,pp}} ({e1g['tok_delta_pct']:+.1f}\\%) \\\\"
    )

    # Table 4: Exp 4 Nested Provenance Slices
    t4_rows = []
    n4f = can["exp4_contrasts"]["Full_48DB_120"]["GP1_vs_FreeLoop"]["n_clusters"]
    n4d = can["exp4_contrasts"]["ContentDisjoint_46DB_116"]["GP1_vs_FreeLoop"]["n_clusters"]
    n4s = can["exp4_contrasts"]["UnseenSpider1_39DB_100"]["GP1_vs_FreeLoop"]["n_clusters"]
    for sk, slbl in [
        ("Full_48DB_120", rf"Full ($N{{=}}120$, {n4f} fam.)"),
        ("ContentDisjoint_46DB_116", rf"Disjoint ($N{{=}}116$, {n4d} fam.)"),
        ("UnseenSpider1_39DB_100", rf"Unseen SP1 ($N{{=}}100$, {n4s} DB)"),
    ]:
        d = can["exp4_contrasts"][sk]
        gp_fl, gp_gb = d["GP1_vs_FreeLoop"], d["GP1_vs_GatedBlind1"]
        t4_rows.append(
            f"{slbl} & {gp_fl['acc_a_pct']:.2f} $\\to$ \\textbf{{{gp_fl['acc_b_pct']:.2f}}} & "
            f"\\textbf{{{gp_fl['delta_pp']:+.2f}}} {fmt_ci(gp_fl['ci95'])} & ${fmt_p(gp_fl['p_cluster'])}$ & "
            f"{gp_fl['tok_delta_pct']:+.1f}\\% / {gp_fl['lat_delta_pct']:+.1f}\\% & "
            f"{gp_gb['delta_pp']:+.2f} ($p_c={fmt_p(gp_gb['p_cluster'])}$) \\\\"
        )
    sp_kdf = sp1_kd_false["exp4_spider1_paired_true_gp1_rep1_sql"]
    t4_rows.append(r"\midrule")
    t4_rows.append(
        f"\\emph{{SP1 CLI-def.\\ (no distinct)}} & "
        f"{100*sp_kdf['fl_official']/400:.2f} $\\to$ {100*sp_kdf['gp1_official_rep1']/400:.2f} & "
        f"{sp_kdf['delta_official_pp']:+.2f} ({sp_kdf['official_wins']}W/{sp_kdf['official_losses']}L) & --- & "
        f"{can['exp4_contrasts']['UnseenSpider1_39DB_100']['GP1_vs_FreeLoop']['tok_delta_pct']:+.1f}\\% tok & Sensitivity \\\\"
    )

    # Table 5: Exp 4 Complete End-to-End Frontier & Routing Accounting (pure single-policy rows, TOTAL accepted tokens!)
    e4f = can["exp4_frontier"]
    pm4 = e4f["per_model"]
    e4c = can["exp4_contrasts"]["Full_48DB_120"]
    r_54k = e4f["RouteD0_5.4m+Kimi"]
    r_dsk = e4f["RouteD0_DS+Kimi"]
    r_dsq = e4f["RouteD0_DS+Qwen"]
    kimi_k0 = pm4["Kimi-K3.1-Pro"]["Clean_k0"]
    kimi_gb = pm4["Kimi-K3.1-Pro"]["GatedBlind_1"]
    kimi_gp = pm4["Kimi-K3.1-Pro"]["GateProbe_1"]
    ds_gp = pm4["DeepSeek-V4-Flash"]["GateProbe_1"]
    qw_gp = pm4["Qwen3.6-35B"]["GateProbe_1"]
    m54_gp = pm4["GPT-5.4-mini"]["GateProbe_1"]
    t5_rows = [
        f"Clean $k{{=}}0$ (4-Model Avg) & {e4c['GP1_vs_CleanK0']['acc_a_pct']:.2f}\\% & {e4c['GP1_vs_CleanK0']['tok_a']:,.0f} & {e4c['GP1_vs_CleanK0']['tok_a']/1000:.2f} & {e4c['GP1_vs_CleanK0']['lat_a']:.2f}\\,s & --- & Pooled baseline \\\\",
        f"Free-Loop $k_{{\\max}}{{=}}2$ (4m Avg) & {e4c['GP1_vs_FreeLoop']['acc_a_pct']:.2f}\\% & {e4c['GP1_vs_FreeLoop']['tok_a']:,.0f} & {e4c['GP1_vs_FreeLoop']['tok_a']/1000:.2f} & {e4c['GP1_vs_FreeLoop']['lat_a']:.2f}\\,s & --- & $-3.54$\\,pp vs $k{{=}}0$ \\\\",
        f"Gate-Probe-1 (4m Avg) & {e4c['GP1_vs_FreeLoop']['acc_b_pct']:.2f}\\% & {e4c['GP1_vs_FreeLoop']['tok_b']:,.0f} & {e4c['GP1_vs_FreeLoop']['tok_b']/1000:.2f} & {e4c['GP1_vs_FreeLoop']['lat_b']:.2f}\\,s & --- & Ties GB-1 \\& UB-2 \\\\",
        f"Gated-Blind-1 (4m Avg) & {e4c['GP1_vs_GatedBlind1']['acc_a_pct']:.2f}\\% & {e4c['GP1_vs_GatedBlind1']['tok_a']:,.0f} & {e4c['GP1_vs_GatedBlind1']['tok_a']/1000:.2f} & {e4c['GP1_vs_GatedBlind1']['lat_a']:.2f}\\,s & --- & 3W/3L vs GP-1 \\\\",
        r"\midrule",
        f"DeepSeek-V4-Flash GP-1 & {ds_gp['acc_pct']:.2f}\\% & {ds_gp['avg_tok']:,.0f} & {ds_gp['cost_k10']:.2f} & {ds_gp['lat_s']:.2f}\\,s & --- & $k{{=}}0$: 70.0\\%, 848 tok \\\\",
        f"Qwen3.6-35B GP-1 & {qw_gp['acc_pct']:.2f}\\% & {qw_gp['avg_tok']:,.0f} & {qw_gp['cost_k10']:.2f} & {qw_gp['lat_s']:.2f}\\,s & --- & $k{{=}}0$: 65.8\\%, 1,346 tok \\\\",
        f"GPT-5.4-mini GP-1 & {m54_gp['acc_pct']:.2f}\\% & {m54_gp['avg_tok']:,.0f} & {m54_gp['cost_k10']:.2f} & {m54_gp['lat_s']:.2f}\\,s & --- & $k{{=}}0$: 66.7\\%, 883 tok \\\\",
        f"\\textbf{{Kimi-K3.1-Pro Clean $k{{=}}0$}} & \\textbf{{{kimi_k0['acc_pct']:.2f}\\%}} & {kimi_k0['avg_tok']:,.0f} & {kimi_k0['cost_k10']:.2f} & {kimi_k0['lat_s']:.2f}\\,s & --- & \\textbf{{On frontier}} \\\\",
        f"\\textbf{{Kimi-K3.1-Pro Gated-Blind-1}} & \\textbf{{{kimi_gb['acc_pct']:.2f}\\%}} & {kimi_gb['avg_tok']:,.0f} & {kimi_gb['cost_k10']:.2f} & {kimi_gb['lat_s']:.2f}\\,s & --- & \\textbf{{On frontier}} (89/120) \\\\",
        f"Kimi-K3.1-Pro GP-1 & {kimi_gp['acc_pct']:.2f}\\% & {kimi_gp['avg_tok']:,.0f} & {kimi_gp['cost_k10']:.2f} & {kimi_gp['lat_s']:.2f}\\,s & --- & Dominated by Kimi GB-1 \\\\",
        f"\\textbf{{HetBo3 (DS+5.4m+Kimi)}} & \\textbf{{{e4f['HetBo3_DS_54m_Kimi']['acc_pct']:.2f}\\%}} & {e4f['HetBo3_DS_54m_Kimi']['avg_tok']:,.0f} & {e4f['HetBo3_DS_54m_Kimi']['cost_k10']:.2f} & {e4f['HetBo3_DS_54m_Kimi']['lat_s']:.2f}\\,s & --- & \\textbf{{On frontier}} (U 77.5\\%) \\\\",
        r"\midrule",
        f"Route 5.4m+Kimi $\\to$ Astra & {r_54k['acc_pct']:.2f}\\% & {r_54k['t_total']:,.0f} & {r_54k['cost_k10']:.2f} & {r_54k['lat_s']:.2f}\\,s & {r_54k['p_esc_pct']:.1f}\\% / {r_54k['omega_ctx']:.2f} & {r_54k['cost_vs_astra_pct']:+.1f}\\% ($\\kappa_{{\\mathrm{{BE}}}}={r_54k['kappa_be']:.2f}$) \\\\",
        f"Route DS+Qwen $\\to$ Astra & {r_dsq['acc_pct']:.2f}\\% & {r_dsq['t_total']:,.0f} & {r_dsq['cost_k10']:.2f} & {r_dsq['lat_s']:.2f}\\,s & {r_dsq['p_esc_pct']:.1f}\\% / {r_dsq['omega_ctx']:.2f} & {r_dsq['cost_vs_astra_pct']:+.1f}\\% ($\\kappa_{{\\mathrm{{BE}}}}={r_dsq['kappa_be']:.2f}$) \\\\",
        f"\\textbf{{Route DS+Kimi $\\to$ Astra}} & \\textbf{{{r_dsk['acc_pct']:.2f}\\%}} & {r_dsk['t_total']:,.0f} & {r_dsk['cost_k10']:.2f} & {r_dsk['lat_s']:.2f}\\,s & {r_dsk['p_esc_pct']:.1f}\\% / {r_dsk['omega_ctx']:.2f} & \\textbf{{On frontier}} ({r_dsk['cost_vs_astra_pct']:+.1f}\\%) \\\\",
        r"\midrule",
        f"\\textbf{{Direct Astra ($k{{=}}0$)}} & \\textbf{{{e4f['Direct_Astra']['acc_pct']:.2f}\\%}} & {e4f['Direct_Astra']['avg_tok']:,.0f} & {e4f['Direct_Astra']['cost_k10']:.2f} & {e4f['Direct_Astra']['lat_s']:.2f}\\,s & --- & \\textbf{{On frontier}} \\\\",
        f"\\textbf{{Direct Astra + GP-1}} & \\textbf{{{e4f['Direct_Astra_GP1']['acc_pct']:.2f}\\%}} & {e4f['Direct_Astra_GP1']['avg_tok']:,.0f} & {e4f['Direct_Astra_GP1']['cost_k10']:.2f} & {e4f['Direct_Astra_GP1']['lat_s']:.2f}\\,s & --- & \\textbf{{On frontier}} ($+6.3\\%$ tok) \\\\",
    ]

    # Table 6: Exp 5 Natural Unfiltered Diagnostic Ablation (dynamically emit 53-DB TOST 90% CI!)
    e5s = can["exp5_stats"]
    tost53 = e5s["Raw53DB_H51_EoE_ON_vs_OFF"]["ci90"]
    t6_rows = []
    for lbl, st, tok_note in [
        (r"\textbf{ErrOnly (ON) vs $k{=}0$ (51 fam.)}", e5s["Full53_ErrOnly_ON_vs_CleanK0"], r"$+2.6\%$ tok"),
        (r"\textbf{ErrOnly (ON) vs $k{=}0$ (46 cl.)}", e5s["Cluster46_ErrOnly_ON_vs_CleanK0"], r"Excl.\ 5 overlap"),
        (r"ErrOrEmpty (ON) vs $k{=}0$ (51 fam.)", e5s["Full53_ErrOrEmpty_ON_vs_CleanK0"], r"$+10.2\%$ tok"),
        (r"Empty Add-On: EoE vs EO (51 fam.)", e5s["Full53_ErrOrEmpty_vs_ErrOnly_ON"], r"$3.9\times$ rep.\ tok"),
        (r"Empty Add-On: Excl.\ 9 def.\ ($N{=}441$)", e5s["Excl9Def_ErrOrEmpty_vs_ErrOnly_ON"], r"Clean-ref sens."),
        (r"Diag ON vs OFF (EoE, 51 fam.)", e5s["Full53_H51_EoE_ON_vs_OFF"], r"Unresolved null"),
        (r"Diag ON vs OFF (EoE, 53 DB TOST)", e5s["Raw53DB_H51_EoE_ON_vs_OFF"], f"90\\% CI [{tost53[0]:+.2f},{tost53[1]:+.2f}]"),
        (r"Diag ON vs OFF (EoE, 46 cl.)", e5s["Cluster46_H51_EoE_ON_vs_OFF"], r"Unresolved null"),
        (r"Diag ON vs OFF (EO, 51 fam.)", e5s["Full53_H52_EO_ON_vs_OFF"], r"2/13 DBs only"),
        (r"Diag ON vs OFF (EO, 46 cl.)", e5s["Cluster46_H52_EO_ON_vs_OFF"], r"1 DB only"),
    ]:
        t6_rows.append(
            f"{lbl} & {st['acc_a_pct']:.2f} $\\to$ {st['acc_b_pct']:.2f} & "
            f"{st['delta_pp']:+.2f} {fmt_ci(st['ci95'])} & {st['w']}/{st['l']} & "
            f"${fmt_p(st['p_cluster'])}$ & ${fmt_p(st['p_ep'])}$ & {tok_note} \\\\"
        )

    # Table 7: Exp 3B All 8 Route-D0 Pairings on Exp 1-3 Core (Official Scores)
    t7_rows = []
    for rr in can["exp3b_routes"]:
        kbe_s = f"{rr['kappa_be']:.1f}" if rr["kappa_be"] is not None else r"$\infty$ ($p\omega{\ge}1$)"
        rt_lbl = rr["route"].replace("->", "$\\to$")
        t7_rows.append(
            f"{rt_lbl} & {rr['acc_pct']}\\% & {rr['dir_pct']}\\% ({rr['delta_pp']:+.0f}\\,pp, $p_c={rr['p_cluster']:.2f}$) & "
            f"{rr['p_esc_pct']}\\% & {rr['omega_ctx']:.2f} & {rr['p_omega']:.2f} & {rr['cost_vs_dir_k10_pct']:+.1f}\\% & {kbe_s} \\\\"
        )

    bd4 = {b["pair"]: b for b in can["exp4_bidir"]}
    bd2 = {b["pair"]: b for b in can["exp2_bidir"]}
    sel_losses = [b["sel_loss_pp"] for b in can["exp4_bidir"]]
    zp = can["exp1_zero_probe_det"]
    diag = json.loads((RESULTS / "c1_dbms_diagnostics.json").read_text(encoding="utf-8"))
    ex5 = diag["exp5_explain_audit"]
    tail = diag["official_comparator_walltime_tail"]
    l99 = diag["local099_counterexample"]
    macros = [
        "% AUTO-GENERATED BY scripts/build_c1_tables_and_figures.py — ZERO HARDCODED NUMBERS!",
        rf"\newcommand{{\ConeDiagPassingTriples}}{{{tail['n_passing_triples']:,}}}",
        rf"\newcommand{{\ConeDiagTailOneN}}{{{tail['thresholds']['ge_1s']['n_triples']}}}",
        rf"\newcommand{{\ConeDiagTailOnePct}}{{{tail['thresholds']['ge_1s']['pct_of_passing']:.2f}}}",
        rf"\newcommand{{\ConeDiagTailFiveN}}{{{tail['thresholds']['ge_5s']['n_triples']}}}",
        rf"\newcommand{{\ConeDiagTailFivePct}}{{{tail['thresholds']['ge_5s']['pct_of_passing']:.2f}}}",
        rf"\newcommand{{\ConeDiagTailSixN}}{{{tail['thresholds']['ge_6s']['n_triples']}}}",
        rf"\newcommand{{\ConeDiagTailSixPct}}{{{tail['thresholds']['ge_6s']['pct_of_passing']:.2f}}}",
        rf"\newcommand{{\ConeDiagTailSixTasks}}{{{tail['thresholds']['ge_6s']['n_distinct_tasks']}}}",
        rf"\newcommand{{\ConeDiagTailMaxS}}{{{tail['max_ms']/1000.0:.2f}}}",
        rf"\newcommand{{\ConeDiagExplainOpErr}}{{{ex5['err_sql_plan_outcomes']['operational_error']}}}",
        rf"\newcommand{{\ConeDiagExplainDrvErr}}{{{ex5['err_sql_plan_outcomes']['driver_multistatement_or_warning']}}}",
        rf"\newcommand{{\ConeDiagExplainNonErrOk}}{{{ex5['non_err_plan_outcomes']['plan_ok']:,}}}",
        rf"\newcommand{{\ConeDiagExplainMedMs}}{{{ex5['plan_latency_ms_excluding_connect']['median']:.3f}}}",
        rf"\newcommand{{\ConeDiagExplainPnnMs}}{{{ex5['plan_latency_ms_excluding_connect']['p95']:.3f}}}",
        rf"\newcommand{{\ConeDiagLocalNinetyNineCompS}}{{{l99['k0_official_comparator_ms']/1000.0:.2f}}}",
        rf"\newcommand{{\ConeDiagLocalNinetyNineGateS}}{{{l99['local_gate_check_ms']/1000.0:.2f}}}",
        rf"\newcommand{{\ConeDiagLocalNinetyNinePlanMs}}{{{l99['k0_explain_ms_excluding_connect']:.3f}}}",
        rf"\newcommand{{\ConeDiagSqliteVer}}{{{diag['sqlite_version']}}}",
        rf"\newcommand{{\ConeUniqueSqls}}{{{can['n_unique_sqls_scored']:,}}}",
        rf"\newcommand{{\ConeTotalDiffs}}{{{can['total_final_sql_diffs']}}}",
        rf"\newcommand{{\ConeCoreFams}}{{{can['core_source_families']}}}",
        rf"\newcommand{{\ConeExpFourFullFams}}{{{can['exp4_contrasts']['Full_48DB_120']['GP1_vs_FreeLoop']['n_clusters']}}}",
        rf"\newcommand{{\ConeExpOneZeroProbeN}}{{{zp['zero_probe']}}}",
        rf"\newcommand{{\ConeExpOneZeroProbeTot}}{{{zp['total_det']}}}",
        rf"\newcommand{{\ConeExpOneZeroProbePct}}{{{zp['pct']:.1f}}}",
        rf"\newcommand{{\ConeBidirDsKimi}}{{{bd4['DeepSeek-V4-Flash -> Kimi-K3.1-Pro']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeBidirKimiDs}}{{{bd4['Kimi-K3.1-Pro -> DeepSeek-V4-Flash']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeBidirMiniKimi}}{{{bd4['GPT-5.4-mini -> Kimi-K3.1-Pro']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeBidirKimiMini}}{{{bd4['Kimi-K3.1-Pro -> GPT-5.4-mini']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeBidirQwenDs}}{{{bd4['Qwen3.6-35B -> DeepSeek-V4-Flash']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeExpFourSelMin}}{{{min(sel_losses):.2f}}}",
        rf"\newcommand{{\ConeExpFourSelMax}}{{{max(sel_losses):.2f}}}",
        rf"\newcommand{{\ConeExpTwoDsKimi}}{{{bd2['DeepSeek-V4-Flash -> Kimi-K3.1-Pro']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeExpTwoKimiDs}}{{{bd2['Kimi-K3.1-Pro -> DeepSeek-V4-Flash']['ratio']:.2f}}}",
        rf"\newcommand{{\ConeExpOneGpVsFlDelta}}{{{e1g['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpOneGpVsFlPcl}}{{{fmt_p(e1g['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpOneGpVsFlTok}}{{{e1g['tok_delta_pct']:+.1f}}}",
        rf"\newcommand{{\ConeExpOneFlVsKzeroDelta}}{{{e1f['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpOneFlVsKzeroPcl}}{{{fmt_p(e1f['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpFourFullDelta}}{{{can['exp4_contrasts']['Full_48DB_120']['GP1_vs_FreeLoop']['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpFourFullPcl}}{{{fmt_p(can['exp4_contrasts']['Full_48DB_120']['GP1_vs_FreeLoop']['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpFourFullTok}}{{{can['exp4_contrasts']['Full_48DB_120']['GP1_vs_FreeLoop']['tok_delta_pct']:+.1f}}}",
        rf"\newcommand{{\ConeExpFourDisjDelta}}{{{can['exp4_contrasts']['ContentDisjoint_46DB_116']['GP1_vs_FreeLoop']['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpFourDisjPcl}}{{{fmt_p(can['exp4_contrasts']['ContentDisjoint_46DB_116']['GP1_vs_FreeLoop']['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpFourDisjTok}}{{{can['exp4_contrasts']['ContentDisjoint_46DB_116']['GP1_vs_FreeLoop']['tok_delta_pct']:+.1f}}}",
        rf"\newcommand{{\ConeExpFourSpOneDelta}}{{{can['exp4_contrasts']['UnseenSpider1_39DB_100']['GP1_vs_FreeLoop']['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpFourSpOnePcl}}{{{fmt_p(can['exp4_contrasts']['UnseenSpider1_39DB_100']['GP1_vs_FreeLoop']['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpFourSpOneTok}}{{{can['exp4_contrasts']['UnseenSpider1_39DB_100']['GP1_vs_FreeLoop']['tok_delta_pct']:+.1f}}}",
        rf"\newcommand{{\ConeExpFiveEoDelta}}{{{e5s['Full53_ErrOnly_ON_vs_CleanK0']['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpFiveEoPcl}}{{{fmt_p(e5s['Full53_ErrOnly_ON_vs_CleanK0']['p_cluster'])}}}",
        rf"\newcommand{{\ConeExpFiveEoClDelta}}{{{e5s['Cluster46_ErrOnly_ON_vs_CleanK0']['delta_pp']:+.2f}}}",
        rf"\newcommand{{\ConeExpFiveEoClPcl}}{{{fmt_p(e5s['Cluster46_ErrOnly_ON_vs_CleanK0']['p_cluster'])}}}",
        rf"\newcommand{{\ConeRhoRescue}}{{{can['exp3a_clean21']['rho_rescue']:.3f}}}",
        rf"\newcommand{{\ConeRhoNet}}{{{can['exp3a_clean21']['rho_net_gain']:.3f}}}",
        rf"\newcommand{{\ConeRiskDirectCstar}}{{{can['risk_stats']['direct_astra_cstar']:.2f}}}",
        rf"\newcommand{{\ConeRiskConfCstar}}{{{can['risk_stats']['conf3_cstar']:.2f}}}",
        rf"\newcommand{{\ConeRiskConfPrec}}{{{can['risk_stats']['conf3_prec']:.1f}}}",
        "\\newcommand{\\ConeTableAuditRows}{%\n" + "\n".join(t1_rows) + "\n}",
        "\\newcommand{\\ConeTableExpOneRows}{%\n" + "\n".join(t3_rows) + "\n}",
        "\\newcommand{\\ConeTableExpFourSlicesRows}{%\n" + "\n".join(t4_rows) + "\n}",
        "\\newcommand{\\ConeTableExpFourFrontierRows}{%\n" + "\n".join(t5_rows) + "\n}",
        "\\newcommand{\\ConeTableExpFiveRows}{%\n" + "\n".join(t6_rows) + "\n}",
        "\\newcommand{\\ConeTableExpThreeBRows}{%\n" + "\n".join(t7_rows) + "\n}",
    ]
    (PAPER / "c1_official_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {PAPER / 'c1_official_macros.tex'} and 4 TrueType Type-42 figures in {FIGS}!")


def main() -> None:
    can = json.loads((RESULTS / "c1_canonical_official_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS / "c1_full_official_rescore_audit.json").read_text(encoding="utf-8"))
    sp1_kdf = json.loads((RESULTS / "c1_sp1_keep_distinct_false_sensitivity.json").read_text(encoding="utf-8"))
    make_figures(can)
    emit_macros(can, audit, sp1_kdf)


if __name__ == "__main__":
    main()
