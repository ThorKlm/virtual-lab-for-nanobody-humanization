#!/usr/bin/env python3
"""
generate_figures.py -- Publication figures for nanobody humanization report.

All data loaded from result files, nothing hardcoded.

Usage:
    python generate_figures.py --figure all \
        --e5 results/e5_overlap_20260303_004723.json \
        --e4 results/e4_proxy_20260303_010136.json \
        --e4-cache results/e4_cache.json \
        --embeddings embeddings.npz \
        --out figures/

    python generate_figures.py --figure fig2 \
        --e5 results/e5_overlap_20260303_004723.json

    python generate_figures.py --figure fig3 figS1 \
        --embeddings embeddings.npz
"""
import sys, argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures_utils import (
    setup_publication_style, savefig, label_panel, model_tag,
    FULL_W, HALF_W, COL_W, SEED, FIGURES_DIR,
    CONDITION_COLORS, CONDITION_ORDER, CONDITION_LABELS, CONDITION_SHORT,
    SOURCE_TO_CONDITION, CASE_LABELS, CASE_ORDER,
    CATEGORY_COLORS, CATEGORY_MARKERS, CATEGORY_ZORDER, CATEGORY_LABELS,
    RADAR_AXES, RADAR_COLORS,
    load_e5, load_e4_cache, load_e4_results, load_embeddings,
    classify_embedding_samples, seq_hash,
    run_pca, run_umap, scatter_by_category,
    grouped_bar_positions, condition_legend_handles,
    normalize_proxy_scores, compute_identity, radar_chart,
)


# ===================================================================
# Fig 2: E5 best-per-case OR bar chart
# ===================================================================
def fig2_overlap_bars(e5_path, out_dir):
    """Grouped bar chart of best-per-case overlap rate from E5 JSON."""
    print("Fig 2: E5 overlap bar chart")
    e5_data, raw = load_e5(e5_path)
    if not e5_data:
        print("  [SKIP] No E5 data found"); return
    random_baseline = raw.get("summary", {}).get("random_baseline_OR", 0.02)
    n_cases = len(CASE_ORDER)
    conds_present = [c for c in CONDITION_ORDER if c in e5_data]
    n_bars = len(conds_present)
    if n_bars == 0:
        print("  [SKIP] No conditions in E5 data"); return
    bar_w = 0.12
    positions, centers = grouped_bar_positions(n_cases, n_bars,
                                               bar_width=bar_w, group_gap=0.35)
    fig, ax = plt.subplots(figsize=(FULL_W, 7))
    for bi, cond in enumerate(conds_present):
        vals = [e5_data[cond].get(cid, 0.0) for cid in CASE_ORDER]
        color = CONDITION_COLORS[cond]
        bars = ax.bar(positions[bi], vals, width=bar_w * 0.9,
                      color=color, edgecolor="black", linewidth=0.4,
                      label=CONDITION_LABELS[cond], zorder=3)
        # Value labels on top of bars (skip zeros for clarity)
        for rect, v in zip(bars, vals):
            if v > 0.01:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012,
                        f"{v:.2f}", ha="center", va="bottom",
                        fontsize=13, rotation=65)
    # Random baseline
    ax.axhline(random_baseline, color="#666666", ls="--", lw=1.5,
               zorder=2, label=f"Random baseline ({random_baseline})")
    # Axis formatting
    ax.set_xticks(centers)
    ax.set_xticklabels([CASE_LABELS.get(c, c) for c in CASE_ORDER], fontsize=18)
    ax.set_ylabel("Best-per-case Overlap Rate (OR)")
    all_vals = [e5_data[c].get(cid, 0) for c in conds_present for cid in CASE_ORDER]
    ax.set_ylim(0, min(1.15, max(max(all_vals), 0.3) + 0.15))
    ax.grid(alpha=0.2, axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=14, ncol=2, framealpha=0.9)
    # Annotation for E2b Campath n=1 outlier if present
    e2b_campath = e5_data.get("E2b", {}).get("T1-1_campath", 0)
    if e2b_campath > 0.9:
        bi_e2b = conds_present.index("E2b") if "E2b" in conds_present else None
        if bi_e2b is not None:
            xpos = positions[bi_e2b][0]
            ax.annotate("n=1", xy=(xpos, e2b_campath),
                        xytext=(xpos + 0.15, e2b_campath - 0.08),
                        fontsize=12, fontstyle="italic", color="#882255",
                        arrowprops=dict(arrowstyle="->", color="#882255", lw=1.2))
    fig.tight_layout()
    savefig(fig, "fig2_e5_overlap_bars", out_dir)


# ===================================================================
# Fig 3: UMAP embedding landscape (ESM-2)
# ===================================================================
def fig3_umap(embeddings_path, out_dir):
    """UMAP of ESM-2 embeddings colored by sequence category."""
    print("Fig 3: ESM-2 UMAP landscape")
    emb = load_embeddings(embeddings_path)
    X = emb.get("esm2")
    if X is None:
        print("  [SKIP] No ESM-2 embeddings found"); return
    # Filter out zero-vector rows (failed embeddings)
    norms = np.linalg.norm(X, axis=1)
    valid = norms > 1e-6
    n_dropped = (~valid).sum()
    if n_dropped:
        print(f"  Dropping {n_dropped} zero-vector sequences")
    X_valid = X[valid]
    emb_valid = {k: (v[valid] if isinstance(v, np.ndarray) and v.ndim >= 1
                     and len(v) == len(valid) else v)
                 for k, v in emb.items()}
    categories = classify_embedding_samples(emb_valid)
    print(f"  {len(X_valid)} sequences, running UMAP...")
    X_2d = run_umap(X_valid, n_neighbors=30, min_dist=0.3)
    fig, ax = plt.subplots(figsize=(HALF_W, 7))
    scatter_by_category(ax, X_2d, categories, title=None)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    model_tag(ax, "ESM-2 (650M)", x=0.02, y=0.03, va="bottom", ha="left")
    # Category counts as subtitle
    from collections import Counter
    counts = Counter(categories)
    count_str = "  ".join(f"{CATEGORY_LABELS.get(c, c)}: {n}"
                          for c, n in sorted(counts.items(),
                                             key=lambda x: CATEGORY_ZORDER.get(x[0], 0)))
    ax.set_title(count_str, fontsize=13, fontstyle="italic", pad=12)
    fig.tight_layout()
    savefig(fig, "fig3_umap_esm2", out_dir)


# ===================================================================
# Fig 4: Radar plot for representative case (Campath)
# ===================================================================
def fig4_radar(e4_path, e4_cache_path, out_dir):
    """Spider chart showing multi-axis proxy trade-off for Campath."""
    print("Fig 4: Radar plot (Campath)")
    scores_list = load_e4_results(e4_path)
    cache = load_e4_cache(e4_cache_path)
    if not scores_list:
        print("  [SKIP] No E4 scores"); return
    # Filter Campath entries
    campath_scores = [s for s in scores_list
                      if "campath" in s.get("label", "").lower()]
    if not campath_scores:
        print("  [SKIP] No Campath entries in E4"); return
    # Classify entries
    parental = None
    experimental = None
    e1_variants = []
    e3_variants = []
    for s in campath_scores:
        lbl = s["label"]
        if lbl.endswith("_parental"):
            parental = s
        elif lbl.endswith("_experimental"):
            experimental = s
        elif any(m in lbl for m in ("sapiens", "abnativ", "hudiff")):
            e1_variants.append(s)
        elif "agent_" in lbl:
            e3_variants.append(s)
    if not parental:
        print("  [SKIP] No parental found for Campath"); return
    parental_seq = parental["sequence"]
    def get_humanness(s):
        return _scalar(s.get("humanness_score")) or 0.0
    e1_best = max(e1_variants, key=get_humanness) if e1_variants else None
    e3_best = max(e3_variants, key=get_humanness) if e3_variants else None
    # Build radar traces
    traces = {}
    def make_trace(entry, name):
        if entry is None:
            return
        vals = normalize_proxy_scores(entry)
        vals[4] = compute_identity(parental_seq, entry["sequence"])
        traces[name] = vals
    make_trace(parental, "parental")
    make_trace(experimental, "experimental")
    make_trace(e1_best, "E1_best")
    make_trace(e3_best, "E3_best")
    if len(traces) < 2:
        print(f"  [SKIP] Only {len(traces)} traces available"); return
    print(f"  Traces: {list(traces.keys())}")
    fig = plt.figure(figsize=(COL_W, COL_W))
    ax = fig.add_subplot(111, polar=True)
    radar_chart(ax, traces)
    fig.tight_layout()
    savefig(fig, "fig4_radar_campath", out_dir)


# ===================================================================
# Fig S1: PCA per PLM (ESM-2, nanoBERT, AbLang)
# ===================================================================
def figS1_pca_per_plm(embeddings_path, out_dir):
    """Three-panel PCA showing humanization shift across embedding spaces."""
    print("Fig S1: PCA per PLM")
    emb = load_embeddings(embeddings_path)
    plm_keys = [("esm2", "ESM-2 (1280d)"),
                ("nanobert", "nanoBERT (320d)"),
                ("ablang", "AbLang (768d)")]
    available = [(k, name) for k, name in plm_keys if emb.get(k) is not None]
    if not available:
        print("  [SKIP] No PLM embeddings found"); return
    n_panels = len(available)
    fig, axes = plt.subplots(1, n_panels, figsize=(FULL_W, 8), squeeze=False)
    for col, (plm_key, plm_name) in enumerate(available):
        X = emb[plm_key]
        # Filter zero vectors
        norms = np.linalg.norm(X, axis=1)
        valid = norms > 1e-6
        X_valid = X[valid]
        emb_valid = {k: (v[valid] if isinstance(v, np.ndarray) and v.ndim >= 1
                         and len(v) == len(valid) else v)
                     for k, v in emb.items()}
        categories = classify_embedding_samples(emb_valid)
        X_2d, pca = run_pca(X_valid, n_components=2)
        ax = axes[0, col]
        scatter_by_category(ax, X_2d, categories,
                            show_legend=(col == n_panels - 1))
        var1 = pca.explained_variance_ratio_[0] * 100
        var2 = pca.explained_variance_ratio_[1] * 100
        ax.set_xlabel(f"PC1 ({var1:.1f}%)")
        ax.set_ylabel(f"PC2 ({var2:.1f}%)")
        model_tag(ax, plm_name, x=0.02, y=0.03, va="bottom", ha="left")
        label_panel(ax, chr(65 + col))
    fig.tight_layout()
    savefig(fig, "figS1_pca_per_plm", out_dir)


# ===================================================================
# Fig S2: E3 orchestration comparison
# ===================================================================
def figS2_orchestration(e5_path, out_dir):
    """Bar chart comparing agent backbone aggregate E5 statistics."""
    print("Fig S2: Agent backbone comparison")
    _, raw = load_e5(e5_path)
    per_source = raw.get("summary", {}).get("per_source", {})
    agent_keys = ["agent_gpt", "agent_claude", "agent_ft"]
    agent_labels = ["GPT Agent", "Claude Agent", "FT Agent"]
    agent_colors = [CONDITION_COLORS["E3a"], CONDITION_COLORS["E3b"],
                    CONDITION_COLORS["E3c"]]
    metrics = {}
    for ak in agent_keys:
        src = per_source.get(ak, {})
        metrics[ak] = {
            "n_variants": src.get("n_variants", 0),
            "mean_OR": src.get("mean_OR", 0),
            "std_OR": src.get("std_OR", 0),
            "best_per_case": src.get("best_OR_per_case", 0),
            "tier1_mean_OR": src.get("tier1_mean_OR", 0),
        }
    if all(m["n_variants"] == 0 for m in metrics.values()):
        print("  [SKIP] No agent data in E5"); return
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_W, 7))
    x = np.arange(len(agent_keys))
    # Panel A: mean OR with std
    means = [metrics[k]["mean_OR"] or 0 for k in agent_keys]
    stds = [metrics[k]["std_OR"] or 0 for k in agent_keys]
    bars_a = ax_a.bar(x, means, yerr=stds, width=0.55,
                      color=agent_colors, edgecolor="black", linewidth=0.5,
                      capsize=6, zorder=3)
    for rect, v in zip(bars_a, means):
        ax_a.text(rect.get_x() + rect.get_width() / 2, v + 0.005,
                  f"{v:.3f}", ha="center", va="bottom", fontsize=16)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(agent_labels, fontsize=16)
    ax_a.set_ylabel("Mean Overlap Rate (OR)")
    ax_a.grid(alpha=0.2, axis="y", zorder=0)
    for i, k in enumerate(agent_keys):
        n = metrics[k]["n_variants"]
        ax_a.text(i, -0.008, f"n={n}", ha="center", va="top",
                  fontsize=15, fontstyle="italic", color="#555")
    label_panel(ax_a, "A")
    # Panel B: best-per-case OR
    bpc = [metrics[k]["best_per_case"] or 0 for k in agent_keys]
    bars_b = ax_b.bar(x, bpc, width=0.55, color=agent_colors,
                      edgecolor="black", linewidth=0.5, zorder=3)
    for rect, v in zip(bars_b, bpc):
        ax_b.text(rect.get_x() + rect.get_width() / 2, v + 0.005,
                  f"{v:.3f}", ha="center", va="bottom", fontsize=16)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(agent_labels, fontsize=16)
    ax_b.set_ylabel("Mean Best-per-Case OR")
    ax_b.grid(alpha=0.2, axis="y", zorder=0)
    label_panel(ax_b, "B")
    fig.tight_layout()
    savefig(fig, "figS2_agent_comparison", out_dir)


# ===================================================================
# Fig 5: E4 proxy score distributions by condition
# ===================================================================
def _classify_e4_label(label):
    """Map E4 score label to condition key or special category."""
    if label.endswith("_parental"):
        return "parental"
    if label.endswith("_experimental"):
        return "experimental"
    if "agent_gpt" in label:
        return "E3a"
    if "agent_claude" in label:
        return "E3b"
    if "agent_ft" in label:
        return "E3c"
    if any(m in label for m in ("sapiens", "abnativ", "hudiff")):
        return "E1"
    if "llm_ft" in label:
        return "E2c"
    if "llm_claude" in label:
        return "E2b"
    if "llm_only" in label or "llm_gpt" in label:
        return "E2a"
    return None


def _scalar(v):
    """Extract scalar float from value that might be dict or None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        for k in ("score", "vh_score", "humanness_score", "value"):
            if k in v and isinstance(v[k], (int, float)):
                return float(v[k])
        return None
    return None


def fig5_proxy_distributions(e4_path, out_dir):
    """Multi-panel box/violin showing proxy score distributions per condition."""
    print("Fig 5: E4 proxy distributions")
    scores_list = load_e4_results(e4_path)
    if not scores_list:
        print("  [SKIP] No E4 scores"); return
    # Classify each scored sequence
    records = []
    for s in scores_list:
        cond = _classify_e4_label(s.get("label", ""))
        if cond is None:
            continue
        humanness = _scalar(s.get("humanness_score"))
        tm = _scalar(s.get("melting_temp"))
        inst = _scalar(s.get("instability_index"))
        sol = _scalar(s.get("solubility"))
        records.append({
            "condition": cond,
            "humanness": humanness,
            "Tm": tm,
            "stability": (1.0 - inst / 100) if inst is not None else None,
            "solubility": sol,
        })
    if not records:
        print("  [SKIP] No classifiable records"); return
    # Axes to plot: only those with sufficient data
    proxy_axes = [
        ("humanness", "Humanness (AbNatiV)"),
        ("Tm",        "Predicted Tm"),
        ("stability", "Biophysical stability\n(1 - instability/100)"),
    ]
    # Check if solubility has data
    sol_vals = [r["solubility"] for r in records if r["solubility"] is not None]
    if len(sol_vals) > 10:
        proxy_axes.append(("solubility", "Solubility (CamSol)"))
    n_axes = len(proxy_axes)
    # Condition ordering: parental/experimental as references, then E1, E2, E3
    cond_order = ["parental", "experimental", "E1",
                  "E2a", "E2b", "E2c", "E3a", "E3b", "E3c"]
    cond_order = [c for c in cond_order
                  if any(r["condition"] == c for r in records)]
    cond_colors = {
        "parental": "#CC3311", "experimental": "#EE7733", "E1": "#0077BB",
        "E2a": CONDITION_COLORS["E2a"], "E2b": CONDITION_COLORS["E2b"],
        "E2c": CONDITION_COLORS["E2c"], "E3a": CONDITION_COLORS["E3a"],
        "E3b": CONDITION_COLORS["E3b"], "E3c": CONDITION_COLORS["E3c"],
    }
    cond_display = {
        "parental": "Parent.", "experimental": "Exper.", "E1": "E1",
        "E2a": "E2a", "E2b": "E2b", "E2c": "E2c",
        "E3a": "E3a", "E3b": "E3b", "E3c": "E3c",
    }
    fig, axes = plt.subplots(1, n_axes, figsize=(FULL_W, 7), squeeze=False)
    for col, (key, ylabel) in enumerate(proxy_axes):
        ax = axes[0, col]
        data_by_cond = []
        colors = []
        labels = []
        for ci, cond in enumerate(cond_order):
            vals = [r[key] for r in records
                    if r["condition"] == cond and r[key] is not None]
            if not vals:
                vals = [np.nan]
            data_by_cond.append(vals)
            colors.append(cond_colors.get(cond, "#999"))
            labels.append(cond_display.get(cond, cond))
        positions = np.arange(len(cond_order))
        bp = ax.boxplot(data_by_cond, positions=positions, widths=0.55,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.5))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.5)
        # Jittered strip overlay
        rng = np.random.RandomState(SEED)
        for ci, vals in enumerate(data_by_cond):
            arr = np.array([v for v in vals if not np.isnan(v)])
            if len(arr) == 0:
                continue
            if len(arr) <= 20:
                jitter = rng.normal(0, 0.06, size=len(arr))
                ax.scatter(np.full_like(arr, ci) + jitter, arr,
                           alpha=0.6, s=8, color="black", zorder=3)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=14, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2, axis="y")
        label_panel(ax, chr(65 + col))
    fig.tight_layout()
    savefig(fig, "fig5_e4_proxy_distributions", out_dir)


# ===================================================================
# Fig S3: E4 proxy delta heatmap (mean change vs parental per condition)
# ===================================================================
def figS3_proxy_heatmap(e4_path, out_dir):
    """Heatmap of mean proxy deltas relative to parental, per condition x case."""
    print("Fig S3: E4 proxy delta heatmap")
    scores_list = load_e4_results(e4_path)
    if not scores_list:
        print("  [SKIP] No E4 scores"); return
    # Extract parental baseline values per case
    parental_vals = {}
    for s in scores_list:
        lbl = s.get("label", "")
        if not lbl.endswith("_parental"):
            continue
        parts = lbl.split("_")
        case_key = "_".join(parts[:2]) if len(parts) >= 2 else lbl
        parental_vals[case_key] = {
            "humanness": _scalar(s.get("humanness_score")),
            "Tm": _scalar(s.get("melting_temp")),
            "stability": (1.0 - _scalar(s.get("instability_index")) / 100)
                         if _scalar(s.get("instability_index")) is not None else None,
        }
    if not parental_vals:
        print("  [SKIP] No parental baselines"); return
    # Aggregate deltas per condition x case
    proxy_keys = ["humanness", "Tm", "stability"]
    proxy_labels = ["dHumanness", "dTm", "dStability"]
    cond_order = ["E1", "E2a", "E2b", "E2c", "E3a", "E3b", "E3c"]
    case_order_present = [c for c in CASE_ORDER if c in parental_vals]
    # Collect values
    from collections import defaultdict
    deltas = {pk: defaultdict(lambda: defaultdict(list))
              for pk in proxy_keys}
    for s in scores_list:
        lbl = s.get("label", "")
        cond = _classify_e4_label(lbl)
        if cond is None or cond in ("parental", "experimental"):
            continue
        parts = lbl.split("_")
        case_key = "_".join(parts[:2]) if len(parts) >= 2 else None
        if case_key not in parental_vals:
            continue
        pv = parental_vals[case_key]
        h = _scalar(s.get("humanness_score"))
        if h is not None and pv["humanness"] is not None:
            deltas["humanness"][cond][case_key].append(h - pv["humanness"])
        tm = _scalar(s.get("melting_temp"))
        if tm is not None and pv["Tm"] is not None:
            deltas["Tm"][cond][case_key].append(tm - pv["Tm"])
        inst = _scalar(s.get("instability_index"))
        if inst is not None and pv["stability"] is not None:
            stab = 1.0 - inst / 100
            deltas["stability"][cond][case_key].append(stab - pv["stability"])
    # Build matrices: one heatmap per proxy axis
    from matplotlib.colors import TwoSlopeNorm
    n_axes = len(proxy_keys)
    fig, axes = plt.subplots(1, n_axes, figsize=(FULL_W, 6), squeeze=False)
    for col, (pk, plabel) in enumerate(zip(proxy_keys, proxy_labels)):
        ax = axes[0, col]
        mat = np.full((len(cond_order), len(case_order_present)), np.nan)
        for ri, cond in enumerate(cond_order):
            for ci, case in enumerate(case_order_present):
                vals = deltas[pk][cond].get(case, [])
                if vals:
                    mat[ri, ci] = np.mean(vals)
        all_vals = mat[~np.isnan(mat)]
        if len(all_vals) == 0:
            ax.set_visible(False)
            continue
        vmax = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 0.01)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm)
        ax.set_xticks(range(len(case_order_present)))
        ax.set_xticklabels([CASE_LABELS.get(c, c) for c in case_order_present],
                           fontsize=14, rotation=45, ha="right")
        ax.set_yticks(range(len(cond_order)))
        ax.set_yticklabels(cond_order, fontsize=14)
        ax.set_title(plabel, fontsize=18, pad=8)
        # Annotate cells
        for ri in range(mat.shape[0]):
            for ci in range(mat.shape[1]):
                v = mat[ri, ci]
                if np.isnan(v):
                    continue
                tc = "white" if abs(v) > vmax * 0.5 else "black"
                ax.text(ci, ri, f"{v:+.3f}", ha="center", va="center",
                        fontsize=12, color=tc)
        label_panel(ax, chr(65 + col))
    fig.tight_layout()
    fig.subplots_adjust(right=0.92)
    # Add shared colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.70])
    fig.colorbar(im, cax=cbar_ax).set_label("Mean delta vs parental")
    savefig(fig, "figS3_proxy_delta_heatmap", out_dir)


# ===================================================================
# Dispatch
# ===================================================================
FIGS = {
    "fig2":  {"fn": fig2_overlap_bars,       "needs": ["e5"]},
    "fig3":  {"fn": fig3_umap,               "needs": ["embeddings"]},
    "fig4":  {"fn": fig4_radar,              "needs": ["e4", "e4_cache"]},
    "fig5":  {"fn": fig5_proxy_distributions, "needs": ["e4"]},
    "figS1": {"fn": figS1_pca_per_plm,       "needs": ["embeddings"]},
    "figS2": {"fn": figS2_orchestration,      "needs": ["e5"]},
    "figS3": {"fn": figS3_proxy_heatmap,      "needs": ["e4"]},
}


def main():
    ap = argparse.ArgumentParser(description="Generate publication figures")
    ap.add_argument("--figure", nargs="+", default=["all"],
                    choices=list(FIGS) + ["all"],
                    help="Which figures to generate")
    ap.add_argument("--e5", default=None, help="E5 overlap JSON path")
    ap.add_argument("--e4", default=None, help="E4 proxy results JSON path")
    ap.add_argument("--e4-cache", default=None, help="E4 cache JSON path")
    ap.add_argument("--embeddings", default=None, help="embeddings.npz path")
    ap.add_argument("--out", default="figures", help="Output directory")
    args = ap.parse_args()
    setup_publication_style()
    out_dir = Path(args.out)
    todo = list(FIGS) if "all" in args.figure else args.figure
    arg_vals = {
        "e5": args.e5,
        "e4": args.e4,
        "e4_cache": args.e4_cache,
        "embeddings": args.embeddings,
    }
    for name in todo:
        entry = FIGS[name]
        needs = entry["needs"]
        missing = [n for n in needs if not arg_vals.get(n)]
        if missing:
            flags = [f"--{n.replace('_', '-')}" for n in missing]
            print(f"  [SKIP] {name}: missing {', '.join(flags)}")
            continue
        fn = entry["fn"]
        fn_args = [arg_vals[n] for n in needs] + [out_dir]
        try:
            fn(*fn_args)
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")
            import traceback; traceback.print_exc()
    print(f"\nFigures -> {out_dir}")


if __name__ == "__main__":
    main()
