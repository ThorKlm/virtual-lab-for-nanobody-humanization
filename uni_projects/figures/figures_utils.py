"""
figures_utils.py -- Publication figure utilities for nanobody humanization report.

Style paradigm from 07_figures.py / ext2_dataset_figures.py:
  - Large canvas, uniform ~0.35x LaTeX downscaling at \\textwidth
  - Wong colorblind-safe palette (Nat Methods 2011)
  - 600 dpi PDF+PNG dual export
  - Panel labels (A, B, ...) at fixed offsets
  - Minimal clutter, rasterized scatter points

Data loaders for: embeddings.npz, e5_overlap JSON, e4_proxy JSON, e4_cache.json
"""
import json, hashlib
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Canvas sizing (large, ~0.35x downscaled in LaTeX at \textwidth=7in)
# ---------------------------------------------------------------------------
FULL_W = 20.0   # full-width figure, included at \textwidth
HALF_W = 9.6    # half-width, side-by-side in figure*
COL_W  = 10.0   # single-column at \columnwidth
SEED   = 42

FIGURES_DIR = Path("figures")


def setup_publication_style():
    plt.rcParams.update({
        "font.size": 18, "axes.titlesize": 24, "axes.labelsize": 20,
        "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
        "font.family": "sans-serif",
    })


# ---------------------------------------------------------------------------
# Save / label helpers (verbatim from 07_figures.py)
# ---------------------------------------------------------------------------
def savefig(fig, name, figures_dir=None):
    d = Path(figures_dir) if figures_dir else FIGURES_DIR
    d.mkdir(parents=True, exist_ok=True)
    w, h = fig.get_size_inches()
    for ext in ["pdf", "png"]:
        fig.savefig(d / f"{name}.{ext}", dpi=600,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {name}  [{w:.1f} x {h:.1f} in]")


def label_panel(ax, label, x=-0.08, y=1.06, fontsize=22):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left")


def model_tag(ax, text, x=0.98, y=0.97, fontsize=18, va="top", ha="right"):
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=fontsize, fontweight="semibold", va=va, ha=ha,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="#cccccc", alpha=0.75))


# ---------------------------------------------------------------------------
# Color palette -- Wong (2011) colorblind-safe, adapted for 6 conditions
# ---------------------------------------------------------------------------
# E2 (LLM-only): lighter shades
# E3 (Agent):    saturated shades
CONDITION_COLORS = {
    "E2a": "#56B4E9",   # sky blue   -- GPT LLM
    "E2b": "#66C2A5",   # teal       -- Claude LLM
    "E2c": "#CC79A7",   # rose       -- FT LLM
    "E3a": "#0072B2",   # blue       -- GPT Agent
    "E3b": "#009E73",   # green      -- Claude Agent
    "E3c": "#882255",   # wine       -- FT Agent
}

CONDITION_ORDER = ["E2a", "E2b", "E2c", "E3a", "E3b", "E3c"]

CONDITION_LABELS = {
    "E2a": "E2a GPT LLM",
    "E2b": "E2b Claude LLM",
    "E2c": "E2c FT LLM",
    "E3a": "E3a GPT Agent",
    "E3b": "E3b Claude Agent",
    "E3c": "E3c FT Agent",
}

CONDITION_SHORT = {
    "E2a": "GPT\nLLM",
    "E2b": "Claude\nLLM",
    "E2c": "FT\nLLM",
    "E3a": "GPT\nAgent",
    "E3b": "Claude\nAgent",
    "E3c": "FT\nAgent",
}

# E5 source prefixes -> condition keys
SOURCE_TO_CONDITION = {
    "llm_only":     "E2a",
    "llm_claude":   "E2b",
    "llm_ft":       "E2c",
    "agent_gpt":    "E3a",
    "agent_claude": "E3b",
    "agent_ft":     "E3c",
}

# Scatter plot categories (UMAP / PCA)
CATEGORY_COLORS = {
    "sabdab_human":       "#999999",
    "sabdab_camelid":     "#E69F00",
    "sabdab_other":       "#BBBBBB",
    "parental":           "#CC3311",
    "experimental":       "#EE7733",
    "E1_variant":         "#0077BB",
    "E3a_variant":        "#0072B2",
    "E3b_variant":        "#009E73",
    "E3c_variant":        "#882255",
    "E2a_variant":        "#56B4E9",
    "E2b_variant":        "#66C2A5",
    "E2c_variant":        "#CC79A7",
    "E3_variant":         "#009988",
    "E2_variant":         "#56B4E9",
}

CATEGORY_MARKERS = {
    "sabdab_human":       ("o",  9,  0.30),
    "sabdab_camelid":     ("o",  9,  0.33),
    "sabdab_other":       ("o",  7,  0.22),
    "parental":           ("D", 65,  1.0),
    "experimental":       ("*", 95,  1.0),
    "E1_variant":         ("o", 13,  0.5),
    "E3a_variant":        ("o", 13,  0.55),
    "E3b_variant":        ("o", 13,  0.55),
    "E3c_variant":        ("o", 13,  0.55),
    "E2a_variant":        ("o", 11,  0.40),
    "E2b_variant":        ("o", 11,  0.40),
    "E2c_variant":        ("o", 11,  0.40),
    "E3_variant":         ("o", 13,  0.5),
    "E2_variant":         ("o", 11,  0.35),
}

CATEGORY_LABELS = {
    "sabdab_human":       "SAbDab human VH",
    "sabdab_camelid":     "SAbDab camelid VHH",
    "sabdab_other":       "SAbDab other",
    "parental":           "Parental",
    "experimental":       "Experimental humanized",
    "E1_variant":         "E1 standalone tool",
    "E3a_variant":        "E3a GPT agent",
    "E3b_variant":        "E3b Claude agent",
    "E3c_variant":        "E3c FT agent",
    "E2a_variant":        "E2a GPT LLM",
    "E2b_variant":        "E2b Claude LLM",
    "E2c_variant":        "E2c FT LLM",
    "E3_variant":         "E3 agent-guided",
    "E2_variant":         "E2 LLM-only",
}

# Draw order: background first, important last
CATEGORY_ZORDER = {
    "sabdab_other": 1, "sabdab_human": 2, "sabdab_camelid": 3,
    "E2a_variant": 4, "E2b_variant": 4, "E2c_variant": 4,
    "E2_variant": 4, "E1_variant": 5,
    "E3a_variant": 6, "E3b_variant": 6, "E3c_variant": 6,
    "E3_variant": 6, "experimental": 7, "parental": 8,
}

# Tier-1 case display names
CASE_LABELS = {
    "T1-1_campath":   "Campath",
    "T1-2_herceptin": "Herceptin",
    "T1-3_mylotarg":  "Mylotarg",
    "T1-4_tysabri":   "Tysabri",
}

CASE_ORDER = ["T1-1_campath", "T1-2_herceptin", "T1-3_mylotarg", "T1-4_tysabri"]

# Radar axis labels
RADAR_AXES = ["Humanness", "Thermal\nstability", "Solubility",
              "Biophysical\nstability", "Parental\nidentity"]

RADAR_COLORS = {
    "parental":     ("#CC3311", "--", 2.5),
    "E1_best":      ("#0077BB", "-",  2.0),
    "E3_best":      ("#009988", "-",  2.0),
    "experimental": ("#EE7733", "-",  2.5),
}


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_e5(path):
    """Load E5 overlap JSON -> dict of {condition: {case: best_OR}}.
    Also returns the full summary dict for detailed access."""
    data = json.loads(Path(path).read_text())
    summary = data.get("summary", {})
    per_source = summary.get("per_source", {})
    result = {}
    for src_prefix, cond_key in SOURCE_TO_CONDITION.items():
        src_stats = per_source.get(src_prefix)
        if not src_stats:
            continue
        by_case = src_stats.get("by_case", {})
        case_or = {}
        for cid in CASE_ORDER:
            cs = by_case.get(cid)
            case_or[cid] = cs["best_OR"] if cs else 0.0
        result[cond_key] = case_or
    return result, data


def load_e4_cache(path):
    """Load e4_cache.json -> dict keyed by seq_hash."""
    return json.loads(Path(path).read_text())


def load_e4_results(path):
    """Load E4 proxy result JSON -> list of score dicts."""
    data = json.loads(Path(path).read_text())
    return data.get("scores", [])


def seq_hash(seq):
    return hashlib.sha256(seq.encode()).hexdigest()[:16]


def load_embeddings(path):
    """Load embeddings.npz -> dict with metadata arrays + embedding matrices.
    Returns: {
        'sample_ids': ndarray, 'experiments': ndarray,
        'descriptions': ndarray, 'sequences': ndarray, 'species': ndarray,
        'esm2': ndarray (N,1280) or None,
        'nanobert': ndarray (N,320) or None,
        'ablang': ndarray (N,768) or None,
    }"""
    d = np.load(path, allow_pickle=True)
    out = {}
    for key in ["sample_ids", "experiments", "descriptions",
                "sequences", "species"]:
        out[key] = np.array([str(x) for x in d[key]]) if key in d else None
    for key in ["esm2", "nanobert", "ablang"]:
        out[key] = d[key] if key in d else None
    return out


# ---------------------------------------------------------------------------
# Category classification for embedding scatter plots
# ---------------------------------------------------------------------------
CAMELID_SPECIES = {
    "lama glama", "vicugna pacos", "camelus dromedarius",
    "camelidae", "camelus bactrianus",
}


def classify_embedding_samples(emb_data):
    """Assign visual category to each sequence in embeddings.npz.
    Returns ndarray of category strings (same length as sample_ids)."""
    n = len(emb_data["sample_ids"])
    categories = np.empty(n, dtype=object)
    for i in range(n):
        sid = str(emb_data["sample_ids"][i])
        exp = str(emb_data["experiments"][i]) if emb_data["experiments"] is not None else ""
        spc = str(emb_data["species"][i]).lower() if emb_data["species"] is not None else ""
        # SAbDab reference
        if exp == "sabdab" or sid.startswith("sabdab_"):
            if "homo sapiens" in spc or "human" in spc:
                categories[i] = "sabdab_human"
            elif any(c in spc for c in CAMELID_SPECIES):
                categories[i] = "sabdab_camelid"
            else:
                categories[i] = "sabdab_other"
        # Parental / experimental
        elif "_parental" in sid:
            categories[i] = "parental"
        elif "_experimental" in sid:
            categories[i] = "experimental"
        # E3 agent variants -- split by backbone
        elif "agent_gpt" in sid:
            categories[i] = "E3a_variant"
        elif "agent_claude" in sid:
            categories[i] = "E3b_variant"
        elif "agent_ft" in sid:
            categories[i] = "E3c_variant"
        elif "agent_" in sid:
            categories[i] = "E3_variant"
        # E1 standalone tool variants (sapiens, abnativ, hudiff in sid)
        elif any(m in sid for m in ("sapiens", "abnativ", "hudiff")):
            categories[i] = "E1_variant"
        # E2 LLM-only variants -- split by backbone
        elif "llm_ft" in sid:
            categories[i] = "E2c_variant"
        elif "llm_claude" in sid:
            categories[i] = "E2b_variant"
        elif "llm_only" in sid or "llm_gpt" in sid:
            categories[i] = "E2a_variant"
        elif "llm_" in sid:
            categories[i] = "E2_variant"
        # Fallback: check experiment field
        elif exp.startswith("E3") or exp.startswith("e3"):
            categories[i] = "E3_variant"
        elif exp.startswith("E1") or exp.startswith("e1"):
            categories[i] = "E1_variant"
        elif exp.startswith("E2") or exp.startswith("e2"):
            categories[i] = "E2_variant"
        else:
            categories[i] = "sabdab_other"
    return categories


# ---------------------------------------------------------------------------
# Dimensionality reduction wrappers
# ---------------------------------------------------------------------------
def run_pca(X, n_components=2, scale=True):
    """PCA on embedding matrix. Returns (X_2d, pca_obj)."""
    if scale:
        X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_components, random_state=SEED)
    X_2d = pca.fit_transform(X)
    return X_2d, pca


def run_umap(X, n_components=2, n_neighbors=30, min_dist=0.3, scale=True):
    """UMAP on embedding matrix. Returns X_2d."""
    try:
        import umap
    except (ImportError, SystemError, Exception) as e:
        print(f"[WARN] umap-learn unavailable ({type(e).__name__}), falling back to PCA")
        X_2d, _ = run_pca(X, n_components=n_components, scale=scale)
        return X_2d
    if scale:
        X = StandardScaler().fit_transform(X)
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                        min_dist=min_dist, random_state=SEED, metric="cosine")
    return reducer.fit_transform(X)


# ---------------------------------------------------------------------------
# Scatter plot helper (shared by UMAP and PCA figures)
# ---------------------------------------------------------------------------
def scatter_by_category(ax, X_2d, categories, title=None, show_legend=True):
    """Plot 2D embedding colored by category with proper layering."""
    # Draw in z-order: background clouds first, special points last
    draw_order = sorted(set(categories),
                        key=lambda c: CATEGORY_ZORDER.get(c, 0))
    legend_handles = []
    for cat in draw_order:
        mask = categories == cat
        if not mask.any():
            continue
        marker, size, alpha = CATEGORY_MARKERS.get(cat, ("o", 10, 0.4))
        color = CATEGORY_COLORS.get(cat, "#999999")
        zorder = CATEGORY_ZORDER.get(cat, 0)
        # Rasterize dense point clouds for PDF size
        rasterized = cat.startswith("sabdab") or mask.sum() > 50
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=color, marker=marker, s=size, alpha=alpha,
                   edgecolors="none" if alpha < 0.8 else "black",
                   linewidths=0.3 if alpha >= 0.8 else 0,
                   zorder=zorder, rasterized=rasterized,
                   label=CATEGORY_LABELS.get(cat, cat))
        legend_handles.append(
            Line2D([0], [0], marker=marker, color="w", markerfacecolor=color,
                   markersize=max(6, size**0.5), alpha=min(1.0, alpha + 0.3),
                   label=CATEGORY_LABELS.get(cat, cat), linestyle="None"))
    if show_legend and legend_handles:
        ax.legend(handles=legend_handles, loc="upper right",
                  fontsize=14, markerscale=1.2, framealpha=0.85)
    if title:
        ax.set_title(title, fontsize=20)
    ax.grid(alpha=0.2)


# ---------------------------------------------------------------------------
# Radar chart helper
# ---------------------------------------------------------------------------
def radar_chart(ax, data_dict, axis_labels=None):
    """Draw radar chart on a polar axes.
    data_dict: {trace_name: [v1, v2, ...]} where values are 0-1 normalized.
    axis_labels: list of axis names (default: RADAR_AXES)."""
    labels = axis_labels or RADAR_AXES
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # close polygon
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=11)
    ax.grid(alpha=0.3)
    legend_handles = []
    for trace_name, values in data_dict.items():
        vals = list(values) + [values[0]]  # close polygon
        color, ls, lw = RADAR_COLORS.get(trace_name, ("#333", "-", 1.5))
        ax.plot(angles, vals, linestyle=ls, linewidth=lw, color=color)
        ax.fill(angles, vals, alpha=0.08, color=color)
        legend_handles.append(
            Line2D([0], [0], color=color, linestyle=ls, linewidth=lw,
                   label=trace_name.replace("_", " ").title()))
    ax.legend(handles=legend_handles, loc="lower right",
              fontsize=13, framealpha=0.85,
              bbox_to_anchor=(1.15, -0.05))


# ---------------------------------------------------------------------------
# E4 proxy score extraction helpers
# ---------------------------------------------------------------------------
def _safe_float(v):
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


def normalize_proxy_scores(scores, parental_scores=None):
    """Normalize E4 proxy scores to 0-1 for radar chart.
    scores: dict with raw proxy values from e4_cache entry.
    Returns: [humanness, tm_norm, sol_norm, biophys_norm, identity_norm]."""
    humanness = _safe_float(scores.get("humanness_score")) or 0.0
    humanness = np.clip(humanness, 0, 1)
    tm = _safe_float(scores.get("melting_temp"))
    tm_norm = np.clip((tm - 40) / 50, 0, 1) if tm is not None else 0.5
    sol = _safe_float(scores.get("solubility"))
    sol_norm = np.clip((sol + 2) / 6, 0, 1) if sol is not None else 0.5
    inst = _safe_float(scores.get("instability_index"))
    biophys = np.clip(1 - inst / 100, 0, 1) if inst is not None else 0.5
    identity = 1.0
    return [humanness, tm_norm, sol_norm, biophys, identity]


def compute_identity(seq1, seq2):
    """Fractional sequence identity (aligned length)."""
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    return sum(a == b for a, b in zip(seq1[:min_len], seq2[:min_len])) / min_len


# ---------------------------------------------------------------------------
# Bar chart helper for E5 overlap
# ---------------------------------------------------------------------------
def grouped_bar_positions(n_groups, n_bars, bar_width=0.12, group_gap=0.3):
    """Compute x positions for grouped bar chart.
    Returns: (positions_dict, group_centers) where positions_dict maps
    bar_index -> array of x positions across groups."""
    positions = {}
    group_centers = np.arange(n_groups) * (n_bars * bar_width + group_gap)
    for b in range(n_bars):
        offset = (b - (n_bars - 1) / 2) * bar_width
        positions[b] = group_centers + offset
    return positions, group_centers


# ---------------------------------------------------------------------------
# Legend construction
# ---------------------------------------------------------------------------
def condition_legend_handles(conditions=None):
    """Build legend handles for E2/E3 conditions."""
    conds = conditions or CONDITION_ORDER
    return [Patch(facecolor=CONDITION_COLORS[c], edgecolor="black",
                  linewidth=0.5, alpha=0.85, label=CONDITION_LABELS[c])
            for c in conds if c in CONDITION_COLORS]


def category_legend_handles(categories_present):
    """Build legend handles for scatter categories."""
    handles = []
    for cat in sorted(set(categories_present),
                      key=lambda c: CATEGORY_ZORDER.get(c, 0)):
        marker, size, alpha = CATEGORY_MARKERS.get(cat, ("o", 10, 0.4))
        color = CATEGORY_COLORS.get(cat, "#999")
        handles.append(
            Line2D([0], [0], marker=marker, color="w",
                   markerfacecolor=color, markersize=max(6, size**0.5),
                   alpha=min(1.0, alpha + 0.3), linestyle="None",
                   label=CATEGORY_LABELS.get(cat, cat)))
    return handles
