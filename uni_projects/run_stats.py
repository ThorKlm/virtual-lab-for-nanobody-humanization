#!/usr/bin/env python3
"""
run_stats.py -- Extract compact summary statistics from all experiment results.

Produces:
  1. Terminal summary tables
  2. summary_stats.json (~10-15KB) for downstream analysis/viz
  3. embedding_manifest.tsv for server-side PLM embedding extraction

Usage:
    python run_stats.py [--e1 path] [--e2a path] ... [--auto]
"""
import argparse, json, math, sys
from pathlib import Path
from collections import Counter, defaultdict

RESULTS_DIR = Path("results")

# CDR boundaries (approximate sequential 1-indexed positions)
CDR_RANGES_VH = [(26, 35), (50, 58), (95, 102)]
CDR_RANGES_VHH = [(26, 35), (50, 58), (95, 102)]
VHH_HALLMARK_POSITIONS = {37, 44, 45, 47}

from shared import ALL_CASES, get_sequence, TIER1, TIER2


# ── Utilities ────────────────────────────────────────────────────────
def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None

def std(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if len(xs) < 2: return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5

def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b: return 1.0
    return len(a & b) / len(a | b) if (a | b) else 0.0

def fmt(v, decimals=3):
    if v is None: return "-"
    if isinstance(v, float): return f"{v:.{decimals}f}"
    return str(v)

def find_latest(prefix):
    matches = sorted(RESULTS_DIR.glob(f"{prefix}*.json"))
    return str(matches[-1]) if matches else None

def load_json(path):
    if not path: return None
    p = Path(path)
    if not p.exists(): return None
    return json.loads(p.read_text())

def in_cdr(pos, ranges=CDR_RANGES_VH):
    return any(lo <= pos <= hi for lo, hi in ranges)

def fr_region(pos):
    if pos < 26: return "FR1"
    if pos < 50: return "FR2"
    if pos < 95: return "FR3"
    return "FR4"

def diff_sequences(parent, child):
    """Compute mutations by aligning two equal-length sequences."""
    if len(parent) != len(child): return []
    return [{"pos": i+1, "from": a, "to": b}
            for i, (a, b) in enumerate(zip(parent, child)) if a != b]


# ── Manifest collector (for embedding export) ────────────────────────
class ManifestCollector:
    """Collects unique (experiment, sample_id, description, sequence) rows."""
    def __init__(self):
        self.rows = {}  # keyed by sequence to deduplicate
    def add(self, experiment, sample_id, sequence, description=""):
        if not sequence: return
        key = sequence.upper().strip()
        if key not in self.rows:
            self.rows[key] = {
                "experiment": experiment,
                "sample_id": sample_id,
                "description": description,
                "sequence": key,
            }
        else:
            # Append additional experiment/sample tags if new
            existing = self.rows[key]
            if experiment not in existing["experiment"]:
                existing["experiment"] += f";{experiment}"
            if sample_id not in existing["sample_id"]:
                existing["sample_id"] += f";{sample_id}"
    def write_tsv(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            f.write("experiment\tsample_id\tdescription\tsequence\n")
            for row in sorted(self.rows.values(), key=lambda r: (r["experiment"], r["sample_id"])):
                f.write(f"{row['experiment']}\t{row['sample_id']}\t{row['description']}\t{row['sequence']}\n")
        print(f"  -> Manifest: {len(self.rows)} unique sequences -> {p}")


# ── E1 Statistics ────────────────────────────────────────────────────
def stats_e1(e1, manifest):
    if not e1: return None
    out = {}
    for cid, case in e1.get("cases", {}).items():
        seq = case.get("parental_sequence", "") or (get_sequence(cid) if cid in ALL_CASES else "")
        pp = case.get("parental_properties", {})
        av = case.get("all_variants", {})
        manifest.add("parental", cid, seq, f"parental {cid}")
        # Experimental humanized (Tier 1 only)
        exp_seq = case.get("experimental_humanized_sequence", "")
        if exp_seq:
            manifest.add("experimental", f"{cid}_exp", exp_seq, f"experimental humanized {cid}")
        derived = {vid: v for vid, v in av.items()
                   if v.get("parent_id") and v.get("sequence")}
        v_stats = []
        for vid, v in derived.items():
            vseq = v.get("sequence", "")
            props = v.get("properties", {})
            manifest.add("E1", f"{cid}_{vid}", vseq, f"E1 {cid} {vid}")
            n_mut = sum(1 for a, b in zip(seq, vseq) if a != b) if len(seq) == len(vseq) else -1
            cdr_muts = 0
            fr_dist = Counter()
            if len(seq) == len(vseq):
                for i, (a, b) in enumerate(zip(seq, vseq)):
                    if a != b:
                        p1 = i + 1
                        if in_cdr(p1): cdr_muts += 1
                        else: fr_dist[fr_region(p1)] += 1
            v_stats.append({
                "n_mutations": n_mut,
                "len_match": len(vseq) == len(seq),
                "cdr_mutations": cdr_muts,
                "humanness_score": props.get("humanness_score"),
                "vhh_score": props.get("vhh_score"),
                "melting_temp": props.get("melting_temp"),
                "instability_index": props.get("instability_index"),
            })
        p_human = pp.get("humanness_score")
        p_tm = pp.get("melting_temp")
        deltas_h = [vs["humanness_score"] - p_human for vs in v_stats
                    if vs["humanness_score"] is not None and p_human is not None]
        deltas_tm = [vs["melting_temp"] - p_tm for vs in v_stats
                     if vs["melting_temp"] is not None and p_tm is not None]
        methods = case.get("methods", {})
        method_counts = {}
        for m, runs in methods.items():
            if isinstance(runs, list):
                method_counts[m] = sum(r.get("n_variants", 0) for r in runs)
        out[cid] = {
            "n_variants": len(derived),
            "method_variant_counts": method_counts,
            "parental_humanness": p_human,
            "parental_tm": p_tm,
            "parental_length": len(seq),
            "mean_mutations": mean([v["n_mutations"] for v in v_stats if v["n_mutations"] >= 0]),
            "mean_humanness": mean([v["humanness_score"] for v in v_stats]),
            "mean_delta_humanness": mean(deltas_h),
            "std_delta_humanness": std(deltas_h),
            "mean_tm": mean([v["melting_temp"] for v in v_stats]),
            "mean_delta_tm": mean(deltas_tm),
            "len_match_rate": mean([1.0 if v["len_match"] else 0.0 for v in v_stats]),
            "cdr_violation_rate": mean([1.0 if v["cdr_mutations"] > 0 else 0.0 for v in v_stats]),
        }
    return out


# ── E2 Statistics ────────────────────────────────────────────────────
def stats_e2(e2, label, manifest):
    """Extract per-case stats from E2 LLM-only results.
    CRITICAL: mutations/humanized_sequence live inside r['response'], not at top level."""
    if not e2: return None
    model = e2.get("model", "unknown")
    out = {"model": model, "cases": {}, "total_cost_usd": e2.get("estimated_cost_usd", 0)}
    for cid, case in e2.get("cases", {}).items():
        parental_len = case.get("parental_length", 0)
        parent_seq = get_sequence(cid) if cid in ALL_CASES else ""
        is_vhh = cid in TIER2
        runs = case.get("runs", [])
        consensus = case.get("consensus", {})
        run_stats = []
        mutation_sets = []
        germlines = []
        for r in runs:
            # E2 nests LLM output under 'response'
            resp = r.get("response", {})
            if resp.get("parse_error"):
                run_stats.append({"parse_error": True})
                continue
            hseq = resp.get("humanized_sequence", "")
            muts = resp.get("mutations", [])
            germline = resp.get("germline_vgene", "")
            # If mutations list is empty but we have sequences, recompute
            if not muts and parent_seq and hseq and len(parent_seq) == len(hseq):
                muts = diff_sequences(parent_seq, hseq)
            # If mutations list exists but is from LLM, also diff sequences for ground truth count
            seq_muts = diff_sequences(parent_seq, hseq) if parent_seq and hseq and len(parent_seq) == len(hseq) else []
            n_seq_mutations = len(seq_muts)
            # Manifest
            if hseq:
                manifest.add(label, f"{cid}_{label}_r{r.get('run',0)}", hseq,
                             f"{label} {cid} run{r.get('run',0)}")
            # Mutation set for Jaccard
            mut_keys = frozenset((m.get("pos"), m.get("from"), m.get("to")) for m in muts)
            mutation_sets.append(mut_keys)
            germlines.append(germline)
            # Length check
            len_match = len(hseq) == parental_len if hseq else False
            # CDR violations
            cdr_muts = sum(1 for m in muts if in_cdr(m.get("pos", 0)))
            # VHH hallmark violations
            hallmark_v = sum(1 for m in muts if m.get("pos") in VHH_HALLMARK_POSITIONS) if is_vhh else 0
            # Germline match with known family
            known_vgene = ALL_CASES.get(cid, {}).get("vgene", "")
            germline_match = 1 if (known_vgene and germline and known_vgene.lower() in germline.lower()) else 0
            run_stats.append({
                "n_mutations_llm": len(muts),
                "n_mutations_seq": n_seq_mutations,
                "len_match": len_match,
                "seq_length": len(hseq),
                "cdr_mutations": cdr_muts,
                "hallmark_violations": hallmark_v,
                "germline": germline,
                "germline_match": germline_match,
                "confidence": resp.get("confidence", ""),
            })
        # Pairwise Jaccard
        valid_sets = [s for s in mutation_sets if s]
        pairwise_j = []
        for i in range(len(valid_sets)):
            for j in range(i + 1, len(valid_sets)):
                pairwise_j.append(jaccard(valid_sets[i], valid_sets[j]))
        unique_germlines = set(g for g in germlines if g)
        n_high = len(consensus.get("high_confidence_3of3", []))
        n_med = len(consensus.get("medium_confidence_2of3", []))
        n_low = len(consensus.get("low_confidence_1of3", []))
        out["cases"][cid] = {
            "parse_success_rate": mean([0.0 if rs.get("parse_error") else 1.0 for rs in run_stats]),
            "mean_mutations_llm": mean([rs["n_mutations_llm"] for rs in run_stats if "n_mutations_llm" in rs]),
            "mean_mutations_seq": mean([rs["n_mutations_seq"] for rs in run_stats if "n_mutations_seq" in rs]),
            "len_match_rate": mean([1.0 if rs.get("len_match") else 0.0 for rs in run_stats if "len_match" in rs]),
            "mean_seq_length": mean([rs.get("seq_length") for rs in run_stats if rs.get("seq_length")]),
            "parental_length": parental_len,
            "cdr_violation_rate": mean([1.0 if rs.get("cdr_mutations", 0) > 0 else 0.0
                                        for rs in run_stats if "cdr_mutations" in rs]),
            "mean_cdr_mutations": mean([rs.get("cdr_mutations", 0) for rs in run_stats if "cdr_mutations" in rs]),
            "hallmark_violation_rate": mean([1.0 if rs.get("hallmark_violations", 0) > 0 else 0.0
                                             for rs in run_stats if "hallmark_violations" in rs]) if is_vhh else None,
            "germline_match_rate": mean([rs.get("germline_match", 0) for rs in run_stats if "germline_match" in rs]),
            "mean_jaccard": mean(pairwise_j),
            "n_unique_germlines": len(unique_germlines),
            "germlines": sorted(unique_germlines),
            "consensus_high": n_high,
            "consensus_med": n_med,
            "consensus_low": n_low,
            "inter_run_agreement": consensus.get("inter_run_agreement"),
            "tokens_in": sum(r.get("tokens_in", 0) for r in runs),
            "tokens_out": sum(r.get("tokens_out", 0) for r in runs),
            "total_time_s": sum(r.get("time_s", 0) for r in runs),
        }
    out["aggregate"] = aggregate_e2(out["cases"])
    return out


def aggregate_e2(cases):
    all_vals = defaultdict(list)
    for cid, cs in cases.items():
        for k in ["parse_success_rate", "mean_mutations_llm", "mean_mutations_seq",
                   "len_match_rate", "cdr_violation_rate", "mean_jaccard",
                   "inter_run_agreement", "germline_match_rate"]:
            v = cs.get(k)
            if v is not None: all_vals[k].append(v)
    tier1 = {k: v for k, v in cases.items() if k.startswith("T1")}
    tier2 = {k: v for k, v in cases.items() if k.startswith("T2")}
    return {
        "n_cases": len(cases),
        "mean_parse_success": mean(all_vals["parse_success_rate"]),
        "mean_len_match_rate": mean(all_vals["len_match_rate"]),
        "mean_mutations_llm": mean(all_vals["mean_mutations_llm"]),
        "mean_mutations_seq": mean(all_vals["mean_mutations_seq"]),
        "mean_jaccard": mean(all_vals["mean_jaccard"]),
        "mean_inter_run_agreement": mean(all_vals["inter_run_agreement"]),
        "mean_cdr_violation_rate": mean(all_vals["cdr_violation_rate"]),
        "mean_germline_match_rate": mean(all_vals["germline_match_rate"]),
        "tier1_mean_jaccard": mean([cs.get("mean_jaccard") for cs in tier1.values()
                                    if cs.get("mean_jaccard") is not None]),
        "tier2_mean_jaccard": mean([cs.get("mean_jaccard") for cs in tier2.values()
                                    if cs.get("mean_jaccard") is not None]),
    }


# ── E3 Statistics ────────────────────────────────────────────────────
def extract_tool_usage(trace):
    """Robust tool accounting across trace schemas."""
    if not trace: return [], [], 0, {}, 0
    tool_calls = [t for t in trace if isinstance(t, dict) and t.get("tool")]
    tool_names = [t.get("tool") for t in tool_calls]
    tool_errors = sum(1 for t in tool_calls if t.get("status") == "error")
    tool_freq = dict(Counter(tool_names))
    unique_tools = len(set(tool_names))
    return tool_calls, tool_names, tool_errors, tool_freq, unique_tools


def classify_strategy(trace):
    """Classify agent strategy: score-first, mutate-first, or iterative."""
    score_tools = {"compute_humanness", "compute_stability", "compute_nb_properties"}
    mutate_tools = {"humanize_sapiens", "humanize_abnativ", "humanize_hudiff",
                    "register_samples"}
    tool_names = [t.get("tool") for t in trace if isinstance(t, dict) and t.get("tool")]
    first_score = next((i for i, t in enumerate(tool_names) if t in score_tools), 999)
    first_mutate = next((i for i, t in enumerate(tool_names) if t in mutate_tools), 999)
    score_count = sum(1 for t in tool_names if t in score_tools)
    mutate_count = sum(1 for t in tool_names if t in mutate_tools)
    if score_count > mutate_count and first_score < first_mutate:
        return "score_first"
    if mutate_count > 0 and score_count > mutate_count:
        return "iterative"
    return "mutate_first"


def stats_e3(e3, label, manifest):
    if not e3: return None
    model = e3.get("model", "unknown")
    out = {"model": model, "cases": {}, "total_cost_usd": e3.get("estimated_cost_usd", 0)}
    for cid, case in e3.get("cases", {}).items():
        seq = case.get("parental_sequence", "") or (get_sequence(cid) if cid in ALL_CASES else "")
        runs = case.get("runs", [])
        run_stats = []
        strategies = []
        for r in runs:
            av = r.get("all_variants", {})
            trace = r.get("trace", [])
            derived = {vid: v for vid, v in av.items()
                       if v and v.get("parent_id") and v.get("sequence")}
            # Tool usage
            tool_calls, tool_names, tool_errors, tool_freq, unique_tools = extract_tool_usage(trace)
            strategy = classify_strategy(trace)
            strategies.append(strategy)
            # Variant analysis
            v_stats = []
            for vid, v in derived.items():
                vseq = v.get("sequence", "")
                props = v.get("properties", {})
                manifest.add(label, f"{cid}_{label}_r{runs.index(r)}_{vid}", vseq,
                             f"{label} {cid} {vid}")
                n_mut = sum(1 for a, b in zip(seq, vseq) if a != b) if len(seq) == len(vseq) else -1
                cdr_muts = 0
                if len(seq) == len(vseq):
                    cdr_muts = sum(1 for i, (a, b) in enumerate(zip(seq, vseq))
                                   if a != b and in_cdr(i + 1))
                v_stats.append({
                    "n_mutations": n_mut,
                    "len_match": len(vseq) == len(seq),
                    "humanness_score": props.get("humanness_score"),
                    "melting_temp": props.get("melting_temp"),
                    "cdr_mutations": cdr_muts,
                })
            # Pareto efficiency: count non-dominated variants on humanness vs Tm
            pareto_count = 0
            h_vals = [(vs.get("humanness_score"), vs.get("melting_temp")) for vs in v_stats]
            for i, (h1, t1) in enumerate(h_vals):
                if h1 is None or t1 is None: continue
                dominated = False
                for j, (h2, t2) in enumerate(h_vals):
                    if i == j or h2 is None or t2 is None: continue
                    if h2 >= h1 and t2 >= t1 and (h2 > h1 or t2 > t1):
                        dominated = True; break
                if not dominated: pareto_count += 1
            run_stats.append({
                "n_variants": len(derived),
                "n_tool_calls": len(tool_calls),
                "unique_tools": unique_tools,
                "tool_freq": tool_freq,
                "tool_errors": tool_errors,
                "strategy": strategy,
                "n_turns": r.get("turns", len(trace)),
                "tokens_in": r.get("tokens_in", 0),
                "tokens_out": r.get("tokens_out", 0),
                "time_s": r.get("time_s", 0),
                "mean_mutations": mean([vs["n_mutations"] for vs in v_stats if vs["n_mutations"] >= 0]),
                "len_match_rate": mean([1.0 if vs["len_match"] else 0.0 for vs in v_stats]) if v_stats else None,
                "mean_humanness": mean([vs["humanness_score"] for vs in v_stats]),
                "mean_tm": mean([vs["melting_temp"] for vs in v_stats]),
                "cdr_violation_rate": mean([1.0 if vs["cdr_mutations"] > 0 else 0.0 for vs in v_stats]) if v_stats else None,
                "pareto_count": pareto_count,
            })
        # Aggregate tool usage
        all_tool_freq = Counter()
        for rs in run_stats:
            all_tool_freq.update(rs.get("tool_freq", {}))
        strategy_dist = dict(Counter(strategies))
        out["cases"][cid] = {
            "mean_variants_per_run": mean([rs["n_variants"] for rs in run_stats]),
            "mean_tool_calls": mean([rs["n_tool_calls"] for rs in run_stats]),
            "mean_unique_tools": mean([rs["unique_tools"] for rs in run_stats]),
            "mean_turns": mean([rs["n_turns"] for rs in run_stats]),
            "mean_tool_errors": mean([rs["tool_errors"] for rs in run_stats]),
            "tool_error_rate": mean([rs["tool_errors"] / max(rs["n_tool_calls"], 1) for rs in run_stats]),
            "aggregate_tool_freq": dict(all_tool_freq.most_common()),
            "strategy_distribution": strategy_dist,
            "mean_mutations": mean([rs["mean_mutations"] for rs in run_stats if rs["mean_mutations"] is not None]),
            "len_match_rate": mean([rs["len_match_rate"] for rs in run_stats if rs["len_match_rate"] is not None]),
            "mean_humanness": mean([rs["mean_humanness"] for rs in run_stats if rs["mean_humanness"] is not None]),
            "mean_tm": mean([rs["mean_tm"] for rs in run_stats if rs["mean_tm"] is not None]),
            "cdr_violation_rate": mean([rs["cdr_violation_rate"] for rs in run_stats if rs["cdr_violation_rate"] is not None]),
            "mean_pareto_count": mean([rs["pareto_count"] for rs in run_stats]),
            "tokens_in": sum(rs["tokens_in"] for rs in run_stats),
            "tokens_out": sum(rs["tokens_out"] for rs in run_stats),
            "total_time_s": sum(rs["time_s"] for rs in run_stats),
        }
    out["aggregate"] = aggregate_e3(out["cases"])
    return out


def aggregate_e3(cases):
    keys = ["mean_variants_per_run", "mean_tool_calls", "mean_unique_tools",
            "mean_turns", "tool_error_rate", "mean_mutations",
            "len_match_rate", "mean_humanness", "mean_tm", "cdr_violation_rate",
            "mean_pareto_count"]
    agg = {}
    for k in keys:
        vals = [cs[k] for cs in cases.values() if cs.get(k) is not None]
        agg[f"mean_{k}"] = mean(vals)
    agg["n_cases"] = len(cases)
    for tp, tl in [("T1", "tier1"), ("T2", "tier2")]:
        tc = {k: v for k, v in cases.items() if k.startswith(tp)}
        agg[f"{tl}_mean_humanness"] = mean([c["mean_humanness"] for c in tc.values() if c.get("mean_humanness") is not None])
        agg[f"{tl}_mean_variants"] = mean([c["mean_variants_per_run"] for c in tc.values() if c.get("mean_variants_per_run") is not None])
    return agg


# ── E4 Statistics ────────────────────────────────────────────────────
def stats_e4(e4):
    if not e4: return None
    scores = e4.get("scores", [])
    out = {"n_sequences": len(scores)}
    groups = defaultdict(list)
    for s in scores:
        label = s.get("label", "")
        if "parental" in label: src = "parental"
        elif "experimental" in label: src = "experimental"
        elif "_sapiens" in label: src = "e1_sapiens"
        elif "_abnativ" in label: src = "e1_abnativ"
        elif "_hudiff" in label: src = "e1_hudiff"
        elif "_claude_" in label: src = "e3_claude"
        elif "_ft_" in label: src = "e3_ft"
        else: src = "other"
        h = s.get("humanness", {})
        st = s.get("stability", {})
        groups[src].append({
            "humanness_score": h.get("humanness_score"),
            "vhh_score": h.get("vhh_score"),
            "melting_temp": st.get("melting_temp"),
            "instability_index": st.get("instability_index"),
        })
    source_stats = {}
    for src, entries in groups.items():
        source_stats[src] = {
            "n": len(entries),
            "mean_humanness": mean([e["humanness_score"] for e in entries]),
            "std_humanness": std([e["humanness_score"] for e in entries]),
            "mean_vhh_score": mean([e["vhh_score"] for e in entries]),
            "mean_tm": mean([e["melting_temp"] for e in entries]),
            "mean_instability": mean([e["instability_index"] for e in entries]),
        }
    out["by_source"] = source_stats
    # Spearman correlation (optional)
    try:
        from scipy.stats import spearmanr
        all_h = [s.get("humanness", {}).get("humanness_score") for s in scores]
        all_v = [s.get("humanness", {}).get("vhh_score") for s in scores]
        pairs = [(h, v) for h, v in zip(all_h, all_v) if h is not None and v is not None]
        if len(pairs) > 2:
            rho, pval = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
            out["humanness_vhh_spearman_rho"] = round(rho, 4)
            out["humanness_vhh_spearman_p"] = round(pval, 6)
    except ImportError:
        pass
    return out


# ── E5 Statistics ────────────────────────────────────────────────────
def stats_e5(e5):
    if not e5: return None
    analysis = e5.get("analysis", {})
    summary = e5.get("summary", {})
    out = {"summary": summary, "cases": {}}
    for cid, case in analysis.items():
        n_exp = case.get("n_experimental_mutations", 0)
        sources = defaultdict(lambda: {"ors": [], "aors": [], "n_proposed": [], "errors": 0})
        for key, val in case.items():
            if key in ("case_id", "n_experimental_mutations"): continue
            if not isinstance(val, dict): continue
            if key.startswith("llm_only"): src = "llm_only"
            elif key.startswith("llm_claude"): src = "llm_claude"
            elif key.startswith("llm_ft"): src = "llm_ft"
            elif key.startswith("agent_gpt"): src = "agent_gpt"
            elif key.startswith("agent_claude"): src = "agent_claude"
            elif key.startswith("agent_ft"): src = "agent_ft"
            else: src = key.rsplit("_r", 1)[0] if "_r" in key else key
            if val.get("error"):
                sources[src]["errors"] += 1
            else:
                if val.get("OR") is not None: sources[src]["ors"].append(val["OR"])
                if val.get("AOR") is not None: sources[src]["aors"].append(val["AOR"])
                if val.get("n_proposed") is not None: sources[src]["n_proposed"].append(val["n_proposed"])
        per_source = {}
        for src, data in sources.items():
            per_source[src] = {
                "mean_OR": mean(data["ors"]),
                "mean_AOR": mean(data["aors"]),
                "mean_n_proposed": mean(data["n_proposed"]),
                "n_runs": len(data["ors"]),
                "n_errors": data["errors"],
            }
        out["cases"][cid] = {"n_experimental_mutations": n_exp, "sources": per_source}
    # Global per-source aggregates
    global_sources = defaultdict(lambda: {"ors": [], "aors": []})
    for cid, cdata in out["cases"].items():
        for src, sdata in cdata["sources"].items():
            if sdata["mean_OR"] is not None: global_sources[src]["ors"].append(sdata["mean_OR"])
            if sdata["mean_AOR"] is not None: global_sources[src]["aors"].append(sdata["mean_AOR"])
    out["global_by_source"] = {
        src: {"mean_OR": mean(d["ors"]), "mean_AOR": mean(d["aors"]), "n_cases": len(d["ors"])}
        for src, d in global_sources.items()
    }
    return out


# ── Cross-cutting comparisons ────────────────────────────────────────
def cross_comparisons(e1_stats, e2_dict, e3_dict, e5_stats):
    out = {}
    # Backbone effect on humanness (E3)
    for bb, key in [("gpt", "e3a"), ("claude", "e3b"), ("ft", "e3c")]:
        e3 = e3_dict.get(key)
        if e3:
            agg = e3.get("aggregate", {})
            out[f"e3_{bb}_mean_humanness"] = agg.get("mean_mean_humanness")
            out[f"e3_{bb}_mean_tm"] = agg.get("mean_mean_tm")
    # E2 backbone comparison
    for bb, key in [("gpt", "e2a"), ("claude", "e2b"), ("ft", "e2c")]:
        e2 = e2_dict.get(key)
        if e2:
            agg = e2.get("aggregate", {})
            out[f"e2_{bb}_mean_mutations"] = agg.get("mean_mutations_seq")
            out[f"e2_{bb}_mean_jaccard"] = agg.get("mean_jaccard")
            out[f"e2_{bb}_mean_len_match"] = agg.get("mean_len_match_rate")
    # E5 OR by source
    if e5_stats and e5_stats.get("global_by_source"):
        gs = e5_stats["global_by_source"]
        out["or_by_source"] = {src: d.get("mean_OR") for src, d in gs.items()}
        out["aor_by_source"] = {src: d.get("mean_AOR") for src, d in gs.items()}
    # Variant-level Hamming distance within vs across E3 conditions
    # (deferred to viz pipeline -- needs full sequences)
    # Cost summary
    costs = {}
    for lbl, stats in {**e2_dict, **e3_dict}.items():
        if stats and "total_cost_usd" in stats:
            costs[lbl] = stats["total_cost_usd"]
    out["costs_usd"] = costs
    return out


# ── Terminal output ──────────────────────────────────────────────────
def print_table(title, rows):
    if not rows: return
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    headers = rows[0]
    col_w = [max(len(str(row[i])) for row in rows) + 2 for i in range(len(headers))]
    line = "  ".join(f"{{:<{w}}}" for w in col_w)
    print(line.format(*[str(h) for h in headers]))
    print("-" * sum(col_w))
    for row in rows[1:]:
        print(line.format(*[str(v) for v in row]))


def print_summary(all_stats):
    print("\n" + "#" * 70)
    print("#  EXPERIMENT SUMMARY STATISTICS")
    print("#" * 70)
    # E1
    e1 = all_stats.get("e1")
    if e1:
        rows = [["Case", "Vars", "MeanMut", "H_parent", "H_variant", "dH", "Tm_p", "Tm_v", "LenOK"]]
        for cid, cs in e1.items():
            rows.append([cid[:16], cs["n_variants"], fmt(cs["mean_mutations"], 1),
                         fmt(cs["parental_humanness"]), fmt(cs["mean_humanness"]),
                         fmt(cs["mean_delta_humanness"]), fmt(cs["parental_tm"], 1),
                         fmt(cs["mean_tm"], 1), fmt(cs["len_match_rate"])])
        print_table("E1: Tool-Only Baselines", rows)
    # E2 conditions
    for label, key in [("E2a GPT-4.1-mini", "e2a"), ("E2b Claude Haiku", "e2b"),
                        ("E2c Fine-tuned", "e2c")]:
        e2 = all_stats.get(key)
        if not e2: continue
        agg = e2.get("aggregate", {})
        print(f"\n--- {label} (model: {e2.get('model','?')}) ---")
        print(f"  Parse success:  {fmt(agg.get('mean_parse_success'))}")
        print(f"  Length match:   {fmt(agg.get('mean_len_match_rate'))}")
        print(f"  Mean muts (LLM): {fmt(agg.get('mean_mutations_llm'), 1)}")
        print(f"  Mean muts (seq): {fmt(agg.get('mean_mutations_seq'), 1)}")
        print(f"  Mean Jaccard:   {fmt(agg.get('mean_jaccard'))}")
        print(f"  CDR violations: {fmt(agg.get('mean_cdr_violation_rate'))}")
        print(f"  Germline match: {fmt(agg.get('mean_germline_match_rate'))}")
        print(f"  Cost: ${e2.get('total_cost_usd', 0):.4f}")
        rows = [["Case", "Muts_LLM", "Muts_seq", "LenOK", "Jaccard", "CDR", "Germline", "3/3", "2/3"]]
        for cid, cs in e2.get("cases", {}).items():
            rows.append([cid[:16], fmt(cs["mean_mutations_llm"], 1), fmt(cs["mean_mutations_seq"], 1),
                         fmt(cs["len_match_rate"]), fmt(cs["mean_jaccard"]),
                         fmt(cs["cdr_violation_rate"]), fmt(cs["germline_match_rate"]),
                         cs.get("consensus_high", 0), cs.get("consensus_med", 0)])
        print_table(f"{label}: Per-case", rows)
    # E3 conditions
    for label, key in [("E3a GPT Agent", "e3a"), ("E3b Claude Agent", "e3b"),
                        ("E3c FT Agent", "e3c")]:
        e3 = all_stats.get(key)
        if not e3: continue
        agg = e3.get("aggregate", {})
        print(f"\n--- {label} (model: {e3.get('model','?')}) ---")
        print(f"  Mean variants/run: {fmt(agg.get('mean_mean_variants_per_run'), 1)}")
        print(f"  Mean tool calls:   {fmt(agg.get('mean_mean_tool_calls'), 1)}")
        print(f"  Mean unique tools: {fmt(agg.get('mean_mean_unique_tools'), 1)}")
        print(f"  Mean turns:        {fmt(agg.get('mean_mean_turns'), 1)}")
        print(f"  Tool error rate:   {fmt(agg.get('mean_tool_error_rate'))}")
        print(f"  Mean humanness:    {fmt(agg.get('mean_mean_humanness'))}")
        print(f"  Mean Tm:           {fmt(agg.get('mean_mean_tm'), 1)}")
        print(f"  CDR violations:    {fmt(agg.get('mean_cdr_violation_rate'))}")
        print(f"  Pareto-optimal:    {fmt(agg.get('mean_mean_pareto_count'), 1)}")
        print(f"  Cost: ${e3.get('total_cost_usd', 0):.4f}")
        rows = [["Case", "Vars", "Tools", "Turns", "Muts", "Human", "Tm", "CDR", "Pareto", "Strategy"]]
        for cid, cs in e3.get("cases", {}).items():
            strat = max(cs.get("strategy_distribution", {"?": 1}),
                        key=cs.get("strategy_distribution", {"?": 1}).get)
            rows.append([cid[:16], fmt(cs["mean_variants_per_run"], 1),
                         fmt(cs["mean_tool_calls"], 1), fmt(cs["mean_turns"], 1),
                         fmt(cs["mean_mutations"], 1), fmt(cs["mean_humanness"]),
                         fmt(cs["mean_tm"], 1), fmt(cs["cdr_violation_rate"]),
                         fmt(cs["mean_pareto_count"], 1), strat[:12]])
        print_table(f"{label}: Per-case", rows)
    # E5
    e5 = all_stats.get("e5")
    if e5 and e5.get("global_by_source"):
        rows = [["Source", "MeanOR", "MeanAOR", "N_cases"]]
        for src, d in e5["global_by_source"].items():
            rows.append([src, fmt(d.get("mean_OR")), fmt(d.get("mean_AOR")), d.get("n_cases", 0)])
        print_table("E5: Mutation Overlap (OR/AOR by source)", rows)
    # Costs
    cc = all_stats.get("cross_comparisons", {})
    if cc.get("costs_usd"):
        print(f"\n--- Cost summary ---")
        for lbl, cost in cc["costs_usd"].items():
            print(f"  {lbl}: ${cost:.4f}")


# ── Main ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Summary statistics for all experiments")
    ap.add_argument("--e1", default=None)
    ap.add_argument("--e2a", default=None, help="E2 GPT vanilla")
    ap.add_argument("--e2b", default=None, help="E2 Claude")
    ap.add_argument("--e2c", default=None, help="E2 fine-tuned")
    ap.add_argument("--e3a", default=None, help="E3 GPT agent")
    ap.add_argument("--e3b", default=None, help="E3 Claude agent")
    ap.add_argument("--e3c", default=None, help="E3 fine-tuned agent")
    ap.add_argument("--e4", default=None)
    ap.add_argument("--e5", default=None)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--out", default="results/summary_stats.json")
    ap.add_argument("--manifest", default="results/embedding_manifest.tsv")
    args = ap.parse_args()
    # Auto-discover
    if args.auto or all(v is None for v in [args.e1, args.e2a, args.e2b, args.e2c,
                                             args.e3a, args.e3b, args.e3c, args.e4, args.e5]):
        print("[AUTO] Discovering result files in results/ ...")
        args.e1 = args.e1 or find_latest("e1_baselines")
        args.e2a = args.e2a or find_latest("e2_gpt41mini")
        args.e2b = args.e2b or find_latest("e2_claude_haiku")
        args.e2c = args.e2c or find_latest("e2_ft_")
        args.e3a = args.e3a or find_latest("e3_gpt41mini")
        args.e3b = args.e3b or find_latest("e3_claude")
        args.e3c = args.e3c or find_latest("e3_ft_")
        args.e4 = args.e4 or find_latest("e4_proxy")
        args.e5 = args.e5 or find_latest("e5_overlap")
        # Legacy naming fallback
        if not args.e2a: args.e2a = find_latest("e2_llm_only")
        if not args.e3a: args.e3a = find_latest("e3_agent")
        for attr in ["e1", "e2a", "e2b", "e2c", "e3a", "e3b", "e3c", "e4", "e5"]:
            v = getattr(args, attr)
            print(f"  {attr}: {v or '(not found)'}")
    # Load
    e1_data = load_json(args.e1)
    e2a_data = load_json(args.e2a)
    e2b_data = load_json(args.e2b)
    e2c_data = load_json(args.e2c)
    e3a_data = load_json(args.e3a)
    e3b_data = load_json(args.e3b)
    e3c_data = load_json(args.e3c)
    e4_data = load_json(args.e4)
    e5_data = load_json(args.e5)
    # Manifest collector
    manifest = ManifestCollector()
    # Process
    all_stats = {}
    all_stats["e1"] = stats_e1(e1_data, manifest)
    e2_dict, e3_dict = {}, {}
    for lbl, data in [("e2a", e2a_data), ("e2b", e2b_data), ("e2c", e2c_data)]:
        s = stats_e2(data, lbl, manifest)
        if s: all_stats[lbl] = s; e2_dict[lbl] = s
    for lbl, data in [("e3a", e3a_data), ("e3b", e3b_data), ("e3c", e3c_data)]:
        s = stats_e3(data, lbl, manifest)
        if s: all_stats[lbl] = s; e3_dict[lbl] = s
    all_stats["e4"] = stats_e4(e4_data)
    all_stats["e5"] = stats_e5(e5_data)
    all_stats["cross_comparisons"] = cross_comparisons(
        all_stats.get("e1"), e2_dict, e3_dict, all_stats.get("e5"))
    # Print
    print_summary(all_stats)
    # Save JSON
    def round_floats(obj, d=4):
        if isinstance(obj, float):
            return round(obj, d) if not math.isnan(obj) else None
        if isinstance(obj, dict): return {k: round_floats(v, d) for k, v in obj.items()}
        if isinstance(obj, list): return [round_floats(v, d) for v in obj]
        return obj
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(round_floats(all_stats), indent=2, default=str))
    sz = out_path.stat().st_size / 1024
    print(f"\n-> Saved summary to {out_path} ({sz:.1f} KB)")
    # Save manifest
    manifest.write_tsv(args.manifest)


if __name__ == "__main__":
    main()
