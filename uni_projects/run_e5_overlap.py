#!/usr/bin/env python3
"""
E5 -- Mutation overlap analysis (aggregated).
Compares proposed mutations against experimental ground truth.
Computes OR (overlap rate) and AOR (approximate overlap rate).
No server or API calls needed.

Usage:
    python run_e5_overlap.py --e2 results/e2_llm_only_*.json \
                             --e3 results/e3_agent_*.json \
                             [--e2b ...] [--e2c ...] [--e3c ...] [--e3ft ...]
"""
import argparse, json
from pathlib import Path
from collections import defaultdict
from shared import ALL_CASES, get_sequence, save_json, ts, RESULTS_DIR

AA_CLASSES = {
    "G": "small",  "A": "small",  "S": "small",  "T": "small",
    "D": "neg",    "E": "neg",
    "K": "pos",    "R": "pos",    "H": "pos",
    "N": "polar",  "Q": "polar",
    "V": "hydro",  "I": "hydro",  "L": "hydro",  "M": "hydro",
    "F": "arom",   "Y": "arom",   "W": "arom",
    "P": "pro",    "C": "cys",
}

VHH_HALLMARKS_IMGT = {37, 44, 45, 47}


def classify_aa(aa):
    return AA_CLASSES.get(aa, "other")


def compute_mutations(parental, variant):
    muts = []
    for i, (p, v) in enumerate(zip(parental, variant)):
        if p != v:
            muts.append((i + 1, p, v))
    return muts


def overlap_rate(proposed_muts, experimental_muts):
    if not proposed_muts:
        return 0.0
    exp_set = {(pos, to_aa) for pos, _, to_aa in experimental_muts}
    matches = sum(1 for pos, _, to_aa in proposed_muts if (pos, to_aa) in exp_set)
    return matches / len(proposed_muts)


def approx_overlap_rate(proposed_muts, experimental_muts):
    if not proposed_muts:
        return 0.0
    exp_by_pos = {pos: to_aa for pos, _, to_aa in experimental_muts}
    matches = 0
    for pos, _, to_aa in proposed_muts:
        if pos in exp_by_pos:
            exp_aa = exp_by_pos[pos]
            if to_aa == exp_aa or classify_aa(to_aa) == classify_aa(exp_aa):
                matches += 1
    return matches / len(proposed_muts)


def analyze_tier1_case(case_id, info, proposed_seqs):
    parental = info.get("parental_vh", "")
    experimental = info.get("humanized_vh", "")
    if not parental or not experimental:
        return {"case_id": case_id, "error": "missing parental or experimental"}
    exp_muts = compute_mutations(parental, experimental)
    results = {"case_id": case_id, "n_experimental_mutations": len(exp_muts)}
    for label, variant_seq in proposed_seqs.items():
        if len(variant_seq) != len(parental):
            results[label] = {"error": f"length mismatch: {len(variant_seq)} vs {len(parental)}"}
            continue
        prop_muts = compute_mutations(parental, variant_seq)
        results[label] = {
            "n_proposed": len(prop_muts),
            "OR": round(overlap_rate(prop_muts, exp_muts), 4),
            "AOR": round(approx_overlap_rate(prop_muts, exp_muts), 4),
            "mutations": [(p, f, t) for p, f, t in prop_muts],
        }
    return results


def analyze_tier2_case(case_id, info, proposed_seqs):
    parental = info.get("parental_vhh", "")
    if not parental:
        return {"case_id": case_id, "error": "missing parental VHH"}
    results = {"case_id": case_id}
    for label, variant_seq in proposed_seqs.items():
        if len(variant_seq) != len(parental):
            results[label] = {"error": "length mismatch"}
            continue
        muts = compute_mutations(parental, variant_seq)
        hallmark_positions = {36, 43, 44, 46}
        hallmark_mutations = [(p, f, t) for p, f, t in muts if p in hallmark_positions]
        fr2_muts = [(p, f, t) for p, f, t in muts if 38 <= p <= 54]
        hydro_to_phil = sum(1 for _, f, t in fr2_muts
                           if classify_aa(f) == "hydro"
                           and classify_aa(t) in ("polar", "pos", "neg"))
        results[label] = {
            "n_mutations": len(muts),
            "hallmark_mutations": hallmark_mutations,
            "hallmark_preserved": len(hallmark_mutations) == 0,
            "fr2_mutations": len(fr2_muts),
            "fr2_hydro_to_hydrophilic": hydro_to_phil,
        }
    return results


def extract_proposed_from_e2(e2_data, case_id):
    seqs = {}
    case = e2_data.get("cases", {}).get(case_id, {})
    for run in case.get("runs", []):
        resp = run.get("response", {})
        hseq = resp.get("humanized_sequence", "")
        if hseq:
            seqs[f"llm_only_r{run.get('run', 0)}"] = hseq
    return seqs


def extract_proposed_from_agent(agent_data, case_id, prefix="agent"):
    seqs = {}
    case = agent_data.get("cases", {}).get(case_id, {})
    for run_idx, run in enumerate(case.get("runs", [])):
        all_v = run.get("all_variants", {})
        for vid, vdata in all_v.items():
            if not vdata or not vdata.get("sequence"):
                continue
            if not vdata.get("parent_id"):
                continue
            seqs[f"{prefix}_r{run_idx}_{vid}"] = vdata["sequence"]
    return seqs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def fmt(v, d=3):
    return f"{v:.{d}f}" if v is not None else "-"


# ── Aggregation ──────────────────────────────────────────────────────

SOURCE_PREFIXES = ["llm_only", "llm_claude", "llm_ft",
                   "agent_gpt", "agent_claude", "agent_ft"]
SOURCE_LABELS = {
    "llm_only": "E2a GPT LLM",
    "llm_claude": "E2b Claude LLM",
    "llm_ft": "E2c FT LLM",
    "agent_gpt": "E3a GPT Agent",
    "agent_claude": "E3b Claude Agent",
    "agent_ft": "E3c FT Agent",
}

TIER1_CASES = [c for c, info in ALL_CASES.items() if "parental_vh" in info]
TIER2_CASES = [c for c, info in ALL_CASES.items() if "parental_vhh" in info]


def aggregate_stats(all_analysis):
    """Compute per-source, per-case, per-tier, and best-per-case stats."""
    stats = {}
    for prefix in SOURCE_PREFIXES:
        src = {"all": [], "tier1": [], "tier2": [], "by_case": {},
               "best_per_case": []}
        for cid, analysis in all_analysis.items():
            case_vals = []
            for lbl, res in analysis.items():
                if not isinstance(res, dict):
                    continue
                if not lbl.startswith(prefix):
                    continue
                if "OR" in res:
                    entry = {"OR": res["OR"], "AOR": res["AOR"],
                             "n_proposed": res["n_proposed"]}
                    src["all"].append(entry)
                    case_vals.append(entry)
                    is_t1 = cid in TIER1_CASES
                    (src["tier1"] if is_t1 else src["tier2"]).append(entry)
            if case_vals:
                src["by_case"][cid] = {
                    "n_variants": len(case_vals),
                    "mean_OR": mean([v["OR"] for v in case_vals]),
                    "mean_AOR": mean([v["AOR"] for v in case_vals]),
                    "best_OR": max(v["OR"] for v in case_vals),
                    "best_AOR": max(v["AOR"] for v in case_vals),
                }
                src["best_per_case"].append(max(v["OR"] for v in case_vals))
        if src["all"]:
            stats[prefix] = {
                "n_variants": len(src["all"]),
                "mean_OR": mean([v["OR"] for v in src["all"]]),
                "std_OR": std([v["OR"] for v in src["all"]]),
                "mean_AOR": mean([v["AOR"] for v in src["all"]]),
                "std_AOR": std([v["AOR"] for v in src["all"]]),
                "best_OR_per_case": mean(src["best_per_case"]),
                "tier1_mean_OR": mean([v["OR"] for v in src["tier1"]]),
                "tier1_mean_AOR": mean([v["AOR"] for v in src["tier1"]]),
                "tier2_n": len(src["tier2"]),
                "by_case": src["by_case"],
            }
    # Tier 2 hallmark stats
    hallmark_stats = {}
    for prefix in SOURCE_PREFIXES:
        preserved, total = 0, 0
        for cid in TIER2_CASES:
            analysis = all_analysis.get(cid, {})
            for lbl, res in analysis.items():
                if not isinstance(res, dict) or not lbl.startswith(prefix):
                    continue
                if "hallmark_preserved" in res:
                    total += 1
                    if res["hallmark_preserved"]:
                        preserved += 1
        if total:
            hallmark_stats[prefix] = {
                "preserved": preserved, "total": total,
                "rate": round(preserved / total, 3)
            }
    return stats, hallmark_stats


def print_summary(stats, hallmark_stats):
    """Compact terminal output."""
    print("\n" + "=" * 78)
    print("E5 MUTATION OVERLAP SUMMARY")
    print("=" * 78)
    print(f"{'Source':<20} {'N':>5} {'mean OR':>8} {'std':>6} "
          f"{'mean AOR':>9} {'best/case':>10} {'T1 OR':>7}")
    print("-" * 78)
    for prefix in SOURCE_PREFIXES:
        s = stats.get(prefix)
        if not s:
            continue
        label = SOURCE_LABELS.get(prefix, prefix)
        print(f"{label:<20} {s['n_variants']:>5} "
              f"{fmt(s['mean_OR']):>8} {fmt(s['std_OR']):>6} "
              f"{fmt(s['mean_AOR']):>9} "
              f"{fmt(s['best_OR_per_case']):>10} "
              f"{fmt(s['tier1_mean_OR']):>7}")
    print(f"{'Random baseline':<20} {'':>5} {'0.020':>8} {'':>6} "
          f"{'0.050':>9}")
    # Per-case breakdown for agent sources
    print("\nPer-case best OR (agent sources):")
    print(f"{'Case':<20}", end="")
    agent_srcs = [p for p in SOURCE_PREFIXES if p.startswith("agent") and p in stats]
    for p in agent_srcs:
        print(f" {SOURCE_LABELS[p]:>16}", end="")
    print()
    print("-" * (20 + 17 * len(agent_srcs)))
    all_cases_sorted = TIER1_CASES + TIER2_CASES
    for cid in all_cases_sorted:
        print(f"{cid:<20}", end="")
        for p in agent_srcs:
            bc = stats[p].get("by_case", {}).get(cid)
            val = fmt(bc["best_OR"]) if bc else "-"
            print(f" {val:>16}", end="")
        print()
    # Hallmark preservation
    if hallmark_stats:
        print("\nTier 2 VHH hallmark preservation:")
        for prefix, hs in hallmark_stats.items():
            label = SOURCE_LABELS.get(prefix, prefix)
            print(f"  {label}: {hs['preserved']}/{hs['total']} "
                  f"({hs['rate']:.0%})")


def main():
    ap = argparse.ArgumentParser(description="E5: Mutation overlap analysis")
    ap.add_argument("--e1", default=None, help="E1 results JSON")
    ap.add_argument("--e2", default=None, help="E2a results JSON")
    ap.add_argument("--e3", default=None, help="E3a (GPT) results JSON")
    ap.add_argument("--e3c", default=None, help="E3b (Claude) results JSON")
    ap.add_argument("--e2b", default=None, help="E2b (Claude LLM) results JSON")
    ap.add_argument("--e2c", default=None, help="E2c (FT LLM) results JSON")
    ap.add_argument("--e3ft", default=None, help="E3c (FT agent) results JSON")
    args = ap.parse_args()
    e2_data = json.loads(Path(args.e2).read_text()) if args.e2 else {}
    e2b_data = json.loads(Path(args.e2b).read_text()) if args.e2b else {}
    e2c_data = json.loads(Path(args.e2c).read_text()) if args.e2c else {}
    e3_data = json.loads(Path(args.e3).read_text()) if args.e3 else {}
    e3c_data = json.loads(Path(args.e3c).read_text()) if args.e3c else {}
    e3ft_data = json.loads(Path(args.e3ft).read_text()) if args.e3ft else {}
    all_analysis = {}
    for cid, info in ALL_CASES.items():
        proposed_seqs = {}
        if e2_data:
            proposed_seqs.update(extract_proposed_from_e2(e2_data, cid))
        if e2b_data:
            for k, v in extract_proposed_from_e2(e2b_data, cid).items():
                proposed_seqs[k.replace("llm_only", "llm_claude")] = v
        if e2c_data:
            for k, v in extract_proposed_from_e2(e2c_data, cid).items():
                proposed_seqs[k.replace("llm_only", "llm_ft")] = v
        if e3_data:
            proposed_seqs.update(
                extract_proposed_from_agent(e3_data, cid, "agent_gpt"))
        if e3c_data:
            proposed_seqs.update(
                extract_proposed_from_agent(e3c_data, cid, "agent_claude"))
        if e3ft_data:
            proposed_seqs.update(
                extract_proposed_from_agent(e3ft_data, cid, "agent_ft"))
        if not proposed_seqs:
            continue
        is_tier1 = "parental_vh" in info
        if is_tier1:
            analysis = analyze_tier1_case(cid, info, proposed_seqs)
        else:
            analysis = analyze_tier2_case(cid, info, proposed_seqs)
        all_analysis[cid] = analysis
    # Aggregate
    stats, hallmark_stats = aggregate_stats(all_analysis)
    print_summary(stats, hallmark_stats)
    # Save full results (raw per-variant data preserved for viz)
    summary = {
        "experiment": "E5_mutation_overlap",
        "analysis": all_analysis,
        "summary": {
            "per_source": stats,
            "hallmark_preservation": hallmark_stats,
            "random_baseline_OR": 0.02,
            "random_baseline_AOR": 0.05,
        }
    }
    outpath = RESULTS_DIR / f"e5_overlap_{ts()}.json"
    save_json(summary, outpath)
    print(f"\nSaved {outpath}")


if __name__ == "__main__":
    main()