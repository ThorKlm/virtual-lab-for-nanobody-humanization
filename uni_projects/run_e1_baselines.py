#!/usr/bin/env python3
"""
E1 -- Standalone tool baselines (no agent).
Runs each humanization tool individually on each parental sequence.
Tools: AbNatiV humanization, Sapiens, HuDiff-Nb (5x stochastic).
No LLM involved; direct server tool calls with manual configuration.

Results JSON is self-contained: variant sequences, scores, FASTA all inline.

Usage:
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    python run_e1_baselines.py [--host localhost] [--port 9000]
"""
import argparse, json, time
from shared import (ToolServerClient, safe_call, save_json, ts,
                    ALL_CASES, get_sequence, RESULTS_DIR, ping_server)

METHODS = ["sapiens", "abnativ", "hudiff"]
HUDIFF_REPEATS = 5
N_VARIANTS = 5


def register_parental(client, case_id, seq):
    """Register parental sequence and return sample_id."""
    r = safe_call(client, "register_samples", {
        "samples": {case_id: seq},
        "sample_type": "nanobody"
    })
    if r.get("status") != "success":
        print(f"  ERROR registering {case_id}: {r}")
        return None
    mapping = r.get("mapping", {})
    sid = list(mapping.keys())[0] if mapping else None
    if not sid:
        print(f"  WARNING: empty mapping. Full response: {json.dumps(r)[:300]}")
    print(f"  registered {case_id} -> {sid}")
    return sid


def fetch_sample_full(client, sample_id):
    """Single call to get sequence + all accumulated properties."""
    r = safe_call(client, "get_sample_data", {"sample_id": sample_id})
    if r.get("status") != "success":
        return None
    return {
        "sample_id": sample_id,
        "sequence": r.get("sequence", r.get("smiles", "")),
        "name": r.get("name", ""),
        "parent_id": r.get("parent_id"),
        "properties": r.get("properties", {}),
        "flags": r.get("flags", []),
    }


def fetch_variant_data(client, variant_ids):
    """Fetch full data for all variants. Returns {sid: {sequence, properties, ...}}."""
    data = {}
    for vid in variant_ids:
        info = fetch_sample_full(client, vid)
        data[vid] = info
    n_ok = sum(1 for v in data.values() if v and v.get("sequence"))
    return data, n_ok


def run_humanization(client, sid, method, n_variants=N_VARIANTS):
    """Call generate_humanized with the given method."""
    t0 = time.time()
    r = safe_call(client, "generate_humanized", {
        "sample_ids": [sid],
        "n_variants": n_variants,
        "method": method,
    })
    dt = time.time() - t0
    print(f"    {method}: {dt:.1f}s | status={r.get('status')}")
    return r


def score_variants(client, variant_ids):
    """Run humanness + stability + properties scoring on a batch."""
    results = {}
    if not variant_ids:
        return results
    for tool in ["compute_humanness", "compute_stability", "compute_nb_properties"]:
        r = safe_call(client, tool, {"sample_ids": variant_ids})
        results[tool] = r
    return results


def run_case(client, case_id):
    """Run all baseline methods on a single case. Returns self-contained results."""
    seq = get_sequence(case_id)
    info = ALL_CASES[case_id]
    print(f"\n{'='*60}")
    print(f"Case: {case_id} ({info.get('name','')})")
    print(f"  seq length: {len(seq)}")
    sid = register_parental(client, case_id, seq)
    if not sid:
        return {"case_id": case_id, "error": "registration failed"}
    # Score parental
    score_variants(client, [sid])
    parental_full = fetch_sample_full(client, sid)
    case_results = {
        "case_id": case_id,
        "name": info.get("name", ""),
        "origin": info.get("origin", info.get("source", "")),
        "vgene": info.get("vgene", ""),
        "parental_id": sid,
        "parental_sequence": seq,
        "parental_properties": parental_full.get("properties", {}) if parental_full else {},
        "methods": {},
        "all_variants": {},  # {sid: {sequence, properties, ...}}
    }
    exp_vh = info.get("humanized_vh") or info.get("humanized_vhh")
    if exp_vh:
        case_results["experimental_humanized_sequence"] = exp_vh
    all_variant_ids = [sid]
    for method in METHODS:
        repeats = HUDIFF_REPEATS if method == "hudiff" else 1
        method_results = []
        for rep in range(repeats):
            tag = f"{method}_r{rep}" if repeats > 1 else method
            print(f"  [{tag}] humanizing...")
            r = run_humanization(client, sid, method)
            variant_ids = []
            for entry in r.get("results", []):
                variant_ids.extend(entry.get("variant_ids", []))
            # Score before fetching so properties are populated
            score_variants(client, variant_ids)
            # Now fetch sequence + properties in one call per variant
            variant_data, n_ok = fetch_variant_data(client, variant_ids)
            print(f"    -> {len(variant_ids)} variants, {n_ok} with sequences+scores")
            method_results.append({
                "repeat": rep,
                "variant_ids": variant_ids,
                "variants": variant_data,
                "n_variants": len(variant_ids),
            })
            case_results["all_variants"].update(variant_data)
            all_variant_ids.extend(variant_ids)
        case_results["methods"][method] = method_results
    # FASTA export of everything
    fasta_r = safe_call(client, "export_sequences",
                        {"sample_ids": all_variant_ids})
    case_results["fasta"] = fasta_r.get("fasta", "")
    n_total = len(case_results["all_variants"])
    print(f"  case complete: {n_total} total variants captured")
    return case_results


def summarize(all_results):
    """Print compact summary table."""
    print(f"\n{'='*70}")
    print(f"{'Case':<20} {'Sapiens':>8} {'AbNatiV':>8} {'HuDiff':>8} {'Total':>8}")
    print(f"{'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cid, cr in all_results.items():
        if "error" in cr:
            print(f"{cid:<20} ERROR: {cr['error']}")
            continue
        counts = {}
        for method, runs in cr.get("methods", {}).items():
            counts[method] = sum(r.get("n_variants", 0) for r in runs)
        total = sum(counts.values())
        print(f"{cid:<20} {counts.get('sapiens',0):>8} "
              f"{counts.get('abnativ',0):>8} {counts.get('hudiff',0):>8} "
              f"{total:>8}")


def main():
    ap = argparse.ArgumentParser(description="E1: Standalone tool baselines")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cases", nargs="*", default=None,
                    help="Subset of case IDs to run (default: all)")
    args = ap.parse_args()
    client = ToolServerClient(args.host, args.port)
    client.connect()
    print(f"Connected to {args.host}:{args.port}")
    if not ping_server(client):
        print("Cannot reach server. Is the SSH tunnel open and server running?")
        return
    safe_call(client, "clear_experiment")
    cases = args.cases or list(ALL_CASES.keys())
    all_results = {}
    t0 = time.time()
    for cid in cases:
        all_results[cid] = run_case(client, cid)
    dt = time.time() - t0
    summarize(all_results)
    outpath = RESULTS_DIR / f"e1_baselines_{ts()}.json"
    save_json({"experiment": "E1_standalone_baselines",
               "cases": all_results,
               "total_time_s": round(dt, 1)}, outpath)
    client.disconnect()
    print(f"\nE1 complete: {len(cases)} cases in {dt:.0f}s")
    print(f"Results: {outpath}")


if __name__ == "__main__":
    main()
