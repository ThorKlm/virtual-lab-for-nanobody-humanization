#!/usr/bin/env python3
"""
E4 -- Proxy concordance evaluation (cached, incremental).
Computes full proxy panel on every unique sequence from E1-E3 + ground truth.
Skips already-computed axes via a persistent local cache (e4_cache.json).
Pre-populates cache from inline properties stored in E1/E3 result JSONs.

Axes:
  1. AbNatiV humanness score       (humanness_score)
  2. AbNatiV VHH nativeness        (vhh_nativeness, Tier 2)
  3. NanoMelt predicted Tm          (melting_temp)
  4. Biophysical properties         (pI, instability, GRAVY, MW)
  5. CamSol solubility              (solubility)
  6. ESM-2 embeddings               (embedding -- for distance computation)

Usage:
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    python run_e4_proxy.py --e1 results/e1_baselines_*.json \
                           --e3 results/e3_agent_*.json \
                           [--e3c results/e3_claude_*.json] \
                           [--e3ft results/e3_ft_v4_*.json] \
                           [--no-server]   # offline: only use cache + E3 props
                           [--reset-failures]  # clear previous failure markers
"""
import argparse, hashlib, json, time
from pathlib import Path
from collections import defaultdict
from shared import (ToolServerClient, safe_call, save_json, ts,
                    ALL_CASES, get_sequence, RESULTS_DIR)

CACHE_PATH = RESULTS_DIR / "e4_cache.json"

# Mapping from E3 inline property keys -> canonical axis keys
E3_PROP_MAP = {
    "humanness_score": "humanness_score",
    "vhh_nativeness": "vhh_nativeness",
    "vhh_score": "vhh_score",
    "cdr1_vhh_score": "cdr1_vhh_score",
    "cdr2_vhh_score": "cdr2_vhh_score",
    "cdr3_vhh_score": "cdr3_vhh_score",
    "fr_vhh_score": "fr_vhh_score",
    "melting_temp": "melting_temp",
    "instability_index": "instability_index",
    "molecular_weight": "molecular_weight",
    "isoelectric_point": "isoelectric_point",
    "gravy": "gravy",
    "aromaticity": "aromaticity",
    "sequence_length": "sequence_length",
}

# Which canonical keys constitute each scoring axis
AXIS_KEYS = {
    "humanness": {"humanness_score"},
    "stability": {"melting_temp"},
    "properties": {"instability_index", "molecular_weight",
                   "isoelectric_point", "gravy"},
    "solubility": {"solubility"},
}  #     "embedding": {"embedding"},

ALL_AXES = set(AXIS_KEYS.keys())
# Sentinel value stored in cache when an axis permanently fails
AXIS_FAILED = "__FAILED__"


def seq_hash(seq):
    return hashlib.sha256(seq.encode()).hexdigest()[:16]


def load_cache():
    if CACHE_PATH.exists():
        data = json.loads(CACHE_PATH.read_text())
        print(f"[CACHE] Loaded {len(data)} entries from {CACHE_PATH}")
        return data
    return {}


def save_cache(cache):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=1))


def invalidate_sample_ids(cache):
    """Remove all sample_ids from cache -- they are session-specific and
    become stale after clear_experiment or server restart."""
    n = 0
    for h, entry in cache.items():
        if "sample_id" in entry:
            del entry["sample_id"]
            n += 1
    if n:
        print(f"[CACHE] Invalidated {n} stale sample_ids")


def clear_failure_markers(cache):
    """Remove all AXIS_FAILED sentinels so axes are retried."""
    n = 0
    for h, entry in cache.items():
        for k in list(entry.keys()):
            if entry[k] == AXIS_FAILED:
                del entry[k]
                n += 1
    if n:
        print(f"[CACHE] Cleared {n} failure markers")


def axis_complete(entry, axis):
    """An axis is complete if all its keys are present (even if marked failed)."""
    keys = AXIS_KEYS.get(axis, set())
    return all(k in entry for k in keys) if keys else False


def missing_axes(entry):
    return {ax for ax in ALL_AXES if not axis_complete(entry, ax)}


# ── Sequence collection ──────────────────────────────────────────────

def collect_sequences(e1_path=None, e3_path=None, e3c_path=None, e3ft_path=None):
    sequences = {}
    for cid, info in ALL_CASES.items():
        seq_p = info.get("parental_vh") or info.get("parental_vhh")
        if seq_p:
            sequences[f"{cid}_parental"] = seq_p
        seq_h = info.get("humanized_vh") or info.get("humanized_vhh")
        if seq_h:
            sequences[f"{cid}_experimental"] = seq_h
    if e1_path:
        _extract_e1(json.loads(Path(e1_path).read_text()), sequences)
    for path, prefix in [(e3_path, "agent_gpt"), (e3c_path, "agent_claude"),
                         (e3ft_path, "agent_ft")]:
        if path:
            _extract_e3(json.loads(Path(path).read_text()), sequences, prefix)
    return sequences


def _extract_e1(e1, sequences):
    for cid, case_data in e1.get("cases", {}).items():
        all_v = case_data.get("all_variants", {})
        for vid, vdata in all_v.items():
            if not vdata or not vdata.get("sequence"):
                continue
            method = "unknown"
            vname = vdata.get("name", vid).lower()
            for m in ("sapiens", "abnativ", "hudiff"):
                if m in vname:
                    method = m
                    break
            sequences[f"{cid}_{method}_{vid}"] = vdata["sequence"]


def _extract_e3(e3, sequences, prefix):
    for cid, case_data in e3.get("cases", {}).items():
        for run_idx, run in enumerate(case_data.get("runs", [])):
            all_v = run.get("all_variants", {})
            for vid, vdata in all_v.items():
                if not vdata or not vdata.get("sequence"):
                    continue
                if not vdata.get("parent_id"):
                    continue
                sequences[f"{cid}_{prefix}_r{run_idx}_{vid}"] = vdata["sequence"]


def prepopulate_cache_from_results(cache, e1_path=None, e3_path=None,
                                    e3c_path=None, e3ft_path=None):
    """Extract inline properties from E1/E3 results into cache."""
    n_new = 0
    sources = []
    if e1_path:
        sources.append(json.loads(Path(e1_path).read_text()))
    for path in (e3_path, e3c_path, e3ft_path):
        if path:
            sources.append(json.loads(Path(path).read_text()))
    for data in sources:
        for cid, case_data in data.get("cases", {}).items():
            variants_lists = []
            if "all_variants" in case_data:
                variants_lists.append(case_data["all_variants"])
            for run in case_data.get("runs", []):
                if "all_variants" in run:
                    variants_lists.append(run["all_variants"])
            for all_v in variants_lists:
                for vid, vdata in all_v.items():
                    if not vdata or not vdata.get("sequence"):
                        continue
                    seq = vdata["sequence"]
                    h = seq_hash(seq)
                    if h not in cache:
                        cache[h] = {"sequence": seq}
                    entry = cache[h]
                    props = vdata.get("properties", {})
                    if not props:
                        continue
                    for src_key, dst_key in E3_PROP_MAP.items():
                        if src_key in props and dst_key not in entry:
                            entry[dst_key] = props[src_key]
                            n_new += 1
    print(f"[CACHE] Pre-populated {n_new} property values from results")
    return cache


# ── Server scoring (only missing axes) ───────────────────────────────

def _register_fresh(client, label, seq):
    """Register sequence on server, return sample_id or None."""
    r = safe_call(client, "register_samples", {
        "samples": {label: seq}, "sample_type": "nanobody"
    })
    if r.get("status") != "success":
        print(f"    [WARN] registration failed for {label}: "
              f"{str(r.get('message',''))[:200]}")
        return None
    mapping = r.get("mapping", {})
    sid = list(mapping.keys())[0] if mapping else None
    if not sid:
        print(f"    [WARN] empty mapping for {label}")
    return sid


def score_missing(client, label, seq, entry, max_retries=1):
    """Score all missing axes. Marks permanently failed axes with sentinel
    so they are not retried on subsequent runs (use --reset-failures to clear)."""
    needed = missing_axes(entry)
    if not needed:
        return entry
    # Always register fresh -- sample_ids are invalidated after clear_experiment
    sid = _register_fresh(client, label, seq)
    if not sid:
        return entry
    entry["sample_id"] = sid
    if "humanness" in needed:
        success = False
        for attempt in range(max_retries + 1):
            r = safe_call(client, "compute_humanness", {"sample_ids": [sid]})
            if r.get("status") == "success" and r.get("results"):
                res = r["results"][0]
                got_any = False
                for k in ("humanness_score", "vhh_nativeness", "vhh_score",
                           "cdr1_vhh_score", "cdr2_vhh_score", "cdr3_vhh_score",
                           "fr_vhh_score"):
                    if k in res and res[k] is not None:
                        entry[k] = res[k]
                        got_any = True
                if got_any:
                    success = True
                    break
                else:
                    print(f"    [WARN] compute_humanness returned empty results "
                          f"for {label} (attempt {attempt+1}): {res}")
            else:
                msg = r.get("message", "")[:200]
                print(f"    [WARN] compute_humanness failed for {label} "
                      f"(attempt {attempt+1}): {msg}")
            if attempt < max_retries:
                # Re-register in case server lost state
                sid2 = _register_fresh(client, label, seq)
                if sid2:
                    sid = sid2
                    entry["sample_id"] = sid
        if not success:
            print(f"    [FAIL] humanness permanently failed for {label}, "
                  f"marking as failed")
            entry["humanness_score"] = AXIS_FAILED
    if "stability" in needed:
        r = safe_call(client, "compute_stability", {"sample_ids": [sid]})
        if r.get("status") == "success" and r.get("results"):
            res = r["results"][0]
            val = res.get("melting_temp") or res.get("predicted_tm")
            entry["melting_temp"] = val if val is not None else AXIS_FAILED
        else:
            print(f"    [WARN] compute_stability failed for {label}: "
                  f"{r.get('message','')[:200]}")
            entry["melting_temp"] = AXIS_FAILED
    if "properties" in needed:
        r = safe_call(client, "compute_nb_properties", {"sample_ids": [sid]})
        if r.get("status") == "success" and r.get("results"):
            res = r["results"][0]
            for k in ("instability_index", "molecular_weight",
                       "isoelectric_point", "gravy", "aromaticity"):
                entry[k] = res.get(k, AXIS_FAILED)
        else:
            print(f"    [WARN] compute_nb_properties failed for {label}: "
                  f"{r.get('message','')[:200]}")
            for k in ("instability_index", "molecular_weight",
                       "isoelectric_point", "gravy"):
                entry[k] = AXIS_FAILED
    if "solubility" in needed:
        r = safe_call(client, "compute_solubility", {"sample_ids": [sid]})
        if r.get("status") == "success" and r.get("results"):
            entry["solubility"] = r["results"][0]
        else:
            print(f"    [WARN] compute_solubility failed for {label}: "
                  f"{r.get('message','')[:200]}")
            entry["solubility"] = AXIS_FAILED
    if "embedding" in needed:
        r = safe_call(client, "compute_embeddings", {
            "sample_ids": [sid], "embedding_type": "esm2"
        })
        if r.get("status") == "success" and r.get("results"):
            entry["embedding"] = r["results"][0]
        else:
            print(f"    [WARN] compute_embeddings failed for {label}: "
                  f"{r.get('message','')[:200]}")
            entry["embedding"] = AXIS_FAILED
    return entry


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="E4: Proxy concordance (cached)")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--e1", default=None, help="Path to E1 results JSON")
    ap.add_argument("--e3", default=None, help="Path to E3 (GPT) results JSON")
    ap.add_argument("--e3c", default=None, help="Path to E3-Claude results JSON")
    ap.add_argument("--e3ft", default=None, help="Path to E3 fine-tuned results JSON")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--no-server", action="store_true",
                    help="Offline: only use cache + inline properties")
    ap.add_argument("--reset-failures", action="store_true",
                    help="Clear all failure markers so failed axes are retried")
    ap.add_argument("--max-retries", type=int, default=1,
                    help="Max retries per axis before marking as failed (default: 1)")
    args = ap.parse_args()
    # Load + prepopulate cache
    cache = load_cache()
    if args.reset_failures:
        clear_failure_markers(cache)
    cache = prepopulate_cache_from_results(
        cache, args.e1, args.e3, args.e3c, args.e3ft)
    save_cache(cache)
    # Collect sequences
    sequences = collect_sequences(args.e1, args.e3, args.e3c, args.e3ft)
    if args.cases:
        sequences = {k: v for k, v in sequences.items()
                     if any(c in k for c in args.cases)}
    # Triage: what needs server
    n_cached, n_partial, n_new = 0, 0, 0
    for label, seq in sequences.items():
        h = seq_hash(seq)
        if h not in cache:
            cache[h] = {"sequence": seq}
            n_new += 1
        else:
            if missing_axes(cache[h]):
                n_partial += 1
            else:
                n_cached += 1
    print(f"\n{len(sequences)} sequences: {n_cached} fully cached, "
          f"{n_partial} partial, {n_new} new")
    need_server = (n_partial + n_new > 0) and not args.no_server
    client = None
    if need_server:
        print(f"Connecting to server {args.host}:{args.port}...")
        client = ToolServerClient(args.host, args.port)
        client.connect()
        safe_call(client, "clear_experiment")
        # Critical: invalidate all cached sample_ids -- they are now stale
        invalidate_sample_ids(cache)
    elif n_partial + n_new > 0:
        print(f"[OFFLINE] {n_partial + n_new} sequences need server "
              f"(run without --no-server)")
    t0 = time.time()
    n_calls, n_ok, n_fail = 0, 0, 0
    for i, (label, seq) in enumerate(sequences.items()):
        h = seq_hash(seq)
        entry = cache[h]
        entry.setdefault("labels", [])
        if label not in entry["labels"]:
            entry["labels"].append(label)
        needed = missing_axes(entry)
        if not needed or not client:
            continue
        print(f"  [{i+1}/{len(sequences)}] {label}  "
              f"(need: {', '.join(sorted(needed))})")
        score_missing(client, label, seq, entry, max_retries=args.max_retries)
        n_calls += 1
        still_missing = missing_axes(entry)
        if still_missing:
            n_fail += 1
        else:
            n_ok += 1
        if n_calls % 20 == 0:
            save_cache(cache)
    dt = time.time() - t0
    save_cache(cache)
    if client:
        client.disconnect()
    # Build output -- strip sentinels and sample_ids from exported scores
    all_scores = []
    for label, seq in sequences.items():
        h = seq_hash(seq)
        entry = cache[h]
        score = {"label": label, "sequence": seq, "seq_hash": h}
        for k, v in entry.items():
            if k in ("sequence", "labels", "sample_id"):
                continue
            if v == AXIS_FAILED:
                score[k] = None  # export as null, not sentinel
            else:
                score[k] = v
        all_scores.append(score)
    by_case = defaultdict(list)
    for s in all_scores:
        parts = s["label"].split("_")
        case_key = "_".join(parts[:2]) if len(parts) >= 2 else s["label"]
        by_case[case_key].append(s["label"])
    n_complete = sum(1 for s in all_scores
                     if not missing_axes(cache[s["seq_hash"]]))
    # Count how many are "complete" only because of failure sentinels
    n_failed_entries = sum(
        1 for h in set(seq_hash(s) for _, s in sequences.items())
        if any(cache.get(h, {}).get(k) == AXIS_FAILED
               for keys in AXIS_KEYS.values() for k in keys)
    )
    summary = {
        "experiment": "E4_proxy_concordance",
        "n_sequences": len(all_scores),
        "n_complete": n_complete,
        "n_with_failures": n_failed_entries,
        "n_server_calls": n_calls,
        "n_resolved": n_ok,
        "n_still_missing": n_fail,
        "scores": all_scores,
        "by_case": dict(by_case),
        "total_time_s": round(dt, 1),
    }
    outpath = RESULTS_DIR / f"e4_proxy_{ts()}.json"
    save_json(summary, outpath)
    print(f"\nE4 complete: {len(all_scores)} sequences "
          f"({n_complete} fully scored, {n_failed_entries} with failed axes), "
          f"{n_calls} server calls in {dt:.0f}s")
    if n_fail:
        print(f"  {n_fail} sequences had axes that permanently failed "
              f"(use --reset-failures to retry)")


if __name__ == "__main__":
    main()