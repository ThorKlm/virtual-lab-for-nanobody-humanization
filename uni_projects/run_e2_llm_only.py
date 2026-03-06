#!/usr/bin/env python3
"""
E2 -- LLM-only ablation (no tool access).
LLM proposes humanization mutations using only parametric knowledge.
3 runs per sequence at temperature 0.7. No server tools called.

Supports three backbones:
  E2a: python run_e2_llm_only.py                                      # GPT-4.1-mini (default)
  E2b: python run_e2_llm_only.py --provider anthropic                  # Claude Haiku 4.5
  E2c: python run_e2_llm_only.py --model ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b

Requires: openai>=1.0, anthropic (for --provider anthropic)
"""
import argparse, json, time, os
from shared import ALL_CASES, get_sequence, save_json, ts, RESULTS_DIR

MODEL = "gpt-4.1-mini-2025-04-14"
TEMPERATURE = 0.7
RUNS_PER_CASE = 3

# Pricing per 1M tokens
PRICING_TABLE = {
    "gpt-4.1-mini-2025-04-14":     {"input": 0.40, "output": 1.60},
    "gpt-4o-mini-2024-07-18":      {"input": 0.15, "output": 0.60},
    "claude-haiku-4-5-20251001":    {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5-20250929":   {"input": 3.00, "output": 15.00},
}
PRICING_DEFAULT = {"input": 0.40, "output": 1.60}

SYSTEM_PROMPT = """\
You are an expert antibody/nanobody engineer. When given a parental VH or VHH
sequence, you propose framework mutations to humanize it while preserving CDR
integrity and antigen-binding function.

Rules:
- Only mutate framework residues (FR1, FR2, FR3, FR4).
- Never mutate CDR1, CDR2, or CDR3 residues.
- Use IMGT numbering mentally but report mutations as sequential position.
- Preserve VHH hallmark residues at IMGT 37, 44, 45, 47 for nanobodies.
- Preserve Vernier zone residues unless clearly non-human.
- Target the closest human germline V-gene family.
- Be conservative: fewer high-confidence mutations beat many speculative ones.

Output format (JSON):
{
  "germline_vgene": "IGHV3-23*01",
  "mutations": [
    {"pos": 5, "from": "L", "to": "V", "rationale": "FR1 consensus"},
    ...
  ],
  "humanized_sequence": "QVQL...",
  "confidence": "high/medium/low",
  "notes": "brief reasoning"
}
Return ONLY valid JSON, no markdown fences.
"""


def build_prompt(case_id, info, seq):
    tier = "VH (antibody)" if "parental_vh" in info else "VHH (nanobody)"
    origin = info.get("origin", "camelid")
    return (
        f"Humanize this {tier} sequence from {origin} origin.\n"
        f"Case: {info.get('name', case_id)}\n"
        f"V-gene family: {info.get('vgene', 'unknown')}\n"
        f"Sequence ({len(seq)} aa):\n{seq}\n\n"
        f"Propose framework mutations to maximize humanness while "
        f"preserving binding. Return JSON as specified."
    )


def parse_response(msg):
    """Parse JSON from LLM response, stripping markdown fences if present."""
    clean = msg.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1]
        clean = clean.rsplit("```", 1)[0]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"raw_response": msg, "parse_error": True}


def query_openai(client, model, prompt, run_idx):
    t0 = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=TEMPERATURE,
        max_tokens=2000,
    )
    dt = time.time() - t0
    msg = response.choices[0].message.content or ""
    usage = response.usage
    tokens_in = usage.prompt_tokens if usage else 0
    tokens_out = usage.completion_tokens if usage else 0
    parsed = parse_response(msg)
    print(f"    run {run_idx}: {dt:.1f}s, {tokens_in}+{tokens_out} tok, "
          f"{len(parsed.get('mutations', []))} mutations")
    return {
        "run": run_idx,
        "response": parsed,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "time_s": round(dt, 1),
    }


def query_anthropic(client, model, prompt, run_idx):
    t0 = time.time()
    response = client.messages.create(
        model=model,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=2000,
    )
    dt = time.time() - t0
    msg = ""
    for block in response.content:
        if hasattr(block, "text"):
            msg += block.text
    tokens_in = response.usage.input_tokens
    tokens_out = response.usage.output_tokens
    parsed = parse_response(msg)
    print(f"    run {run_idx}: {dt:.1f}s, {tokens_in}+{tokens_out} tok, "
          f"{len(parsed.get('mutations', []))} mutations")
    return {
        "run": run_idx,
        "response": parsed,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "time_s": round(dt, 1),
    }


def analyze_consensus(runs):
    """Find mutations appearing in 2/3 or 3/3 runs."""
    from collections import Counter
    mutation_counts = Counter()
    for r in runs:
        resp = r.get("response", {})
        for m in resp.get("mutations", []):
            key = (m.get("pos"), m.get("from"), m.get("to"))
            mutation_counts[key] += 1
    high_conf = [k for k, v in mutation_counts.items() if v == 3]
    medium_conf = [k for k, v in mutation_counts.items() if v == 2]
    low_conf = [k for k, v in mutation_counts.items() if v == 1]
    return {
        "high_confidence_3of3": [{"pos": p, "from": f, "to": t}
                                  for p, f, t in high_conf],
        "medium_confidence_2of3": [{"pos": p, "from": f, "to": t}
                                    for p, f, t in medium_conf],
        "low_confidence_1of3": [{"pos": p, "from": f, "to": t}
                                 for p, f, t in low_conf],
        "inter_run_agreement": len(high_conf) / max(len(mutation_counts), 1),
    }


def model_tag(model_str):
    """Short tag for output filenames."""
    if "ft:" in model_str:
        parts = model_str.split(":")
        suffix = [p for p in parts if p.startswith("antibody")]
        return "ft_" + suffix[0].split("-")[-1] if suffix else "ft"
    if "claude" in model_str:
        if "haiku" in model_str: return "claude_haiku"
        if "sonnet" in model_str: return "claude_sonnet"
        return "claude"
    if "4.1-mini" in model_str: return "gpt41mini"
    if "4o-mini" in model_str: return "gpt4omini"
    return model_str.replace("/", "_").replace(":", "_")[:20]


def main():
    ap = argparse.ArgumentParser(description="E2: LLM-only ablation")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--model", default=MODEL,
                    help="Model ID (default: gpt-4.1-mini-2025-04-14)")
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic"],
                    help="API provider (default: openai)")
    ap.add_argument("--runs", type=int, default=RUNS_PER_CASE)
    args = ap.parse_args()
    # Auto-detect provider from model name
    if "claude" in args.model and args.provider == "openai":
        args.provider = "anthropic"
    # Default model per provider
    if args.provider == "anthropic" and args.model == MODEL:
        args.model = "claude-haiku-4-5-20251001"
    # Build client
    if args.provider == "openai":
        from openai import OpenAI
        api_client = OpenAI()
        query_fn = lambda prompt, ri: query_openai(api_client, args.model, prompt, ri)
    else:
        from anthropic import Anthropic
        api_client = Anthropic()
        query_fn = lambda prompt, ri: query_anthropic(api_client, args.model, prompt, ri)
    # Resolve pricing: fine-tuned models use base model pricing
    if args.model.startswith("ft:"):
        base = args.model.split(":")[1]
        pricing = PRICING_TABLE.get(base, PRICING_DEFAULT)
    else:
        pricing = PRICING_TABLE.get(args.model, PRICING_DEFAULT)
    cases = args.cases or list(ALL_CASES.keys())
    all_results = {}
    total_tokens_in, total_tokens_out = 0, 0
    tag = model_tag(args.model)
    print(f"[E2] provider={args.provider}, model={args.model}, tag={tag}")
    t0 = time.time()
    for cid in cases:
        info = ALL_CASES[cid]
        seq = get_sequence(cid)
        prompt = build_prompt(cid, info, seq)
        print(f"\n{'='*60}")
        print(f"Case: {cid} ({info.get('name','')})")
        runs = []
        for i in range(args.runs):
            r = query_fn(prompt, i)
            runs.append(r)
            total_tokens_in += r["tokens_in"]
            total_tokens_out += r["tokens_out"]
        consensus = analyze_consensus(runs)
        all_results[cid] = {
            "case_id": cid,
            "info": {k: v for k, v in info.items()
                     if k not in ("parental_vh", "parental_vhh",
                                  "humanized_vh", "humanized_vhh")},
            "parental_length": len(seq),
            "runs": runs,
            "consensus": consensus,
        }
        print(f"  consensus: {len(consensus['high_confidence_3of3'])} high, "
              f"{len(consensus['medium_confidence_2of3'])} medium, "
              f"{len(consensus['low_confidence_1of3'])} low")
    dt = time.time() - t0
    cost_in = total_tokens_in / 1e6 * pricing["input"]
    cost_out = total_tokens_out / 1e6 * pricing["output"]
    summary = {
        "experiment": "E2_llm_only_ablation",
        "model": args.model,
        "provider": args.provider,
        "temperature": TEMPERATURE,
        "runs_per_case": args.runs,
        "cases": all_results,
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "estimated_cost_usd": round(cost_in + cost_out, 4),
        "total_time_s": round(dt, 1),
    }
    outpath = RESULTS_DIR / f"e2_{tag}_{ts()}.json"
    save_json(summary, outpath)
    print(f"\nE2 complete: {len(cases)} cases x {args.runs} runs "
          f"in {dt:.0f}s, ~${cost_in + cost_out:.4f}")


if __name__ == "__main__":
    main()
