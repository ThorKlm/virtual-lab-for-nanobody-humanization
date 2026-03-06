#!/usr/bin/env python3
"""
E3 -- Agent-guided humanization (full pipeline).
LLM agent autonomously selects and executes server tools.
3 runs per sequence, temperature 0.3 for orchestration.

Supports OpenAI-compatible backbones:
  E3a: python run_e3_agent.py                                         # GPT-4.1-mini (default)
  E3c: python run_e3_agent.py --model ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b

For Claude backbone, use run_e3_claude.py (Anthropic API differs structurally).

Usage:
    export OPENAI_API_KEY=sk-...
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    python run_e3_agent.py [--host localhost] [--port 9000] [--cases T1-1_campath]
"""
import argparse, json, time, textwrap
from pathlib import Path
from openai import OpenAI
from shared import (ToolServerClient, safe_call, save_json, ts,
                    ALL_CASES, get_sequence, RESULTS_DIR)

MODEL = "gpt-4.1-mini-2025-04-14"
TEMPERATURE = 0.3
MAX_TURNS = 40
RUNS_PER_CASE = 3

# Pricing per 1M tokens
PRICING_TABLE = {
    "gpt-4.1-mini-2025-04-14":     {"input": 0.40, "output": 1.60},
    "gpt-4o-mini-2024-07-18":      {"input": 0.15, "output": 0.60},
}
PRICING_DEFAULT = {"input": 0.40, "output": 1.60}

# Tools the agent can call on the server
TOOL_WHITELIST = {
    "register_samples", "register_antigen", "register_target",
    "list_samples", "get_sample_data", "get_sample_history",
    "compute_humanness", "compute_stability", "compute_nb_properties",
    "compute_solubility", "compute_embeddings", "compute_embedding_distance",
    "predict_binding", "predict_structure", "generate_humanized",
    "compare_structures", "cluster_samples",
    "get_sample_table", "compute_pareto_front", "select_final_candidates",
    "export_sequences", "get_experiment_summary",
}

SYSTEM_PROMPT = textwrap.dedent("""\
You are the Virtual Lab Humanization Agent. Your task is to humanize a
nanobody or antibody VH sequence using computational tools while preserving
binding affinity.

AVAILABLE TOOLS (call by name):
- register_samples: register parental + variants. Dict {name: seq}, sample_type="nanobody"
- compute_humanness: AbNatiV humanness/nativeness scoring (VH + VHH modes)
- compute_stability: NanoMelt predicted Tm (nanobody only)
- compute_nb_properties: MW, pI, instability index, GRAVY
- compute_solubility: CamSol intrinsic solubility
- compute_embeddings: ESM-2 sequence embeddings
- compute_embedding_distance: cosine distance between two samples
- predict_binding: DeepNano binding prediction (needs registered antigen)
- generate_humanized: produce humanized variants via method=sapiens|hudiff|abnativ
- predict_structure: ColabFold structure prediction
- compare_structures: TM-score between two structures
- cluster_samples: K-means on ESM-2 embeddings
- compute_pareto_front: multi-objective Pareto ranking
- select_final_candidates: mark best variants
- export_sequences: FASTA export
- get_sample_table: tabular view of properties

PIPELINE (execute all phases):
1. REGISTER parental sequence as nanobody
2. SCORE parental: humanness, stability, solubility, properties
3. HUMANIZE: generate_humanized with 2-3 methods (sapiens, abnativ, hudiff)
4. SCORE all variants: humanness, stability, properties, embeddings
5. COMPARE: embedding distances from parental, cluster variants
6. RANK: compute_pareto_front on humanness_score + melting_temp (minimize humanness=maximize)
7. SELECT top 3 candidates with rationale
8. EXPORT final sequences

OUTPUT: After all tool calls, write a structured summary:
- Parental baseline scores
- Methods used and variants generated
- Scoring comparison table
- Top 3 candidates with justification
- Key mutations identified

RULES:
- Execute ALL phases. Do not stop to summarize mid-pipeline.
- If a tool fails, retry once with corrected params, then skip.
- Aim for 25-45 tool calls total.
- Be systematic: score everything, then compare, then select.
""")


def bootstrap_tools(client):
    """Fetch tool catalog from server, filter to whitelist, build OpenAI function defs.
    Falls back to hardcoded definitions if get_catalog is unavailable."""
    r = safe_call(client, "get_catalog")
    # No reconnect -- persistent connection.
    catalog = r.get("catalog", {})
    if not catalog:
        # Server may not have get_catalog; try list_tools
        r2 = safe_call(client, "list_tools")
        if r2.get("status") == "success":
            print(f"[BOOT] Server has {r2.get('count','?')} tools (no catalog schema)")
        else:
            print(f"[BOOT] No catalog available, using hardcoded tool defs")
    defs = []
    for name, schema in catalog.items():
        if name not in TOOL_WHITELIST:
            continue
        params = schema.get("parameters", {})
        required = schema.get("required", [])
        properties = {}
        for pname, pdef in params.items():
            prop = {"type": pdef.get("type", "string")}
            if "enum" in pdef: prop["enum"] = pdef["enum"]
            if "items" in pdef: prop["items"] = pdef["items"]
            if "default" in pdef: prop["default"] = pdef["default"]
            # OpenAI requires "items" on every array type
            if prop["type"] == "array" and "items" not in prop:
                prop["items"] = {"type": "string"}
            properties[pname] = prop
        defs.append({"type": "function", "function": {
            "name": name,
            "description": schema.get("description", name)[:1024],
            "parameters": {"type": "object", "properties": properties,
                           "required": required},
        }})
    # Always ensure core tools are present (hardcoded fallback)
    existing = {d["function"]["name"] for d in defs}
    fallbacks = [
        ("register_samples", "Register samples. samples={name:seq} dict, sample_type=nanobody|protac|antigen|target",
         {"samples": {"type": "object"}, "sample_type": {"type": "string"}}, ["samples"]),
        ("register_antigen", "Register an antigen protein.",
         {"name": {"type": "string"}, "sequence": {"type": "string"}}, ["name", "sequence"]),
        ("list_samples", "List all registered samples. Optional filter by sample_type.",
         {"sample_type": {"type": "string"}}, []),
        ("get_sample_data", "Get primary data for a sample.",
         {"sample_id": {"type": "string"}}, ["sample_id"]),
        ("compute_humanness", "Score nanobody humanness via AbNatiV.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("compute_stability", "Predict Tm via NanoMelt (nanobody only).",
         {"sample_ids": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("compute_nb_properties", "Biophysical properties: MW, pI, instability, GRAVY.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("compute_solubility", "CamSol intrinsic solubility (nanobody only).",
         {"sample_ids": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("compute_embeddings", "ESM-2 or nanoBERT embeddings.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "embedding_type": {"type": "string", "default": "esm2"}}, ["sample_ids"]),
        ("compute_embedding_distance", "Cosine distance between two embedded samples.",
         {"sample_a": {"type": "string"}, "sample_b": {"type": "string"},
          "embedding_type": {"type": "string", "default": "esm2"}}, ["sample_a", "sample_b"]),
        ("predict_binding", "DeepNano binding prediction. Needs nanobody + antigen.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "antigen_id": {"type": "string"}}, ["sample_ids", "antigen_id"]),
        ("generate_humanized", "Generate humanized variants. method=sapiens|hudiff|abnativ|igcraft",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "n_variants": {"type": "integer", "default": 5},
          "method": {"type": "string", "default": "sapiens"}}, ["sample_ids"]),
        ("predict_structure", "ColabFold structure prediction.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "num_models": {"type": "integer", "default": 1}}, ["sample_ids"]),
        ("compare_structures", "TM-score between two structures.",
         {"sample_a": {"type": "string"}, "sample_b": {"type": "string"}}, ["sample_a", "sample_b"]),
        ("cluster_samples", "K-means on embeddings.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "embedding_type": {"type": "string", "default": "esm2"},
          "n_clusters": {"type": "integer", "default": 3}}, ["sample_ids"]),
        ("get_sample_table", "Tabular view of sample properties.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "columns": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("compute_pareto_front", "Multi-objective Pareto ranking.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "objectives": {"type": "array", "items": {"type": "string"}},
          "minimize": {"type": "array", "items": {"type": "string"}}},
         ["sample_ids", "objectives"]),
        ("select_final_candidates", "Mark final candidates with rationale.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}},
          "rationale": {"type": "string"}}, ["sample_ids"]),
        ("export_sequences", "Export FASTA.",
         {"sample_ids": {"type": "array", "items": {"type": "string"}}}, ["sample_ids"]),
        ("get_experiment_summary", "Summary of current experiment.", {}, []),
        ("clear_experiment", "Reset experiment state.", {}, []),
    ]
    for name, desc, props, req in fallbacks:
        if name not in existing:
            defs.append({"type": "function", "function": {
                "name": name, "description": desc,
                "parameters": {"type": "object", "properties": props,
                               "required": req},
            }})
    print(f"[BOOT] {len(catalog)} catalog tools + fallbacks = {len(defs)} tool defs")
    return defs


def run_agent(client, oai, tool_defs, task_prompt, run_id=""):
    """Single agent loop: LLM + tool calls until completion or max_turns."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    trace = []
    total_in, total_out, n_calls = 0, 0, 0
    recent_tools = []  # track last N tool names for stuck detection
    t0 = time.time()
    for turn in range(MAX_TURNS):
        # Retry OpenAI calls with exponential backoff
        for attempt in range(5):
            try:
                response = oai.chat.completions.create(
                    model=MODEL, messages=messages,
                    tools=tool_defs, tool_choice="auto",
                    temperature=TEMPERATURE,
                )
                break
            except Exception as e:
                wait = 2 ** attempt * 5
                print(f"  [OAI ERROR] attempt {attempt+1}: {type(e).__name__}: {e}")
                if attempt < 4:
                    print(f"  retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [OAI FATAL] giving up after 5 attempts")
                    return {
                        "final_response": f"[OpenAI error: {e}]",
                        "trace": trace, "turns": turn + 1,
                        "tool_calls": n_calls,
                        "tokens_in": total_in, "tokens_out": total_out,
                        "time_s": round(time.time() - t0, 1),
                        "error": str(e),
                    }
        usage = response.usage
        if usage:
            total_in += usage.prompt_tokens
            total_out += usage.completion_tokens
        msg = response.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            # Agent finished
            content = msg.content or ""
            print(f"  [{run_id}] done at turn {turn+1}, "
                  f"{n_calls} tool calls, {total_in}+{total_out} tok")
            return {
                "final_response": content,
                "trace": trace,
                "turns": turn + 1,
                "tool_calls": n_calls,
                "tokens_in": total_in,
                "tokens_out": total_out,
                "time_s": round(time.time() - t0, 1),
            }
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            print(f"    [{run_id} t{turn+1}] {fn_name}({str(fn_args)[:120]})")
            t_call = time.time()
            result = safe_call(client, fn_name, fn_args)
            dt_call = time.time() - t_call
            result_str = json.dumps(result, indent=2, default=str)
            if len(result_str) > 5000:
                result_str = result_str[:5000] + f"\n...[truncated]"
            trace.append({
                "turn": turn + 1,
                "tool": fn_name,
                "args": fn_args,
                "status": result.get("status"),
                "time_s": round(dt_call, 1),
                "result_preview": result_str[:500],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })
            n_calls += 1
            recent_tools.append((fn_name, json.dumps(fn_args, sort_keys=True)))
        # Stuck detection: if last 3+ calls are identical (same tool AND args), inject nudge
        if len(recent_tools) >= 3 and len(set(recent_tools[-3:])) == 1:
            stuck_tool = recent_tools[-1][0]
            nudge = (
                f"You have called '{stuck_tool}' {len(recent_tools)} times. "
                f"This suggests you may be stuck. "
                f"Remember: after clear_experiment, no samples exist. "
                f"Use 'register_samples' to register the parental sequence first, "
                f"then use humanization tools (compute_humanness, compute_stability, "
                f"humanize_sapiens, humanize_abnativ, humanize_hudiff) to generate "
                f"and evaluate variants. Do not keep querying for samples that "
                f"have not been registered yet."
            )
            messages.append({"role": "user", "content": nudge})
            print(f"    [{run_id}] STUCK on {stuck_tool}, injecting nudge")
            recent_tools.clear()  # reset so we don't nudge every turn
    return {
        "final_response": "[max turns reached]",
        "trace": trace,
        "turns": MAX_TURNS,
        "tool_calls": n_calls,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "time_s": round(time.time() - t0, 1),
    }


def build_task(case_id, info, seq):
    tier = "antibody VH" if "parental_vh" in info else "nanobody VHH"
    origin = info.get("origin", info.get("source", "unknown"))
    return (
        f"Humanize this {tier} sequence.\n\n"
        f"Case: {case_id} -- {info.get('name', '')}\n"
        f"Origin: {origin}\n"
        f"V-gene: {info.get('vgene', 'unknown')}\n"
        f"Sequence ({len(seq)} aa):\n{seq}\n\n"
        f"Execute the full humanization pipeline using the available tools. "
        f"Generate variants via multiple methods, score everything, rank by "
        f"Pareto optimality across humanness and stability, select top 3, "
        f"and export. Provide a detailed summary at the end."
    )


def capture_variants(client, parental_sid=None):
    """Fetch all registered variants (sequence + properties) from current server state.
    Call BEFORE clear_experiment to preserve data."""
    r = safe_call(client, "list_samples", {"sample_type": "nanobody"})
    if r.get("status") != "success":
        return {}
    variants = {}
    for sid in r.get("sample_ids", []):
        data = safe_call(client, "get_sample_data", {"sample_id": sid})
        if data.get("status") == "success":
            variants[sid] = {
                "sequence": data.get("sequence", ""),
                "name": data.get("name", ""),
                "parent_id": data.get("parent_id"),
                "properties": data.get("properties", {}),
            }
    return variants


def model_tag(model_str):
    """Short tag for output filenames."""
    if "ft:" in model_str:
        parts = model_str.split(":")
        suffix = [p for p in parts if p.startswith("antibody")]
        return "ft_" + suffix[0].split("-")[-1] if suffix else "ft"
    if "4.1-mini" in model_str: return "gpt41mini"
    if "4o-mini" in model_str: return "gpt4omini"
    return model_str.replace("/", "_").replace(":", "_")[:20]


def main():
    global MODEL
    ap = argparse.ArgumentParser(description="E3: Agent-guided humanization")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=RUNS_PER_CASE)
    ap.add_argument("--model", default=MODEL,
                    help="OpenAI model ID (default: gpt-4.1-mini-2025-04-14)")
    ap.add_argument("--resume", default=None,
                    help="Path to partial E3 checkpoint to resume from")
    args = ap.parse_args()
    # Resolve model and pricing
    MODEL = args.model
    if MODEL.startswith("ft:"):
        base = MODEL.split(":")[1]
        pricing = PRICING_TABLE.get(base, PRICING_DEFAULT)
    else:
        pricing = PRICING_TABLE.get(MODEL, PRICING_DEFAULT)
    tag = model_tag(MODEL)
    print(f"[E3] model={MODEL}, tag={tag}")
    client = ToolServerClient(args.host, args.port)
    client.connect()
    oai = OpenAI()
    tool_defs = bootstrap_tools(client)
    cases = args.cases or list(ALL_CASES.keys())
    # Resume from checkpoint if provided
    all_results = {}
    grand_tokens_in, grand_tokens_out = 0, 0
    if args.resume:
        ckpt = json.loads(Path(args.resume).read_text())
        all_results = ckpt.get("cases", {})
        grand_tokens_in = ckpt.get("total_tokens_in", 0)
        grand_tokens_out = ckpt.get("total_tokens_out", 0)
        done = set(all_results.keys())
        cases = [c for c in cases if c not in done]
        print(f"[RESUME] {len(done)} cases done, {len(cases)} remaining")
    checkpoint_path = RESULTS_DIR / f"e3_{tag}_checkpoint.json"
    t0_global = time.time()
    for cid in cases:
        info = ALL_CASES[cid]
        seq = get_sequence(cid)
        task = build_task(cid, info, seq)
        case_runs = []
        print(f"\n{'='*70}")
        print(f"Case: {cid} ({info.get('name','')})")
        for run_idx in range(args.runs):
            run_id = f"{cid}_r{run_idx}"
            safe_call(client, "clear_experiment")
            print(f"\n--- Run {run_idx+1}/{args.runs} ---")
            result = run_agent(client, oai, tool_defs, task, run_id)
            # Capture all variants BEFORE next clear
            result["all_variants"] = capture_variants(client)
            n_v = len([v for v in result["all_variants"].values()
                       if v.get("parent_id")])
            print(f"  captured {n_v} variants with sequences+properties")
            case_runs.append(result)
            grand_tokens_in += result["tokens_in"]
            grand_tokens_out += result["tokens_out"]
        all_results[cid] = {
            "case_id": cid,
            "info": {k: v for k, v in info.items()
                     if not k.startswith("parental") and not k.startswith("humanized")},
            "parental_sequence": seq,
            "runs": case_runs,
        }
        # Save checkpoint after each case
        cost = (grand_tokens_in / 1e6 * pricing["input"] +
                grand_tokens_out / 1e6 * pricing["output"])
        save_json({
            "experiment": "E3_agent_guided_humanization",
            "model": MODEL, "temperature": TEMPERATURE, "max_turns": MAX_TURNS,
            "cases": all_results,
            "total_tokens_in": grand_tokens_in,
            "total_tokens_out": grand_tokens_out,
            "estimated_cost_usd": round(cost, 4),
            "total_time_s": round(time.time() - t0_global, 1),
            "status": "checkpoint",
        }, checkpoint_path)
        print(f"  [CHECKPOINT] saved {len(all_results)} cases -> {checkpoint_path}")
    dt = time.time() - t0_global
    cost = (grand_tokens_in / 1e6 * pricing["input"] +
            grand_tokens_out / 1e6 * pricing["output"])
    summary = {
        "experiment": "E3_agent_guided_humanization",
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_turns": MAX_TURNS,
        "cases": all_results,
        "total_tokens_in": grand_tokens_in,
        "total_tokens_out": grand_tokens_out,
        "estimated_cost_usd": round(cost, 4),
        "total_time_s": round(dt, 1),
        "status": "complete",
    }
    outpath = RESULTS_DIR / f"e3_{tag}_{ts()}.json"
    save_json(summary, outpath)
    client.disconnect()
    print(f"\nE3 complete: {len(cases)} cases x {args.runs} runs, "
          f"{dt:.0f}s, ~${cost:.4f}")


if __name__ == "__main__":
    main()
