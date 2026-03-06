#!/usr/bin/env python3
"""
E3-Claude -- Agent-guided humanization using Anthropic Claude as backbone.
Identical pipeline to E3 (GPT-4o-mini) but uses claude-haiku-4-5 for
LLM backbone ablation: same tools, same prompt, different model.

Usage:
    set ANTHROPIC_API_KEY=sk-ant-...
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    python run_e3_claude.py [--host localhost] [--port 9000] [--cases T1-1_campath]
"""
import argparse, json, time, textwrap
from pathlib import Path
from anthropic import Anthropic
from shared import (ToolServerClient, safe_call, save_json, ts,
                    ALL_CASES, get_sequence, RESULTS_DIR)

MODEL = "claude-haiku-4-5-20251001"
TEMPERATURE = 0.3
MAX_TURNS = 40
MAX_TOKENS = 4096
RUNS_PER_CASE = 3

# Anthropic pricing per 1M tokens
PRICING_TABLE = {
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "claude-opus-4-6":            {"input": 5.00, "output": 25.00},
}
PRICING = PRICING_TABLE.get(MODEL, {"input": 1.00, "output": 5.00})

# Same tool whitelist as E3-GPT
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

# Identical system prompt to E3-GPT for fair comparison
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
    """Fetch tool catalog from server, build Anthropic tool defs.
    Anthropic format: {name, description, input_schema: {type, properties, required}}"""
    r = safe_call(client, "get_catalog")
    catalog = r.get("catalog", {})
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
            if prop["type"] == "array" and "items" not in prop:
                prop["items"] = {"type": "string"}
            properties[pname] = prop
        # Anthropic tool format uses input_schema, not parameters
        defs.append({
            "name": name,
            "description": schema.get("description", name)[:1024],
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        })
    # Hardcoded fallbacks for core tools
    existing = {d["name"] for d in defs}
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
            defs.append({
                "name": name,
                "description": desc,
                "input_schema": {"type": "object", "properties": props, "required": req},
            })
    print(f"[BOOT] {len(catalog)} catalog tools + fallbacks = {len(defs)} tool defs")
    return defs


def run_agent(server_client, anthropic_client, tool_defs, task_prompt, run_id=""):
    """Single agent loop: Claude + tool calls until completion or max_turns.
    Anthropic Messages API: tool_use blocks in response, tool_result blocks in follow-up."""
    messages = [
        {"role": "user", "content": task_prompt},
    ]
    trace = []
    total_in, total_out, n_calls = 0, 0, 0
    recent_tools = []
    t0 = time.time()
    for turn in range(MAX_TURNS):
        # Retry Anthropic calls with exponential backoff
        for attempt in range(5):
            try:
                response = anthropic_client.messages.create(
                    model=MODEL,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    tools=tool_defs,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                )
                break
            except Exception as e:
                wait = 2 ** attempt * 5
                print(f"  [API ERROR] attempt {attempt+1}: {type(e).__name__}: {e}")
                if attempt < 4:
                    print(f"  retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [API FATAL] giving up after 5 attempts")
                    return {
                        "final_response": f"[API error: {e}]",
                        "trace": trace, "turns": turn + 1,
                        "tool_calls": n_calls,
                        "tokens_in": total_in, "tokens_out": total_out,
                        "time_s": round(time.time() - t0, 1),
                        "error": str(e),
                    }
        total_in += response.usage.input_tokens
        total_out += response.usage.output_tokens
        # Check if model wants to use tools or is done
        # Only continue tool loop if stop_reason is explicitly "tool_use"
        has_tool_use = any(block.type == "tool_use" for block in response.content)
        if not has_tool_use or response.stop_reason != "tool_use":
            # Agent finished (end_turn, max_tokens, or no tool calls)
            content = ""
            for block in response.content:
                if hasattr(block, "text"):
                    content += block.text
            print(f"  [{run_id}] done at turn {turn+1} (stop={response.stop_reason}), "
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
        # Process tool use blocks
        # First, add the assistant message with all content blocks
        # Anthropic SDK returns content as list of typed objects; serialize for messages
        assistant_content = []
        for block in response.content:
            if block.type == "text":
                assistant_content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                assistant_content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
        messages.append({"role": "assistant", "content": assistant_content})
        # Execute each tool call and collect results
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            fn_name = block.name
            fn_args = block.input
            tool_use_id = block.id
            print(f"    [{run_id} t{turn+1}] {fn_name}({str(fn_args)[:120]})")
            t_call = time.time()
            result = safe_call(server_client, fn_name, fn_args)
            dt_call = time.time() - t_call
            result_str = json.dumps(result, indent=2, default=str)
            if len(result_str) > 5000:
                result_str = result_str[:5000] + "\n...[truncated]"
            trace.append({
                "turn": turn + 1,
                "tool": fn_name,
                "args": fn_args,
                "status": result.get("status"),
                "time_s": round(dt_call, 1),
                "result_preview": result_str[:500],
            })
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": result_str,
            })
            n_calls += 1
            recent_tools.append((fn_name, json.dumps(fn_args, sort_keys=True)))
        # Send tool results back as a user message
        if tool_results:
            # Stuck detection: if last 3+ calls are identical, add nudge to same message
            if len(recent_tools) >= 3 and len(set(recent_tools[-3:])) == 1:
                stuck_tool = recent_tools[-1][0]
                nudge = (
                    f"You have called '{stuck_tool}' {len(recent_tools)} times with identical arguments. "
                    f"This suggests you may be stuck. "
                    f"Remember: after clear_experiment, no samples exist. "
                    f"Use 'register_samples' to register the parental sequence first, "
                    f"then use humanization tools (compute_humanness, compute_stability, "
                    f"humanize_sapiens, humanize_abnativ, humanize_hudiff) to generate "
                    f"and evaluate variants."
                )
                tool_results.append({"type": "text", "text": nudge})
                print(f"    [{run_id}] STUCK on {stuck_tool}, injecting nudge")
                recent_tools.clear()
            messages.append({"role": "user", "content": tool_results})
        else:
            # Edge case: stop_reason was tool_use but no tool_use blocks found
            # Send a minimal user message to maintain alternation
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "No tool calls were detected. Please continue with the humanization pipeline."}
            ]})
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
    """Identical task prompt to E3-GPT for fair comparison."""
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


def capture_variants(client):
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


def main():
    global MODEL, PRICING
    ap = argparse.ArgumentParser(description="E3-Claude: Agent-guided humanization (Anthropic backbone)")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=RUNS_PER_CASE)
    ap.add_argument("--resume", default=None,
                    help="Path to partial checkpoint to resume from")
    ap.add_argument("--model", default=MODEL, help="Anthropic model ID")
    args = ap.parse_args()
    MODEL = args.model
    PRICING = PRICING_TABLE.get(MODEL, {"input": 1.00, "output": 5.00})
    server_client = ToolServerClient(args.host, args.port)
    server_client.connect()
    anthropic_client = Anthropic()  # uses ANTHROPIC_API_KEY env var
    tool_defs = bootstrap_tools(server_client)
    cases = args.cases or list(ALL_CASES.keys())
    # Resume support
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
    checkpoint_path = RESULTS_DIR / "e3_claude_checkpoint.json"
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
            safe_call(server_client, "clear_experiment")
            print(f"\n--- Run {run_idx+1}/{args.runs} ---")
            result = run_agent(server_client, anthropic_client, tool_defs, task, run_id)
            result["all_variants"] = capture_variants(server_client)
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
        # Per-case checkpoint
        cost = (grand_tokens_in / 1e6 * PRICING["input"] +
                grand_tokens_out / 1e6 * PRICING["output"])
        save_json({
            "experiment": "E3_claude_agent_humanization",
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
    cost = (grand_tokens_in / 1e6 * PRICING["input"] +
            grand_tokens_out / 1e6 * PRICING["output"])
    summary = {
        "experiment": "E3_claude_agent_humanization",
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
    outpath = RESULTS_DIR / f"e3_claude_{ts()}.json"
    save_json(summary, outpath)
    server_client.disconnect()
    print(f"\nE3-Claude complete: {len(all_results)} cases x {args.runs} runs, "
          f"{dt:.0f}s, ~${cost:.4f}")


if __name__ == "__main__":
    main()
