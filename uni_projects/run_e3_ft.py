#!/usr/bin/env python3
"""
E3-ft -- Hardened agent runner for unstable connections.
Identical experiment logic to run_e3_agent.py but with:
  - connection health check before every tool call
  - wait-and-retry when server is unreachable (blocks until back)
  - per-RUN checkpointing (not just per-case)
  - auto-resume from checkpoint (no --resume flag needed)

Default model: fine-tuned GPT-4.1-mini (antibody-seq-expert-v4).

Usage:
    export OPENAI_API_KEY=sk-...
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    python run_e3_ft.py [--host localhost] [--port 9000]
"""
import argparse, json, time, textwrap, socket
from pathlib import Path
from openai import OpenAI
from shared import (ToolServerClient, save_json, ts,
                    ALL_CASES, get_sequence, RESULTS_DIR)

MODEL = "ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b"
TEMPERATURE = 0.3
MAX_TURNS = 40
RUNS_PER_CASE = 3
PRICING_DEFAULT = {"input": 0.40, "output": 1.60}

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
  e.g. sample_type: 'nanobody', samples: {name1: sequence1}. 
  Please make sure to have a dictionary of sample names and the sequence.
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


# -- Connection resilience ---------------------------------------------

def wait_for_server(client, label="", max_wait=600, interval=5):
    """Block until tool server is reachable. Returns True on success."""
    elapsed = 0
    while elapsed < max_wait:
        try:
            client.reconnect()
            r = client.call("list_samples", {})
            if isinstance(r, dict) and r.get("status") == "success":
                if elapsed > 0:
                    print(f"  [{label}] server back after {elapsed:.0f}s")
                return True
        except Exception:
            pass
        print(f"  [{label}] server unreachable, retry in {interval}s "
              f"(waited {elapsed:.0f}/{max_wait}s)...")
        time.sleep(interval)
        elapsed += interval
        interval = min(interval * 1.5, 60)
    print(f"  [{label}] GAVE UP after {max_wait}s")
    return False


def resilient_call(client, tool_name, arguments=None, label=""):
    """Tool call with connection check and wait-for-server on failure."""
    for attempt in range(3):
        try:
            r = client.call(tool_name, arguments or {})
            if isinstance(r, dict) and r.get("status") == "error":
                msg = r.get("message", "")
                if any(k in msg.lower() for k in ("connection", "broken", "refused")):
                    raise ConnectionError(msg)
            return r
        except (ConnectionError, BrokenPipeError, OSError,
                socket.error, socket.timeout, json.JSONDecodeError) as e:
            print(f"  [{label}] connection lost during {tool_name}: "
                  f"{type(e).__name__}: {e}")
            if not wait_for_server(client, label):
                return {"status": "error",
                        "message": f"server unreachable: {e}"}
        except Exception as e:
            if attempt < 2:
                print(f"  [{label}] {tool_name} error (attempt {attempt+1}): {e}")
                time.sleep(2 ** attempt)
            else:
                return {"status": "error", "message": str(e)}
    return {"status": "error", "message": "max retries exceeded"}


# -- Tool bootstrap ----------------------------------------------------

def bootstrap_tools(client):
    r = resilient_call(client, "get_tool_catalog", label="BOOT")
    catalog = r.get("tools", []) if isinstance(r, dict) else []
    defs = []
    for t in catalog:
        name = t.get("name", t.get("tool_name", ""))
        if name not in TOOL_WHITELIST:
            continue
        schema = t.get("parameters", t.get("input_schema", {}))
        schema.pop("additionalProperties", None)
        for prop_val in schema.get("properties", {}).values():
            if prop_val.get("type") == "array" and "items" in prop_val:
                if isinstance(prop_val["items"], dict) and "type" not in prop_val["items"]:
                    prop_val["items"]["type"] = "string"
        defs.append({
            "type": "function",
            "function": {"name": name, "description": t.get("description", ""),
                         "parameters": schema},
        })
    for fn, desc, schema in [
        ("list_samples", "List registered samples",
         {"type": "object", "properties": {
             "sample_type": {"type": "string", "default": "nanobody"}},
          "required": []}),
        ("clear_experiment", "Clear experiment state",
         {"type": "object", "properties": {}, "required": []}),
    ]:
        if not any(d["function"]["name"] == fn for d in defs):
            defs.append({"type": "function",
                         "function": {"name": fn, "description": desc,
                                      "parameters": schema}})
    print(f"[BOOT] {len(catalog)} catalog -> {len(defs)} whitelisted defs")
    return defs


# -- Agent loop --------------------------------------------------------

def run_agent(client, oai, tool_defs, task_prompt, run_id=""):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    trace = []
    total_in, total_out, n_calls = 0, 0, 0
    t0 = time.time()
    for turn in range(MAX_TURNS):
        # LLM call with retry
        response = None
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
                print(f"  [{run_id}] OAI error (attempt {attempt+1}): "
                      f"{type(e).__name__}: {e}")
                if attempt < 4:
                    print(f"  retrying in {wait}s...")
                    time.sleep(wait)
                else:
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
            content = msg.content or ""
            print(f"  [{run_id}] done at turn {turn+1}, "
                  f"{n_calls} tool calls, {total_in}+{total_out} tok")
            return {
                "final_response": content, "trace": trace,
                "turns": turn + 1, "tool_calls": n_calls,
                "tokens_in": total_in, "tokens_out": total_out,
                "time_s": round(time.time() - t0, 1),
            }
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            print(f"    [{run_id} t{turn+1}] {fn_name}({str(fn_args)[:120]})")
            # Connection health check before every tool call
            wait_for_server(client, run_id)
            t_call = time.time()
            result = resilient_call(client, fn_name, fn_args, label=run_id)
            dt_call = time.time() - t_call
            result_str = json.dumps(result, indent=2, default=str)
            if len(result_str) > 5000:
                result_str = result_str[:5000] + "\n...[truncated]"
            trace.append({
                "turn": turn + 1, "tool": fn_name, "args": fn_args,
                "status": result.get("status") if isinstance(result, dict) else "unknown",
                "time_s": round(dt_call, 1),
                "result_preview": result_str[:500],
            })
            messages.append({
                "role": "tool", "tool_call_id": tc.id, "content": result_str,
            })
            n_calls += 1
    return {
        "final_response": "[max turns reached]",
        "trace": trace, "turns": MAX_TURNS, "tool_calls": n_calls,
        "tokens_in": total_in, "tokens_out": total_out,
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


def capture_variants(client, label=""):
    r = resilient_call(client, "list_samples",
                       {"sample_type": "nanobody"}, label=label)
    if not isinstance(r, dict) or r.get("status") != "success":
        return {}
    samples = r.get("samples", [])
    variants = {}
    for s in samples:
        sid = s.get("sample_id", s.get("id", ""))
        if not sid:
            continue
        data = resilient_call(client, "get_sample_data",
                              {"sample_id": sid}, label=label)
        if isinstance(data, dict) and data.get("status") == "success":
            variants[sid] = data
    return variants


def model_tag(model_str):
    if "ft:" in model_str:
        parts = model_str.split(":")
        suffix = [p for p in parts if p.startswith("antibody")]
        return "ft_" + suffix[0].split("-")[-1] if suffix else "ft"
    if "4.1-mini" in model_str: return "gpt41mini"
    if "4o-mini" in model_str: return "gpt4omini"
    return model_str.replace("/", "_").replace(":", "_")[:20]


# -- Checkpoint: per-run granularity -----------------------------------

def load_checkpoint(ckpt_path):
    """Returns (all_results, completed_runs_set, tokens_in, tokens_out)."""
    if not ckpt_path.exists():
        return {}, set(), 0, 0
    ckpt = json.loads(ckpt_path.read_text())
    all_results = ckpt.get("cases", {})
    completed = set()
    for cid, cdata in all_results.items():
        for ri in range(len(cdata.get("runs", []))):
            completed.add((cid, ri))
    return (all_results, completed,
            ckpt.get("total_tokens_in", 0),
            ckpt.get("total_tokens_out", 0))


def save_checkpoint(ckpt_path, all_results, tokens_in, tokens_out, t0):
    cost = tokens_in / 1e6 * PRICING_DEFAULT["input"] + \
           tokens_out / 1e6 * PRICING_DEFAULT["output"]
    save_json({
        "experiment": "E3_agent_guided_humanization",
        "model": MODEL, "temperature": TEMPERATURE, "max_turns": MAX_TURNS,
        "cases": all_results,
        "total_tokens_in": tokens_in,
        "total_tokens_out": tokens_out,
        "estimated_cost_usd": round(cost, 4),
        "total_time_s": round(time.time() - t0, 1),
        "status": "checkpoint",
    }, ckpt_path)


# -- Main --------------------------------------------------------------

def main():
    global MODEL
    ap = argparse.ArgumentParser(
        description="E3-ft: Hardened agent runner for fine-tuned model")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=RUNS_PER_CASE)
    ap.add_argument("--model", default=MODEL, help="OpenAI model ID")
    args = ap.parse_args()
    MODEL = args.model
    tag = model_tag(MODEL)
    ckpt_path = RESULTS_DIR / f"e3_{tag}_checkpoint.json"
    print(f"[E3-ft] model={MODEL}")
    print(f"[E3-ft] tag={tag}, checkpoint={ckpt_path}")
    # Auto-resume
    all_results, completed, grand_in, grand_out = load_checkpoint(ckpt_path)
    if completed:
        print(f"[RESUME] {len(completed)} runs already done, skipping those")
    # Connect with wait
    client = ToolServerClient(args.host, args.port)
    if not wait_for_server(client, "INIT"):
        print("[FATAL] cannot reach server")
        return
    oai = OpenAI()
    tool_defs = bootstrap_tools(client)
    cases = args.cases or list(ALL_CASES.keys())
    t0 = time.time()
    for cid in cases:
        info = ALL_CASES[cid]
        seq = get_sequence(cid)
        task = build_task(cid, info, seq)
        # Get existing runs from checkpoint
        case_runs = all_results.get(cid, {}).get("runs", [])
        print(f"\n{'='*70}")
        print(f"Case: {cid} ({info.get('name', '')})")
        for run_idx in range(args.runs):
            if (cid, run_idx) in completed:
                print(f"  run {run_idx}: already done, skipping")
                continue
            run_id = f"{cid}_r{run_idx}"
            wait_for_server(client, run_id)
            resilient_call(client, "clear_experiment", label=run_id)
            print(f"\n--- Run {run_idx+1}/{args.runs} ---")
            result = run_agent(client, oai, tool_defs, task, run_id)
            wait_for_server(client, run_id)
            result["all_variants"] = capture_variants(client, run_id)
            n_v = len([v for v in result["all_variants"].values()
                       if isinstance(v, dict) and v.get("parent_id")])
            print(f"  captured {n_v} variants")
            case_runs.append(result)
            grand_in += result["tokens_in"]
            grand_out += result["tokens_out"]
            # Save after EVERY run
            all_results[cid] = {
                "case_id": cid,
                "info": {k: v for k, v in info.items()
                         if not k.startswith("parental")
                         and not k.startswith("humanized")},
                "parental_sequence": seq,
                "runs": case_runs,
            }
            save_checkpoint(ckpt_path, all_results, grand_in, grand_out, t0)
            completed.add((cid, run_idx))
            print(f"  [SAVED] run {run_idx} done "
                  f"({len(completed)}/{len(cases)*args.runs} total)")
    # Final
    dt = time.time() - t0
    cost = grand_in / 1e6 * PRICING_DEFAULT["input"] + \
           grand_out / 1e6 * PRICING_DEFAULT["output"]
    summary = {
        "experiment": "E3_agent_guided_humanization",
        "model": MODEL, "temperature": TEMPERATURE, "max_turns": MAX_TURNS,
        "cases": all_results,
        "total_tokens_in": grand_in, "total_tokens_out": grand_out,
        "estimated_cost_usd": round(cost, 4),
        "total_time_s": round(dt, 1),
        "status": "complete",
    }
    outpath = RESULTS_DIR / f"e3_{tag}_{ts()}.json"
    save_json(summary, outpath)
    client.disconnect()
    print(f"\nE3-ft complete: {len(cases)} cases x {args.runs} runs, "
          f"{dt:.0f}s, ~${cost:.4f}")


if __name__ == "__main__":
    main()
