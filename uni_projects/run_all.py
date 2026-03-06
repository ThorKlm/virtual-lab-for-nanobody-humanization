#!/usr/bin/env python3
"""
run_all.py -- Sequential runner for the full 1+3+3 factorial.

Experiments:
  E1:  Tools only (fixed pipeline, no LLM)
  E2a: LLM-only, GPT-4.1-mini (vanilla)
  E2b: LLM-only, Claude Haiku 4.5
  E2c: LLM-only, GPT-4.1-mini fine-tuned (antibody-seq-expert-v4)
  E3a: Agent, GPT-4.1-mini (vanilla)
  E3b: Agent, Claude Haiku 4.5
  E3c: Agent, GPT-4.1-mini fine-tuned
  E4:  Proxy concordance (all variants from E1/E3)
  E5:  Mutation overlap analysis (all E2/E3 vs experimental ground truth)

Usage:
    ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>
    export OPENAI_API_KEY=sk-...
    export ANTHROPIC_API_KEY=sk-ant-...
    python run_all.py [--host localhost] [--port 9000]
"""
import subprocess, sys, argparse, time
from pathlib import Path

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

FT_MODEL = "ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b"


def run(cmd, label):
    print(f"\n{'#'*70}")
    print(f"# {label}")
    print(f"# {' '.join(cmd)}")
    print(f"{'#'*70}\n")
    t0 = time.time()
    ret = subprocess.run(cmd, text=True)
    dt = time.time() - t0
    status = "OK" if ret.returncode == 0 else "FAILED"
    print(f"\n[{status}] {label} in {dt:.0f}s")
    return ret.returncode


def find_latest(prefix):
    matches = sorted(RESULTS.glob(f"{prefix}*.json"))
    return str(matches[-1]) if matches else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--skip-e1", action="store_true")
    ap.add_argument("--skip-e2a", action="store_true", help="Skip E2 GPT vanilla")
    ap.add_argument("--skip-e2b", action="store_true", help="Skip E2 Claude")
    ap.add_argument("--skip-e2c", action="store_true", help="Skip E2 fine-tuned")
    ap.add_argument("--skip-e3a", action="store_true", help="Skip E3 GPT vanilla")
    ap.add_argument("--skip-e3b", action="store_true", help="Skip E3 Claude")
    ap.add_argument("--skip-e3c", action="store_true", help="Skip E3 fine-tuned")
    ap.add_argument("--skip-e4", action="store_true")
    ap.add_argument("--skip-e5", action="store_true")
    ap.add_argument("--ft-model", default=FT_MODEL,
                    help="Fine-tuned model ID for E2c/E3c")
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()
    py = sys.executable
    ca = ["--cases"] + args.cases if args.cases else []
    srv = ["--host", args.host, "--port", str(args.port)]
    t0 = time.time()

    # === E1: Tools only ===
    if not args.skip_e1:
        run([py, "run_e1_baselines.py"] + srv + ca,
            "E1: Standalone tool baselines")

    # === E2: LLM-only (3 backbones) ===
    if not args.skip_e2a:
        run([py, "run_e2_llm_only.py"] + ca,
            "E2a: LLM-only (GPT-4.1-mini)")
    if not args.skip_e2b:
        run([py, "run_e2_llm_only.py", "--provider", "anthropic"] + ca,
            "E2b: LLM-only (Claude Haiku 4.5)")
    if not args.skip_e2c:
        run([py, "run_e2_llm_only.py", "--model", args.ft_model] + ca,
            "E2c: LLM-only (fine-tuned GPT)")

    # === E3: Agent + tools (3 backbones) ===
    if not args.skip_e3a:
        run([py, "run_e3_agent.py"] + srv + ca,
            "E3a: Agent (GPT-4.1-mini)")
    if not args.skip_e3b:
        run([py, "run_e3_claude.py"] + srv + ca,
            "E3b: Agent (Claude Haiku 4.5)")
    if not args.skip_e3c:
        run([py, "run_e3_agent.py", "--model", args.ft_model] + srv + ca,
            "E3c: Agent (fine-tuned GPT)")

    # === E4: Proxy concordance ===
    if not args.skip_e4:
        cmd = [py, "run_e4_proxy.py"] + srv
        e1 = find_latest("e1_baselines")
        e3a = find_latest("e3_gpt41mini")
        e3b = find_latest("e3_claude")
        e3c = find_latest("e3_ft_")
        if e1: cmd += ["--e1", e1]
        if e3a: cmd += ["--e3", e3a]
        if e3b: cmd += ["--e3c", e3b]
        if e3c: cmd += ["--e3ft", e3c]
        cmd += ca
        run(cmd, "E4: Proxy concordance")

    # === E5: Mutation overlap ===
    if not args.skip_e5:
        cmd = [py, "run_e5_overlap.py"]
        e2a = find_latest("e2_gpt41mini")
        e2b = find_latest("e2_claude_haiku")
        e2c = find_latest("e2_ft_")
        e3a = find_latest("e3_gpt41mini")
        e3b = find_latest("e3_claude")
        e3c = find_latest("e3_ft_")
        if e2a: cmd += ["--e2", e2a]
        if e2b: cmd += ["--e2b", e2b]
        if e2c: cmd += ["--e2c", e2c]
        if e3a: cmd += ["--e3", e3a]
        if e3b: cmd += ["--e3c", e3b]
        if e3c: cmd += ["--e3ft", e3c]
        run(cmd, "E5: Mutation overlap analysis")

    dt = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All experiments complete in {dt:.0f}s")
    print(f"Results in: {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
