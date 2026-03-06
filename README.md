# Nanobody Humanization -- Virtual Lab Experiments

Client-side scripts for the nanobody humanization factorial ablation (3 backbones x 3 conditions, 7 benchmark cases). All experiment scripts run locally and connect to the remote tool server via SSH tunnel.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  LLM Agent (Claude / GPT-4)                          │
│  Plans experiments, interprets results, iterates     │
└──────────────┬───────────────────────────────────────┘
               │ JSON over TCP
┌──────────────▼───────────────────────────────────────┐
│  Tool Server                                         │
│  ┌────────────┐ ┌──────────────┐ ┌────────────────┐  │
│  │  server.py │ │ registry.py  │ │  tools_*.py    │  │
│  │  routing,  │ │ sample mgmt, │ │  protein,      │  │
│  │  protocol  │ │ history,     │ │  smallmol,     │  │
│  │            │ │ persistence  │ │  synbio        │  │
│  └────────────┘ └──────────────┘ └───────┬────────┘  │
└──────────────────────────────────────────┼───────────┘
               │                           │
    ┌──────────▼──────────┐    ┌───────────▼──────────┐
    │  Main env (Py 3.12) │    │  Conda envs (~20)    │
    │  torch, esm, rdkit, │    │  boltz2, colabfold,  │
    │  cobra, dnachisel,  │    │  viennarna, plip,    │
    │  biotite, prolif... │    │  tellurium, unimol,  │
    │  numpy==1.26.4      │    │  reinvent4, ...      │
    └─────────────────────┘    └──────────────────────┘
                        │         │
                    ┌───▼─────────▼───┐
                    │   RTX 4090 GPU  │
                    │   CUDA 12.8     │
                    └─────────────────┘
```

The agent sends `{tool_name, arguments}` requests over TCP and receives structured JSON responses. E1 bypasses the agent, E2 bypasses the server, E3 uses both.

## Server-side setup

The tool server runs on a Vast.ai instance (NVIDIA RTX 4090, 25 GB VRAM, ~512 GB disk). Tools with incompatible dependencies run in isolated conda environments:

| Env | Python | Key packages | Used for |
|-----|--------|--------------|----------|
| main | 3.12 | torch 2.10, esm, rdkit | ESM-2, DeepNano, BioPython |
| colabfold | 3.10 | colabfold | Structure prediction, complex iPTM |
| sapiens | 3.9 | sapiens | Humanization (Sapiens) |
| antifold | 3.10 | antifold | Inverse folding scoring |
| humatch | 3.9 | humatch, tensorflow | Gene-specific humanness |
| paragraph | 3.8 | paragraph | Paratope prediction |
| aggreprot | 3.8 | nnap, tensorflow 2.8 | Aggregation propensity |
| boltz2 | 3.12 | boltz | Structure prediction (alt.) |

Critical invariants: numpy must stay at 1.26.4 in the main env (half the platform breaks on 2.x). Every `pip install` in the main env uses `--no-deps`.

### Sample registry

All sequences are tracked as typed samples with parent-child lineage via dot notation:

| Type | Prefix | Primary field | Example |
|------|--------|---------------|---------|
| nanobody | NB | sequence | NB001 |
| antigen | AG | sequence | AG001 |
| target | TG | sequence | TG001 |

Variants: `NB001.1`, `NB001.2`, etc. Each sample gets a directory:

```
experiments/<name>/samples/NB001/
  sample.json          # sequence, properties, flags
  history.jsonl        # append-only provenance log
  sequence.fasta
  embeddings/esm2.npy
  structures/colabfold_rank1.pdb
  scores/humanness.json, nanomelt.json, ...
```

Every tool call appends to `history.jsonl` with timestamp, operation, inputs, outputs, and files created.

## Client-side setup

```bash
# 1. SSH tunnel to vast.ai server
ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>

# 2. On the server, start the tool server
cd /workspace && python -m virtual_lab.server --port 9000 --experiment humanization &

# 3. Locally, set API keys
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

# 4. Install local dependencies
pip install openai anthropic matplotlib scikit-learn umap-learn
```

## Running

```bash
# Full factorial (~$7 API cost, ~4h wall time)
python run_all.py

# Individual experiments
python run_e1_baselines.py                # E1: server tools only, no LLM
python run_e2_llm_only.py                 # E2a: GPT-4.1-mini LLM-only
python run_e2_llm_only.py --provider anthropic   # E2b: Claude Haiku LLM-only
python run_e2_llm_only.py --model ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b  # E2c
python run_e3_agent.py                    # E3a: GPT agent + tools
python run_e3_claude.py                   # E3b: Claude agent + tools
python run_e3_ft.py                       # E3c: fine-tuned agent + tools
python run_e4_proxy.py --e1 results/e1_*.json --e3 results/e3_*.json
python run_e5_overlap.py --e2 results/e2_*.json --e3 results/e3_*.json

# Subset of cases
python run_e3_agent.py --cases T1-1_campath T2-1_nb21

# Analysis and figures
python run_stats.py --auto
python generate_figures.py --figure all --e5 results/e5_*.json --embeddings embeddings.npz
```

## File map

| File | Experiment | Server | LLM | Description |
|------|-----------|--------|-----|-------------|
| shared.py | -- | -- | -- | TCP client, benchmark sequences, utilities |
| run_e1_baselines.py | E1 | yes | no | Standalone tool baselines (Sapiens, HuDiff, AbNatiV) |
| run_e2_llm_only.py | E2 | no | yes | LLM-only ablation (3 backbones) |
| run_e3_agent.py | E3a | yes | yes | Agent-guided humanization (GPT-4.1-mini) |
| run_e3_claude.py | E3b | yes | yes | Agent-guided humanization (Claude Haiku 4.5) |
| run_e3_ft.py | E3c | yes | yes | Agent-guided humanization (fine-tuned GPT, hardened) |
| run_e4_proxy.py | E4 | yes | no | 6-axis proxy concordance (830 sequences) |
| run_e5_overlap.py | E5 | no | no | Mutation overlap vs experimental ground truth |
| run_all.py | all | yes | yes | Sequential master runner with skip flags |
| run_stats.py | -- | no | no | Summary statistics for all paper tables |
| generate_figures.py | -- | no | no | Publication figures (Fig 2-5, S1-S3) |
| figures_utils.py | -- | no | no | Plotting utilities, color palettes, data loaders |

## Results

All outputs are JSON in `results/` with timestamps. Key files:

- `e1_baselines_*.json` -- variant sequences + scores per method per case
- `e2_<backbone>_*.json` -- LLM responses, parsed mutations, consensus analysis
- `e3_<backbone>_*.json` -- full agent traces, tool call logs, captured variants
- `e4_proxy_*.json` -- 6-axis scores for all unique sequences
- `e4_cache.json` -- incremental scoring cache (survives reruns)
- `e5_overlap_*.json` -- OR/AOR per variant, hallmark preservation stats
- `summary_stats.json` -- compact aggregates for paper tables (~15 KB)
- `embedding_manifest.tsv` -- unique sequences for server-side PLM embedding extraction
- `embeddings.npz` -- ESM-2, nanoBERT, AbLang embeddings (1692 x {1280, 320, 768})

## Known limitations

- **Single GPU:** All GPU models share one RTX 4090. The server offloads models between calls to manage 25 GB VRAM, but concurrent GPU-heavy calls will OOM.
- **TCP protocol:** Single-threaded, length-prefixed JSON framing. Sufficient for single-agent use; not designed for multi-client.
- **Benchmark size:** 7 cases (4 Tier-1 VH, 3 Tier-2 VHH), one uninformative (Tysabri parental = humanized). Evaluation on the full Hu-mAb 25-pairs would strengthen conclusions.
- **Sequence-only proxies:** No experimental binding affinity measurements. All scoring uses computational proxies (AbNatiV, NanoMelt, CamSol, ESM-2).
