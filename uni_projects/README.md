# Experiment Scripts

Client-side scripts for the nanobody humanization project.
All connect to the remote tool server via SSH tunnel.

## Setup

```bash
# 1. SSH tunnel to vast.ai server
ssh -L 9000:localhost:9000 root@<vast_ip> -p <ssh_port>

# 2. On the server, start the tool server
cd /workspace && python -m virtual_lab.server --port 9000 --experiment humanization &

# 3. Locally, set API key
export OPENAI_API_KEY=sk-...

# 4. Install local dependencies
pip install openai
```

## Running

```bash
# All experiments sequentially
python run_all.py

# Individual experiments
python run_e1_baselines.py                # Server tools only, no LLM
python run_e2_llm_only.py                 # LLM only, no server
python run_e3_agent.py                    # LLM + server (main experiment)
python run_e4_proxy.py --e1 results/e1_*.json --e3 results/e3_*.json
python run_e5_overlap.py --e2 results/e2_*.json

# Subset of cases
python run_e3_agent.py --cases T1-1_campath T2-1_nb21
```

## File map

| File | Experiment | Server | LLM | Description |
|------|-----------|--------|-----|-------------|
| shared.py | -- | -- | -- | TCP client, benchmark sequences, utilities |
| run_e1_baselines.py | E1 | yes | no | Standalone tool baselines |
| run_e2_llm_only.py | E2 | no | yes | LLM-only ablation |
| run_e3_agent.py | E3 | yes | yes | Agent-guided humanization |
| run_e4_proxy.py | E4 | yes | no | 6-axis proxy concordance |
| run_e5_overlap.py | E5 | no | no | Mutation overlap analysis |
| run_all.py | all | yes | yes | Sequential master runner |

## Results

All outputs are JSON in `results/` with timestamps.
