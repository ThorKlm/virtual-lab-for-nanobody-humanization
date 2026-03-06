# Domain Fine-Tuning (Appendix C)

Fine-tuning GPT-4.1-mini on antibody/nanobody sequence tasks via the OpenAI API.
Produces the `antibody-seq-expert-v4` model used in E2c/E3c experiments.

## Training data

Pre-built JSONL files are provided in `processed/`. The dataset contains 7918 instances
across 6 tasks, derived from OAS/SAbDab antibody repertoires filtered to human, mouse,
and camelid species (90/10 stratified split, random_state=42):

| Task | Prefix | Train % | Description |
|------|--------|---------|-------------|
| Sequence annotation | `[ANN]` | 20.5 | Species, chain type, engineered flag |
| CDR extraction | `[CDR]` | 20.5 | Extract CDR1/2/3 from full sequence |
| Masked denoising | `[DEN]` | 20.5 | Recover 5%-masked positions (implicit MLM) |
| Stability prediction | `[STB]` | 14.5 | NanoMelt Tm tier (L/M/G/H/P) |
| Mutation detection | `[M→]` | 11.9 | Identify mutations between two sequences |
| Mutation application | `[→M]` | 11.9 | Apply specified mutations to a sequence |

Each instance follows the OpenAI chat format:
```json
{"messages": [
  {"role": "system", "content": "You are a Antibody Sequence Expert..."},
  {"role": "user", "content": "[ANN] QVQLVESGGGLVQ..."},
  {"role": "assistant", "content": "S:H;T:H;E:0"}
]}
```

## Quick start

```bash
export OPENAI_API_KEY=sk-...
pip install openai tiktoken scikit-learn tqdm

# Launch fine-tuning (~$2-4, ~30 min)
python run_finetune.py

# Resume evaluation on an existing model
python run_finetune.py --model ft:gpt-4.1-mini-2025-04-14:personal:antibody-seq-expert-v4:DEs5Z61b --eval-only
```

The script uploads the data, launches fine-tuning (3 epochs on gpt-4.1-mini), polls until
complete, and runs evaluation across all 6 tasks on the validation set. Final model ID is
saved to `processed/model_id.txt`.

## Files

| File | Purpose |
|------|---------|
| `processed/train.jsonl` | Training split (7126 instances) |
| `processed/validation.jsonl` | Validation split (792 instances) |
| `run_finetune.py` | Upload, train, evaluate (single script) |
| `dataset_aggregation.ipynb` | How training data was built from SAbDab + NanoMelt + AbNatiV |
| `validation_notebook.ipynb` | Original interactive development notebook |

## Expected output

```
Train/val loss: ~0.060/0.061 (no overfitting)
Token accuracy: ~0.95 by epoch 1, ~0.98 by epoch 3

Task evaluation (n=100 per task):
  Annotation:  species ~0.94, chain ~0.99, engineered ~0.97
  CDR extract: all_cdrs ~0.88, cdr1 ~0.95, cdr2 ~0.96, cdr3 ~0.90
  Stability:   tier accuracy ~0.52 (5-class, adjacent tiers confused)
  Denoising:   token accuracy ~0.93
  Mut detect:  exact match ~0.78
  Mut apply:   exact match ~0.82
```

## Notes

- The fine-tuned model improves sequence understanding but degrades tool orchestration
  (error rate 0.3% to 9.9% in E3 agent experiments). See paper Section 4 for discussion.
- Rebuilding training data from source requires SAbDab and AbNatiV CSVs
  (see `dataset_aggregation.ipynb` for the full pipeline).
- Hyperparameters: 3 epochs, batch size 14 (auto), learning rate multiplier 2.0.
  OpenAI determines batch size and LR automatically; the multiplier is set via the API.
