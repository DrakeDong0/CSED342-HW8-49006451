# Problem 3 experiments

Each experiment trains from scratch for 5,000 steps with batch size 16, seed 2026, the supplied TinyStories splits, the unchanged 512-token BPE tokenizer, and context length 128. All runs use the supplied trainer and evaluator. The best checkpoint within each run is selected by validation loss, and the optional winner is selected by validation PPL across the three runs. Only that winner receives an optional test evaluation.

| Experiment | Module | Training configuration | Change from preceding model |
| --- | --- | --- | --- |
| `prenorm` | `model_prenorm` | `configs/small.json` | Move LayerNorm inside each residual branch; add final LayerNorm |
| `rotary` | `model_refined` | `configs/small.json` | Replace learned position embeddings with rotary Query/Key embeddings |
| `rotary_lr` | `model_refined` | `configs/refined_lr.json` | Double peak learning rate to 0.0006 |

All other training settings stay fixed. The pre-normalized model has 4,902,912 parameters; the rotary model has 4,870,144. Both are below the assignment's 5M limit. The required baseline remains in `model.py`, with its checkpoint under `runs/baseline/`.

Run all experiments and evaluate the validation-selected winner:

```bash
python run_bonus.py
```

Individual training commands, from the repository root:

```bash
python train.py --module model_prenorm --out runs/prenorm --device auto
python train.py --module model_refined --out runs/rotary --device auto
python train.py --module model_refined --config configs/refined_lr.json --out runs/rotary_lr --device auto
```

The trainer requires a fresh output directory. To repeat a run after cloning, replace its output path with an unused path, such as `runs/prenorm_reproduction`. To repeat all runs while preserving the submitted checkpoints and metrics:

```bash
python run_bonus.py --out-root runs/bonus_reproduction --artifacts report/experiments_reproduction
```

The runner can reuse completed local runs when resuming, but a partial run is left intact for inspection.

To evaluate or sample an existing checkpoint, substitute the relevant run directory:

```bash
python evaluate.py --checkpoint runs/rotary_lr/best.pt --split val
python sample.py --checkpoint runs/rotary_lr/best.pt --prompt "Once upon a time"
```

`results.json` records all configurations and validation results. Each experiment directory retains the full validation history, summary, evaluation output, and training output. `best.json` records the validation-selected winner and its test result. `source_hashes.json` records the implementation and configuration hashes used for these runs.

References used for the architectural changes:

- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html), ICML 2020.
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021.
