# Homework 3: Nemotron Reasoning Finetuning

This folder contains a Kaggle-oriented scaffold for the NVIDIA Nemotron Model Reasoning Challenge used in Homework 3.

The goal is not just to train a LoRA adapter, but to measure it well before submission. The workflow here emphasizes three things:

1. A local evaluator that mirrors Kaggle's boxed-answer extraction and matching rules.
2. A reproducible train/validation split so runs are comparable.
3. A simple path from training output to a valid `submission.zip`.

## Files

- `metric_utils.py`: boxed-answer extraction, answer matching, and scoring helpers.
- `project_utils.py`: split creation, prompt formatting, and shared utilities.
- `train_lora.py`: QLoRA-style finetuning entrypoint.
- `evaluate_lora.py`: local validation runner that saves metrics and predictions.
- `package_submission.py`: zips the adapter into the format Kaggle expects.
- `baseline_config.json`: default hyperparameters and file paths.
- `hw3_submission_notes.md`: a short template for the homework write-up.

## Recommended Workflow

1. Join the Kaggle competition and download `train.csv` and `test.csv`.
2. Place the files under `nemotron_challenge/data/` or in the workspace-level `data/` folder.
3. Run split preparation first:

```bash
python train_lora.py --config baseline_config.json --prepare-only
```

The current `baseline_config.json` is already set up for the workspace-level `../data/train.csv` path.

4. Launch training on Kaggle or another Linux GPU machine with enough memory:

```bash
python train_lora.py --config kaggle_config.json
```

In a Kaggle notebook, do not type shell commands into a normal Python cell without a prefix. Use either `!python ...` in a notebook cell or open a terminal.

For this competition accelerator, internet may be disabled. Do not rely on `pip install` from the public internet. The scaffold now bootstraps the same internal Nemotron utility path used by the official starter notebook.

Best practice: start from the competition's own notebook flow, not a generic Kaggle notebook. The official `NVIDIA Nemotron Submission Demo` is a `Competition Notebook`, and some generic offline notebooks do not expose the vendor `mamba_ssm` runtime required by the Nemotron model.

Recommended Kaggle notebook sequence:

```python
!python /kaggle/input/datasets/thampygautam/bundle/nemotron_challenge_bundle/train_lora.py --config /kaggle/input/datasets/thampygautam/bundle/nemotron_challenge_bundle/kaggle_config.json
```

```python
!python /kaggle/input/datasets/thampygautam/bundle/nemotron_challenge_bundle/evaluate_lora.py --config /kaggle/input/datasets/thampygautam/bundle/nemotron_challenge_bundle/kaggle_config.json --adapter-dir /kaggle/working/artifacts/baseline
```

```python
!python /kaggle/input/datasets/thampygautam/bundle/nemotron_challenge_bundle/package_submission.py --adapter-dir /kaggle/working/artifacts/baseline --output /kaggle/working/submission.zip
```

5. Evaluate the adapter on the local validation split:

```bash
python evaluate_lora.py --config baseline_config.json
```

6. Package the adapter for Kaggle submission:

```bash
python package_submission.py --adapter-dir artifacts/baseline --output submission.zip
```

## Notes

- The default config uses rank-32 LoRA because the competition caps the adapter rank at 32.
- The default training target is the final boxed answer, not a synthetic chain-of-thought. That keeps the finetuning objective aligned with the competition metric and avoids fabricating reasoning traces.
- `evaluate_lora.py` writes both `predictions.csv` and `metrics.json` under `artifacts/baseline/evaluation/` so you can report overall accuracy plus per-type breakdowns.
- The `metric/...` model handle in the config is resolved through `kagglehub` when run on Kaggle. Outside Kaggle, replace it with a local model path if needed.
- The local baseline config is for split preparation and lightweight local checks. The Kaggle config is the one intended for actual 30B finetuning runs.
- The Kaggle config uses `/kaggle/working/...` for all writable artifacts because `/kaggle/input/...` is read-only.
- The training loader now accepts both `/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge/train.csv` and older direct `/kaggle/input/...` layouts, so fresh bundles should not fail on the train.csv mount path.
- If you uploaded an older bundle before this fix, regenerate and re-upload `nemotron_challenge_bundle.zip` so the updated Kaggle runtime bootstrap and config are included.

## Homework Submission Tips

For Canvas, include at least:

1. Your Kaggle profile or submission link.
2. Your best public leaderboard score.
3. Your local validation accuracy from `metrics.json`.
4. A short explanation of the finetuning recipe, split design, and anything you tried that improved validation quality.

If you want a stronger grade, do not stop at the public leaderboard number alone. Include the evaluation breakdowns and explain what failure modes remain.