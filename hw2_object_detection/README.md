# HW2 Object Detection

This folder contains a Colab-first scaffold for the CMPE 258 object-detection homework.

The current implementation targets Option 1: training optimization. It gives you a reproducible baseline run, a stronger improved run, and a comparison script that turns both runs into a report-ready metrics table.

## Structure

- `train.py`: Ultralytics YOLO training and validation entrypoint
- `compare_runs.py`: builds a markdown comparison table from two completed runs
- `configs/smoke_test.yaml`: tiny sanity-check run for local or Colab smoke testing
- `configs/baseline_voc.yaml`: baseline Pascal VOC fine-tuning recipe
- `configs/improved_voc.yaml`: longer improved Pascal VOC recipe for a less time-constrained run
- `configs/improved_voc_tonight.yaml`: submitted improved Pascal VOC recipe used for the final report
- `reports/option1_report_template.md`: write-up skeleton for the assignment submission
- `requirements-colab.txt`: extra packages for Colab or a clean Python environment
- `TRAINING.ipynb`: notebook version of the submitted workflow

## Recommended Workflow

1. Open a GPU-backed Google Colab runtime.
2. Clone this repository or upload the `hw2_object_detection/` folder.
3. Change into the folder and install the dependencies:

```bash
cd hw2_object_detection
pip install -r requirements-colab.txt
```

4. Run a smoke test if you want a quick pipeline check before the real experiment:

```bash
python train.py configs/smoke_test.yaml
```

5. Run the baseline experiment:

```bash
python train.py configs/baseline_voc.yaml
```

6. Run the improved experiment used in the final report:

```bash
python train.py configs/improved_voc_tonight.yaml
```

If you want a heavier alternative for a longer Colab session, you can also try:

```bash
python train.py configs/improved_voc.yaml
```

7. Compare the two summaries and save a markdown table for the report:

```bash
python compare_runs.py \
  artifacts/baseline_yolov8n_voc/summary.json \
  artifacts/improved_yolov8s_voc_tonight/summary.json \
  --output reports/results_table.md
```

## Dataset Choice

The default configs use `VOC.yaml`, which Ultralytics can download automatically. Pascal VOC is a reasonable middle ground for an end-of-day assignment because it is much more credible than toy datasets like `coco8`, but still small enough to run two full experiments on Colab Pro.

If you later decide to use your own annotated data, export it in YOLO format and override the dataset path:

```bash
python train.py configs/improved_voc_tonight.yaml --data /content/your_dataset.yaml
```

## Expected Artifacts

Each completed run writes to `artifacts/<experiment_name>/` and includes:

- `summary.json`: the run configuration plus report-ready COCO-style metrics
- `config_used.yaml`: the frozen experiment config for reproducibility
- `train/`: Ultralytics training outputs, curves, labels, and checkpoints
- `val/`: validation plots and metrics

The assignment write-up can be completed directly from `summary.json` and the table produced by `compare_runs.py`.
