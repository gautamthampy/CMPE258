# CMPE 258 Homework 2: Object Detection Training Optimization

## Problem Setup

This submission targets Option 1: training optimization for 2D object detection.

### Dataset

- Dataset name: Pascal VOC detection dataset
- Source: Ultralytics built-in `VOC.yaml` dataset definition
- Number of classes: 20
- Why this dataset was chosen: Pascal VOC is large enough to make the comparison credible, but still small enough to complete a baseline run and an improved run on Google Colab Pro within the assignment deadline.

### Baseline Model

- Model: YOLOv8n
- Pretrained weights: `yolov8n.pt`
- Image size: 640
- Batch size: 16
- Epochs: 50
- Optimizer: SGD
- Scheduler: default learning-rate decay without cosine scheduling

## What Changed

### Architecture or Configuration Changes

- Switched from `yolov8n` to `yolov8s`, which uses a larger backbone and detection head capacity.

### Training Strategy Changes

- Changed the optimizer from SGD to AdamW.
- Enabled cosine learning-rate scheduling.
- Added stronger augmentation by enabling `mixup=0.1` and small geometric jitter (`degrees=5.0`).
- Used RAM caching to reduce data-loading overhead in Colab.
- Kept pretrained initialization and the same dataset split and seed so the comparison stayed controlled.

## Why These Changes Were Chosen

- The larger YOLOv8s model should extract richer features than YOLOv8n, which is useful for a multi-class detection dataset like Pascal VOC.
- AdamW generally converges faster and more smoothly than plain SGD in short training budgets, which mattered because the assignment had a hard deadline.
- Cosine learning-rate scheduling helps the model start aggressively and then refine later epochs more stably.
- Mixup and light geometric augmentation were used to improve generalization without dramatically increasing training complexity.
- The improved run was intentionally time-constrained to 40 epochs at image size 640 so the experiment could finish within the available Colab window while still reflecting meaningful optimization changes.

## COCO-Style Evaluation Comparison

| Metric | Baseline | Improved | Delta |
| --- | ---: | ---: | ---: |
| Precision | 0.8197 | 0.8381 | +0.0184 |
| Recall | 0.7333 | 0.7792 | +0.0459 |
| mAP@0.50 | 0.8212 | 0.8541 | +0.0329 |
| mAP@0.75 | 0.6803 | 0.7218 | +0.0415 |
| mAP@0.50:0.95 | 0.6137 | 0.6443 | +0.0306 |

## Results Discussion

The improved configuration outperformed the baseline on every reported detection metric. The most important result is the increase in mAP@0.50:0.95 from 0.6137 to 0.6443, which shows better localization and class prediction quality across IoU thresholds. Recall improved by 0.0459, indicating that the improved model recovered more true objects on the validation set. Precision also improved, so the recall gain did not come from simply producing more false positives.

The stronger results likely came from the combined effect of a larger model, AdamW optimization, cosine scheduling, and slightly stronger augmentation. The main tradeoff was cost: the improved run used a larger detector and had slower inference on the validation summary, with per-image inference increasing from about 1.31 ms to 2.89 ms. The improved run also took longer wall-clock time despite fewer epochs because YOLOv8s is heavier than YOLOv8n.

## Training Time Comparison

| Run | Wall Clock Seconds | Approx. Hours |
| --- | ---: | ---: |
| Baseline | 6867.67 | 1.91 |
| Improved | 7673.32 | 2.13 |

## Conclusion

The optimized training setup produced a clear improvement over the baseline. The best single summary result is the gain in mAP@0.50:0.95 from 0.6137 to 0.6443 while also improving precision, recall, and mAP@0.50. For this assignment, the extra training cost was justified because it delivered consistently better detection performance across all key evaluation metrics.