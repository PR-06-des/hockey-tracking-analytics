# Vision-Based Ice Hockey Analytics

This project uses YOLOv8n to locate skaters, goaltenders and referees in hockey footage. The first experiment focuses on detecting people in individual frames. Tracking the same player across frames is a separate task.

## Experimentation · Fine-tuning YOLOv8n

**Question:** How much does detection improve when we fine-tune for 30 epochs instead of one, and which mistakes remain?

**Main finding:** Validation recall rose from **31.48% to 84.88%**. Goaltenders showed the largest improvement in AP50, but the detector still confused them with skaters more often than it confused skaters with goaltenders.

### Experimental setup

Both runs started independently from the same COCO-pretrained `yolov8n.pt` weights. The longer run started fresh, so its 30 epochs exclude the one-epoch benchmark. Both runs used the same hockey dataset, image size, batch size, device and seed.

| Setting | Value |
|---|---|
| Dataset | [Hockey Player Detection v1](https://universe.roboflow.com/hockeyfan/hockeyplayerdetection/dataset/1) by hockeyfan, exported in YOLO format |
| Training data | 1,201 images |
| Validation data | 316 images containing 3,336 annotated objects |
| Classes | 0 = goaltender, 1 = player, 2 = referee |
| Image size and batch size | 640 pixels, 8 images per batch |
| Hardware | AMD Ryzen 3 3100, CPU training |
| Seed and data loader workers | 42 and 0 |
| Longer run | 30 epochs, early-stopping patience of 10 epochs, 3.44 hours |

One epoch covers the training set once. With 1,201 images and batches of eight, each epoch has 150 full batches and one final image. The model learns from training labels. Validation measures how well it performs on separate images and helps select a checkpoint.

### 1. Did longer training help?

| Validation metric | One-epoch run | Epoch 30 | Change in percentage points |
|---|---:|---:|---:|
| Precision | 61.96% | 88.46% | +26.50 |
| Recall | 31.48% | 84.88% | +53.40 |
| mAP50 | 30.68% | 89.34% | +58.66 |
| mAP50–95 | 16.21% | 60.81% | +44.60 |

The largest practical improvement was the reduction in missed detections. Precision also improved, so the gain in recall did not come at the expense of more frequent mistakes among predictions.

- **Precision** asks how many detections were correct. It equals TP / (TP + FP).
- **Recall** asks how many labelled objects the model found. It equals TP / (TP + FN).
- **IoU** measures overlap between a predicted box and a labelled box. Divide their intersection area by their combined area, counting the overlap once.
- **AP50** summarizes one class's precision–recall curve at an IoU threshold of 0.50. **mAP50** averages AP50 across classes.
- **mAP50–95** averages across classes and ten IoU thresholds from 0.50 to 0.95. The drop from 89.34% to 60.81% shows how much harder it is to place boxes precisely.

TP, FP and FN stand for true positives, false positives and false negatives. The reported precision and recall are class averages, so they cannot be multiplied by the total object count to recover exact numbers of mistakes.

### 2. Did the model start overfitting?

[![Training and validation losses decrease while recall and average precision rise over 30 epochs](docs/experiments/learning-curves.png)](docs/experiments/learning-curves.png)

Read each training loss alongside its validation counterpart. **Box loss** measures localization error, **classification loss** penalizes wrong object classes, and **distribution focal loss (DFL)** helps refine box boundaries. Lower is better for all three. The upper and lower panels use different scales, so compare trends and values rather than line heights.

All three validation losses continued downward overall. Validation box loss ended at 0.9630, close to the training value of 0.9355. Precision and mAP50 flattened earlier than recall and mAP50–95. The later epochs still helped the model find objects and place boxes more accurately.

**Interpretation:** There is no sustained pattern of falling training loss alongside rising validation loss. The curves show diminishing returns, but they do not establish performance on a new game.

### 3. Which class was hardest?

![Precision–recall curves for three classes, with goaltenders trailing players and referees](docs/experiments/precision-recall.png)

| Class | One-epoch AP50 | AP50 from the longer run's PR plot |
|---|---:|---:|
| Goaltender | 5.07% | 83.0% |
| Player | 72.92% | 94.0% |
| Referee | 14.05% | 91.5% |

Higher curves indicate better precision at a given recall. The goaltender curve drops earlier, so recovering more goalies comes with more false detections. The training set contained roughly 15 player boxes for each goaltender box. That imbalance is one possible explanation. This experiment cannot isolate its effect from differences in pose, occlusion or visibility.

**Why two mAP50 values?** The learning curve explicitly reports 89.34% for epoch 30. The separate precision–recall plot reports 89.5%, the mean of 83.0%, 94.0% and 91.5%. A selected checkpoint can differ from the last epoch. The plot alone does not identify its checkpoint, so the comparison table uses the epoch-30 value.

### 4. Was the detector missing goalies or calling them players?

![Confusion matrix normalized by true class showing 12 percent of goalies labelled as players](docs/experiments/confusion-matrix.png)

Read **down a column**. Each column starts with the true class, and the rows show the predictions. The goaltender column is the most useful example.

- 86% of labelled goalies were correctly classified.
- 12% were classified as players.
- About 2% were missed, shown in the background row.

At the matrix's evaluation settings, the model more often found a goalie and assigned the wrong role than missed the goalie entirely. The reverse error was less common. Only 1% of true players were labelled as goalies.

The background **column** describes unmatched predictions. Players accounted for 64% of these false detections. This does not mean that 64% of player predictions were wrong. Percentages are rounded, and the matrix can use different thresholds from the summary metrics.

### 5. Which confidence threshold should we try?

![Average F1 peaks at 86.6 percent with a confidence threshold of 0.344](docs/experiments/f1-confidence.png)

F1 combines precision and recall using their harmonic mean, 2 × precision × recall / (precision + recall). The average F1 peaked at **86.6% at a confidence threshold of 0.344**. The curve is fairly flat near its peak, so 0.34 is a reasonable starting point for standalone detection. The goaltender curve falls sooner as the threshold increases.

Confidence controls which predictions we keep. IoU controls how much overlap counts as a match during evaluation. A confidence threshold of 0.344 and an IoU threshold of 0.50 serve different purposes.

### Next experiment · Full-video evaluation

1. Load `weights/best.pt` and replay the same Chicago–Toronto clip used for the pretrained baseline. Remove the old `classes=[0]` filter because class 0 now means goaltender.
2. Review the same moments in both outputs, especially falls, fast skating and partial occlusion along the boards. Record missed detections separately from incorrect role assignments.
3. Evaluate tracking separately. A detector can score well on individual frames and still lose a player across consecutive frames.
4. Before reporting test performance, check whether adjacent frames or games overlap across splits. Keep an unseen game for final evaluation. The Chicago–Toronto clip has already informed development.

All scores above are validation results. The comparison uses one run per training budget, so it does not measure variability across random seeds.
