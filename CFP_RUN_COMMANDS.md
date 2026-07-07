# Counterfactual Prototype Experiments

This branch adds five DeepMIL experiment modes for weakly supervised video anomaly detection.

## Modes

| Mode | Score | Extra loss |
| --- | --- | --- |
| 1 | DeepMIL base score | DeepMIL base loss |
| 2 | base + alpha * (s_a - s_n) | base loss |
| 3 | base + alpha * (s_a - s_n) | base + prototype margin |
| 4 | base + alpha * (s_a - s_n) | base + prototype margin + counterfactual margin |
| 5 | base + alpha * (s_a - s_n) + gamma * (s_a - s_c) | base + prototype margin + counterfactual margin |

`s_n`, `s_a`, and `s_c` are the max cosine similarities to the normal, anomaly, and counterfactual prototype banks.

## Best Warmup Command

The current best setting is mode 5 with prototype losses warmed up for 5 epochs. Prototype score fusion is enabled from epoch 0, matching the `0.78693086` ROC-AUC run.

```bash
python3 main.py \
  --feat-extractor i3d \
  --feature-size 2048 \
  --rgb-list list/ucf-i3d.list \
  --test-rgb-list list/ucf-i3d-test.list \
  --gt list/gt-ucf.npy \
  --gpus 0 \
  --max-epoch 30 \
  --exp-mode 5 \
  --proto-warmup 5 \
  --model-name deepmil_cfp_exp5_warmup5
```

With `--proto-warmup 5`, epochs 0-4 use only the base DeepMIL loss, and epoch 5 starts adding prototype and counterfactual losses.

## Run All Five Modes

Use the helper script to wait for a free GPU and run modes sequentially.

```bash
MODES="1 2 3 4 5" \
MAX_EPOCH=30 \
GPU_ID=auto \
MAX_USED_MB=1000 \
bash run_cfp_modes_when_gpu_free.sh
```

To run the warmup setting for selected modes:

```bash
MODES="3 4 5" \
MAX_EPOCH=30 \
GPU_ID=auto \
bash run_cfp_modes_when_gpu_free.sh --proto-warmup 5
```

## Optional Score Warmup

If you want prototype score fusion disabled for the first 5 epochs as well, add:

```bash
--proto-score-warmup 5
```

Example:

```bash
python3 main.py \
  --feat-extractor i3d \
  --feature-size 2048 \
  --rgb-list list/ucf-i3d.list \
  --test-rgb-list list/ucf-i3d-test.list \
  --gt list/gt-ucf.npy \
  --gpus 0 \
  --max-epoch 30 \
  --exp-mode 5 \
  --proto-warmup 5 \
  --proto-score-warmup 5 \
  --model-name deepmil_cfp_exp5_loss_score_warmup5
```

## Verification

Run the lightweight checks before launching long experiments:

```bash
python3 test_cfp_prototypes.py
python3 -m py_compile model.py train.py option.py main.py test.py test_cfp_prototypes.py
```
