# LIDAR_Motion_MotionNet

**PAI-SG Phase 11 `MotionNet` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| MotionNet | `perception.tracking_motion` | supervised | from_scratch, S budget | pass | 0.911 | 5 / 5 |

## Method

Spatio-temporal pyramid network on 5 bird's-eye sweeps; cell category, state and motion. The sweeps are made from single KITTI scans by moving labelled objects with random velocities. Reference: nothing moves; minimum 0.30.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wu et al., MotionNet: Joint perception and motion prediction for autonomous driving based on bird's eye view maps, CVPR 2020

## Results

Data: KITTI Object LiDAR, first 3,000 training frames, every 5th frame is test; 0-48 m ahead, 24 m to each side.

Value: skill = 1 - displacement error / error of 'nothing moves', on moving cells.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `lm_motionnet` | 0.911 | 0.000 | 0.300 | 1.750 -> 0.283 | pass |
| 778 | `lm_motionnet_s778` | 0.916 | 0.000 | 0.300 | 1.740 -> 0.286 | pass |
| 779 | `lm_motionnet_s779` | 0.915 | 0.000 | 0.300 | 1.783 -> 0.296 | pass |
| 780 | `lm_motionnet_s780` | 0.915 | 0.000 | 0.300 | 1.742 -> 0.287 | pass |
| 781 | `lm_motionnet_s781` | 0.913 | 0.000 | 0.300 | 1.733 -> 0.283 | pass |

All 5 finished seeds: mean 0.914, range 0.911 - 0.916 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 1448551 |
| train_min | 8.1 |
| simple_reference | 0.0 |
| peak_vram_gb | 1.1 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `lm_motionnet_model.pth` (5.8 MB), SHA-256 `fc410e7cf316776b97633729318eeb1903325287fcbe7e86b87319b1522005e6`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_mix.py --model motionnet --name lm_motionnet
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
