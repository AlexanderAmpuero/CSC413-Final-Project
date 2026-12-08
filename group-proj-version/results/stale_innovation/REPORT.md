# Stale-innovation predictor: results

Folds [0, 1, 2, 3, 4], seeds [0, 1, 2, 3, 4]. RMSE in degrees of joints 1-4, 102 ms ahead, over every test frame.
Columns are the dropout length (age of the newest reading). ± is the standard deviation over seeds.

## All folds pooled

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 0.783 | 3.740 | 6.486 | 9.059 |
| Dead reckoning | 0.783 | 1.203 | 1.769 | 2.235 |
| Smith predictor | 0.307 | 1.132 | 1.710 | 2.149 |
| Anchor only (g = 0) | 2.285 ± 0.025 | 2.285 ± 0.025 | 2.285 ± 0.025 | 2.285 ± 0.025 |
| Anchor, unit gain (g = 1) | 0.294 ± 0.005 | 1.063 ± 0.025 | 1.593 ± 0.038 | 2.002 ± 0.044 |
| Anchor, fitted gain (ours) | 0.307 ± 0.005 | 1.061 ± 0.023 | 1.551 ± 0.030 | 1.869 ± 0.030 |

## All folds pooled, longer dropouts

Scored from frame 150 of each recording, so on fewer frames than the table above. The two tables are not comparable.

| Predictor | 100 frames (1700 ms) | 150 frames (2550 ms) |
|---|---|---|
| Hold last reading | 12.328 | 17.038 |
| Dead reckoning | 2.772 | 3.255 |
| Smith predictor | 2.642 | 3.075 |
| Anchor only (g = 0) | 2.384 ± 0.027 | 2.384 ± 0.027 |
| Anchor, unit gain (g = 1) | 2.470 ± 0.047 | 2.904 ± 0.039 |
| Anchor, fitted gain (ours) | 2.168 ± 0.031 | 2.358 ± 0.028 |

## Fold 0

Test tasks: pick_place_empty, pick_place_no_force, pick_place_object_200g, pick_place_object_300g, pick_place_object_400g, pick_place_object_500g

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 0.559 | 2.557 | 4.294 | 5.823 |
| Dead reckoning | 0.559 | 0.546 | 0.565 | 0.606 |
| Smith predictor | 0.172 | 0.329 | 0.432 | 0.524 |
| Anchor only (g = 0) | 0.934 ± 0.085 | 0.934 ± 0.085 | 0.934 ± 0.085 | 0.934 ± 0.085 |
| Anchor, unit gain (g = 1) | 0.189 ± 0.005 | 0.452 ± 0.034 | 0.632 ± 0.054 | 0.777 ± 0.071 |
| Anchor, fitted gain (ours) | 0.190 ± 0.005 | 0.441 ± 0.034 | 0.602 ± 0.051 | 0.716 ± 0.062 |

## Fold 1

Test tasks: go_up_and_stay_still, go_up_and_stay_still_no_force, go_up_and_stay_still_with_object_200g, go_up_and_stay_still_with_object_300g, go_up_and_stay_still_with_object_400g

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 0.801 | 3.859 | 6.690 | 9.324 |
| Dead reckoning | 0.801 | 1.224 | 1.770 | 2.170 |
| Smith predictor | 0.310 | 1.147 | 1.680 | 2.015 |
| Anchor only (g = 0) | 1.574 ± 0.058 | 1.574 ± 0.058 | 1.574 ± 0.058 | 1.574 ± 0.058 |
| Anchor, unit gain (g = 1) | 0.255 ± 0.010 | 0.831 ± 0.053 | 1.122 ± 0.096 | 1.282 ± 0.120 |
| Anchor, fitted gain (ours) | 0.253 ± 0.010 | 0.798 ± 0.051 | 1.039 ± 0.086 | 1.170 ± 0.101 |

## Fold 2

Test tasks: force_y_minus, force_y_minus_ref, force_y_plus, force_y_plus_ref, force_z_minus, force_z_minus_ref, force_z_plus, force_z_plus_ref, joint_sweep_motor15

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 0.298 | 1.240 | 1.947 | 2.417 |
| Dead reckoning | 0.298 | 0.307 | 0.363 | 0.427 |
| Smith predictor | 0.145 | 0.297 | 0.381 | 0.448 |
| Anchor only (g = 0) | 0.655 ± 0.011 | 0.655 ± 0.011 | 0.655 ± 0.011 | 0.655 ± 0.011 |
| Anchor, unit gain (g = 1) | 0.167 ± 0.002 | 0.416 ± 0.009 | 0.501 ± 0.009 | 0.557 ± 0.009 |
| Anchor, fitted gain (ours) | 0.255 ± 0.004 | 0.447 ± 0.006 | 0.510 ± 0.008 | 0.549 ± 0.008 |

## Fold 3

Test tasks: backward_forward, force_x_minus, force_x_minus_ref, force_x_plus, force_x_plus_ref

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 0.917 | 4.410 | 7.646 | 10.666 |
| Dead reckoning | 0.917 | 1.392 | 1.999 | 2.403 |
| Smith predictor | 0.341 | 1.276 | 1.850 | 2.168 |
| Anchor only (g = 0) | 1.909 ± 0.228 | 1.909 ± 0.228 | 1.909 ± 0.228 | 1.909 ± 0.228 |
| Anchor, unit gain (g = 1) | 0.324 ± 0.029 | 1.206 ± 0.154 | 1.773 ± 0.245 | 2.120 ± 0.302 |
| Anchor, fitted gain (ours) | 0.322 ± 0.029 | 1.156 ± 0.147 | 1.611 ± 0.220 | 1.825 ± 0.253 |

## Fold 4

Test tasks: circular_ccw, circular_cw, joint_sweep_motor11, joint_sweep_motor12, joint_sweep_motor13, joint_sweep_motor14

| Predictor | 0 frames (0 ms) | 24 frames (408 ms) | 48 frames (816 ms) | 72 frames (1224 ms) |
|---|---|---|---|---|
| Hold last reading | 1.058 | 5.114 | 8.957 | 12.629 |
| Dead reckoning | 1.058 | 1.756 | 2.665 | 3.446 |
| Smith predictor | 0.433 | 1.698 | 2.624 | 3.382 |
| Anchor only (g = 0) | 3.774 ± 0.017 | 3.774 ± 0.017 | 3.774 ± 0.017 | 3.774 ± 0.017 |
| Anchor, unit gain (g = 1) | 0.415 ± 0.002 | 1.626 ± 0.008 | 2.511 ± 0.011 | 3.230 ± 0.013 |
| Anchor, fitted gain (ours) | 0.415 ± 0.002 | 1.641 ± 0.010 | 2.488 ± 0.018 | 3.059 ± 0.022 |

## Training cost

One run = 4 cross-fitting anchors + the final anchor, the gain fit and the test.

| Fold | Parameters | Epochs chosen (max) | Seconds per run, mean over seeds | Device |
|---|---|---|---|---|
| 0 | 87,364 | 135, 145, 80, 130, 140 (150) | 129 | cuda |
| 1 | 87,364 | 50, 20, 15, 25, 30 (150) | 114 | cuda |
| 2 | 87,364 | 10, 10, 10, 10, 10 (150) | 99 | cuda |
| 3 | 87,364 | 15, 50, 45, 20, 30 (150) | 115 | cuda |
| 4 | 87,364 | 5, 5, 5, 5, 5 (150) | 90 | cuda |

Total: 45.6 minutes for 25 runs.
