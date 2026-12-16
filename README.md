# CSC413 Final Project: Investigating Discrete- and Continuous-Time Recurrent Neural Network Architectures for Addressing Sensor Gaps in Robotic State Prediction

The code is in `group-proj-version/`. The figures in `group-proj-version/figures/` were made from a clean rebuild that followed the steps below.

A robot controller always knows the commands it sent, but its joint readings can arrive late or not at all. We predict a low-cost arm's joint positions 100 ms ahead when the newest reading may be seconds old. Experiment 1 compares a gated recurrent unit (GRU) and a closed-form continuous-time network (CfC) on unseen motions and long dropouts. Experiment 2 is our final model, the stale-innovation predictor (SI): a GRU reads only the commands, and the old reading corrects its estimate through a gain that shrinks with the reading's age and is measured on ordinary recordings.

## 1. Clone

```bash
git clone https://github.com/AlexanderAmpuero/CSC413-Final-Project.git
cd CSC413-Final-Project
```

## 2. Download the data

Both datasets go in `downloads/`, which git ignores.

**Robot recordings.** These come from the Neural Actuation Dataset (NAD, MIT license), which is shipped in the NeuralActuator repository. Only the four folders we use are downloaded; the motor-fault tasks in `motor_condition` are left out.

```bash
mkdir -p downloads && cd downloads
git clone --depth 1 --filter=blob:none --sparse https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git
cd Dynamics-Modeling
git sparse-checkout set NeuralActuator/data/force_sensor NeuralActuator/data/force_unlabeled \
    NeuralActuator/data/weight NeuralActuator/data/so101 NeuralActuator/LICENSE
cd ../..
```

We used commit `541a93a`, which gives 410 CSV files and about 134 MB.

**Network delay traces.** These are the round-trip times from "Roundtrip times in networked telerobots for sensory data transmissions" (Zenodo record 14967644, CC BY 4.0). The record is a single 4.6 MB zip file, md5 `124e3ab645aaaf64c82d9d7a3b61782c`.

```bash
curl -L -o downloads/dataset040325.zip "https://zenodo.org/records/14967644/files/dataset040325.zip?download=1"
unzip downloads/dataset040325.zip -d downloads/rtt
```

## 3. Prepare the dataset

The code reads the CSV files as they are, with no resampling or filtering. They only need to be copied to where `data/dataset.py` looks for them:

```bash
R=group-proj-version/data/raw_data
N=downloads/Dynamics-Modeling/NeuralActuator
mkdir -p $R/open-mani-x
cp -r $N/data/force_sensor $N/data/force_unlabeled $N/data/weight $R/open-mani-x/
cp -r $N/data/so101 $R/so101
cp $N/LICENSE $R/LICENSE
```

Next, install the packages and build the delay pools. The pools are 7 traces, halved to one-way delays and saved to `data/rtt_pools.npz`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd group-proj-version
python -m data.dataset ../downloads/rtt
```

## 4. Train and evaluate

Run these from `group-proj-version`. Each `experiments.train` call writes a checkpoint and a run record under `results/<model>/`. Each `evaluation.evaluate` call scores every model trained for that split, together with the classical baselines, and writes `results/evaluation/<dataset>/<split>_seed<N>.json`. A GPU is used if one is found.

**Held-out motions (Experiment 1, and SI's "new motions" split).** These are 5 folds × 10 seeds. For each, train SI and the six window networks, then evaluate:

```bash
for fold in fold0 fold1 fold2 fold3 fold4; do for seed in 0 1 2 3 4 5 6 7 8 9; do
  python -m experiments.train --model stale_innovation --dataset omx --split $fold --seed $seed
  for m in cfc gru; do for p in P0 P1 P2; do
    python -m experiments.train --model $m --prior $p --dataset omx --split $fold --seed $seed
  done; done
  python -m evaluation.evaluate --dataset omx --split $fold --seed $seed
done; done
```

**The other splits (Experiment 2).** These train SI only, on 13 splits × 10 seeds:

```bash
for ds_split in "omx_repetition repetitions" "omx_variant fold0" "omx_variant fold1" "omx_variant fold2" \
    "omx_variant fold3" "so101 go_up_and_stay_still" "so101 pick_and_place" "so101_payload 200g" \
    "so101_payload 300g" "so101_payload 400g" "so101_payload 500g" "so101_payload empty" \
    "so101_repetition repetitions"; do
  set -- $ds_split
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    python -m experiments.train --model stale_innovation --dataset $1 --split $2 --seed $seed
    python -m evaluation.evaluate --dataset $1 --split $2 --seed $seed
  done
done
```

On one L40S GPU, a fold and seed of the first loop takes about an hour: half training, half scoring. The runs are independent, so they can be spread over as many GPUs as are available.

## 5. Figures

`python -m evaluation.plots` writes the Experiment 1 figures and the cost table to `results/figures/`. `evaluate.py` also runs it after every held-out-motion evaluation.

| Figure | What it shows |
|---|---|
| `fig_data` | One OMX test recording: commanded and measured position of one joint, and its tracking error |
| `fig_cell_vs_prior` | Experiment 1: error of each cell and prior level at a 72-frame gap |
| `fig_extra_error` | Experiment 1: the error each gap adds over no gap |
| `fig_per_task` | Experiment 1: error on each held-out task at a 72-frame gap |
| `fig_loss_curves` | Experiment 1: training and validation loss of the window networks |
| `fig_training` | SI: training and held-out loss |
| `fig_gain_age` | SI: the measured gain against the reading's age |
| `fig_age_error` | Error against the reading's age on the three OMX splits |
| `fig_examples` | One success and one failure at the 2.6 s delay |

The four Experiment 1 figures come from `evaluation/plots.py`. The other five were made from the same results with scripts that are not in the repository.

## 6. Reproducibility

These steps were run on a fresh clone and checked against the results in the paper. The 410 CSV files and every array in `rtt_pools.npz` were identical to the copies used for the paper. All 480 checkpoints (300 window networks and 180 SI models) were byte-identical, and so were all 488,160 scores in the 180 evaluation files. In the cost table only the times per prediction differ, since they are wall-clock times on whichever machine scored the run.

The results were made with Python 3.11, torch 2.14.1, numpy 2.4.2, scipy 1.17.1, pandas 3.0.5, matplotlib 3.11.1, seaborn 0.13.2 and pykalman 0.11.2.

## 7. Model

### Architecture

**Final model: the stale-innovation predictor (SI).** Top row: the *anchor*, a GRU that reads only commands and predicts the tracking error $\hat e$ (how far the arm is from its delayed command). Bottom row: a new reading's innovation (reading minus anchor) corrects the anchor through the gain table, which is measured on held-out recordings, not trained.

![The stale-innovation predictor](group-proj-version/figures/fig_si_model.png)

The forward pass, for the prediction made at frame $t$ for frame $t+H$ ($H$ = 6 frames, about 100 ms), with $t^*$ the frame of the newest reading:

1. **Anchor.** The GRU $f_\theta$ reads the commands up to frame $t$ and predicts the tracking error, which is added to the delayed command: $m_j(\tau) = q_{\text{cmd},j}(\tau - d_j) + \hat e_j(\tau)$, where $d_j$ is joint $j$'s dead time. The anchor uses no reading, so a dropout never changes its input.
2. **Innovation.** The newest reading tells us how wrong the anchor was at frame $t^*$. Since that reading is old, we call this a *stale innovation*, $q_j(t^*) - m_j(t^*)$.
3. **Gain.** With $a = t + H - t^*$ the reading's age, part of the innovation is carried forward: $\hat q_j(t+H) = m_j(t+H) + g_j(a)\,(q_j(t^*) - m_j(t^*))$, with $0 \le g_j(a) \le 1$. The gain $g = 1$ gives the neural Smith predictor and $g = 0$ ignores the reading. The best linear gain is the correlation of the anchor's error between frames $a$ apart, so $g_j(a)$ is measured as the regression slope of the anchor's error on its value $a$ frames earlier, for $a = 0, \dots, 400$, clipped to [0, 1].

**Experiment 1: the window networks.** The GRU and the CfC share one pipeline and differ only in the recurrent cell. The cell reads a 240-frame window one frame at a time; during a dropout the sensor columns hold their last values while the commands keep updating. A linear layer maps the final hidden state to a correction for joints 1–4, which is added to the prior: hold-last at prior levels P0 and P1, dead reckoning at P2. The CfC's time step is fixed at one frame (17 ms).

![Shared pipeline of the Experiment 1 networks](group-proj-version/figures/fig_pipeline.png)

![One GRU cell update](group-proj-version/figures/fig_gru_cell.png)

![One CfC cell update](group-proj-version/figures/fig_cfc_cell.png)

### Parameters

SI's trainable parameters (Section 9) are all in the anchor: 31,104 in the first GRU layer (10 inputs: the standardized command of the five servos and its one-frame change), 55,872 in the second GRU layer and 388 in the linear output layer (96 units to 4 joints). On the SO-101 the anchor reads six servos (12 inputs) and predicts five joints, so it has 88,037. Besides its trained parameters, SI holds a further 1,622 values that are fitted from data, not trained: the gain table (401 ages × 4 joints), four dead times and 14 normalization statistics.

The Experiment 1 networks:

| Model | P0 | P1 | P2 |
|---|---:|---:|---:|
| GRU | 6,923 | 7,367 | 7,367 |
| CfC | 7,172 | 7,300 | 7,300 |

P1 and P2 have four more inputs than P0 (the command change since the last reading, $\Delta q_{\text{cmd}}$).

### Two examples from the test set

![One success and one failure at the 2.6 s delay](group-proj-version/figures/fig_examples.png)

Test recordings at the 2.6 s delay (seed 0): the true angle of one joint in degrees against time, with the predictions of the Smith predictor, the KF and SI. The errors quoted here are ten-seed averages over all joints.

- **Success (left).** In the held-out repetition of the OpenManipulator-X sweep of servo 4 (joint 4), SI follows the true angle (0.66°) while the Smith predictor and the KF are at 5.1°. They cannot know how far the arm lags behind a fast sweep.
- **Failure (right).** In the empty-gripper recordings of the SO-101 lift-and-hold motion, with the anchor trained only on pick-and-place, SI is at 1.50° against 0.92° for the KF. Joint 3 is held still, but the anchor predicts a tracking error learned from the other motion, and the old reading does not correct it.

## 8. Data

### Source

We use the public Neural Actuation Dataset (NAD), released with NeuralActuator (MIT license): recordings of an OpenManipulator-X arm whose follower mirrors a hand-moved leader, sampled at about 58.8 Hz (17.0 ms between frames). Each frame holds, for every joint, the measured position $q$, velocity $\dot q$ and motor current $u$, plus the commanded position $q_{\text{cmd}}$ sent by the leader. The OpenManipulator-X part has 35 tasks with 10 trajectories each. We use the 31 tasks of free motion, payload carrying and end-effector pushes, and exclude the four motor-condition tasks, which were designed for fault detection rather than tracking. A second arm in NAD, the SO-101, is used only as a further investigation.

The network delays come from a second public dataset of round-trip times measured on a networked telerobot (Fernández-Madrigal, Zenodo record 14967644, CC BY 4.0). It has 36 sequences of round-trip times in milliseconds, one per sensor message; we halve them to one-way delays and use three sequences for training and four for testing.

### Summary statistics

Writing $d_j$ for the *dead time* of joint $j$ (the number of frames before its servo reacts to a command), the *tracking error* $e_j(\tau) = q_j(\tau) - q_{\text{cmd},j}(\tau - d_j)$ is how far the arm is from where its delayed command says it should be. Tracking errors and motions below are root mean square (RMS) values in degrees, per joint.

| | OpenManipulator-X (joints 1–4) | SO-101 (5 scored joints) |
|---|---|---|
| Tasks / motions | 31 / 12 motion families | 10 / 2 (2 motions × 5 payloads) |
| Recordings / frames; rate | 310 / 268,794; 58.6 Hz | 100 / 65,916; 62.3 Hz |
| Total length; median recording | 76.4 min; 13.4 s | 17.6 min; 10.6 s |
| Dead time $d_j$ (frames, searched from 6 up) | 6 for every joint | 6–8 |
| Tracking error RMS | 0.43, 2.69, 2.79, 2.83 | 0.31, 5.00, 3.49, 1.42, 0.46 |
| Motion in 100 ms, RMS | 0.54, 0.75, 0.77, 0.91 | 0.69, 0.71, 0.87, 1.69, 0.35 |

On joints 2–4 of the OpenManipulator-X the tracking error is about 3 times larger than the motion in 100 ms, so the command alone is not enough and the tracking error has to be modelled. The recordings have no natural gaps (the longest interval between frames is 32 ms).

![One OMX test recording](group-proj-version/figures/fig_data.png)

One test recording (pick-and-place with a 400 g payload, joint 3). Top: commanded position (dashed) and measured position (solid) in degrees. Bottom: its tracking error, with RMS 1.78° and largest value 2.90°.

### Transformations

We follow the NeuralActuator pipeline. Each recorded row is one frame, with no downsampling or filtering. Per frame we keep 20 channels: position, velocity and motor current for the five servos, and the five commanded positions. Every channel is standardized with the mean and standard deviation of the training recordings only. SI's anchor reads only the five standardized commands and their one-frame change divided by 0.01 rad.

Unlike NeuralActuator, which reads the current frame and the eight before it, the window networks read 240 frames (about 4 s), and we create the dropouts after standardization: during a dropout the position, velocity and current channels stay at their last received values while the commands keep updating, and each frame records how old the last reading is and whether a new reading arrived.

Dropouts are added synthetically as a stress test. When the window networks are trained (the only augmentation we use), each window ends in a dropout of 0 to 24 frames (up to about 400 ms), drawn at random. At test time we use fixed dropouts of 24, 48, 72, 100 and 150 frames (about 0.4 to 2.6 s), all but the first longer than anything seen in training. We also test irregular conditions: randomly dropped readings, outage bursts of 200 to 1200 ms, a reduced reading rate, per-joint losses, a fixed latency, and network delays with bursty Gilbert–Elliott packet loss. A network delay makes each reading arrive late by a base delay plus a one-way delay from the Zenodo traces.

### Train / validation / test split

Each task has eight training, one validation and one test recording in the dataset. We use three kinds of split, from hardest to easiest:

- **Unseen motions:** the 31 tasks are divided into five folds by motion family (such as pick-and-place, pushes or joint sweeps), and each fold is held out in turn, so every variant of a test motion is absent from training. This is our main setting. Training and test recordings per fold: 250 and 60, 260 and 50, 220 and 90, 260 and 50, 250 and 60.
- **Unseen variants:** the 25 tasks of the six families that have several variants (for example the same motion with a different payload) are divided into four folds, so each test task has a sibling variant in training: 240 and 70, then 250 and 60 in three folds.
- **Seen tasks:** each task's dataset test recording is held out and the model trains on the rest of the same tasks, as in NeuralActuator: 279 and 31.

On the SO-101, **seen tasks** holds out the labelled test recording of every task (90 and 10), **unseen payload** holds out one payload in turn (five folds, 80 and 20), and **unseen motion** holds out one motion (two folds, 50 and 50).

Holding out whole groups matters because recordings of the same task are strongly related. The validation recordings belong to training tasks, so they are used for training; Section 9 gives how the epochs are chosen instead. The held-out groups match the split (motion, variant or repetition), and the test dropouts are never used for training or tuning.

## 9. Training

All models use the same setup: AdamW (learning rate 2e-3, weight decay 1e-4), a cosine schedule, batches of 32 recordings, gradient clipping at 1, and an MSE loss.

**Training curves.** For SI, the training loss keeps falling. On new repetitions of trained tasks the held-out loss falls with it, but on new motions it rises, so the anchor memorizes the trained motions rather than learning the arm.

![SI training curves](group-proj-version/figures/fig_training.png)

For the CfC and GRU, the held-out loss levels off well above the training loss at every prior level. The CfC generalizes better (lower held-out loss), while the GRU fits the training data more closely.

![CfC and GRU training curves](group-proj-version/figures/fig_loss_curves.png)

**Hyperparameter tuning.** We did not search over the settings above or the network sizes. SI's anchor is two GRU layers of 96 units (87,364 parameters), and the CfC (32 units) and GRU (37 units) were sized to have about 7k parameters each. The only value we tuned is the number of training epochs. We pick it on held-out groups of the training recordings, never on test data, then retrain on all training recordings for that many epochs. SI checks four held-out groups every 5 epochs up to 150; the CfC and GRU check one group every 10 epochs up to 600.

## 10. Results

### Measures

Each model predicts joints 1–4 six frames (about 100 ms) ahead at every frame of a test recording that has a full 240-frame history behind it. We report the root-mean-square error (RMSE) in degrees, pooled over joints, frames, test tasks, folds and seeds. Every model is scored on the same frames, and under the random dropout conditions every model sees the same random draws.

To compare a model $M$ with a baseline $B$ in Experiment 2 we average the log-ratio of their errors over the set $L$ of long ("delay") conditions: $A = \frac{1}{|L|} \sum_{\ell \in L} \log \frac{\mathrm{RMSE}_M(\ell)}{\mathrm{RMSE}_B(\ell)}$. $A < 0$ means $M$ is better, and $A = -0.10$ means about 10% lower error. The log lets conditions with very different error sizes count equally.

Windows cut from the same recording overlap heavily and are not independent, so a 95% interval is the 2.5th to 97.5th percentile of the pooled RMSE over 2,000 resamples of the test tasks with replacement.

### Experiment 1: is it the cell or the prior?

![Cell vs prior](group-proj-version/figures/fig_cell_vs_prior.png)

On unseen motions at a 72-frame dropout (about 1.2 s), where the prior enters matters more than the cell. With the prior in the prediction, the error falls from 4.50 to 2.40° for the CfC and from 3.98 to 2.09° for the GRU. The GRU has the lower error at every level (3.98, 2.33 and 2.09° against 4.50, 4.69 and 2.40°), but at P2 the two intervals overlap almost entirely. The GRU at P2 is the only learned model below dead reckoning (2.38°) and the Kalman filter (2.30°), but its interval contains both; neither cell reaches stale innovation (1.94°).

![Extra error from a dropout](group-proj-version/figures/fig_extra_error.png)

Up to 24 frames, the longest dropout seen in training, every learned model adds less than one degree over its no-dropout error, no more than the Kalman filter. Beyond that range the models separate: the CfC at P0 and P1 grows steepest, the GRU at P2 stays with dead reckoning, and only stale innovation levels off. Per-task errors are in `fig_per_task`.

### Experiment 2: the stale-innovation predictor

Joint RMSE in degrees with no dropouts, on the 1.2 s burst and at the 2.6 s delay, averaged over ten seeds (OpenManipulator-X). Bold marks the lowest error in each column.

| Predictor | Seen: none | Seen: 1.2 s | Seen: 2.6 s | Variants: none | Variants: 1.2 s | Variants: 2.6 s | Motions: none | Motions: 1.2 s | Motions: 2.6 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smith predictor | 0.283 | 0.767 | 2.380 | 0.208 | 0.474 | 1.210 | 0.309 | 0.911 | 3.213 |
| KF | 0.225 | 0.721 | 2.436 | 0.204 | 0.488 | 1.271 | **0.265** | 0.923 | 3.256 |
| Linear anchor, measured g | 0.286 | 0.558 | 1.615 | 0.229 | 0.438 | 1.167 | 0.313 | **0.748** | **2.328** |
| Anchor alone (g = 0) | 0.751 | 0.751 | 0.751 | 0.695 | 0.695 | 0.695 | 2.416 | 2.416 | 2.416 |
| Unit gain (g = 1) | 0.205 | 0.376 | 0.955 | **0.178** | 0.283 | 0.712 | 0.295 | 0.819 | 3.040 |
| **SI (ours)** | **0.201** | **0.330** | **0.741** | 0.180 | **0.273** | **0.638** | 0.311 | 0.752 | 2.408 |

| Split | A, SI vs. KF | SI better in | Result |
|---|---|---|---|
| Seen tasks | −0.96 [−1.29, −0.60] | 11 of 12 families | met |
| Unseen variants | −0.31, p = 0.091 | 5 of 6 | not met |
| Unseen motions | −0.04, p = 0.64 | 7 of 12 | not met |
| SO-101, seen tasks | −0.52 [−0.62, −0.35] | 10 of 10 tasks | met |
| SO-101, unseen payload | −0.45 [−0.53, −0.31] | 9 of 10 | met |
| SO-101, unseen motion | +0.08 [+0.02, +0.20] | 3 of 10 | not met (KF better) |

- **Seen tasks.** SI has the lowest error of every predictor in every condition, including with no dropouts (0.201° against 0.225° for the KF). At the 2.6 s delay it is at 0.74°, about a third of the KF (2.44°) and the Smith predictor (2.38°).
- **Unseen variants.** At 2.6 s, SI's error is about half that of either classical predictor (0.64° against 1.21–1.27°), and it has a lower error than the KF in five of six families, but the test does not reach significance.
- **Unseen motions.** SI only ties the KF.
- **SO-101.** SI beats the KF at 2.6 s with a new repetition or a new payload (0.71° and 0.92° against 1.95° and 2.05°). With the motion held out it loses narrowly to the KF over the long conditions.

![Error against the reading's age](group-proj-version/figures/fig_age_error.png)

As the reading ages, SI levels off at its anchor-alone error while the KF and the Smith predictor keep growing on seen tasks and unseen motions. In every test condition of all six splits, SI is no worse than its anchor alone.

### Why it performs as it does

- **The prior, not the cell (Experiment 1).** The GRU has the lower error at every prior level, so a continuous-time cell does not cope better with gaps here. Our setup never uses what makes the CfC continuous-time: commands arrive at every frame, so the CfC steps once per frame with the real time step of 17 ms, and it sees a dropout only through the reading-age input, like the GRU.
- **Why every network gets worse beyond the training range.** The reading-age input takes values never seen in training, and the error grows with the dropout. The prior limits the damage, since a network that outputs zero falls back to dead reckoning. On fast sweeps the arm lags well behind its command and the GRU at P2 learns to predict that lag; where dead reckoning is already nearly exact, its correction only adds error. With unseen test motions and no reading for 1.2 s, matching the classical estimators with about 7 thousand parameters is reasonable, but not an improvement. Experiment 2 therefore keeps the reading's age out of the network.
- **Why SI works on seen tasks.** Commands look the same whatever the delay, so SI's network never sees an input outside its training range. On seen tasks the anchor alone is almost as good as SI at the 2.6 s delay (0.751°): when a recording repeats a trained task, the commands nearly determine the motion.
- **Why SI fails on unseen motions.** SI extrapolates in delay, not in motion. On a new motion the anchor is wrong (Section 9), and SI falls back to it as the reading ages. On unseen motions the anchor alone is at 2.42°, eight times SI's error with fresh readings, so the prediction relies almost entirely on the readings.
- **Caveats.** The networks are trained on dropouts of at most 24 frames and tested on up to 150. The unseen-motion results rest on 12 motion families in five folds, so the intervals are wide; the unseen-variant test rests on 6 families; the SO-101 has only two motions, and its cross-fitting groups are payloads, so its gain is measured on a known motion. With no dropouts the KF beats SI in four of six splits.

## 11. Ethical Considerations

**Use.** People working near robots, such as factory workers or users of assistive arms, benefit from an arm that moves smoothly through brief dropouts, but a confident estimate can be wrong during a long one. Hobbyists and small labs with low-cost arms gain the most, since cheap hardware tends to lose readings more often, yet they are also the least likely to have safety checks that catch bad estimates. Manufacturers could misuse such a model to justify cheaper sensors or removed redundancy, shifting risk onto workers and end users.

**Model.** SI reports a position even when its only reading is seconds old, and our laboratory data support no safety claim. On motions it has never seen, it only ties the Kalman filter or loses to it. All dropouts are imposed on recordings that have none, and nothing is tested in closed loop on hardware. A deployed system should report the reading's age and its expected error, and slow down or stop when that error is too large.

**Training data.** Public NAD recordings (MIT license) and Zenodo delay traces (CC BY 4.0): measurements of robots and a network link, with no personal data.

## 12. Authors
**Daniel DeBrun**: Implemented the data pipeline (splits, cross-fitting groups and the imposed dropouts and network delays), the training loop, the stale-innovation predictor and its evaluation and ablations, including the SO-101 investigation (Additional) (Experiment 2). I also primarily wrote the abstract, introduction, Experiment 2 results and discussion, limitations and ethical considerations.

**Rushi Parmar**: Created the CfC and GRU model figures, performed extensive literature review on CfCs and Kalman Filters, found and adapted the CfC implementation into our code, ran initial CfC training and testing, implemented the Kalman filter by utilizing the PyKalman library. I primarily wrote the CfC and Kalman Filter portions, and contributed to the introduction section. 

**Sasha Ampuero**: Implemented the prior levels and the shared window model that the CfC and GRU build on, the GRU itself, and the evaluation (extra-error measure, task-resampled intervals, per-prediction timing, Experiment 1 figures and cost table). I also primarily wrote the background and related work, data, evaluation and Experiment 1 results sections.

All three of us reviewed the text before submission.
