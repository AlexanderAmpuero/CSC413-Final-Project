# CSC413 Final Project: Investigating Discrete- and Continuous-Time Recurrent Neural Network Architectures for Addressing Sensor Gaps in Robotic State Prediction

The code is in `group-proj-version/`. The figures in `group-proj-version/figures/` were made from a clean rebuild that followed the steps below.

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

## 7. Training

All models use the same setup: AdamW (learning rate 2e-3, weight decay 1e-4), a cosine schedule, batches of 32 recordings, gradient clipping at 1, and an MSE loss.

**Training curves.** For SI, the training loss keeps falling. On new repetitions of trained tasks the held-out loss falls with it, but on new motions it rises, so the anchor memorizes the trained motions rather than learning the arm.

![SI training curves](group-proj-version/figures/fig_training.png)

For the CfC and GRU, the held-out loss levels off well above the training loss at every prior level. The CfC generalizes better (lower held-out loss), while the GRU fits the training data more closely.

![CfC and GRU training curves](group-proj-version/figures/fig_loss_curves.png)

**Hyperparameter tuning.** We did not search over the settings above or the network sizes. SI's anchor is two GRU layers of 96 units (87,364 parameters), and the CfC (32 units) and GRU (37 units) were sized to have about 7k parameters each. The only value we tuned is the number of training epochs. We pick it on held-out groups of the training recordings, never on test data, then retrain on all training recordings for that many epochs. SI checks four held-out groups every 5 epochs up to 150; the CfC and GRU check one group every 10 epochs up to 600.

## 8. Ethical Considerations

**Use.** People working near robots, such as factory workers or users of assistive arms, benefit from an arm that moves smoothly through brief dropouts, but a confident estimate can be wrong during a long one. Hobbyists and small labs with low-cost arms gain the most, since cheap hardware tends to lose readings more often, yet they are also the least likely to have safety checks that catch bad estimates. Manufacturers could misuse such a model to justify cheaper sensors or removed redundancy, shifting risk onto workers and end users.

**Model.** SI reports a position even when its only reading is seconds old, and our laboratory data support no safety claim. On motions it has never seen, it only ties the Kalman filter or loses to it. All dropouts are imposed on recordings that have none, and nothing is tested in closed loop on hardware. A deployed system should report the reading's age and its expected error, and slow down or stop when that error is too large.

**Training data.** Public NAD recordings (MIT license) and Zenodo delay traces (CC BY 4.0): measurements of robots and a network link, with no personal data.

## 9. Authors
**Daniel DeBrun**: Implemented the data pipeline (splits, cross-fitting groups and the imposed dropouts and network delays), the training loop, the stale-innovation predictor and its evaluation and ablations, including the SO-101 investigation (Additional) (Experiment 2). I also primarily wrote the abstract, introduction, Experiment 2 results and discussion, limitations and ethical considerations.

**Rushi Parmar**: Created the CfC and GRU model figures, performed extensive literature review on CfCs and Kalman Filters, found and adapted the CfC implementation into our code, ran initial CfC training and testing, implemented the Kalman filter by utilizing the PyKalman library. I primarily wrote the CfC and Kalman Filter portions, and contributed to the introduction section. 

**Sasha Ampuero**: Implemented the prior levels and the shared window model that the CfC and GRU build on, the GRU itself, and the evaluation (extra-error measure, task-resampled intervals, per-prediction timing, Experiment 1 figures and cost table). I also primarily wrote the background and related work, data, evaluation and Experiment 1 results sections.

All three of us reviewed the text before submission.
