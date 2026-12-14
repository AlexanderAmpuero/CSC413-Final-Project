import numpy as np
import matplotlib.pyplot as plt

from data.dataset import HORIZON, TEST_GAPS
from evaluation.evaluate import eval_frames
from models.cfc import CfcModel
from models.train import train_model
from data.recordings import load_omx

fold = 0
train, val, _test = load_omx(fold)

model = CfcModel()
model.fit(train)  # Keep normalization fitted on training data only.

history = train_model(
    model,
    train,
    val,
    batch_size=32,
    num_epochs=150,
    val_every=5,
)


gaps = list(TEST_GAPS)
n_joints = val[0].pos.shape[1]

total_sse = np.zeros(len(gaps))
total_count = np.zeros(len(gaps))
joint_sse = np.zeros((len(gaps), n_joints))
joint_count = np.zeros(len(gaps))
task_stats = {}

model.eval()

for rec in val:
    t = eval_frames(rec, max(gaps))
    if len(t) == 0:
        continue

    for gap_index, gap in enumerate(gaps):
        prediction = model.predict(rec, t, np.repeat((t - gap)[:, None], n_joints, axis=1))
        actual = rec.pos[t + HORIZON]
        error_deg = np.degrees(prediction - actual)
        squared_error = error_deg**2

        total_sse[gap_index] += squared_error.sum()
        total_count[gap_index] += squared_error.size
        joint_sse[gap_index] += squared_error.sum(axis=0)
        joint_count[gap_index] += len(t)

        stats = task_stats.setdefault(
            rec.task, np.zeros((len(gaps), 2), dtype=float)
        )
        stats[gap_index, 0] += squared_error.sum()
        stats[gap_index, 1] += squared_error.size

overall_rmse = np.sqrt(total_sse / total_count)
joint_rmse = np.sqrt(joint_sse / joint_count[:, None])

task_names = sorted(task_stats)
task_rmse = np.full((len(task_names), len(gaps)), np.nan)
for row, task in enumerate(task_names):
    stats = task_stats[task]
    valid = stats[:, 1] > 0
    task_rmse[row, valid] = np.sqrt(stats[valid, 0] / stats[valid, 1])

# Training and validation loss, overall validation RMSE, and joint/task breakdowns.
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

axes[0, 0].plot(
    range(1, len(history["train_loss"]) + 1),
    history["train_loss"],
    label="Train",
)
val_points = sorted(history["val_loss"].items())
if val_points:
    axes[0, 0].plot(
        [epoch for epoch, _ in val_points],
        [loss for _, loss in val_points],
        marker="o",
        label="Validation",
    )
axes[0, 0].set(
    title="Loss over epochs",
    xlabel="Epoch",
    ylabel="MSE (rad²)",
)
axes[0, 0].legend()

axes[0, 1].plot(gaps, overall_rmse, marker="o")
axes[0, 1].set(
    title="Overall validation RMSE by dropout gap",
    xlabel="Dropout gap (frames)",
    ylabel="RMSE (degrees)",
)
axes[0, 1].set_xticks(gaps)

joint_image = axes[1, 0].imshow(joint_rmse.T, aspect="auto", cmap="magma")
axes[1, 0].set(
    title="Validation RMSE by joint and gap",
    xlabel="Dropout gap (frames)",
    ylabel="Joint",
)
axes[1, 0].set_xticks(range(len(gaps)), gaps)
axes[1, 0].set_yticks(range(n_joints), [f"Joint {j + 1}" for j in range(n_joints)])
fig.colorbar(joint_image, ax=axes[1, 0], label="RMSE (degrees)")

task_image = axes[1, 1].imshow(task_rmse, aspect="auto", cmap="magma")
axes[1, 1].set(
    title="Validation RMSE by task and gap",
    xlabel="Dropout gap (frames)",
    ylabel="Task",
)
axes[1, 1].set_xticks(range(len(gaps)), gaps)
axes[1, 1].set_yticks(range(len(task_names)), task_names, fontsize=7)
fig.colorbar(task_image, ax=axes[1, 1], label="RMSE (degrees)")

fig.tight_layout()
plt.show()

# Example trajectory for the longest validation recording at a 24-frame gap.
example_rec = max(val, key=lambda rec: len(rec.pos))
trace_gap = 72 if 72 in gaps else gaps[0]
trace_t = eval_frames(example_rec, max(gaps))

if len(trace_t):
    sample_indices = np.linspace(
        0, len(trace_t) - 1, min(500, len(trace_t)), dtype=int
    )
    sample_t = trace_t[sample_indices]
    predicted = model.predict(example_rec, sample_t, np.repeat((sample_t - trace_gap)[:, None], n_joints, axis=1))
    actual = example_rec.pos[sample_t + HORIZON]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for joint, ax in enumerate(axes.flat):
        ax.plot(sample_t, np.degrees(actual[:, joint]), label="Actual")
        ax.plot(sample_t, np.degrees(predicted[:, joint]), label="Predicted")
        ax.set_title(f"Joint {joint + 1}")
        ax.set_xlabel("Frame t")
        ax.set_ylabel("Position (degrees)")
        ax.legend()

    fig.suptitle(f"Validation example: {example_rec.task}, gap={trace_gap}")
    fig.tight_layout()
    plt.show()