"""Training loop shared by every trainable model.

Structure: train_model in CSC413 Labs 7 and 10, and
https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
Gradient clipping: https://github.com/pytorch/examples/blob/main/word_language_model/main.py
Checkpoints: https://pytorch.org/tutorials/beginner/saving_loading_models.html
"""
from copy import deepcopy

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from data.recordings import Recording
from models.base import Model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
    model: Model,
    train_data: list[Recording],
    val_data: list[Recording] | None = None,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    num_epochs: int = 150,
    schedule_epochs: int | None = None,  # length of the cosine schedule; defaults to num_epochs
    val_every: int = 5,
    max_grad_norm: float = 1.0,
    device: torch.device = DEVICE,
) -> dict:
    """Returns train_loss per epoch and, every val_every epochs, val_loss and a checkpoint."""
    model.fit(train_data)
    model.to(device)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=list)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_epochs or num_epochs)
    history = {"train_loss": [], "val_loss": {}, "checkpoints": {}}

    for epoch in range(1, num_epochs + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            loss = model.loss(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item() * len(batch)
        scheduler.step()
        history["train_loss"].append(total / len(train_data))

        if val_data and epoch % val_every == 0:
            model.eval()
            with torch.no_grad():
                history["val_loss"][epoch] = model.loss(val_data).item()
            history["checkpoints"][epoch] = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    return history
