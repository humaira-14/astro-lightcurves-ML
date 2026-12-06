"""Training and inference utilities."""
from __future__ import annotations

import copy
import time
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .preprocess import ArrayDataset


def make_loader(ds: ArrayDataset, g_scaled: np.ndarray, batch_size: int = 128, shuffle: bool = False) -> DataLoader:
    tensors = TensorDataset(
        torch.from_numpy(ds.x),
        torch.from_numpy(ds.mask),
        torch.from_numpy(ds.times),
        torch.from_numpy(g_scaled),
        torch.from_numpy(ds.y),
    )
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle)


def _evaluate(model: nn.Module, loader: DataLoader, loss_fn) -> (float, float):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, m, t, g, y in loader:
            logits = model(x, m, t, g)
            total_loss += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    log: Callable[[str], None] = print,
) -> Dict[str, List[float]]:
    """AdamW + cosine schedule, early stopping on validation loss.

    The best weights (lowest validation loss) are restored at the end.
    """
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        running, n = 0.0, 0
        for x, m, t, g, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x, m, t, g), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(y)
            n += len(y)
        sched.step()

        val_loss, val_acc = _evaluate(model, val_loader, loss_fn)
        history["train_loss"].append(running / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        log(
            f"  epoch {epoch:2d}  train_loss {running / n:.4f}  val_loss {val_loss:.4f}  "
            f"val_acc {val_acc:.4f}  ({time.time() - start:.1f}s)"
        )

        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"  early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    return torch.cat([model(x, m, t, g) for x, m, t, g, _ in loader]).numpy()


@torch.no_grad()
def predict_embeddings(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    return torch.cat([model.embed(x, m, t, g) for x, m, t, g, _ in loader]).numpy()
