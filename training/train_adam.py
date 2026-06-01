import torch
from config import EPOCHS, LR
from training.train_epoch import train_epoch


def train_adam(model, nu, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {
        "loss": [],
        "pde": [],
        "ic": [],
        "bc": [],
        "grad_norm": [],
    }

    for epoch in range(EPOCHS):
        metrics = train_epoch(model, optimizer, nu, device)

        for key in history:
            history[key].append(metrics[key])

        if epoch % 100 == 0:
            print(
                f"Epoch {epoch:5d} | "
                f"Total: {metrics['loss']:.6e} | "
                f"PDE: {metrics['pde']:.6e} | "
                f"IC: {metrics['ic']:.6e} | "
                f"BC: {metrics['bc']:.6e} | "
                f"Grad: {metrics['grad_norm']:.6e}"
            )

    return history
