import torch
from loss import burgers_loss
from sampling import (
    sample_interior_points,
    sample_initial_points,
    sample_boundary_points,
)
from training.compute_gradient_norm import compute_gradient_norm
from config import N_F, N_IC, N_BC


def train_epoch(model, optimizer, nu, device):
    X_f = sample_interior_points(N_F).to(device)
    X_ic, u_ic = sample_initial_points(N_IC)
    X_ic, u_ic = X_ic.to(device), u_ic.to(device)
    X_left, X_right = sample_boundary_points(N_BC)
    X_left, X_right = X_left.to(device), X_right.to(device)

    optimizer.zero_grad()

    losses = burgers_loss(
        model=model,
        X_f=X_f,
        X_ic=X_ic,
        u_ic=u_ic,
        X_left=X_left,
        X_right=X_right,
        nu=nu,
    )

    losses["loss"].backward()

    grad_norm = compute_gradient_norm(model)

    optimizer.step()

    return {
        "loss": losses["loss"].item(),
        "pde": losses["pde"].item(),
        "ic": losses["ic"].item(),
        "bc": losses["bc"].item(),
        "grad_norm": grad_norm,
    }
