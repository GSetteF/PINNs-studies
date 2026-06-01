import torch
from config import LR
from loss import burgers_loss
from sampling import (
    sample_interior_points,
    sample_initial_points,
    sample_boundary_points,
)
from training.compute_gradient_norm import compute_gradient_norm
from config import N_F, N_IC, N_BC


def train_lbfgs(model, nu, device, max_iter=500):
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=LR,
        max_iter=max_iter,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    history = {
        "loss": [],
        "pde": [],
        "ic": [],
        "bc": [],
        "grad_norm": [],
    }

    X_f = sample_interior_points(N_F).to(device)
    X_ic, u_ic = sample_initial_points(N_IC)
    X_ic, u_ic = X_ic.to(device), u_ic.to(device)
    X_left, X_right = sample_boundary_points(N_BC)
    X_left, X_right = X_left.to(device), X_right.to(device)

    iteration = [0]

    def closure():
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

        history["loss"].append(losses["loss"].item())
        history["pde"].append(losses["pde"].item())
        history["ic"].append(losses["ic"].item())
        history["bc"].append(losses["bc"].item())
        history["grad_norm"].append(grad_norm)

        if iteration[0] % 50 == 0:
            print(
                f"Iter {iteration[0]:5d} | "
                f"Total: {losses['loss'].item():.6e} | "
                f"PDE: {losses['pde'].item():.6e} | "
                f"Grad: {grad_norm:.6e}"
            )

        iteration[0] += 1
        return losses["loss"]

    optimizer.step(closure)

    return history
