#falta ajustar!

import torch
import numpy as np
import matplotlib.pyplot as plt

from solutions.numerical_solution import (
    burgers_reference_solution
)

from evaluation.metrics import (
    compute_mae,
    compute_mse,
    compute_relative_l2
)


def plot_error_heatmap(
    model,
    device,
    nx=256,
    nt=100,
    nu=0.01/np.pi
):

    # =====================================================
    # REFERENCE SOLUTION
    # =====================================================

    x, t, U_true = burgers_reference_solution(
        nx=nx,
        nt=nt,
        nu=nu
    )

    # =====================================================
    # GRID
    # =====================================================

    X, T = np.meshgrid(x, t)

    XT = np.hstack([
        X.flatten()[:, None],
        T.flatten()[:, None]
    ])

    XT_tensor = torch.tensor(
        XT,
        dtype=torch.float32
    ).to(device)

    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    model.eval()

    with torch.no_grad():

        U_pred = model(XT_tensor)

    U_pred = U_pred.cpu().numpy()

    U_pred = U_pred.reshape(nt, nx)

    # =====================================================
    # ERROR MAP
    # =====================================================

    error = np.abs(
        U_pred - U_true
    )

    # =====================================================
    # METRICS
    # =====================================================

    mae = compute_mae(
        U_pred,
        U_true
    )

    mse = compute_mse(
        U_pred,
        U_true
    )

    rel_l2 = compute_relative_l2(
        U_pred,
        U_true
    )

    print("\n========== METRICS ==========")

    print(f"MAE         : {mae:.6e}")

    print(f"MSE         : {mse:.6e}")

    print(f"Relative L2 : {rel_l2:.6e}")

    print("=============================\n")

    # =====================================================
    # PLOT
    # =====================================================

    plt.figure(figsize=(10,6))

    heatmap = plt.imshow(
        error,
        extent=[-1,1,0,1],
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(heatmap)

    plt.xlabel("x")

    plt.ylabel("t")

    plt.title("Absolute Error Heatmap")

    plt.tight_layout()

    plt.show()