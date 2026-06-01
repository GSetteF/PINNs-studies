import numpy as np

import torch

from evaluation.metrics import (
    compute_mae,
    compute_mse,
    compute_relative_l2
)


def evaluate_model(
    model,
    x,
    t,
    U_true,
    device
):

    """
    Avalia PINN contra solução referência.
    """

    model.eval()

    # =====================================================
    # GRID COMPLETO
    # =====================================================

    X, T = np.meshgrid(x, t)

    X_flat = X.flatten()[:, None]

    T_flat = T.flatten()[:, None]

    XT = np.hstack([X_flat, T_flat])

    XT_tensor = torch.tensor(
        XT,
        dtype=torch.float32
    ).to(device)

    # =====================================================
    # PREDIÇÃO DA PINN
    # =====================================================

    with torch.no_grad():

        U_pred = model(XT_tensor)

    U_pred = (
        U_pred
        .cpu()
        .numpy()
        .reshape(len(t), len(x))
    )

    # =====================================================
    # ERRO ABSOLUTO
    # =====================================================

    abs_error = np.abs(U_true - U_pred)

    # =====================================================
    # MÉTRICAS
    # =====================================================

    mae_value = compute_mae(U_true, U_pred)

    mse_value = compute_mse(U_true, U_pred)

    l2_value = compute_relative_l2(
        U_true,
        U_pred
    )

    # =====================================================
    # LOGS
    # =====================================================

    print("\n========== MODEL EVALUATION ==========")

    print(f"MAE          : {mae_value:.6e}")

    print(f"MSE          : {mse_value:.6e}")

    print(f"Relative L2  : {l2_value:.6e}")

    print("======================================\n")

    return {
        "U_pred": U_pred,
        "abs_error": abs_error,
        "mae": mae_value,
        "mse": mse_value,
        "relative_l2": l2_value
    }