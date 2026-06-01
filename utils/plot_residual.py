import torch
import numpy as np
import matplotlib.pyplot as plt

from loss import burgers_residual


def plot_residual(
    model,
    device,
    nu,
    nx=256,
    nt=100,
    save_path=None
):

    model.eval()

    x = np.linspace(-1,1,nx)

    t = np.linspace(0,1,nt)

    X,T = np.meshgrid(x,t)

    XT = np.hstack([
        X.flatten()[:,None],
        T.flatten()[:,None]
    ])

    XT_tensor = torch.tensor(
        XT,
        dtype=torch.float32,
        requires_grad=True
    ).to(device)

    f = burgers_residual(
        model,
        XT_tensor,
        nu
    )

    f = f.detach().cpu().numpy()

    f = np.abs(f)

    f = f.reshape(nt,nx)

    plt.figure(figsize=(10,6))

    heatmap = plt.imshow(
        f,
        extent=[-1,1,0,1],
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(heatmap)

    plt.xlabel("x")
    plt.ylabel("t")

    plt.title("PDE Residual Heatmap")

    plt.show()