import torch
import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D


def plot_3d_solution(
    model,
    device,
    save_path=None,
    x_min=-1,
    x_max=1,
    t_min=0,
    t_max=1,
    nx=128,
    nt=128
):

    model.eval()

    x = np.linspace(x_min, x_max, nx)

    t = np.linspace(t_min, t_max, nt)

    X, T = np.meshgrid(x, t)

    XT = np.hstack([
        X.flatten()[:, None],
        T.flatten()[:, None]
    ])

    XT_tensor = torch.tensor(
        XT,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        U = model(XT_tensor)

    U = U.cpu().numpy().reshape(nt, nx)

    fig = plt.figure(figsize=(12,8))

    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(
        X,
        T,
        U
    )

    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("u(x,t)")

    ax.set_title("3D PINN Solution")

    plt.show()