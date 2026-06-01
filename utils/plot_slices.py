import torch
import numpy as np
import matplotlib.pyplot as plt


def plot_slices(
    model,
    device,
    save_path=None,
    times=[0.0,0.25,0.5,0.75,1.0],
    nx=500
):

    model.eval()

    x = np.linspace(-1,1,nx)

    plt.figure(figsize=(10,6))

    for t_value in times:

        t = np.full_like(x, t_value)

        XT = np.stack([x,t], axis=1)

        XT_tensor = torch.tensor(
            XT,
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():

            u = model(XT_tensor)

        u = u.cpu().numpy()

        plt.plot(
            x,
            u,
            label=f"t={t_value:.2f}"
        )

    plt.xlabel("x")

    plt.ylabel("u(x,t)")

    plt.title("Temporal Slices")

    plt.legend()

    plt.grid(True)

    plt.show()