import numpy as np

import matplotlib.pyplot as plt


def plot_error_heatmap(
    x,
    t,
    abs_error,
    save_path=None
):

    """
    Heatmap do erro absoluto.
    """

    plt.figure(figsize=(12,7))

    heatmap = plt.imshow(
        abs_error,
        extent=[
            x.min(),
            x.max(),
            t.min(),
            t.max()
        ],
        origin="lower",
        aspect="auto",
        cmap="inferno"
    )

    plt.colorbar(heatmap)

    plt.xlabel("x")

    plt.ylabel("t")

    plt.title("Absolute Error Heatmap")

    plt.tight_layout()

    plt.show()


def plot_temporal_error(
    t,
    abs_error,
    save_path=None
):

    """
    Erro médio ao longo do tempo.
    """

    temporal_error = np.mean(
        abs_error,
        axis=1
    )

    plt.figure(figsize=(10,6))

    plt.plot(
        t,
        temporal_error
    )

    plt.xlabel("t")

    plt.ylabel("Mean Absolute Error")

    plt.title("Temporal Error")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


def plot_spatial_error(
    x,
    abs_error,
    save_path=None
):

    """
    Erro médio ao longo do espaço.
    """

    spatial_error = np.mean(
        abs_error,
        axis=0
    )

    plt.figure(figsize=(10,6))

    plt.plot(
        x,
        spatial_error
    )

    plt.xlabel("x")

    plt.ylabel("Mean Absolute Error")

    plt.title("Spatial Error")

    plt.grid(True)

    plt.tight_layout()

    plt.show()