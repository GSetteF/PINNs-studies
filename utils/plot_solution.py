import torch
import numpy as np
import matplotlib.pyplot as plt


def plot_solution(
    model,
    device,
    x_min=-1,
    x_max=1,
    t_min=0,
    t_max=1,
    nx=256,
    nt=100,
    save_path="results/solution.png"
):

    """
    Gera visualização da solução aprendida pela PINN.

    A PINN aprende:
        u(x,t)

    Esta função:
    - cria um grid (x,t)
    - faz inferência da rede
    - produz heatmap da solução
    """

    # MODO EVAL
    model.eval()

    # GRID DO DOMÍNIO
    x = np.linspace(x_min, x_max, nx)
    t = np.linspace(t_min, t_max, nt)

    X, T = np.meshgrid(x, t)

    # CONVERTER PARA INPUT DA REDE
    XT = np.hstack([
        X.flatten()[:, None],
        T.flatten()[:, None]
    ])

    XT_tensor = torch.tensor(
        XT,
        dtype=torch.float32
    ).to(device)

    # INFERÊNCIA
    with torch.no_grad():

        U_pred = model(XT_tensor)

    # CONVERTER PARA NUMPY
    U_pred = U_pred.cpu().numpy()

    # RESHAPE PARA GRI
    U_pred = U_pred.reshape(nt, nx)

    # PLOT
    plt.figure(figsize=(10,6))

    heatmap = plt.imshow(
        U_pred,
        extent=[x_min, x_max, t_min, t_max],
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(heatmap)

    plt.xlabel("x")

    plt.ylabel("t")

    plt.title("PINN Solution - Burgers Equation")

    plt.tight_layout()

    plt.savefig(save_path)

    plt.show()