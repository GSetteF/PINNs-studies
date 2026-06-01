import matplotlib.pyplot as plt


def plot_gradient_norms(gradient_history, save_path=None):

    plt.figure(figsize=(10,6))

    plt.plot(gradient_history)

    plt.yscale("log")

    plt.xlabel("Epoch")

    plt.ylabel("Gradient Norm")

    plt.title("Gradient Norm Evolution")

    plt.grid(True)

    plt.show()