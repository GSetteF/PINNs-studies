import matplotlib.pyplot as plt


def plot_losses(history, save_path="results/losses.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(history["loss"], label="Total Loss")
    plt.plot(history["pde"], label="PDE Loss")
    plt.plot(history["ic"], label="IC Loss")
    plt.plot(history["bc"], label="BC Loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Losses")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Loss plot saved to {save_path}")
