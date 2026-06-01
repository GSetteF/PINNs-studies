import numpy as np
from visualization.plot_losses import plot_losses
from utils.plot_solution import plot_solution
from utils.plot_3d_solution import plot_3d_solution
from utils.plot_residual import plot_residual
from utils.plot_slices import plot_slices
from utils.plot_gradients import plot_gradient_norms
from evaluation.error_plots import (
    plot_error_heatmap,
    plot_temporal_error,
    plot_spatial_error,
)


def generate_all_plots(model, device, history, x_ref, t_ref, abs_error, results_dir="results"):
    nu = 0.01 / np.pi

    plot_losses(history, save_path=f"{results_dir}/losses.png")

    plot_solution(model=model, device=device, save_path=f"{results_dir}/plot_solution.png")

    plot_3d_solution(model=model, device=device, save_path=f"{results_dir}/plot_3d_solution.png")

    plot_slices(
        model=model,
        device=device,
        times=[0.0, 0.25, 0.5, 0.75, 1.0],
        save_path=f"{results_dir}/plot_slices.png",
    )

    plot_residual(model=model, device=device, nu=nu, save_path=f"{results_dir}/plot_residual.png")

    plot_gradient_norms(history["grad_norm"], save_path=f"{results_dir}/gradient_norms.png")

    plot_error_heatmap(x=x_ref, t=t_ref, abs_error=abs_error, save_path=f"{results_dir}/plot_error_heatmap.png")

    plot_temporal_error(t=t_ref, abs_error=abs_error, save_path=f"{results_dir}/plot_temporal_error.png")

    plot_spatial_error(x=x_ref, abs_error=abs_error, save_path=f"{results_dir}/plot_spatial_error.png")

    print(f"All plots saved to {results_dir}/")
