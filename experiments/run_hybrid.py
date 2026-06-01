import time
import torch
import numpy as np
import os

from models.PINN import PINN
from training.train_hybrid import train_hybrid
from analytical.spectral_solution import burgers_spectral_solution
from evaluation.evaluate_model import evaluate_model
from visualization.generate_all_plots import generate_all_plots

RESULTS_DIR = "results/hybrid"
os.makedirs(RESULTS_DIR, exist_ok=True)

nu = 0.01 / np.pi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}\n")

model = PINN().to(device)

start_time = time.time()
history = train_hybrid(model, nu, device)
elapsed = time.time() - start_time
print(f"\nTraining finished in {elapsed:.2f} seconds")

torch.save(model.state_dict(), f"{RESULTS_DIR}/model.pt")
print(f"Model saved to {RESULTS_DIR}/model.pt\n")

print("Generating spectral reference solution...\n")
x_ref, t_ref, U_true = burgers_spectral_solution(nx=256, t_max=1.0, nu=nu, dt=1e-4)

results = evaluate_model(model=model, x=x_ref, t=t_ref, U_true=U_true, device=device)
abs_error = results["abs_error"]

generate_all_plots(
    model=model,
    device=device,
    history=history,
    x_ref=x_ref,
    t_ref=t_ref,
    abs_error=abs_error,
    results_dir=RESULTS_DIR,
)

with open(f"{RESULTS_DIR}/metrics.txt", "w") as f:
    f.write("===== HYBRID (Adam + LBFGS) METRICS =====\n\n")
    f.write(f"MAE          : {results['mae']:.6e}\n")
    f.write(f"MSE          : {results['mse']:.6e}\n")
    f.write(f"Relative L2  : {results['relative_l2']:.6e}\n")
    f.write(f"Training Time: {elapsed:.2f} seconds\n")

print(f"Metrics saved to {RESULTS_DIR}/metrics.txt\n")
