from training.train_adam import train_adam
from training.train_lbfgs import train_lbfgs


def train_hybrid(model, nu, device, lbfgs_iter=500):
    print("=== Phase 1: Adam ===")
    history_adam = train_adam(model, nu, device)

    print("\n=== Phase 2: LBFGS ===")
    history_lbfgs = train_lbfgs(model, nu, device, max_iter=lbfgs_iter)

    history = {
        key: history_adam[key] + history_lbfgs[key]
        for key in history_adam
    }

    return history