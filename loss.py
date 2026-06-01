#loss
import torch

def burgers_residual(model, X, nu):

    """
    Calcula o residual da Burgers Equation.

    PDE:
        u_t + u * u_x - nu * u_xx = 0

    Args:
        model : PINN
        X     : tensor (N,2) contendo [x,t]
        nu    : viscosidade

    Returns:
        f : residual da PDE
    """

    # Garantir gradientes
    X.requires_grad_(True)

    # Forward pass
    u = model(X)

    # Derivadas de primeira ordem
    grads = torch.autograd.grad(
        outputs=u,
        inputs=X,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # Separar derivadas
    u_x = grads[:, 0:1]
    u_t = grads[:, 1:2]

    # Segunda derivada u_xx
    grads_x = torch.autograd.grad(
        outputs=u_x,
        inputs=X,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True
    )[0]

    u_xx = grads_x[:, 0:1]

    # Residual da PDE
    f = u_t + u * u_x - nu * u_xx

    return f

def burgers_loss(
    model,
    X_f,
    X_ic,
    u_ic,
    X_left,
    X_right,
    nu,
    lambda_f=1.0,
    lambda_ic=1.0,
    lambda_bc=1.0
):

    """
    Calcula a loss total da PINN.

    Args:
        model      : PINN
        X_f        : collocation points
        X_ic       : pontos da condição inicial
        u_ic       : solução verdadeira da condição inicial
        X_left     : boundary esquerda
        X_right    : boundary direita
        nu         : viscosidade

    Returns:
        dict contendo losses
    """

    # PDE LOSS
    f = burgers_residual(model, X_f, nu)

    loss_pde = torch.mean(f**2)

    # INITIAL CONDITION LOSS
    u_pred_ic = model(X_ic)

    loss_ic = torch.mean(
        (u_pred_ic - u_ic)**2
    )

    # BOUNDARY CONDITION LOSS
    u_left = model(X_left)

    u_right = model(X_right)

    loss_bc = (
        torch.mean(u_left**2) +
        torch.mean(u_right**2)
    )

    # LOSS TOTAL
    total_loss = (
        lambda_f  * loss_pde +
        lambda_ic * loss_ic +
        lambda_bc * loss_bc
    )

    # RETORNO ORGANIZADO
    return {
        "loss": total_loss,
        "pde": loss_pde,
        "ic": loss_ic,
        "bc": loss_bc
    }