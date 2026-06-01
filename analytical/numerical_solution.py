import numpy as np


def burgers_reference_solution(
    nx=256,
    x_min=-1.0,
    x_max=1.0,
    t_max=1.0,
    nu=0.01 / np.pi,
    cfl=0.01
):

    """
    Solução numérica de referência para a Burgers Equation 1D
    usando o esquema MacCormack.

    PDE:
        u_t + u*u_x = nu*u_xx

    Condição inicial:
        u(x,0) = -sin(pi*x)

    Condições de contorno:
        u(-1,t) = 0
        u( 1,t) = 0

    Parameters
    ----------
    nx : int
        Número de pontos espaciais.

    x_min, x_max : float
        Limites do domínio espacial.

    t_max : float
        Tempo máximo.

    nu : float
        Viscosidade.

    cfl : float
        Número CFL para estabilidade.

    Returns
    -------
    x : ndarray
        Grid espacial.

    t : ndarray
        Grid temporal.

    U : ndarray
        Solução numérica com shape (nt, nx).
    """

    # =====================================================
    # GRID ESPACIAL
    # =====================================================

    x = np.linspace(x_min, x_max, nx)

    dx = x[1] - x[0]

    # =====================================================
    # CFL CONDITION
    # =====================================================

    max_u = 1.0

    dt_conv = cfl * dx / max_u

    dt_diff = cfl * dx**2 / (2 * nu)

    dt = min(dt_conv, dt_diff)

    # =====================================================
    # GRID TEMPORAL
    # =====================================================

    nt = int(t_max / dt) + 1

    t = np.linspace(0, t_max, nt)

    dt = t[1] - t[0]

    # =====================================================
    # MATRIZ DA SOLUÇÃO
    # =====================================================

    U = np.zeros((nt, nx))

    # =====================================================
    # CONDIÇÃO INICIAL
    # =====================================================

    U[0, :] = -np.sin(np.pi * x)

    # =====================================================
    # LOOP TEMPORAL
    # =====================================================

    for n in range(nt - 1):

        u = U[n, :].copy()

        u_pred = u.copy()

        u_next = u.copy()

        # =================================================
        # PREDICTOR STEP
        # =================================================

        for i in range(1, nx - 1):

            # ---------------------------------------------
            # CONVECTIVE TERM
            # ---------------------------------------------

            convection = (
                0.5 *
                (
                    u[i + 1]**2
                    - u[i]**2
                ) / dx
            )

            # ---------------------------------------------
            # DIFFUSIVE TERM
            # ---------------------------------------------

            diffusion = (
                nu *
                (
                    u[i + 1]
                    - 2 * u[i]
                    + u[i - 1]
                ) / dx**2
            )

            # ---------------------------------------------
            # PREDICTOR UPDATE
            # ---------------------------------------------

            u_pred[i] = (
                u[i]
                - dt * convection
                + dt * diffusion
            )

        # boundary conditions
        u_pred[0] = 0.0
        u_pred[-1] = 0.0

        # =================================================
        # CORRECTOR STEP
        # =================================================

        for i in range(1, nx - 1):

            # ---------------------------------------------
            # CONVECTIVE TERM
            # ---------------------------------------------

            convection = (
                0.5 *
                (
                    u_pred[i]**2
                    - u_pred[i - 1]**2
                ) / dx
            )

            # ---------------------------------------------
            # DIFFUSIVE TERM
            # ---------------------------------------------

            diffusion = (
                nu *
                (
                    u_pred[i + 1]
                    - 2 * u_pred[i]
                    + u_pred[i - 1]
                ) / dx**2
            )

            # ---------------------------------------------
            # CORRECTOR UPDATE
            # ---------------------------------------------

            u_next[i] = (
                0.5 *
                (
                    u[i]
                    + u_pred[i]
                    - dt * convection
                    + dt * diffusion
                )
            )

        # boundary conditions
        u_next[0] = 0.0
        u_next[-1] = 0.0

        # =================================================
        # NUMERICAL CHECKS
        # =================================================

        if np.any(np.isnan(u_next)):

            raise ValueError(
                f"NaN detectado no passo temporal {n}"
            )

        if np.any(np.isinf(u_next)):

            raise ValueError(
                f"Inf detectado no passo temporal {n}"
            )

        # salvar solução
        U[n + 1, :] = u_next

    # =====================================================
    # LOGS
    # =====================================================

    print("\n========== NUMERICAL SOLVER ==========")

    print(f"nx           : {nx}")

    print(f"nt           : {nt}")

    print(f"dx           : {dx:.6e}")

    print(f"dt           : {dt:.6e}")

    print(f"viscosity    : {nu:.6e}")

    print(f"solution min : {U.min():.6f}")

    print(f"solution max : {U.max():.6f}")

    print(f"NaNs         : {np.isnan(U).sum()}")

    print(f"Infs         : {np.isinf(U).sum()}")

    print(f"mean         : {np.mean(U):.6f}")

    print(f"std          : {np.std(U):.6f}")

    print("======================================\n")

    return x, t, U