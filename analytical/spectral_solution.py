import numpy as np


def burgers_spectral_solution(
    nx=256,
    t_max=1.0,
    nu=0.01 / np.pi,
    dt=1e-4
):

    """
    Solução espectral da Burgers Equation 1D viscosa.

    PDE:
        u_t + u*u_x = nu*u_xx

    Método:
        - FFT para derivadas espaciais
        - Euler explícito no tempo

    Condição inicial:
        u(x,0) = -sin(pi*x)

    Domínio:
        x in [-1, 1] periódico
    """

    # =====================================================
    # GRID ESPACIAL
    # =====================================================

    x_min = -1.0

    x_max = 1.0

    x = np.linspace(
        x_min,
        x_max,
        nx,
        endpoint=False
    )

    dx = x[1] - x[0]

    # =====================================================
    # GRID TEMPORAL
    # =====================================================

    nt = int(t_max / dt) + 1

    t = np.linspace(0, t_max, nt)

    # =====================================================
    # NÚMEROS DE ONDA (FOURIER MODES)
    # =====================================================

    k = 2 * np.pi * np.fft.fftfreq(nx, d=dx)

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

        u = U[n, :]

        # -------------------------------------------------
        # FFT
        # -------------------------------------------------

        u_hat = np.fft.fft(u)

        # -------------------------------------------------
        # DERIVADAS ESPECTRAIS
        # -------------------------------------------------

        ux_hat = 1j * k * u_hat

        uxx_hat = -(k**2) * u_hat

        ux = np.real(np.fft.ifft(ux_hat))

        uxx = np.real(np.fft.ifft(uxx_hat))

        # -------------------------------------------------
        # RHS DA BURGERS
        # -------------------------------------------------

        rhs = (
            -u * ux
            + nu * uxx
        )

        # -------------------------------------------------
        # EULER EXPLÍCITO
        # -------------------------------------------------

        u_next = u + dt * rhs

        # -------------------------------------------------
        # CHECKS NUMÉRICOS
        # -------------------------------------------------

        if np.any(np.isnan(u_next)):

            raise ValueError(
                f"NaN detectado no passo {n}"
            )

        if np.any(np.isinf(u_next)):

            raise ValueError(
                f"Inf detectado no passo {n}"
            )

        # -------------------------------------------------
        # SALVAR
        # -------------------------------------------------

        U[n + 1, :] = u_next

    # =====================================================
    # LOGS
    # =====================================================

    print("\n========== SPECTRAL SOLVER ==========")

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

    print("=====================================\n")

    return x, t, U