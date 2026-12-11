import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class ResolventSolver:
    """Solver : [H - w^2 I + i w nu(w)] x(w) = Xi, M*_na(w) = -(1/V) Xi^T x(w)."""

    def __init__(self, hessian_sparse):
        self.H = hessian_sparse.tocsc()

    def nonaffine_response(self, omega, xi, volume, nu=1.0):
        nu_of = nu if callable(nu) else (lambda w: nu)
        n = self.H.shape[0]
        Hc = self.H.astype(complex)
        eye = sp.identity(n, format="csc", dtype=complex)
        b = xi.astype(complex)
        m_na = np.empty(omega.size, dtype=complex)

        for k, w in enumerate(omega):
            A = (Hc + (-w ** 2 + 1j * w * nu_of(w)) * eye).tocsc()
            x = spla.splu(A, permc_spec="MMD_AT_PLUS_A").solve(b)
            m_na[k] = -(xi @ x) / volume

        return m_na.real, m_na.imag