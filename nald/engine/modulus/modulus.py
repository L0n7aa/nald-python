import os
import numpy as np
import yaml

ZERO, STABLE, FINITE_SIZE, UNSTABLE = 0, 1, 2, 3
CLASS_NAMES = {ZERO: "zero", STABLE: "stable", FINITE_SIZE: "finite_size", UNSTABLE: "unstable"}

STRESS_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
_N_A = 6.02214076e23
PRESSURE_TO_ENERGY_DENSITY = {
    "lj": 1.0,
    "real": 101325.0 * 1e-30 * _N_A / 4184.0,
    "metal": 1e5 * 1e-30 / 1.602176634e-19,
}


def load_data(paths):
    volume = float(np.atleast_1d(np.loadtxt(paths.volume))[0])
    data = np.load(paths.eigen_gamma)
    return volume, data[:, 0], data[:, 1]


def classify(lam, zero_tol, finite_size_cut=None):
    codes = np.full(lam.shape, STABLE, dtype=np.int8)
    if finite_size_cut is not None:
        codes[lam < finite_size_cut] = FINITE_SIZE
    codes[lam < -zero_tol] = UNSTABLE
    codes[np.abs(lam) < zero_tol] = ZERO
    return codes


def modif_gamma(swp, gamma, threshold):
    gamma = gamma.copy()
    epsilon = np.abs(swp) < 1e-5
    low = (swp > -threshold) & (swp < threshold) & ~epsilon
    gamma[epsilon] = 0.0
    gamma[low] = 65.0 * np.abs(swp[low])
    return gamma


def read_affine_all(path, units, channels):
    """Read M_affine = d(sigma_ch)/d(gamma_ch) for all channels."""
    if not os.path.exists(path):
        return {}
    if units not in PRESSURE_TO_ENERGY_DENSITY:
        raise SystemExit(f"No unit conversion for '{units}'")

    table = {}
    with open(path) as f:
        for line in f:
            tok = line.split()
            if len(tok) == 7:
                table[tok[0]] = dict(zip(STRESS_ORDER, map(float, tok[1:])))

    factor = PRESSURE_TO_ENERGY_DENSITY[units]
    return {ch: table[ch][ch] * factor for ch in channels if ch in table}


def _read_xi(xi_path):
    data = np.genfromtxt(xi_path, skip_header=9, usecols=(1, 2, 3))
    return data.ravel()


def resolvent_response(H, xi, w_all, volume, nu=1.0):
    """[H - w^2 I + i w nu(w)] x(w) = Xi, M*_na(w) = -(1/V) Xi^T x(w)."""
    nu_of = nu if callable(nu) else (lambda w: nu)
    Hc = np.asarray(H, dtype=complex)
    n = Hc.shape[0]
    eye = np.eye(n, dtype=complex)
    b = xi.astype(complex)
    m_na = np.empty(w_all.size, dtype=complex)

    for k, w in enumerate(w_all):
        A = Hc + (-w ** 2 + 1j * w * nu_of(w)) * eye
        x = np.linalg.solve(A, b)
        m_na[k] = -(xi @ x) / volume

    G_p = m_na.real
    G_dp = m_na.imag
    return G_p, G_dp


def save_moduli(paths, w_all, G_p, G_dp, affine_all):
    np.save(paths.gp, np.column_stack([w_all, G_p]))
    np.save(paths.gdp, np.column_stack([w_all, G_dp]))

    if affine_all:
        cols = [w_all, G_p, G_dp]
        names = ["omega", "Mp_nonaffine", "Mdp_nonaffine"]
        for ch, m_aff in affine_all.items():
            cols.extend([np.full_like(w_all, m_aff), m_aff + G_p, G_dp])
            names.extend([f"M_affine_{ch}", f"Mp_total_{ch}", f"Mdp_total_{ch}"])
        np.savetxt(paths.moduli_csv, np.column_stack(cols), delimiter=",", header=",".join(names), comments="# ")


def response(omega, lam, gamma, volume):
    """Non-affine part for nu = 1."""
    Gp = np.empty_like(omega)
    Gdp = np.empty_like(omega)
    for k, w in enumerate(omega):
        d = lam - w ** 2
        den = d ** 2 + w ** 2
        Gp[k] = np.sum(-d * gamma / den) / volume
        Gdp[k] = np.sum(w * gamma / den) / volume
    return Gp, Gdp


def build_report(solver, affine_by_channel, lam=None, gamma=None, codes=None):
    report = {"solver": solver, "affine": affine_by_channel}
    if solver == "resolvent":
        return report

    report["modes"] = {}
    for code, name in CLASS_NAMES.items():
        sel = codes == code
        report["modes"][name] = {
            "count": int(sel.sum()),
            "lambda": [float(x) for x in lam[sel]],
            "gamma": [float(x) for x in gamma[sel]],
        }
    return report


def compute(cfg, paths):
    w_all = np.exp(-15 + 0.1 * np.arange(1, 216))
    affine_all = read_affine_all(paths.stress_response, cfg.units, cfg.channels)

    if cfg.solver == "resolvent":
        volume = float(np.atleast_1d(np.loadtxt(paths.volume))[0])
        xi = _read_xi(paths.af)
        H = np.load(paths.hessian_npy)
        G_p, G_dp = resolvent_response(H, xi, w_all, volume)
        report = build_report(cfg.solver, affine_all)
    else:
        volume, swp, gamma0 = load_data(paths)
        codes = classify(swp, cfg.zero_tol, cfg.finite_size_cut)

        if cfg.legacy_gamma_fix:
            gamma_p = modif_gamma(swp, gamma0, threshold=1.01)
            s, gamma_dp = swp[:-1], modif_gamma(swp[:-1], gamma0[:-1], threshold=1.0)
        else:
            keep = codes != ZERO
            swp_p, gamma_p = swp[keep], gamma0[keep]
            s, gamma_dp = swp_p, gamma_p

        G_p, _ = response(w_all, swp_p, gamma_p, volume)
        _, G_dp = response(w_all, s, gamma_dp, volume)
        report = build_report(cfg.solver, affine_all, swp, gamma0, codes)
        np.save(paths.mode_class, codes)

    with open(paths.modes_report, "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)
    save_moduli(paths, w_all, G_p, G_dp, affine_all)