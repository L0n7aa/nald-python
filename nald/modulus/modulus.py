import numpy as np
import yaml

ZERO, STABLE, FINITE_SIZE, UNSTABLE = 0, 1, 2, 3
CLASS_NAMES = {ZERO: "zero", STABLE: "stable", FINITE_SIZE: "finite_size", UNSTABLE: "unstable"}

def load_data(paths):
    volume = np.atleast_1d(np.loadtxt(paths.volume))[0]
    data = np.load(paths.eigen_gamma)
    swp = data[:, 0]
    gamma0 = data[:, 1]
    return volume, swp, gamma0


def classify(lam, zero_tol, finite_size_cut=None):
    codes = np.full(lam.shape, STABLE, dtype=np.int8)
    if finite_size_cut is not None:
        codes[lam < finite_size_cut] = FINITE_SIZE
    codes[lam < -zero_tol] = UNSTABLE
    codes[np.abs(lam) < zero_tol] = ZERO
    return codes


def modif_gamma(swp, gamma, threshold):
    gamma = gamma.copy()
    epsilon = np.abs(swp) < 10**(-5)
    low = (swp > -threshold) & (swp < threshold) & ~epsilon
    gamma[epsilon] = 0.0
    gamma[low] = 65*np.abs(swp[low])
    return gamma


def response(omega, lam, gamma, volume):
    """Non-affine G'(w) and G''(w) of the given modes.nu = damping (it was implicitly 1 before)."""
    Gp = np.empty_like(omega)
    Gdp = np.empty_like(omega)
    for k, w in enumerate(omega):
        d = lam - w ** 2
        den = d ** 2 + w ** 2
        Gp[k] = np.sum(-d * gamma / den) / volume
        Gdp[k] = np.sum(w * gamma / den) / volume
    return Gp, Gdp

def build_report(lam, gamma, codes):
    report = {}
    for code, name in CLASS_NAMES.items():
        sel = codes == code
        report[name] = {
            "count": int(sel.sum()),
            "lambda": [float(x) for x in lam[sel]],
            "gamma": [float(x) for x in gamma[sel]],
        }
    return report


def compute(cfg, paths):
    volume, swp, gamma0 = load_data(paths)

    gamma_p = gamma0.copy()
    s, gamma_dp = swp[:-1], gamma0[:-1].copy()

    if cfg.legacy_gamma_fix:
        gamma_p = modif_gamma(swp, gamma0, threshold=1.01) 
        s, gamma_dp = swp[:-1], gamma0[:-1]
        gamma_dp = modif_gamma(s, gamma_dp, threshold=1.0)

    codes = classify(swp, cfg.zero_tol, cfg.finite_size_cut)
    report = build_report(swp, gamma0, codes)

    with open(paths.modes_report, "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)

    w_all = np.exp(-15+ 0.1*np.arange(1,216)) 

    G_p, _ = response(w_all, swp, gamma_p, volume)
    _, G_dp = response(w_all, s, gamma_dp, volume)

    np.save(paths.gp, np.column_stack([w_all, G_p]))
    np.save(paths.gdp, np.column_stack([w_all, G_dp]))
    np.save(paths.mode_class, codes)