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
    """Lit M_affine = d(sigma_ch)/d(gamma_ch) pour tous les canaux demandés."""
    if not os.path.exists(path):
        return {}
    if units not in PRESSURE_TO_ENERGY_DENSITY:
        raise SystemExit(f"Pas de conversion d'unités pour '{units}'")

    table = {}
    with open(path) as f:
        for line in f:
            tok = line.split()
            if len(tok) == 7:
                table[tok[0]] = dict(zip(STRESS_ORDER, map(float, tok[1:])))

    factor = PRESSURE_TO_ENERGY_DENSITY[units]
    return {ch: table[ch][ch] * factor for ch in channels if ch in table}


def response(omega, lam, gamma, volume):
    """Parties non-affines G'(w) et G''(w) pour nu = 1."""
    Gp = np.empty_like(omega)
    Gdp = np.empty_like(omega)
    for k, w in enumerate(omega):
        d = lam - w ** 2
        den = d ** 2 + w ** 2
        Gp[k] = np.sum(-d * gamma / den) / volume
        Gdp[k] = np.sum(w * gamma / den) / volume
    return Gp, Gdp


def build_report(lam, gamma, codes, affine_by_channel):
    report = {"affine": affine_by_channel, "modes": {}}
    for code, name in CLASS_NAMES.items():
        sel = codes == code
        report["modes"][name] = {
            "count": int(sel.sum()),
            "lambda": [float(x) for x in lam[sel]],
            "gamma": [float(x) for x in gamma[sel]],
        }
    return report


def compute(cfg, paths):
    volume, swp, gamma0 = load_data(paths)
    codes = classify(swp, cfg.zero_tol, cfg.finite_size_cut)

    if cfg.legacy_gamma_fix:
        gamma_p = modif_gamma(swp, gamma0, threshold=1.01)
        s, gamma_dp = swp[:-1], modif_gamma(swp[:-1], gamma0[:-1], threshold=1.0)
    else:
        keep = codes != ZERO
        swp_p, gamma_p = swp[keep], gamma0[keep]
        s, gamma_dp = swp_p, gamma_p

    w_all = np.exp(-15 + 0.1 * np.arange(1, 216))
    G_p, _ = response(w_all, swp_p, gamma_p, volume)
    _, G_dp = response(w_all, s, gamma_dp, volume)

    affine_all = read_affine_all(paths.stress_response, cfg.units, cfg.channels)
    report = build_report(swp, gamma0, codes, affine_all)

    with open(paths.modes_report, "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)

    # Sauvegarde historique non-affine
    np.save(paths.gp, np.column_stack([w_all, G_p]))
    np.save(paths.gdp, np.column_stack([w_all, G_dp]))
    np.save(paths.mode_class, codes)

    # Sauvegarde séparée affine / non-affine / total pour chaque canal disponible
    if affine_all:
        cols = [w_all, G_p, G_dp]
        names = ["omega", "Mp_nonaffine", "Mdp_nonaffine"]
        for ch, m_aff in affine_all.items():
            cols.extend([np.full_like(w_all, m_aff), m_aff + G_p, G_dp])
            names.extend([f"M_affine_{ch}", f"Mp_total_{ch}", f"Mdp_total_{ch}"])
        np.savetxt(paths.moduli_csv, np.column_stack(cols), delimiter=",", header=",".join(names), comments="# ")