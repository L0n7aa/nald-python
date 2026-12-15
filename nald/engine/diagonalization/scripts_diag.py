from nald.engine.diagonalization.hessian import organize, symetrizing
from nald.engine.diagonalization.diagonalization import load_hessian, diagonalizing, gamma

# TODO code another type of solver for later

def get_hessian(cfg, paths):
    print("Organizing and symetrizing the hessian...")
    organize(cfg.dim, paths.hessian_dat, paths.hessian_npy)
    symetrizing(cfg.dim, paths.hessian_npy)
    print("Data saved in hessian.npy successfully")

def diagonalization(cfg, paths):
    if cfg.solver == "spectral":
        print("Loading Hessian...")
        hessian = load_hessian(paths.hessian_npy)

        print("Diagonalizing...")
        [eigenvalues, eigenvectors] = diagonalizing(hessian, paths.eigenvalues)
        del hessian

        print("Calculations gamma...")
        gamma(eigenvalues, eigenvectors, paths.eigen_gamma, paths.gamma, paths.af, cfg.n_molecules, cfg.n_atoms, cfg.dim)

        print("Data saved successfully")
    else:
        print("Resolvent solver : skip diagonalization step")

def main(cfg, paths):
    get_hessian(cfg, paths)
    diagonalization(cfg,paths)