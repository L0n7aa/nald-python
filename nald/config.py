import os
from dataclasses import dataclass
from typing import Optional, Tuple

import yaml

MODEL_TYPES = ("kremer_grest", "atomistic")
ALL_CHANNELS = ("xx", "yy", "zz", "xy", "xz", "yz")
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Data"))

STYLE_CMDS = {"bond_style", "angle_style", "dihedral_style", "improper_style", "pair_style",
              "pair_modify", "special_bonds", "kspace_style", "kspace_modify", "dielectric",
              "neighbor", "neigh_modify", "comm_modify"}
COEFF_CMDS = {"mass", "pair_coeff", "bond_coeff", "angle_coeff",
              "dihedral_coeff", "improper_coeff"}

KG_PRESET = {
    "units": "lj",
    "atom_style": "bond",
    "forcefield.styles": ["bond_style fene", "special_bonds fene",
                          "pair_style lj/cut 2.5", "pair_modify shift yes"],
    "forcefield.coefficients": ["mass * 1.0", "bond_coeff 1 30.0 1.5 1.0 1.0",
                                "pair_coeff * * 1.0 1.0 2.5"],
}


# used when model.equilibrated = false
KG_PROTOCOL = (
    ("pushoff", "molecules_bonds.data", "end.data", (
        "neighbor 0.5 bin", "neigh_modify every 1 delay 0 check yes", "comm_modify cutoff 3.0",
        "thermo 1000", "thermo_style custom step temp pe ke etotal press density",
        "velocity all create {T} ${seed} mom yes rot no dist gaussian",
        "pair_style soft 1.0", "pair_coeff * * 1.0",
        "variable A equal ramp(1.0,100.0)", "fix adapt all adapt 1 pair soft a * * v_A",
        "fix int all nve/limit 0.01", "fix lang all langevin {T} {T} 1.0 ${seed}",
        "timestep 0.001", "run 50000",
        "unfix adapt", "unfix int", "unfix lang",
        "pair_style lj/cut 2.5", "pair_modify shift yes", "pair_coeff * * 1.0 1.0 2.5",
        "timestep 0.00001",
        "fix int all nve/limit 0.001", "fix lang all langevin {T} {T} 1.0 ${seed}",
        "run 50000", "unfix int", "unfix lang",
        "timestep 0.0001",
        "fix int all nve/limit 0.005", "fix lang all langevin {T} {T} 1.0 ${seed}",
        "run 50000", "unfix int", "unfix lang",
        "timestep 0.001",
        "dump traj all custom 1000 trajectory.lammpstrj id mol type x y z ix iy iz",
        "dump_modify traj sort id",
        "fix NPH all nph iso 0.0 0.0 1.0", "fix Langevin all langevin {T} {T} 1.0 ${seed}",
        "run 50000", "unfix NPH", "unfix Langevin", "undump traj")),
    ("cool", "end.data", "end_cool.data", (
        "neighbor 0.4 bin", "neigh_modify every 1 delay 1 check yes",
        "thermo 50000", "thermo_style custom step temp etotal pe ke press density",
        "timestep 0.005",
        "fix NPT1 all npt temp 1.0 1.0 1.0 iso 0.0 0.0 1", "run 100000", "unfix NPT1",
        "fix NPT2 all npt temp 1.0 {T} 1.0 iso 0.0 0.0 1", "run 100000", "unfix NPT2",
        "fix NPT3 all npt temp {T} {T} 1.0 iso 0.0 0.0 1", "run 200000", "unfix NPT3")),
    ("thermalize", "end_cool.data", "end_Hessian.data", (   
        "neighbor 0.5 bin", "neigh_modify every 10 delay 0 check no",
        "thermo 1000", "thermo_style custom step temp etotal pe ke press density",
        "timestep 0.001",
        "fix NPH all nph iso 0.0 0.0 1", "fix Langevin all langevin {T} {T} 1.0 ${seed}",
        "fix Recenter all recenter INIT INIT INIT", "run 10000", "unfix NPH", "unfix Langevin")),
)

_MISSING = object()


@dataclass(frozen=True)
class Config:
    # run
    name: str
    seed: Optional[int]
    lammps_seed: int
    n_runs: int
    keep_scripts: bool
    output_dir: str
    # model layer
    model_type: str
    generate: bool
    temperature: str
    n_molecules: int
    n_atoms: int
    density: float
    data_file: Optional[str]
    units: str
    atom_style: str
    styles: Tuple[str, ...]
    coefficients: Tuple[str, ...]
    # nald engine layer
    solver: str
    scheme: str  
    delta: float
    channels: Tuple[str, ...]
    hessian_style: str
    hessian_displacement: float
    hessian_binary: bool
    legacy_gamma_fix: bool
    zero_tol: float 
    finite_size_cut: Optional[float]
    # executor layer
    backend: str
    lammps_exe: Optional[str]
    n_procs: int
    max_jobs: int
    protocol: tuple
    
    @property
    def dim(self):
        return 3 * self.n_atoms * self.n_molecules


def _commands(lines, allowed, label):
    if not isinstance(lines, (list, tuple)):
        raise SystemExit(f"{label} must be a list of LAMMPS command")
    out = []
    for n, raw in enumerate(lines, 1):
        line = str(raw).split("#", 1)[0].strip()
        if not line:
            continue
        if any(c in line for c in "$`\\&;|<>") or line.split()[0] not in allowed:
            raise SystemExit(f"{label}, entry {n}: '{line}' denied "
                             f"(commands authorized: {', '.join(sorted(allowed))})")
        out.append(line)
    return tuple(out)


def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def load_config(path):
    """Return (Config, raw dict from yaml file)."""
    path = os.path.abspath(path)
    base = os.path.dirname(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    used = set()

    def get(key, default=_MISSING):
        used.add(key)
        cur = raw
        for k in key.split("."):
            if not isinstance(cur, dict) or k not in cur:
                if default is _MISSING:
                    raise SystemExit(f"config.yaml: missing mandatory key: '{key}'")
                return default
            cur = cur[k]
        return cur

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    mtype = get("model.type")
    if mtype not in MODEL_TYPES:
        raise SystemExit(f"model.type='{mtype}' unknown (valid: {', '.join(MODEL_TYPES)})")

    generate = bool(get("model.generate", mtype == "kremer_grest"))
    if mtype == "atomistic" and generate:
        raise SystemExit("model.type 'atomistic' required 'generate: false' "
                         "(nald does not construct atomistic systems for now).")

    preset = KG_PRESET if mtype == "kremer_grest" else {}

    def sysget(key):
        return get(f"model.{key}", preset.get(key, _MISSING))

    seed = get("run.seed", None)
    raw_data = get("model.data_file", None if generate else _MISSING)

    cfg = Config(
        # run 
        name=str(get("run.name", "nald")),
        seed=None if seed is None else int(seed),
        lammps_seed=int(get("run.lammps_seed", 58545769)),
        n_runs=int(get("run.n_runs", 1)),
        keep_scripts=bool(get("run.keep_scripts", False)),
        output_dir=str(get("run.output_dir", DEFAULT_DATA_DIR)),
        # model layer
        model_type=mtype,
        generate=generate,
        temperature=str(get("model.temperature")),
        n_molecules=int(get("model.n_molecules", 1)),
        n_atoms=int(get("model.n_atoms")),
        density=float(get("model.density", 0.1)),
        data_file=None if generate or raw_data is None else resolve(str(raw_data)),
        units=str(get("model.units", "lj")),
        atom_style=str(get("model.atom_style", "bond")),
        styles=_commands(sysget("forcefield.styles"), STYLE_CMDS, "forcefield.styles"),
        coefficients=_commands(get("model.forcefield.coefficients",
                                           preset.get("forcefield.coefficients", [])),
                                       COEFF_CMDS, "forcefield.coefficients"),
        # nald engine layer  
        solver=str(get("nald_engine.solver", "spectral")),
        scheme=str(get("nald_engine.affine.scheme", "centered")),
        delta=float(get("nald_engine.affine.delta", 1e-6)),
        channels=tuple(get("nald_engine.affine.channels", list(ALL_CHANNELS))),
        hessian_style=str(get("nald_engine.hessian.style", "regular")),
        hessian_displacement=float(get("nald_engine.hessian.displacement", 1e-6)),
        hessian_binary=bool(get("nald_engine.hessian.binary", False)),
        legacy_gamma_fix=bool(get("nald_engine.modes.legacy_gamma_fix", False)),
        zero_tol=float(get("nald_engine.modes.zero_tol", 1e-5)),
        finite_size_cut=get("nald_engine.modes.finite_size_cut", None),
        # executor layer
        backend=str(get("executor.backend", "local")),
        lammps_exe=get("executor.executable", None),
        n_procs=int(get("executor.n_procs", 1)),
        max_jobs=int(get("executor.max_parallel_jobs", 1)),
        protocol=KG_PROTOCOL if generate else (),
        
    )

    if cfg.data_file and (not os.path.isfile(cfg.data_file) or " " in os.path.basename(cfg.data_file)):
        raise SystemExit(f"data_file not found: {cfg.data_file}")
    if cfg.hessian_style not in ("regular", "eskm"):
        raise SystemExit("nald_engine.hessian.style must be 'regular' or 'eskm'")
    if cfg.scheme not in ("centered", "forward"):
        raise SystemExit("nald_engine.affine.scheme must be 'centered' or 'forward'")
    if min(cfg.n_runs, cfg.n_procs, cfg.max_jobs, cfg.n_molecules, cfg.n_atoms) < 1 \
            or cfg.delta <= 0 or cfg.hessian_displacement <= 0 or cfg.density <= 0:
        raise SystemExit("config.yaml: integers, density, delta and displacement must be > 0")

    unused = [p for p in _leaves(raw) if p not in used]
    if unused:
        print("config.yaml: keys not used for this version:", ", ".join(unused))
    if not cfg.generate and cfg.n_runs > 1:
        print("config.yaml: n_runs is ignored when generate: false.")
    return cfg, raw