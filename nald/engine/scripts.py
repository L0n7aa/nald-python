from dataclasses import dataclass, field
import os

from nald.engine.render import num, render

SCALE_AXIS = {"xx": "x", "yy": "y", "zz": "z"}
TILT_LENGTH = {"xy": "ly", "xz": "lz", "yz": "lz"} 


@dataclass(frozen=True)
class Job:
    name: str
    script: str
    log: str
    n_procs: int = 1
    variables: dict = field(default_factory=dict) 


def build_pipeline(cfg, raw_dir="raw", system_in="inputs/system.in"):
    scripts = {"system.in": render("system.in", UNITS=cfg.units, ATOM_STYLE=cfg.atom_style,
                                   FORCEFIELD="\n".join(cfg.styles), 
                                   COEFFICIENTS="\n".join(cfg.coefficients))}
    jobs = []

    data = cfg.data_file or os.path.join(raw_dir, "molecules_bond.data")
    for name, read, write, lines in cfg.protocol:
        scripts[f"{name}.in"] = render(
            "step.in", NAME=name, SYSTEM=system_in, LAMMPS_SEED=cfg.lammps_seed, WRITE=write,
            LINES="\n".join(l.replace("{T}", cfg.temperature) for l in lines))
        jobs.append(Job(name, f"inputs/{name}.in", f"{raw_dir}/log.{name}", cfg.n_procs, {"datafile": read}))
        data = write

    low, high = (-0.5, 0.5) if cfg.scheme == "centered" else (0.0, 1.0)
    blocks = []
    suffix = "centered" if cfg.scheme == "centered" else "forward"
    for i, ch in enumerate(cfg.channels):
        common = dict(CH=ch, RAW=raw_dir, FILEMODE="file" if i == 0 else "append", LOW=num(low))
        if ch in SCALE_AXIS:
            blocks.append(render(f"channel_scale_{suffix}.in", AXIS=SCALE_AXIS[ch], **{k: v for k, v in common.items() if k in {"CH", "DELTA", "FILEMODE", "RAW"}}))
        else:
            blocks.append(render(f"channel_tilt_{suffix}.in", LEN=TILT_LENGTH[ch], **{k: v for k, v in common.items() if k != "LOW"}))

    kspace = [l for l in cfg.styles if l.split()[0] in ("kspace_style", "kspace_modify")]
    scripts["affine.in"] = render("affine.in", SYSTEM=system_in, DELTA=num(cfg.delta),
                                  KSPACE="\n".join(kspace), CHANNELS="\n".join(blocks))
    scripts["hessian.in"] = render("hessian.in", SYSTEM=system_in, RAW=raw_dir, STYLE=cfg.hessian_style,
                                   DISPLACEMENT=num(cfg.hessian_displacement),
                                   BINARY=" binary yes" if cfg.hessian_binary else "")
    jobs.append(Job("affine", "inputs/affine.in", f"{raw_dir}/log.affine", cfg.n_procs, {"datafile": data}))
    jobs.append(Job("hessian", "inputs/hessian.in", f"{raw_dir}/log.hessian", cfg.n_procs, {"datafile": data}))
    return scripts, jobs


def commands_sh(cfg, jobs):
    exe = cfg.lammps_exe or "lmp"
    prefix = f"mpirun -np {cfg.n_procs} " if cfg.n_procs > 1 else ""
    lines = ["#!/bin/sh",
             "# Run from anywhere:  sh commands.sh      (LMP=/path/to/lmp to choose the executable)",
             'cd "$(dirname "$0")" || exit 1',
             f"LMP=${{LMP:-{exe}}}"]
    for j in jobs:
        var = "".join(f" -var {k} {v}" for k, v in j.variables.items())
        lines.append(f"{prefix}$LMP -in {j.script} -log {j.log}{var}")
    return "\n".join(lines) + "\n"