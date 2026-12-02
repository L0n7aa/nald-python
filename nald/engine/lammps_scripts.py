import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

import yaml

from nald.engine.datafile import check_consistency, describe, read_header
from nald.engine.lammps_runner import find_lammps, run_lammps
from nald.engine.scripts import build_pipeline, commands_sh
from nald.utils import git_state, sha256_file, sha256_text


def lammps_version(exe):
    try:
        out = subprocess.run([find_lammps(exe), "-h"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"Large-scale Atomic/Molecular Massively Parallel Simulator\s*-\s*(.+)", out)
        return m.group(1).strip() if m else None
    except Exception:
        return None


def save_provenance(run_dir, cfg, raw, **extra):
    """config.resolved.yaml: reproducibility of the calculation."""
    commit, dirty = git_state()
    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit, "git_dirty": dirty,
        "python": sys.version.split()[0],
        "lammps_version": lammps_version(cfg.lammps_exe),
        "model": cfg.model_type, "generate": cfg.generate,
        "seed_used": cfg.seed,
        **extra,
        "config": raw,
    }
    with open(os.path.join(run_dir, "config.resolved.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False)


def prepare(cfg, raw, run_dir, hdr=None, **extra):
    if not cfg.generate: 
        hdr = hdr or read_header(cfg.data_file)
        print(f"Data file: {cfg.data_file}\n{describe(hdr)}\n")
        for msg in check_consistency(hdr, cfg):
            print(f"WARNING: {msg}")
        extra.update(data_file=cfg.data_file, data_sha256=sha256_file(cfg.data_file),
                     n_atoms=hdr["counts"].get("atoms"))

    scripts, jobs = build_pipeline(cfg)
    inputs = os.path.join(run_dir, "inputs")
    os.makedirs(inputs, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "raw"), exist_ok=True)
    for name, text in scripts.items():
        with open(os.path.join(inputs, name), "w") as f:
            f.write(text)
    with open(os.path.join(run_dir, "commands.sh"), "w") as f:
        f.write(commands_sh(cfg, jobs))

    save_provenance(
        run_dir, cfg, raw, **extra,
        units=cfg.units, atom_style=cfg.atom_style, temperature=cfg.temperature,
        forcefield={"styles": list(cfg.styles), "coefficients": list(cfg.coefficients)},
        protocol=[step[0] for step in cfg.protocol], lammps_seed=cfg.lammps_seed,
        hessian={"style": cfg.hessian_style, "displacement": cfg.hessian_displacement},
        affine={"scheme": cfg.scheme, "delta": cfg.delta, "channels": list(cfg.channels)},
        scripts_sha256={name: sha256_text(text) for name, text in scripts.items()},
    )
    print(f"Scripts written in {inputs}")
    print(f"To run them by hand:  sh {os.path.join(run_dir, 'commands.sh')}")
    return jobs


def run_jobs(cfg, run_dir, jobs, threads=1):
    for job in jobs:
        print(f"[{job.name}] running...", flush=True)
        try:
            run_lammps(job.script, job.variables, job.n_procs, threads, cfg.lammps_exe,
                       cwd=run_dir, log=job.log)
        except Exception:
            print(f"Failure in '{job.name}': scripts kept in {os.path.join(run_dir, 'inputs')}")
            raise
    if not cfg.keep_scripts: 
        shutil.rmtree(os.path.join(run_dir, "inputs"))
        os.remove(os.path.join(run_dir, "commands.sh"))
    print(f"Done. LAMMPS outputs in {os.path.join(run_dir, 'raw')}")


def main(cfg, raw, paths, hdr=None, threads=1, run_index=0):
    jobs = prepare(cfg, raw, paths.run_dir, hdr=hdr, run_index=run_index)
    run_jobs(cfg, paths.run_dir, jobs, threads)