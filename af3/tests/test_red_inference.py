# Added by Biomni
"""Optional real-GPU/installed-weight regression; NOT a pytest auto-discovered GPU test.

From the repository root, with two already-built native binaries:
  python3 af3/tests/test_red_inference.py --baseline /path/baseline/cf-af3 \\
      --modified /path/modified/cf-af3 --job /path/protein-job.json \\
      --weights-dir /path/installed-cache --work-dir /tmp/red-inference --steps 32

Requires an AF3-compatible offline job with >=3 protein CAs and already installed
AF3 weights at <weights-dir>/af3am-af3/af3.int8.bin.zst. No terms are accepted by
this script. The native binary ordinarily downloads missing/stale weights (and
may fetch CCD components); here curl/wget subprocesses are blocked, so those
attempts FAIL instead. This is not a general OS network sandbox. Use an offline
job, a revision-compatible cache and, for nonstandard components, --ccd locally.

Single-seed compatibility uses native fast defaults (no --exact, no sampler
overrides). Active ReD uses Euler/Karras, sequential seeds 1,2,3 and two samples.
32 steps is a quick regression, not reference-quality inference; --steps 200
selects the reference step count. The work directory must be new or empty.

PDB bytes and *all* parsed confidence fields are compared exactly for inactive
runs. Current writers put timings in logs, not these output files; no confidence
keys are silently excluded. This is an output-precision regression, not a check
of hidden/unrounded model tensors. Active checks include history progression and
force-step launch counts, not measured force norms; the no-weights CUDA harness
tests the force numerics. No served-state claim is made: this script launches
independent standalone processes.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parser():
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument("--baseline", required=True, type=Path, help="unmodified cf-af3 binary")
    result.add_argument("--modified", required=True, type=Path, help="AF3-ReD cf-af3 binary")
    result.add_argument("--job", required=True, type=Path, help="local, offline AF3 protein job JSON")
    result.add_argument("--weights-dir", required=True, type=Path, help="already installed native cache")
    result.add_argument("--work-dir", required=True, type=Path, help="new or empty output directory")
    result.add_argument("--steps", type=positive_int, default=32, help="all runs (default: 32; reference: 200)")
    result.add_argument("--ccd", type=Path, help="optional installed components.cif[.gz]; never downloaded")
    result.add_argument("--timeout", type=positive_int, default=3600, help="seconds per fold (default: 3600)")
    return result


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def present(path):
    require(path.is_file() and path.stat().st_size > 0, f"missing/empty output or prerequisite: {path}")


def load_json(path):
    present(path)
    # Python otherwise accepts NaN/Infinity, which are not valid JSON confidences.
    def bad_constant(value):
        raise RuntimeError(f"non-finite JSON constant {value} in {path}")
    with path.open() as handle:
        return json.load(handle, parse_constant=bad_constant)


def finite_tree(value, location):
    if isinstance(value, float):
        require(math.isfinite(value), f"non-finite confidence at {location}")
    elif isinstance(value, dict):
        for key, item in value.items():
            finite_tree(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            finite_tree(item, f"{location}[{index}]")


def outputs(pdb):
    """Validate the actual native PDB + two confidence JSON schemas."""
    present(pdb)
    coords, bfactors = [], []
    for number, line in enumerate(pdb.read_text().splitlines(), 1):
        if line.startswith(("ATOM  ", "HETATM")):
            require(len(line) >= 66, f"short atom record {pdb}:{number}")
            xyz = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
            bfactor = float(line[60:66])
            require(all(math.isfinite(x) for x in (*xyz, bfactor)), f"non-finite atom {pdb}:{number}")
            require(0 <= bfactor <= 100, f"invalid PDB pLDDT {pdb}:{number}")
            coords.append(xyz)
            bfactors.append(bfactor)
    require(bool(coords), f"no coordinate records: {pdb}")
    confidence = load_json(pdb.with_name(pdb.stem + "_confidences.json"))
    summary = load_json(pdb.with_name(pdb.stem + "_summary_confidences.json"))
    require(isinstance(confidence, dict) and isinstance(summary, dict), f"non-object confidence JSON: {pdb}")
    for key in ("atom_chain_ids", "atom_plddts", "pae", "token_chain_ids", "token_res_ids"):
        require(isinstance(confidence.get(key), list), f"missing/invalid {key}: {pdb}")
    plddt = confidence["atom_plddts"]
    require(len(plddt) == len(coords) == len(confidence["atom_chain_ids"]),
            f"atom confidence/coordinate length mismatch: {pdb}")
    require(all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 100 for x in plddt),
            f"invalid atom_plddts: {pdb}")
    # Both are written with two decimals. Allow only decimal conversion roundoff.
    require(all(abs(a - b) <= 1e-9 for a, b in zip(plddt, bfactors)),
            f"PDB B-factors do not equal atom_plddts: {pdb}")
    n = len(confidence["token_chain_ids"])
    require(n > 0 and len(confidence["token_res_ids"]) == n, f"invalid token arrays: {pdb}")
    for key in ("pae", "contact_probs"):
        if key in confidence:
            matrix = confidence[key]
            require(isinstance(matrix, list) and len(matrix) == n and
                    all(isinstance(row, list) and len(row) == n for row in matrix),
                    f"invalid {key} dimensions: {pdb}")
            require(all(isinstance(x, (int, float)) and not isinstance(x, bool)
                        for row in matrix for x in row), f"nonnumeric {key}: {pdb}")
    for key in ("mean_plddt", "ptm", "ranking_score"):
        require(isinstance(summary.get(key), (int, float)) and not isinstance(summary[key], bool),
                f"missing/nonnumeric summary {key}: {pdb}")
    finite_tree(confidence, str(pdb))
    finite_tree(summary, str(pdb))
    return confidence, summary


def compare(reference, candidate):
    ref_conf, ref_summary = outputs(reference)
    conf, summary = outputs(candidate)
    require(reference.read_bytes() == candidate.read_bytes(), f"PDB bytes differ: {candidate}")
    require(ref_conf == conf, f"confidence arrays/metadata differ: {candidate}")
    require(ref_summary == summary, f"summary confidences differ: {candidate}")
    print(f"PASS exact PDB and parsed confidence equality: {candidate.parent.name}")


def run(binary, flags, folder, environment, timeout):
    folder.mkdir()
    pdb = folder / "fold.pdb"
    command = [str(binary), *flags, f"--out={pdb}"]
    print("+ " + shlex.join(command), flush=True)
    (folder / "command.txt").write_text(shlex.join(command) + "\n")
    log_path = folder / "run.log"
    try:
        with log_path.open("wb") as log:
            result = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"fold timed out after {timeout}s; inspect {log_path}") from error
    require(result.returncode == 0, f"fold exited {result.returncode}; inspect {log_path}")
    outputs(pdb)  # Never let a successful process/missing outputs count as a pass.
    return pdb, log_path.read_text(errors="replace")


def no_download_environment(work):
    """Current native fetch/search/CCD paths call curl; reject rather than download."""
    blocked = work / "offline-bin"
    blocked.mkdir()
    for name in ("curl", "wget"):
        wrapper = blocked / name
        wrapper.write_text("#!/bin/sh\n# Added by Biomni\n"
                           "echo 'AF3-ReD regression: network downloads are disabled; install compatible weights/CCD first' >&2\n"
                           "exit 97\n")
        wrapper.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = str(blocked) + os.pathsep + environment.get("PATH", os.defpath)
    return environment


def validate_history_diagnostics(log):
    force = re.findall(r"AF3-ReD: seed (\d+) force_steps=(\d+) references=(\d+)", log)
    require([int(row[0]) for row in force] == [1, 2, 3],
            "missing/duplicated/out-of-order sampler force-step diagnostics")
    require([int(row[2]) for row in force] == [0, 2, 4],
            "sampler did not consume cumulative previous-seed history")
    require(int(force[0][1]) == 0 and all(int(row[1]) > 0 for row in force[1:]),
            "expected no first-seed bias and at least one launched force step for later seeds")
    completed = re.findall(
        r"AF3-ReD: seed (\d+) complete; stored (\d+) samples, (\d+) admitted references, (\d+) selected CAs", log)
    require([int(row[0]) for row in completed] == [1, 2, 3],
            "missing/duplicated/out-of-order seed history commits")
    require([int(row[1]) for row in completed] == [2, 4, 6] and
            [int(row[2]) for row in completed] == [2, 4, 6],
            "unrestricted history should admit all completed samples")
    require(len({int(row[3]) for row in completed}) == 1 and int(completed[0][3]) >= 3,
            "selected-CA mask changed between seeds or has fewer than three CAs")


def validate_active(pdb, log):
    require("AF3-ReD:" in log, "active run has no 'AF3-ReD:' diagnostic; activation not established")
    validate_history_diagnostics(log)
    for seed in (1, 2, 3):
        for sample in (0, 1):  # Native samples are zero-based.
            per_sample = pdb.with_name(f"fold_seed{seed}_sample{sample}.pdb")
            outputs(per_sample)
            require(re.search(rf"\bseed\s+{seed}\s+sample\s+{sample}\s*:", log) is not None,
                    f"missing completion log for seed {seed}, sample {sample}")
    ranking = pdb.with_name("fold_ranking_scores.csv")
    present(ranking)
    with ranking.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["seed", "sample", "ranking_score"], "unexpected ranking CSV schema")
        rows = list(reader)
    pairs = [(int(row["seed"]), int(row["sample"])) for row in rows]
    require(pairs == [(seed, sample) for seed in (1, 2, 3) for sample in (0, 1)],
            f"missing, duplicated or out-of-order seed/sample ranking rows: {pairs}")
    require(all(math.isfinite(float(row["ranking_score"])) for row in rows), "non-finite ranking scores")
    # Step diagnostics establish that the production sampler calls the kernel
    # wrapper; they are not a substitute for CUDA numerical/memory validation.
    red_lines = [line for line in log.splitlines() if "AF3-ReD:" in line]
    print("Active diagnostics:\n" + "\n".join(red_lines))
    print("PASS active smoke/integration checks: 3 seeds x 2 samples, history consumption, force-step launches, finite outputs")


def main(argv=None):
    args = parser().parse_args(argv)
    require(args.steps >= 2, "--steps must be at least 2 so the active test can exercise bias above its noise cutoff")
    for name in ("baseline", "modified", "job", "weights_dir", "work_dir", "ccd"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    for binary in (args.baseline, args.modified):
        present(binary)
        require(os.access(binary, os.X_OK), f"binary is not executable: {binary}")
    present(args.job)
    load_json(args.job)
    present(args.weights_dir / "af3am-af3" / "af3.int8.bin.zst")
    if args.ccd is not None:
        present(args.ccd)
    require(not args.work_dir.exists() or
            (args.work_dir.is_dir() and not any(args.work_dir.iterdir())),
            f"work directory must be new/empty (stale output protection): {args.work_dir}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    environment = no_download_environment(args.work_dir)
    common = [f"--job={args.job}", f"--weights-dir={args.weights_dir}", f"--steps={args.steps}"]
    if args.ccd is not None:
        common.append(f"--ccd={args.ccd}")
    single = [*common, "--seed=42", "--samples=1"]
    baseline, _ = run(args.baseline, single, args.work_dir / "baseline", environment, args.timeout)
    for name, extra in (
        ("modified-default", []),
        ("modified-disabled", ["--no-repulsive-bias"]),
        ("modified-zero-weight", ["--repulsive-bias", "--bias-weight=0"]),
    ):
        candidate, _ = run(args.modified, [*single, *extra], args.work_dir / name, environment, args.timeout)
        compare(baseline, candidate)
    active = [*common, "--seeds=1,2,3", "--samples=2", "--repulsive-bias",
              "--bias-restrict=false", "--update=euler", "--schedule=karras", "--plddt-min=0"]
    pdb, log = run(args.modified, active, args.work_dir / "modified-active", environment, args.timeout)
    validate_active(pdb, log)
    print(f"PASS standalone inference regression; outputs/logs: {args.work_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
