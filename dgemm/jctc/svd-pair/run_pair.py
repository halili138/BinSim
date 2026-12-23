"""Run the CPU SVD1/SVD2 comparison for one system from SI Table S3."""

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE.parent / "anc/svd-inputs.json").read_text())
ORDER = ("svd1", "svd2", "svd2", "svd1")


def prepare(build, directory, case):
    request = directory / "request.json"
    request.write_text(json.dumps(case["request"], indent=2) + "\n")
    generate = HERE.parents[1] / "scripts/pyscf_integrals.py"
    subprocess.run([sys.executable, generate, request, directory], check=True)
    meta = json.loads((directory / "metadata.json").read_text())
    if any(meta[key] != case[key] for key in ("point_group", "nelec", "norb")):
        raise ValueError("Generated orbital space differs from the selected Table S3 system")
    integrals = directory / "integrals.bin"
    if case["symmetry_projection"]:
        projected = directory / "projected.bin"
        with (directory / "projection.json").open("w") as audit:
            subprocess.run([sys.executable, HERE / "project_integrals.py", integrals, projected],
                           stdout=audit, check=True)
        integrals = projected

    for method, executable in (("svd1", "binsim_ham"), ("svd2", "binsim_ham2")):
        config = directory / f"ham-{method}.toml"
        config.write_text(f"""input.integrals = "{integrals.name}"
space.symmetry = true
space.sector = 0
space.fermion_order = "aabb"
compile.mapping = "jw"
compile.jw_tol = 1e-12
compile.svd_tol = 1e-12
output.ham = "{method}.bin"
""")
        result = subprocess.run([build / executable, config], stdout=subprocess.PIPE,
                                text=True, check=True)
        print(result.stdout, end="", flush=True)
        if f" dim={case['dimension']} blocks={meta['physical_irreps']} " not in result.stdout:
            raise ValueError(f"Unexpected CI dimension or block count for {method}")


def compare(build, directory, samples):
    times = {}
    peaks = {}
    reference = None
    for index, method in enumerate(ORDER, 1):
        executable = "binsim_hvec" if method == "svd1" else "binsim_hvec2"
        stem = f"{index}-{method}"
        config = directory / f"{stem}.toml"
        config.write_text(f"""input.ham = "{method}.bin"
run.mode = "hvec_benchmark"
run.backend = "{method}"
run.device = "cpu"
run.contraction = "gather"
run.mapping = "jw"
benchmark.seed = 2026
benchmark.iterations = {samples + 1}
benchmark.warmup = 0
benchmark.memory_budget_bytes = 274877906944
output.result = "{stem}.json"
""")
        subprocess.run([build / executable, config], check=True)
        report = json.loads((directory / f"{stem}.json").read_text())
        steps = report["samples"]
        norms = [step["hpsi_norm"] for step in steps]
        if reference is None:
            reference = norms
        if len(norms) != samples + 1 or any(not math.isclose(x, y, rel_tol=1e-10)
                                            for x, y in zip(norms, reference)):
            raise ValueError(f"Output norms disagree for {stem}")
        times.setdefault(method, []).extend(step["wall_seconds"] for step in steps[1:])
        peaks[method] = max(peaks.get(method, 0), report["summary"]["rss_bytes"]["peak"])
    summary = {key: dict(mean_s=statistics.fmean(seconds), peak_rss_bytes=peaks[key])
               for key, seconds in times.items()}
    summary["svd1_over_svd2"] = summary["svd1"]["mean_s"] / summary["svd2"]["mean_s"]
    summary["rss_svd2_over_svd1"] = peaks["svd2"] / peaks["svd1"]
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=CASES)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--samples", type=int, default=5, help="Timed products per process after call 1")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    args.build_dir = args.build_dir.resolve()
    args.output_dir.mkdir(parents=True)
    prepare(args.build_dir, args.output_dir, CASES[args.system])
    compare(args.build_dir, args.output_dir, args.samples)


if __name__ == "__main__":
    main()
