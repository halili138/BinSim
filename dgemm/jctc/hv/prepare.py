"""Prepare a common BSI1 integral file and a real BSHU operator for one paper case."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = json.loads((ROOT / "jctc/anc/cpu-inputs.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("case", type=Path, help="New directory for the generated files")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    case = SYSTEMS[args.system]
    request = dict(case["request"])
    request["symmetry_projection"] = args.system in {"CH3CN", "CH4", "H2O", "O2"}
    args.case.mkdir(parents=True)
    source = args.case / "request.json"
    source.write_text(json.dumps(request, indent=2) + "\n")
    subprocess.run([sys.executable, ROOT / "scripts/pyscf_integrals.py", source, args.case], check=True)
    meta = json.loads((args.case / "metadata.json").read_text())
    if any(meta[key] != case[key] for key in ("point_group", "norb", "nelec")):
        raise ValueError("The generated active space differs from the paper input")
    config = args.case / "ham.toml"
    shutil.copyfile(ROOT / "examples/ham.toml", config)
    report = subprocess.check_output([args.build_dir / "binsim_ham2", config], text=True)
    print(report, end="")
    if f"dim={case['dimension']}" not in report.split():
        raise ValueError("CI dimension differs from the recorded sector")


if __name__ == "__main__":
    main()
