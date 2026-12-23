"""Project BSI1 integrals onto terms that preserve the supplied XOR irrep."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import struct


HEADER = struct.Struct("<4siiiiQid")
COUNT = struct.Struct("<Q")
REAL = struct.Struct("<d")


def array_payload(data, start, size):
    count, = COUNT.unpack_from(data, start)
    if count != size:
        raise ValueError(f"Expected {size} entries, found {count}.")
    payload = start + COUNT.size
    return payload, payload + count * COUNT.size


def project_tensor(data, start, forbidden):
    removed = []
    for index, is_forbidden in enumerate(forbidden):
        if is_forbidden:
            position = start + REAL.size * index
            value, = REAL.unpack_from(data, position)
            if value != 0:
                removed.append(value)
                REAL.pack_into(data, position, 0.0)
    return {
        "nonzero_removed": len(removed),
        "count_above_1e-12": sum(abs(value) > 1e-12 for value in removed),
        "max_abs": max(map(abs, removed), default=0.0),
        "frobenius": math.sqrt(math.fsum(value * value for value in removed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = bytearray(args.source.read_bytes())
    magic, version, norb, na, nb, irreps, order, _ = HEADER.unpack_from(data)
    if magic != b"BSI1" or version != 1 or order != 0 or norb < 1:
        raise ValueError("Expected a BSI1 v1 aabb integral file.")
    a, cursor = array_payload(data, HEADER.size, norb)
    b, cursor = array_payload(data, cursor, norb)
    h1, cursor = array_payload(data, cursor, norb**2)
    h2, end = array_payload(data, cursor, norb**4)
    orbital_labels = struct.Struct(f"<{norb}Q")
    labels = orbital_labels.unpack_from(data, a)
    if end != len(data) or orbital_labels.unpack_from(data, b) != labels:
        raise ValueError("Unexpected BSI1 size or different alpha/beta orbital labels.")
    if not irreps or irreps & (irreps - 1) or any(label >= irreps for label in labels):
        raise ValueError("The header does not describe valid XOR orbital labels.")

    pair_labels = [p ^ q for q, p in product(labels, repeat=2)]
    audit = {
        "source": str(args.source),
        "output": str(args.output),
        "norb": norb,
        "electrons": [na, nb],
        "physical_irreps": irreps,
        "h1": project_tensor(data, h1, (label != 0 for label in pair_labels)),
        "h2": project_tensor(data, h2, (left != right for left, right in product(pair_labels, repeat=2))),
    }
    with args.output.open("xb") as stream:
        stream.write(data)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
