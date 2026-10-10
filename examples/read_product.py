"""Inspect one overpass of a released SEDLA monthly tile."""
import argparse
import json
from pathlib import Path
from sedla_code.reader import inspect_product

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--time-index', type=int, default=0)
    parser.add_argument('--ims-threshold', type=float)
    args = parser.parse_args()
    print(json.dumps(inspect_product(args.input, args.time_index, args.ims_threshold), indent=2,
                     default=lambda x: x.decode() if isinstance(x, bytes) else str(x)))
