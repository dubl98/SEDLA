"""Check the final 2020 SEDLA release schema, manifests and file hashes."""
import argparse
import json
from pathlib import Path
from sedla_release.validate_release import validate_release

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--expected-source-count', type=int)
    args = p.parse_args()
    print(json.dumps(validate_release(args.root, args.expected_source_count), indent=2))
