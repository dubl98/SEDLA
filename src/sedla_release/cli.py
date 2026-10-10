from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from .config import ReleaseConfig
from .direct import direct_normalize
from .manifests import build_manifests
from .preflight import inventory_masks, inventory_sources


def _path(value: str) -> Path:
    return Path(value).resolve()


def _config(args: argparse.Namespace) -> ReleaseConfig:
    return ReleaseConfig(
        source_root=_path(args.source),
        mod44w_root=_path(args.mod44w),
        output_root=_path(args.output),
        release_time=datetime.fromisoformat(args.release_time.replace("Z", "+00:00")),
        license_text=args.license,
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="sedla-release")
    sub = result.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory", help="Index per-overpass source files")
    inventory.add_argument("--source", required=True)
    inventory.add_argument("--database", required=True)
    inventory.add_argument("--tile")
    inventory.add_argument("--month", type=int)
    masks = sub.add_parser("inventory-masks", help="Index MOD44W ocean masks")
    masks.add_argument("--mod44w", required=True)
    masks.add_argument("--database", required=True)
    direct = sub.add_parser("direct-normalize", help="Write monthly SEDLA files")
    _add_release_args(direct)
    direct.add_argument("--year", type=int, default=2020)
    direct.add_argument("--shard-index", type=int, default=0)
    direct.add_argument("--shard-count", type=int, default=1)
    manifests = sub.add_parser("build-manifests", help="Write inventories and checksums")
    _add_release_args(manifests)
    return result


def _add_release_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", required=True)
    parser.add_argument("--mod44w", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--release-time", required=True)
    parser.add_argument("--license", required=True)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inventory":
        result = inventory_sources(
            _path(args.source), _path(args.database), tile=args.tile, month=args.month
        )
    elif args.command == "inventory-masks":
        result = inventory_masks(_path(args.mod44w), _path(args.database))
    elif args.command == "direct-normalize":
        result = direct_normalize(
            _config(args), _path(args.database), year=args.year,
            shard_index=args.shard_index, shard_count=args.shard_count,
        )
    elif args.command == "build-manifests":
        result = build_manifests(_config(args), _path(args.database))
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
