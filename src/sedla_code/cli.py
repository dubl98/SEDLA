import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description='SEDLA product reading and validation tools')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='Read one released monthly-product overpass')
    inspect.add_argument('input', type=Path)
    inspect.add_argument('--time-index', type=int, default=0)
    inspect.add_argument('--ims-threshold', type=float, default=None)
    metrics = commands.add_parser('metrics', help='Recompute metrics from unique site-overpass events')
    metrics.add_argument('input', type=Path)
    metrics.add_argument('--output', type=Path, required=True)
    plot = commands.add_parser('plot-validation', help='Draw a validation overview from event records')
    plot.add_argument('input', type=Path)
    plot.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'inspect':
            from .reader import inspect_product
            result = inspect_product(args.input, args.time_index, args.ims_threshold)
        elif args.command == 'metrics':
            from .metrics import write_report
            report = write_report(args.input, args.output)
            result = {'event_count': report['event_count'], 'output': str(args.output.resolve())}
        else:
            from .plots import plot_validation
            plot_validation(args.input, args.output)
            result = {'output': str(args.output.resolve())}
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False,
                     default=lambda value: value.decode('utf-8') if isinstance(value, bytes) else str(value)))
    return 0
