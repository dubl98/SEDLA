"""Recompute overall, common-event, availability and AOD-stratified metrics."""
import argparse
from pathlib import Path
from sedla_code.metrics import write_report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='Also write overview.png (requires the plot extra)')
    args = parser.parse_args()
    result = write_report(args.input, args.output)
    if args.plot:
        from sedla_code.plots import plot_validation
        plot_validation(args.input, args.output/'overview.png')
    print(f"Processed {result['event_count']} independent events")
