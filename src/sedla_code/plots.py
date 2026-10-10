"""Plot overall and common-event AOD validation."""
from pathlib import Path

import numpy as np

from .metrics import PRODUCTS, calculate, load_events


def plot_validation(input_path: Path, output_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    frame = load_events(input_path)
    common = frame.loc[frame.validity_code == 7]
    panels = [('SEDLA: all valid events', frame, 'sedla_aod')]
    panels += [(f'{name}: common events', common, column) for name, column in PRODUCTS.items()]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), layout='constrained')
    for ax, (title, group, column) in zip(axes, panels):
        group = group.loc[group[column].notna()]
        metrics = calculate(group, column)
        if len(group):
            x = group.aeronet_aod550.to_numpy()
            y = group[column].to_numpy()
            low = min(0.0, float(min(x.min(), y.min())))
            high = max(1.0, float(max(x.max(), y.max())))
            limit = high + .03 * (high - low)
            histogram = ax.hist2d(x, y, bins=65, range=[[low, limit], [low, limit]],
                                  norm=LogNorm(), cmap='viridis', cmin=1)
            fig.colorbar(histogram[3], ax=ax, shrink=.7, label='Event count')
            line = np.array([low, limit])
            ax.plot(line, line, color='black', lw=.8)
            ax.plot(line, line + .05 + .15*line, '--', color='grey', lw=.8)
            ax.plot(line, line - .05 - .15*line, '--', color='grey', lw=.8)
            ax.set(xlim=(low, limit), ylim=(low, limit))
            label = f"N = {metrics['N']:,}\nRMSE = {metrics['RMSE']:.4f}\nEE = {metrics['EE_pct']:.2f}%"
        else:
            label = 'No valid events'
        ax.text(.04, .96, label, transform=ax.transAxes, va='top', fontsize=9)
        ax.set(title=title, xlabel='AERONET AOD at 550 nm', ylabel='Product AOD at 550 nm')
        ax.set_aspect('equal', adjustable='box')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
