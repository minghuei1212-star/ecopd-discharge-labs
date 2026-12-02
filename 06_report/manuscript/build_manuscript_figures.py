"""Render the manuscript calibration figure from model-specific aggregate bins."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = (
    ('LACE', 'Baseline', '#1F4E79'),
    ('LACE_MISSING3', '+ Missing3', '#B45F06'),
    ('LACE_VALUES3', '+ Values3', '#2F7F63'),
    ('LACE_LAB3', '+ Values3 and Missing3', '#8A4E8F'),
)


def calibration_series(models):
    """Resolve lines by model name even when JSON dictionary order changes."""
    if set(models) != {name for name, _, _ in MODELS}:
        raise ValueError("Both primary endpoints require all four fixed models")
    for name, label, color in MODELS:
        bins = models[name]['calibration_bins_5']
        x = [b['mean_predicted'] for b in bins]
        y = [b['observed_fraction'] for b in bins]
        if len(bins) != 5 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in x + y):
            raise ValueError(f"Invalid calibration bins for {name}")
        yield label, color, x, y


def plot_calibration(points, output):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9.5,
                         'axes.labelsize': 8.5, 'legend.fontsize': 8}):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4))
        try:
            for ax, key, title, limit, panel in zip(
                axes, ('readmission', 'mortality'), ('Observed return', 'Linked mortality'), (.42, .10), ('A', 'B')
            ):
                for label, color, x, y in calibration_series(points['main_interior'][key]['models']):
                    ax.plot(x, y, marker='o', ms=3.5, lw=1.3, color=color, label=label)
                    limit = max(limit, max(x), max(y))
                ax.plot([0, limit], [0, limit], '--', color='#666666', lw=1)
                ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='Mean predicted probability',
                       ylabel='Observed fraction', title=title)
                ax.grid(color='#e3e3e3', lw=.6)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
                ax.text(.03, .95, panel, transform=ax.transAxes, weight='bold', va='top')
            fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .002),
                       ncol=2, frameon=False)
            fig.subplots_adjust(left=.10, right=.95, top=.90, bottom=.27, wspace=.37)
            output.mkdir(parents=True, exist_ok=True)
            for extension in ('png', 'pdf'):
                fig.savefig(output / ('Figure2_main_calibration.' + extension), dpi=300)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--point-results', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    plot_calibration(json.loads(args.point_results.read_text(encoding='utf-8')), args.output_dir)
