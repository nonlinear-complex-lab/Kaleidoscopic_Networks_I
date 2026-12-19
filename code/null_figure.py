"""Second row of the training figure, with an explicit untrained comparison."""
from null_compare import distributions, LEVELS
from null_draws import ROOT
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ink, grey, light, green, fire = '#173449', '#536d80', '#dbe6ec', '#008675', '#bd4622'
mpl.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'axes.titlesize': 8.5,
                     'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': grey,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.color': grey, 'ytick.color': grey, 'xtick.labelsize': 7.2,
                     'ytick.labelsize': 7.2, 'axes.linewidth': .7})


def plot_controls(axes, groups):
    for ax, letter, p in zip(axes, 'def', LEVELS):
        ax.set_title(f'{letter}   $p = {p:.2f}$', loc='left', color=ink,
                     weight='bold', pad=5)
        ax.grid(axis='y', color='#e2e8eb', lw=.55)
        ax.set_axisbelow(True)
        ax.set_ylim(-.035, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1], ['0', '.25', '.50', '.75', '1'])
        ax.axvspan(1, 1.1, color=light)
        for name, col, style, label, width in [
            ('new', green, '-', 'Newly frozen', 1.22),
            ('redraw', fire, (0, (3.7, 1.7)), 'Untrained, matched', 1.16),
            ('initial', grey, (0, (1, 1.2)), 'Silent at preparation', 1.2),
        ]:
            vals = np.array(groups[p, name])
            _, x, w = vals[np.argsort(vals[:, 1])].T
            ax.step(np.r_[.92, x, max(3.2, x[-1]+.1)],
                    np.r_[0, np.cumsum(w)/sum(w), 1], where='post', color=col,
                    ls=style, lw=width, label=label)
        ax.set_xlim(.92, 3.04)
        ax.set_xticks([1, 1.5, 2, 2.5, 3], ['1', '1.5', '2', '2.5', '3'])
        ax.set_xlabel(r'Menu radius $R_{24}=\rho_{24}/p$', labelpad=2)


if __name__ == '__main__':
    groups, _ = distributions()
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.24))
    fig.subplots_adjust(left=.056, right=.983, bottom=.34, top=.864, wspace=.285)
    plot_controls(axes, groups)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
               frameon=False, ncol=3, handlelength=2.5, columnspacing=2.1,
               handletextpad=.57, fontsize=7.8, bbox_to_anchor=(.5, .006))
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures'/'control.pdf')
