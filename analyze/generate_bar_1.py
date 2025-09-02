import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba

save_path = "/path/to/exp_log/position_confirm_exp_log/TempCompass/result.pdf"

titles = {
    'yes_no': 'Yes or No',
    'multi-choice':  'Multiple Choice',
    'caption_matching':  'Caption Matching',
    'captioning': 'Captioning'
}

methods = ['video', 'query']
method_labels = ['Shuffle video position ids', 'Shuffle query position ids']
colors = ['#1f77b4', '#ff7f0e']

all_vals = []

for subset in titles.keys():
    df = pd.read_csv(f"/path/to/exp_log/position_confirm_exp_log/TempCompass/{subset}/8/score_result.csv")
    df['diff_first'] = (df['new_score_first'] - df['base_score_first']) * 100 
    for method in methods:
        val = df[df['shuffle_type'] == method]['diff_first'].mean()
        all_vals.append(val)

video_vals = all_vals[::2]
query_vals = all_vals[1::2]

# x = np.arange(len(titles))
x = np.arange(len(titles)) * 0.8
bar_width = 0.25

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(5.3, 3), height_ratios=[1, 3])

ax1.bar(x - bar_width/2, video_vals, width=bar_width, color=to_rgba(colors[0], 0.5), label=method_labels[0], edgecolor='black', linewidth=0.8)
ax1.bar(x + bar_width/2, query_vals, width=bar_width, color=to_rgba(colors[1], 0.5), label=method_labels[1], edgecolor='black', linewidth=0.8)

ax2.bar(x - bar_width/2, video_vals, width=bar_width, color=to_rgba(colors[0], 0.5), edgecolor='black', linewidth=0.8)
ax2.bar(x + bar_width/2, query_vals, width=bar_width, color=to_rgba(colors[1], 0.5), edgecolor='black', linewidth=0.8)

ax1.set_ylim(-0.2, 0.2)
ax2.set_ylim(-70, -1)

ax2.set_xticks(x)
ax2.set_xticklabels(titles.values(), rotation=0, fontsize=9)
ax2.set_ylabel('GT Probability Change (%)', fontsize=9)
ax2.axhline(0, color='gray', linewidth=0.8)

ax1.spines['bottom'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.tick_params(labeltop=False)

d = 0.02
kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False)
ax1.plot((-d, +d), (-d, +d), **kwargs)
ax1.plot((1 - d, 1 + d), (-d, +d), **kwargs)

kwargs.update(transform=ax2.transAxes)
ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)
ax2.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

for i in range(len(x)):
    v = video_vals[i]
    if v >= -0.2 and v < 0:
        ax1.text(x[i] - bar_width/2, v - 0.02, f'{v:.2f}', ha='center', va='top', fontsize=9)
    else:
        ax1.text(x[i] - bar_width/2, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    q = query_vals[i]
    if q >= -0.2:
        ax1.text(x[i] + bar_width/2, q + 0.01, f'{q:.2f}', ha='center', va='bottom', fontsize=9)
    else:
        ax2.text(x[i] + bar_width/2, q - 1, f'{q:.2f}', ha='center', va='top', fontsize=9)

    ax1.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.3, zorder=0)
    ax2.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.3, zorder=0)

legend_elements = [
    Patch(facecolor=to_rgba(colors[0], 0.5), label='Shuffle Video Position IDs', edgecolor='black', linewidth=0.8),
    Patch(facecolor=to_rgba(colors[1], 0.5), label='Shuffle Query Position IDs', edgecolor='black', linewidth=0.8)
]
fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.55, 0.99), fontsize=9, frameon=False, ncol=2)
plt.tight_layout()
plt.subplots_adjust(hspace=0.05, top=0.88)
plt.savefig(save_path)
plt.show()