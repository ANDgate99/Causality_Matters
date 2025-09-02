import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba

save_path = "/path/to/exp_log/position_order_exp_log/TempCompass/result.pdf"

titles = {
    'yes_no': 'Yes or No',
    'multi-choice':  'Multiple Choice',
    'caption_matching':  'Caption Matching',
    'captioning': 'Captioning'
}

methods = ['PE', 'Order']
method_labels = ['Reverse PE', 'Reverse Order']
colors = ['#1f77b4', '#ff7f0e']

all_vals = []

for subset in titles.keys():
    df = pd.read_csv(f"/path/to/exp_log/position_order_exp_log/TempCompass/{subset}/8/score_result.csv")
    df['diff_first'] = (df['new_score_first'] - df['base_score_first']) * 100 
    for method in methods:
        val = df[df['ablate_type'] == method]['diff_first'].mean()
        all_vals.append(val)

video_vals = all_vals[::2]
query_vals = all_vals[1::2]

# x = np.arange(len(titles))
x = np.arange(len(titles)) * 0.8
bar_width = 0.25

fig, ax = plt.subplots(figsize=(5.3, 3))

ax.bar(x - bar_width/2, video_vals, width=bar_width, color=to_rgba(colors[0], 0.5), label=method_labels[0], edgecolor='black', linewidth=0.8)
ax.bar(x + bar_width/2, query_vals, width=bar_width, color=to_rgba(colors[1], 0.5), label=method_labels[1], edgecolor='black', linewidth=0.8)

ax.set_xticks(x)
ax.set_xticklabels(titles.values(), rotation=0, fontsize=9)
ax.set_ylabel('GT Probability Change (%)', fontsize=9)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_ylim(-15, 0)

for i in range(len(x)):
    ax.text(x[i] - bar_width/2, video_vals[i] - 0.15, f'{video_vals[i]:.2f}', ha='center', va='top', fontsize=9)
    ax.text(x[i] + bar_width/2, query_vals[i] - 0.15, f'{query_vals[i]:.2f}', ha='center', va='top', fontsize=9)

legend_elements = [
    Patch(facecolor=to_rgba(colors[0], 0.5), label='Reverse PE', edgecolor='black', linewidth=0.8),
    Patch(facecolor=to_rgba(colors[1], 0.5), label='Reverse Order', edgecolor='black', linewidth=0.8)
]
# ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), fontsize=9, frameon=False, ncol=2)
ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=9, frameon=False, ncol=2)

ax.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.3, zorder=0)
plt.tight_layout()
# plt.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.15)
plt.subplots_adjust(hspace=0.05, top=0.88, right=0.956)
plt.savefig(save_path)