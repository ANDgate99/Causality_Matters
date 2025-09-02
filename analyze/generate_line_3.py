import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

colors = ['#440154', '#3B528B', '#21908C', '#5DC863']
plt.rcParams['font.family'] = 'DejaVu Sans'

save_file = "/path/to/exp_log/frame_position_reverse_exp_log/TempCompass/exp_reverse_new.pdf"
data_path = {
    'original': "/path/to/exp_log/frame_num_exp_log/TempCompass/yes_no/8/score_result.csv",
    'reverse': "/path/to/exp_log/frame_num_reverse_exp_log/TempCompass/yes_no/8/score_result.csv",
    'reverse_reverse': "/path/to/exp_log/frame_position_reverse_exp_log/TempCompass/yes_no/8/score_result.csv"
}

fig = plt.figure(figsize=(6.3, 2))
gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.25)
plt.rcParams['font.size'] = 9

titles = {
    'original': '(a) Original',
    'reverse':  '(b) Reverse Frames',
    'reverse_reverse':  '(c) Reverse Frames + PE'
}

colors = {
    'Frame1_Query2_0': colors[0],
    'Frame1_Query2_1': colors[1],
    'Frame1_Query2_2': colors[2],
    'Frame1_Query2_3': colors[3]
}

labels = {
    'Frame1_Query2_0': 'Frame1 → Query',
    'Frame1_Query2_1': 'Frame2 → Query',
    'Frame1_Query2_2': 'Frame3 → Query',
    'Frame1_Query2_3': 'Frame4 → Query'
}

axes_a = [fig.add_subplot(gs[0, i]) for i in range(3)]
for i, (ax, qtype) in enumerate(zip(axes_a, titles.keys())):
    ax.set_box_aspect(1)
    df = pd.read_csv(data_path[qtype])
    df['diff_first'] = df['new_score_first'] - df['base_score_first']

    grouped = df.groupby(['layer', 'mask_type'])['diff_first'].agg(['mean', 'std', 'count']).reset_index()
    grouped['ci95'] = 1.96 * grouped['std'] / np.sqrt(grouped['count']) * 100
    grouped['mean'] = grouped['mean'] * 100

    for mask_type in colors.keys():
        data = grouped[grouped['mask_type'] == mask_type]
        ax.plot(data['layer'], data['mean'], label=labels[mask_type], color=colors[mask_type])

    ax.tick_params(axis='both', labelsize=7)
    ax.set_xlim(grouped['layer'].min(), grouped['layer'].max())
    # ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel('Layer', fontsize=9)
    if i in [0]:
        ax.set_ylabel('GT Probability Change (%)', fontsize=9)
    else:
        ax.set_ylabel('')

    ax.grid(True, alpha=0.2)
    ax.set_title(titles[qtype], fontsize=9)
    ax.set_box_aspect(1)

handles_a, labels_a = axes_a[0].get_legend_handles_labels()
fig.legend(handles_a, labels_a, loc='upper center', ncol=4, frameon=False)

fig.subplots_adjust(
    left=0.12,  
    right=0.90,
    top=0.75,
    bottom=0.202,
    wspace=0.6
)
plt.savefig(save_file, dpi=300)