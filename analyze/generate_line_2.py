import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

colors = ['#D62728', '#FF7F0E', '#FFD700']
# colors = ['#440154', '#3B528B', '#21908C', '#5DC863']
plt.rcParams['font.family'] = 'DejaVu Sans'

save_file = "/path/to/exp_log/frame_area_exp_log/TempCompass/exp_frame_area_new.pdf"
data_path = {
    'yes_no': "/path/to/exp_log/frame_area_exp_log/TempCompass/yes_no/8/score_result.csv",
    'multi-choice': "/path/to/exp_log/frame_area_exp_log/TempCompass/multi-choice/8/score_result.csv",
    'caption_matching': "/path/to/exp_log/frame_area_exp_log/TempCompass/caption_matching/8/score_result.csv",
    'captioning': "/path/to/exp_log/frame_area_exp_log/TempCompass/captioning/8/score_result.csv"
}

fig = plt.figure(figsize=(6.3, 2))
gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.4)
plt.rcParams['font.size'] = 9

titles = {
    'yes_no': '(a) Yes or No',
    'multi-choice':  '(b) Multiple Choice',
    'caption_matching':  '(c) Caption Matching',
    'captioning': '(d) Captioning'
}

# colors = {
#     'Frame1_Query2_0': colors[0],
#     'Frame1_Query2_1': colors[1],
#     'Frame1_Query2_2': colors[2],
#     'Frame1_Query2_3': colors[3]
# }

# labels = {
#     'Frame1_Query2_0': 'Frame1 → Query',
#     'Frame1_Query2_1': 'Frame2 → Query',
#     'Frame1_Query2_2': 'Frame3 → Query',
#     'Frame1_Query2_3': 'Frame4 → Query'
# }

colors = {
    'Frame2_Query2_3': colors[0],
    'Frame3_Query2_3': colors[1],
    'Frame4_Query2_3': colors[2]
}

labels = {
    'Frame2_Query2_3': 'Corresponding Area',
    'Frame3_Query2_3': 'Previous Frame',
    'Frame4_Query2_3': 'Corresponding Area in Previous Frame'
}

axes_a = [fig.add_subplot(gs[0, i]) for i in range(4)]
for i, (ax, qtype) in enumerate(zip(axes_a, titles.keys())):
    ax.set_box_aspect(1)
    df = pd.read_csv(data_path[qtype])
    df['diff_first'] = df['new_score_first'] - df['base_score_first']

    grouped = df.groupby(['layer', 'mask_type'])['diff_first'].agg(['mean', 'std', 'count']).reset_index()
    grouped['ci95'] = 1.96 * grouped['std'] / np.sqrt(grouped['count']) * 100
    grouped['mean'] = grouped['mean'] * 100

    data_base = grouped[grouped['mask_type'] == 'Frame1_Query2_3']
    for mask_type in colors.keys():
        data = grouped[grouped['mask_type'] == mask_type]

        # for area experiments only
        merged = data.merge(data_base, on='layer', suffixes=('', '_original'))
        diff = merged['mean'] - merged['mean_original']

        # ax.plot(data['layer'], data['mean'], label=labels[mask_type], color=colors[mask_type])
        ax.plot(merged['layer'], diff, label=labels[mask_type], color=colors[mask_type])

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

handles_a, labels_a = axes_a[0].get_legend_handles_labels()
# fig.legend(handles_a, labels_a, loc='upper center', ncol=4, frameon=False)
fig.legend(handles_a, labels_a, loc='upper center', ncol=3, frameon=False)

fig.subplots_adjust(
    left=0.08,  
    right=0.98,
    top=0.95,
    bottom=0,
    wspace=0.6
)
plt.savefig(save_file, dpi=300)