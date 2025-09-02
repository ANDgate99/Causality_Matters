import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
blue = '#1f77b4'
red = '#d62728'
orange = '#FFA500'
green = '#228B22'

plt.rcParams['font.family'] = 'DejaVu Sans'

save_file = "/path/to/exp_log/query_frame_exp_log/TempCompass/exp_frame_query.pdf"
data_path = {
    'yes_no': "/path/to/exp_log/query_frame_exp_log/TempCompass/yes_no/8/score_result.csv",
    'multi-choice': "/path/to/exp_log/query_frame_exp_log/TempCompass/multi-choice/8/score_result.csv",
    'caption_matching': "/path/to/exp_log/query_frame_exp_log/TempCompass/caption_matching/8/score_result.csv",
    'captioning': "/path/to/exp_log/query_frame_exp_log/TempCompass/captioning/8/score_result.csv"
}

fig = plt.figure(figsize=(6, 2))
gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.4)
plt.rcParams['font.size'] = 9

titles = {
    'yes_no': '(a) Yes or No',
    'multi-choice':  '(b) Multiple Choice',
    'caption_matching':  '(c) Caption Matching',
    'captioning': '(d) Captioning'
}

# colors = {
#     '2': blue,
# }

# labels = {
#     '2': 'Remove PE',
# }

# colors = {
#     'Frame_Last': blue,
#     'Query_Last': red,
# }

# labels = {
#     'Frame_Last': 'Frame ↛ Last',
#     'Query_Last': 'Query ↛ Last',
# }

colors = {
    'Frame_Query': orange,
    'Frame_Frame': green,
}

labels = {
    'Frame_Query': 'Frame ↛ Query',
    'Frame_Frame': 'Frame ↛ Frame',
}

axes_a = [fig.add_subplot(gs[0, i]) for i in range(4)]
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

handles_a, labels_a = axes_a[0].get_legend_handles_labels()
fig.legend(handles_a, labels_a, loc='upper center', ncol=2, frameon=False)

fig.subplots_adjust(
    left=0.1,  
    right=0.98,
    top=0.95,
    bottom=0,
    wspace=0.6
)
plt.savefig(save_file, dpi=300)