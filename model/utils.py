import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns


def find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0):
    N = visual_mask.shape[0]

    if mask_type == "Frame":
        num_true = visual_mask.sum().item()
        res = num_true // frame_cnt
        frame_indices = visual_mask.nonzero(as_tuple=True)[0]
        frame_positions = frame_indices.view(frame_cnt, res)
        return frame_positions[frame_idx, 0].item(), frame_positions[frame_idx, -1].item() + 1

    elif mask_type == "Query":
        frame_indices = visual_mask.nonzero(as_tuple=True)[0]
        first_query_idx = frame_indices[-1].item() + 1
        return first_query_idx, None
    
    elif mask_type == "Last":
        last_frame_idx = N - 1
        return last_frame_idx, None

    else:
        raise ValueError(f"Invalid mask type: {mask_type}")
    return None, None


def get_query2_mask(visual_mask, frame_cnt, mask, frame_idx=None):
    if frame_idx == None:
        frame_idx = frame_cnt - 1

    target_first = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0)[0]
    target_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=frame_cnt - 1)[1]

    frame_first, frame_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=frame_idx)

    source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Query")
    mask = add_mask(mask, (source_first, source_last), (target_first, frame_first))
    mask = add_mask(mask, (source_first, source_last), (frame_last, target_last))
    return mask


def get_frame3_mask(visual_mask, frame_cnt, mask):
    target_first = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0)[0]
    for i in range(frame_cnt - 2):
        target_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=i)[1]
        source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=i + 2)
        mask = add_mask(mask, (source_first, source_last), (target_first, target_last))
    return mask


def get_frame2_mask(visual_mask, N, H, W, mask, window_size=5):
    frame_indices = visual_mask.nonzero(as_tuple=True)[0]
    assert len(frame_indices) == N * H * W

    causal_local_mask = generate_all_relative_mask(
        N, H, W, window_size, device=mask.device, dtype=mask.dtype
    )

    frame_start = frame_indices[0].item()
    frame_end = frame_indices[-1].item() + 1
    mask[frame_start:frame_end, frame_start:frame_end] = causal_local_mask
    return mask


def generate_all_relative_mask(N, H, W, window_size=5, device="cpu", dtype=torch.float32):
    total_length = N * H * W
    half_window = window_size // 2

    positions = torch.arange(total_length, device=device)
    frames = positions // (H * W)                    
    within_frame_pos = positions % (H * W)
    rows = within_frame_pos // W
    cols = within_frame_pos % W

    query_frames = frames.unsqueeze(1)  # shape: (N*H*W, 1)
    key_frames = frames.unsqueeze(0)    # shape: (1, N*H*W)
    
    query_rows = rows.unsqueeze(1)      # shape: (N*H*W, 1)
    key_rows = rows.unsqueeze(0)        # shape: (1, N*H*W)
    
    query_cols = cols.unsqueeze(1)      # shape: (N*H*W, 1)
    key_cols = cols.unsqueeze(0)        # shape: (1, N*H*W)

    upper_triangle = key_frames >= query_frames  # shape: (N*H*W, N*H*W)

    lower_triangle_and_diag = key_frames < query_frames  # shape: (N*H*W, N*H*W)

    row_distance = torch.abs(query_rows - key_rows)  # shape: (N*H*W, N*H*W)
    col_distance = torch.abs(query_cols - key_cols)  # shape: (N*H*W, N*H*W)
    local_condition = (row_distance <= half_window) & (col_distance <= half_window)

    valid_attention = upper_triangle | (lower_triangle_and_diag & local_condition)

    mask = torch.where(
        valid_attention,
        torch.tensor(0.0, device=device, dtype=dtype),
        torch.tensor(float('-inf'), device=device, dtype=dtype)
    )
    
    return mask


def get_frame4_mask(visual_mask, N, H, W, mask, window_size=5):
    frame_indices = visual_mask.nonzero(as_tuple=True)[0]
    assert len(frame_indices) == N * H * W

    causal_local_mask = generate_relative_mask(
        N, H, W, window_size, device=mask.device, dtype=mask.dtype
    )

    frame_start = frame_indices[0].item()
    frame_end = frame_indices[-1].item() + 1
    mask[frame_start:frame_end, frame_start:frame_end] = causal_local_mask
    return mask


def generate_relative_mask(N, H, W, window_size=5, device="cpu", dtype=torch.float32):
    total_length = N * H * W
    half_window = window_size // 2

    positions = torch.arange(total_length, device=device)
    frames = positions // (H * W)                    
    within_frame_pos = positions % (H * W)
    rows = within_frame_pos // W
    cols = within_frame_pos % W

    query_frames = frames.unsqueeze(1)  # shape: (N*H*W, 1)
    key_frames = frames.unsqueeze(0)    # shape: (1, N*H*W)
    
    query_rows = rows.unsqueeze(1)      # shape: (N*H*W, 1)
    key_rows = rows.unsqueeze(0)        # shape: (1, N*H*W)
    
    query_cols = cols.unsqueeze(1)      # shape: (N*H*W, 1)
    key_cols = cols.unsqueeze(0)        # shape: (1, N*H*W)

    upper_triangle = key_frames >= query_frames  # shape: (N*H*W, N*H*W)

    lower_triangle_and_diag = key_frames + 1 == query_frames  # shape: (N*H*W, N*H*W)

    row_distance = torch.abs(query_rows - key_rows)  # shape: (N*H*W, N*H*W)
    col_distance = torch.abs(query_cols - key_cols)  # shape: (N*H*W, N*H*W)
    local_condition = (row_distance <= half_window) & (col_distance <= half_window)

    valid_attention = upper_triangle | (lower_triangle_and_diag & local_condition)

    mask = torch.where(
        valid_attention,
        torch.tensor(0.0, device=device, dtype=dtype),
        torch.tensor(float('-inf'), device=device, dtype=dtype)
    )
    
    return mask


def get_query_mask(start_idx, end_idx, mask):
    N = mask[start_idx:end_idx, start_idx:end_idx].shape[0]
    query_mask = torch.zeros(N, N, device=mask.device, dtype=mask.dtype)
    # query_mask[torch.tril_indices(N, N, offset=0)[0], torch.tril_indices(N, N, offset=0)[1]] = float('-inf')
    query_mask[torch.arange(N), torch.arange(N)] = float('-inf')
    mask[start_idx:end_idx, start_idx:end_idx] = query_mask
    return mask


def generate_mask(model, inputs, device, dtype, mask_type="Frame_Query", frame_grid=None):
    frame_cnt = frame_grid[0][0].item()
    frame_h = frame_grid[0][1].item() // model.config.vision_config.spatial_merge_size
    frame_w = frame_grid[0][2].item() // model.config.vision_config.spatial_merge_size

    N = inputs["input_ids"].shape[1]
    visual_mask = inputs["input_ids"][0] == model.config.video_token_id
    mask = torch.zeros(N, N, device=device, dtype=dtype)

    if mask_type == "Query_Last":
        target_first, target_last = find_range(visual_mask, frame_cnt, mask_type="Query")
        source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Last")
        mask = add_mask(mask, (source_first, source_last), (target_first, target_last))
    
    elif mask_type == "Frame_Last":
        target_first = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0)[0]
        target_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=frame_cnt - 1)[1]
        source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Last")
        mask = add_mask(mask, (source_first, source_last), (target_first, target_last))
    
    elif mask_type == "Query_Query":
        target_first, target_last = find_range(visual_mask, frame_cnt, mask_type="Query")
        mask = get_query_mask(target_first, target_last, mask)

    elif mask_type == "Frame_Query":
        target_first = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0)[0]
        target_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=frame_cnt - 1)[1]
        source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Query")
        mask = add_mask(mask, (source_first, source_last), (target_first, target_last))

    elif mask_type == "Frame_Frame":
        target_first = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=0)[0]
        for i in range(frame_cnt - 1):
            target_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=i)[1]
            source_first, source_last = find_range(visual_mask, frame_cnt, mask_type="Frame", frame_idx=i + 1)
            mask = add_mask(mask, (source_first, source_last), (target_first, target_last))

    elif mask_type == "Frame2_Query1":
        mask = get_frame2_mask(visual_mask, frame_cnt, frame_h, frame_w, mask)
    
    elif mask_type == "Frame3_Query1":
        mask = get_frame3_mask(visual_mask, frame_cnt, mask)

    elif mask_type == "Frame4_Query1":
        mask = get_frame4_mask(visual_mask, frame_cnt, frame_h, frame_w, mask)

    elif "_Query2_" in mask_type:
        frame_type, frame_idx = mask_type.split("_Query2_")
        frame_idx = int(frame_idx)
        mask = get_query2_mask(visual_mask, frame_cnt, mask, frame_idx)
        if frame_type == "Frame2":
            mask = get_frame2_mask(visual_mask, frame_cnt, frame_h, frame_w, mask, window_size=10)
        elif frame_type == "Frame3":
            mask = get_frame3_mask(visual_mask, frame_cnt, mask)
        elif frame_type == "Frame4":
            mask = get_frame4_mask(visual_mask, frame_cnt, frame_h, frame_w, mask, window_size=10)

    else:
        raise ValueError(f"Invalid mask type: {mask_type}")

    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask


def add_mask(mask, source, target):
    mask[source[0]:source[1], target[0]:target[1]] = float('-inf')
    return mask


def save_attention_map(attn_weights, save_path, layer_idx):
    os.makedirs(save_path, exist_ok=True)
    mean_attn_weights = attn_weights.mean(dim=1).to(torch.float32)
    mean_attn_weights = mean_attn_weights[0].cpu().numpy()
    plt.figure(figsize=(10, 10))
    plt.imshow(mean_attn_weights, cmap='Blues', vmin=0, vmax=0.0001)
    plt.colorbar()
    plt.title(f'Layer {layer_idx} Attention Heatmap')
    plt.savefig(os.path.join(save_path, f'layer_{layer_idx}.png'))
    plt.close()


def generate_plot(data, save_file, x="layer",y="score_all_objects", hue=None, layers=0):
    sns.set(context="notebook",
            rc={"font.size": 14,
                "axes.titlesize": 14,
                "axes.labelsize": 14,
                "xtick.labelsize": 14.0,
                "ytick.labelsize": 14.0,
                "legend.fontsize": 10.0})
    palette_ = sns.color_palette("Set1") #9 colors
    palette = palette_[2:5] + palette_[5:6] + palette_[7:] + palette_[0:2] + palette_[6:7]
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(4, 4))
    ax = sns.lineplot(data, x=x, y=y,
                      hue=hue,
                      style=hue,
                      dashes=True,
                      palette=palette, linewidth=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("% change in prediction probability")
    ax.set_xlim(0, layers+0.5)
    plt.subplots_adjust(left=0.2, bottom=0.2)
    plt.legend(title='blocked positions',fontsize=8,handlelength=2, handletextpad=0.1)
    plt.savefig(save_file)