CUDA_VISIBLE_DEVICES=2 python test_qwen.py \
        --method qwen \
        --type "yes_no" \
        --video_path "/data/path/to/TempCompass/videos" \
        --frames 8 \
        --mask_type "Frame_Query" \
        --output "exp_log"
