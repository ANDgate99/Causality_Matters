CUDA_VISIBLE_DEVICES=2 python test_intern_shuffle.py \
        --model "/home/shiyumeng/dataset/InternVL3_5-8B-Instruct" \
        --method intern \
        --type "yes_no" \
        --video_path "/home/shiyumeng/dataset/TempCompass/videos" \
        --frames 8 \
        --output "exp_log"
