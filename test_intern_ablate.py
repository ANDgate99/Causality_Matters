import torch
from PIL import Image
from datasets import load_dataset
from decord import VideoReader, cpu    # pip instal,l decord
import numpy as np
import argparse
import re, json, os
from tqdm import tqdm
from model.internvl_model_ablate import CustomInternVLChatModel, wrap_model
from model.InternVL3_5_8B_Instruct.conversation import get_conv_template
from transformers import AutoTokenizer
import pandas as pd
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode


answer_prompt = {
    "multi-choice": "\nPlease directly give the best option:",
    "yes_no": "\nPlease answer yes or no:",
    "caption_matching": "\nPlease directly give the best option:",
    "captioning": ""    # The answer "Generated Caption:" is already contained in the question
}


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def save_frame(frame, frame_path):
    frame_np = frame.cpu().numpy()
    frame_np = np.transpose(frame_np, (1, 2, 0))
    frame_np = frame_np.astype(np.uint8)
    frame_pil = Image.fromarray(frame_np)
    frame_pil.save(frame_path)


def prepare_question(item, type, question_prompt, num_patches_list, model, tokenizer):
    def clean_question(question):
        question = re.sub(r'\b\w+\s+([A-Z]):', r'\1:', question)
        question = re.sub(r'\b\w+\s+(\d+):', r'\1:', question)
        return question
    if type == "caption_matching":
        question = clean_question(item["question"])
    elif type == "captioning":
        question = item["question"]
        question = question.replace(
            "Generated Caption:", 
            "Choose the correct Information (A, B, C, or D). Respond with only one letter."
        )
    else:
        question = item["question"]
    prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])
    sufix = question_prompt
    prompt = prefix + question + sufix

    template = get_conv_template(model.template)
    template.system_message = model.system_message
    eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

    template.append_message(template.roles[0], prompt)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    print(query)
    return query, eos_token_id


def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
        for idx in range(num_segments)
    ])
    return frame_indices


def prepare_frames(video_path, bound=None, input_size=448, max_num=1, num_segments=32, method="intern"):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    frame_indices = get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)

    if method == "intern-con":
        frame_indices = frame_indices[::-1]

    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
        img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        num_patches_list.append(pixel_values.shape[0])
        pixel_values_list.append(pixel_values)
    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list


def prepare_inputs(model, tokenizer, query, eos_token_id, generation_config, num_patches_list=None, 
                   IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>'):
    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id

    for num_patches in num_patches_list:
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * model.num_image_token * num_patches + IMG_END_TOKEN
        query = query.replace('<image>', image_tokens, 1)
    
    model_inputs = tokenizer(query, return_tensors='pt')
    input_ids = model_inputs['input_ids'].to(model.device)
    attention_mask = model_inputs['attention_mask'].to(model.device)
    generation_config['eos_token_id'] = eos_token_id
    return input_ids, attention_mask, generation_config


def modify_attention_layers(model):
    wrap_model()
    model.reset_flag()


def load_model(model_name, attention):
    print(f"Load model: {model_name}")
    model = CustomInternVLChatModel.from_pretrained(model_name, 
                                              device_map="cuda:0",
                                              attn_implementation=attention,
                                              torch_dtype="auto",
                                              trust_remote_code=True,
                                              local_files_only=True) 
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = model.eval()
    return model, tokenizer


def test_con(model, input_ids, attention_mask, pixel_values, generation_config, token_id):
    model.set_reverse_flag(True)

    # generate
    input_ids_new = input_ids.clone()
    generated_output = model.generate(
        pixel_values=pixel_values,
        input_ids=input_ids_new,
        attention_mask=attention_mask,
        output_scores=True,
        return_dict_in_generate=True,
        **generation_config
    )
    logits = generated_output.scores[0][0]
    new_score_first = torch.softmax(logits, dim=-1)[token_id].item()
    return new_score_first


def test_intern(model, tokenizer, input_ids, attention_mask, pixel_values, generation_config, correct_answer, type):
    model.set_reverse_flag(False)

    input_ids_original = input_ids.clone()
    generated_output = model.generate(
        pixel_values=pixel_values,
        input_ids=input_ids_original,
        attention_mask=attention_mask,
        output_scores=True,
        return_dict_in_generate=True,
        **generation_config
    )
    token_id = generated_output.sequences[0]
    logits = generated_output.scores[0][0]
    if type == "caption_matching":
        correct_answer_capitalized = correct_answer.split(":")[0][-1].capitalize()
    else:
        correct_answer_capitalized = correct_answer.capitalize()
    correct_answer_id = tokenizer.encode(correct_answer_capitalized)[0]
    base_score_first = torch.softmax(logits, dim=-1)[correct_answer_id].item()
    predicted_answer = tokenizer.batch_decode([token_id], skip_special_tokens=True)[0].strip()
    return predicted_answer, correct_answer_id, base_score_first


def test_item(item, frames, frames_reverse, num_patches_list, num_patches_list_reverse, question_prompt, model, tokenizer, args, **params):
    ablate_types = args.ablate_type.split(",")
    
    assert frames is None or len(frames) == sum(num_patches_list)
    assert frames_reverse is None or len(frames_reverse) == sum(num_patches_list_reverse)
    generation_config = dict(max_new_tokens=params.get("max_new_tokens"), do_sample=False, temperature=0)
    prompt, eos_token_id = prepare_question(item, args.type, question_prompt, num_patches_list, model, tokenizer)
    input_ids, attention_mask, generation_config = prepare_inputs(model, tokenizer, prompt, eos_token_id, generation_config, num_patches_list)

    results = []
    predicted_answer, token_id, base_score_first = test_intern(model, tokenizer, input_ids, attention_mask, frames, generation_config, item["answer"], args.type)
    for ablate_type in ablate_types:
        if ablate_type == "PE":
            new_score_first = test_con(model, input_ids, attention_mask, frames, generation_config, token_id)
        elif ablate_type == "Order":
            new_score_first = test_con(model, input_ids, attention_mask, frames_reverse, generation_config, token_id)
        res = {
            "question": item["question"],
            "answer": item["answer"],
            "ablate_type": ablate_type,
            "predicted_answer": predicted_answer,
            "base_score_first": base_score_first,
            "new_score_first": new_score_first,
            "diff_first": (new_score_first - base_score_first) * 100,
        }
        results.append(res)

    item_result = {
        "answer": item["answer"],
        "response": predicted_answer,
    }
    return results, item_result


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", type=str, default="qwen", choices=["intern", "intern-con"])
    parser.add_argument("--model", type=str, default="OpenGVLab/InternVL3_5-8B-Instruct")
    parser.add_argument("--attention", type=str, default="eager")
    parser.add_argument("--dataset", type=str, default="lmms-lab/TempCompass")
    parser.add_argument("--type", type=str, default="yes_no", choices=["multi-choice", "yes_no", "captioning", "caption_matching"])
    parser.add_argument("--video_path", type=str, default="/path/to/TempCompass/videos")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=str, default="exp_log")
    parser.add_argument("--max_new_tokens", type=int, default=1)
    parser.add_argument("--ablate_type", type=str, default="PE,Order")
    args = parser.parse_args()

    return args


def main():
    args = parse_arguments()

    # load dataset
    dataset = load_dataset(args.dataset, args.type, split="test")
    if args.end != 0:
        dataset = dataset.select(range(args.start, args.end))
    print(f"Test dataset len is {len(dataset)}, start from {args.start}, end at {args.end}")

    # load model & tokenizer
    model, tokenizer = load_model(args.model, args.attention)

    # modify attention layers
    modify_attention_layers(model)

    output_folder = os.path.join(args.output, "TempCompass", f'{args.type}', f'{args.frames}')
    os.makedirs(output_folder, exist_ok=True)
    output_file_name = f"{args.method}.json"
    output_file_path = os.path.join(output_folder, output_file_name)
    output_csv_path = os.path.join(output_folder, "score_result.csv")
    print(f"File saved to: {output_file_path}")

    # set decode params for video
    params = {}
    params["max_new_tokens"] = args.max_new_tokens
    params["attention_output_dir"] = output_folder
    question_prompt = answer_prompt[args.type]

    result = {}
    score_result = []
    question_id = args.start
    last_video_id = None
    for item in tqdm(dataset):
        question_id += 1
        video_id = item["video_id"]
        if video_id != last_video_id:
            video_path = os.path.join(args.video_path, item["video_id"] + ".mp4")
            frames, num_patches_list = prepare_frames(video_path, num_segments=args.frames, max_num=1, method="intern")
            frames_reverse, num_patches_list_reverse = prepare_frames(video_path, num_segments=args.frames, max_num=1, method="intern-con")
            frames = frames.to(torch.bfloat16).cuda()
            frames_reverse = frames_reverse.to(torch.bfloat16).cuda()

        res, item_result = test_item(item, frames, frames_reverse, num_patches_list, num_patches_list_reverse, question_prompt, model, tokenizer, args, **params)

        result[question_id] = {
            "video_path": video_path,
            "question": item["question"],
            "answer": item_result["answer"],
            "response": item_result["response"],
        }
        score_result.extend(res)
        
        with open(output_file_path, "w") as f:
            json.dump(result, f, indent=4)
        # break
        
    res_csv = pd.DataFrame.from_records(score_result)
    res_csv.to_csv(output_csv_path, index=False)

if __name__ == "__main__":
    main()