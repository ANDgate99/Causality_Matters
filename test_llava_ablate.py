import torch
from PIL import Image
from datasets import load_dataset
from decord import VideoReader, cpu    # pip instal,l decord
from llava.mm_utils import tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
import numpy as np
import argparse
import re, json, copy, os
from PIL import Image
from tqdm import tqdm
import warnings
from model.llava_qwen_ablate import wrap_model
import pandas as pd
warnings.filterwarnings("ignore")
device = "cuda:0"

answer_prompt = {
    "multi-choice": "\nPlease directly give the best option:",
    "yes_no": "\nPlease answer yes or no:",
    "caption_matching": "\nPlease directly give the best option:",
    "captioning": ""    # The answer "Generated Caption:" is already contained in the question
}

def prepare_question(item, type, question_prompt):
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
    sufix = question_prompt
    prompt = question + sufix

    question = DEFAULT_IMAGE_TOKEN + "\n" + prompt
    conv = copy.deepcopy(conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    print(prompt)
    return prompt


def prepare_frames(video_path, processor, model, num_frames=8, method="llava"):
    vr = VideoReader(video_path, ctx=cpu(0),num_threads=1)
    total_frames = len(vr)
    print("video_duration: {:.1f}, fps: {:.1f}".format(total_frames / vr.get_avg_fps(), vr.get_avg_fps()))

    if num_frames >= total_frames:
        uniform_sampled_frames = np.arange(total_frames, dtype=int)
    else:
        uniform_sampled_frames = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    uniform_sampled_frames = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frame_idx = uniform_sampled_frames.tolist()
    frames = vr.get_batch(frame_idx).asnumpy()
    image_frames = []
    for frame in frames:
        frame = Image.fromarray(frame)
        image_frames.append(frame)
    
    if method == "llava-con":
        image_frames = image_frames[::-1]

    image_sizes = [frame.size for frame in image_frames]    
    video = processor.preprocess(image_frames, return_tensors="pt")["pixel_values"].to(torch.bfloat16).cuda()
    video = [video]
    print(video[0].shape)

    image_features, resolution = model.prepare_visual_embeds(video, modalities=["video"])
    print(image_features[0].shape)
    print(resolution)
    return image_features, resolution, image_sizes


def modify_attention_layers(model):
    wrap_model()
    model.reset_flag()


def load_model(model_name, attention):
    from model.builder_ablate import load_pretrained_model

    tokenizer, model, image_processor, max_length = load_pretrained_model(model_name, None, "llava_qwen", device_map="cuda:0", attn_implementation=attention, torch_dtype="bfloat16")
    model = model.eval()
    return tokenizer, model, image_processor, max_length


def test_con(model, frames, resolution, image_sizes, input_ids, token_id, **params):
    # reset mask and save attention path
    model.set_reverse_flag(True)

    # generate
    generated_output = model.generate(
        input_ids,
        image_features=frames,
        image_sizes=image_sizes,
        resolution=resolution,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        modalities=["video"],
        output_scores=True,
        return_dict_in_generate=True,
    )
    logits = generated_output.scores[0][0]
    new_score_first = torch.softmax(logits, dim=-1)[token_id].item()
    return new_score_first


def test_llava(model, tokenizer, type, correct_answer, frames, resolution, image_sizes, input_ids, **params):
    model.set_reverse_flag(False)

    generated_output = model.generate(
        input_ids,
        image_features=frames,
        image_sizes=image_sizes,
        resolution=resolution,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        modalities=["video"],
        output_scores=True,
        return_dict_in_generate=True,
    )
    logits = generated_output.scores[0][0]
    if type == "caption_matching":
        correct_answer_capitalized = correct_answer.split(":")[0][-1].capitalize()
    else:
        correct_answer_capitalized = correct_answer.capitalize()
    correct_answer_id = tokenizer.encode(correct_answer_capitalized)[0]
    base_score_first = torch.softmax(logits, dim=-1)[correct_answer_id].item()
    predicted_answer = tokenizer.batch_decode([generated_output.sequences[0]], skip_special_tokens=True)[0]
    print(predicted_answer)
    return predicted_answer, correct_answer_id, base_score_first


def test_item(item, frames_original, frames_reverse, resolution, image_sizes, question_prompt, model, tokenizer, args, **params):
    ablate_types = args.ablate_type.split(",")
    prompt = prepare_question(item, args.type, question_prompt)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

    results = []
    predicted_answer, token_id, base_score_first = test_llava(model, tokenizer, args.type, item["answer"], frames_original, resolution, image_sizes, input_ids, **params)
    for ablate_type in ablate_types:
        if ablate_type == "PE":
            new_score_first = test_con(model, frames_original, resolution, image_sizes, input_ids, token_id, **params)
        elif ablate_type == "Order":
            new_score_first = test_con(model, frames_reverse, resolution, image_sizes, input_ids, token_id, **params)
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

    parser.add_argument("--method", type=str, default="llava", choices=["llava", "llava-con"])
    parser.add_argument("--model", type=str, default="lmms-lab/llava-onevision-qwen2-7b-ov")
    parser.add_argument("--attention", type=str, default="eager")
    parser.add_argument("--dataset", type=str, default="lmms-lab/TempCompass")
    parser.add_argument("--type", type=str, default="yes_no", choices=["multi-choice", "yes_no", "captioning", "caption_matching"])
    parser.add_argument("--video_path", type=str, default="/path/to/TempCompass/videos")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--frames", type=int, default=16)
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
    tokenizer, model, processor, max_length = load_model(args.model, args.attention)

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
    params["use_image_id"] = False
    params["max_slice_nums"] = 1
    params["max_new_tokens"] = args.max_new_tokens
    params["num_beams"] = 1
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
            frames_original, resolution, image_sizes = prepare_frames(video_path, processor, model, args.frames, "llava")
            frames_reverse, _, _ = prepare_frames(video_path, processor, model, args.frames, "llava-con")

        res, item_result = test_item(item, frames_original, frames_reverse, resolution, image_sizes, question_prompt, model, tokenizer, args, **params)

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