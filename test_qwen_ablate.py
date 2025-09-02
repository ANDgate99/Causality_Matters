import torch
from PIL import Image
from datasets import load_dataset
from decord import VideoReader, cpu    # pip instal,l decord
from qwen_vl_utils import process_vision_info
import numpy as np
import argparse
import re, json, os
from tqdm import tqdm
from model.qwen2_5_vl_model_ablate import CustomQwen2_5_VLForConditionalGeneration, wrap_model
from model.qwen2_5_vl_processor import CustomQwen2_5_VLProcessor
import pandas as pd

answer_prompt = {
    "multi-choice": "\nPlease directly give the best option:",
    "yes_no": "\nPlease answer yes or no:",
    "caption_matching": "\nPlease directly give the best option:",
    "captioning": ""    # The answer "Generated Caption:" is already contained in the question
}


def save_frame(frame, frame_path):
    frame_np = frame.cpu().numpy()
    frame_np = np.transpose(frame_np, (1, 2, 0))
    frame_np = frame_np.astype(np.uint8)
    frame_pil = Image.fromarray(frame_np)
    frame_pil.save(frame_path)


def prepare_question(item, type, question_prompt, frames, processor):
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

    messages = [
        {
            "role": "user",
            "content": [
                frames["visual_messages"],
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    print(text)
    return text


def prepare_frames(video_path, processor, model, sample_frames, method="qwen", save_path=None, interval=20):
    print(f"Load video: {video_path}")
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    pixels = vr[0].shape[0] * vr[0].shape[1]
    total_frames = len(vr)
    fps = vr.get_avg_fps()
    fps_ratio = float(sample_frames / total_frames) * float(fps)
    if sample_frames >= total_frames:
        fps_ratio = fps
        sample_frames = total_frames

    visual_messages = {
        "type": "video",
        "video": video_path,
        "nframes": sample_frames,
        # "max_pixels": 256 * 256,
        # "fps": 2.0,
    }
    messages = [
        {
            "role": "user",
            "content": [visual_messages],
        }
    ]
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    video_kwargs.update({"fps": 4.0 / interval})

    if hasattr(video_inputs[0], 'shape'):
        print(video_inputs[0].shape)

    if method == "qwen":
        image_inputs, image_grid_thw, video_inputs, video_grid_thw = processor.process_videos(
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
            **video_kwargs,
        )
        video_embeds = model.get_visual_embeds(**video_inputs)
    elif method == "qwen-con":
        single_frames = []
        for i in range(len(video_inputs[0])):
            single_frame = video_inputs[0][i, :, :, :]
            single_frames.append(single_frame.unsqueeze(0))
        video_inputs_new = [torch.cat([frame for frame in single_frames[::-1]], dim=0)]

        image_inputs, image_grid_thw, video_inputs, video_grid_thw = processor.process_videos(
            images=image_inputs,
            videos=video_inputs_new,
            return_tensors="pt",
            padding=True,
            **video_kwargs,
        )
        video_embeds = model.get_visual_embeds(**video_inputs)
    
    print(video_embeds.shape)
    return {
        "image_inputs": image_inputs,
        "image_grid_thw": image_grid_thw,
        "video_inputs": video_inputs,
        "video_grid_thw": video_grid_thw,
        "video_embeds": video_embeds,
        "visual_messages": visual_messages,
    }


def modify_attention_layers(model, sample_frames):
    wrap_model()
    for idx in range(len(model.model.layers)):
        model.reset_mask()
        model.reset_save_attention_path()


def load_model(model_name, attention):
    print(f"Load model: {model_name}")
    model = CustomQwen2_5_VLForConditionalGeneration.from_pretrained(model_name, 
                                                                     device_map="cuda:0",
                                                                     attn_implementation=attention,
                                                                     torch_dtype="auto")
    processor = CustomQwen2_5_VLProcessor.from_pretrained(model_name)
    model = model.eval()
    return model, processor


def prepare_inputs(processor, frames, prompt, **params):
    inputs = processor.process_inputs(
        text=[prompt],
        image_inputs=frames["image_inputs"],
        image_grid_thw=frames["image_grid_thw"],
        videos_inputs=frames["video_inputs"],
        video_grid_thw=frames["video_grid_thw"],
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda:0")
    inputs["video_embeds"] = frames["video_embeds"]
    return inputs


def test_con(model, inputs, token_id, **params):
    # reset mask and save attention path
    model.reset_mask()
    model.reset_save_attention_path()
    model.set_reverse_flag(True)

    # generate
    generated_output = model.generate(
        **inputs,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        output_scores=True,
        return_dict_in_generate=True,
    )
    logits = generated_output.scores[0][0]
    new_score_first = torch.softmax(logits, dim=-1)[token_id].item()
    return new_score_first


def test_qwen(model, processor, inputs, correct_answer, type, **params):
    # reset mask and save attention path
    model.reset_mask()
    model.reset_save_attention_path()

    visual_mask = inputs["input_ids"][0] == model.config.video_token_id
    frame_indices = visual_mask.nonzero(as_tuple=True)[0]
    frame_cnt = 4
    frame_positions = frame_indices.view(frame_cnt, -1)
    first_query_idx = frame_indices[-1].item() + 1
    video_idx = [frame_positions[i, 0].item() for i in range(frame_cnt)]
    model.set_idx(video_idx, first_query_idx)
    model.set_reverse_flag(False)

    # generate
    generated_output = model.generate(
        **inputs,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        output_scores=True,
        return_dict_in_generate=True,
    )
    token_id = [
        out_ids[len(in_ids)] for in_ids, out_ids in zip(inputs.input_ids, generated_output.sequences)
    ][0]
    logits = generated_output.scores[0][0]
    if type == "caption_matching":
        correct_answer_capitalized = correct_answer.split(":")[0][-1].capitalize()
    else:
        correct_answer_capitalized = correct_answer.capitalize()
    correct_answer_id = processor.tokenizer.encode(correct_answer_capitalized)[0]
    base_score_first = torch.softmax(logits, dim=-1)[correct_answer_id].item()
    predicted_answer = processor.batch_decode([token_id], skip_special_tokens=True)[0].strip()
    return predicted_answer, correct_answer_id, base_score_first


def test_item(item, frames_original, frames_reverse, question_prompt, model, processor, args, **params):
    ablate_types = args.ablate_type.split(",")
    prompt_original = prepare_question(item, args.type, question_prompt, frames_original, processor)
    inputs_original = prepare_inputs(processor, frames_original, prompt_original, **params)

    prompt_reverse = prepare_question(item, args.type, question_prompt, frames_reverse, processor)
    inputs_reverse = prepare_inputs(processor, frames_reverse, prompt_reverse, **params)

    results = []
    predicted_answer, token_id, base_score_first = test_qwen(model, processor, inputs_original, item["answer"], args.type, **params)
    for ablate_type in ablate_types:
        if ablate_type == "PE":
            new_score_first = test_con(model, inputs_original, token_id, **params)
        elif ablate_type == "Order":
            new_score_first = test_con(model, inputs_reverse, token_id, **params)
        res = {
            "question": item["question"],
            "answer": item["answer"],
            "ablate_type": ablate_type,
            "predicted_answer": predicted_answer,
            "base_score_first": base_score_first,
            "new_score_first": new_score_first,
            "diff_first": new_score_first - base_score_first,
        }
        results.append(res)

    item_result = {
        "answer": item["answer"],
        "response": predicted_answer,
    }
    return results, item_result


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", type=str, default="qwen", choices=["qwen", "qwen-con"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--attention", type=str, default="eager")
    parser.add_argument("--dataset", type=str, default="lmms-lab/TempCompass")
    parser.add_argument("--type", type=str, default="yes_no", choices=["multi-choice", "yes_no", "captioning", "caption_matching"])
    parser.add_argument("--video_path", type=str, default="/path/to/TempCompass/videos")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=str, default="exp_log")
    parser.add_argument("--max_new_tokens", type=int, default=1)
    parser.add_argument("--interval", type=float, default=2)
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
    model, processor = load_model(args.model, args.attention)

    # modify attention layers
    modify_attention_layers(model, args.frames)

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
            frames_original = prepare_frames(video_path, processor, model, args.frames, "qwen", save_path=None, interval=args.interval)
            frames_reverse = prepare_frames(video_path, processor, model, args.frames, "qwen-con", save_path=None, interval=args.interval)

        res, item_result = test_item(item, frames_original, frames_reverse, question_prompt, model, processor, args, **params)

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