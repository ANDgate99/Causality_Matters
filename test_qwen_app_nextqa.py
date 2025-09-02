import torch
from PIL import Image
from datasets import load_dataset
from decord import VideoReader, cpu    # pip instal,l decord
from qwen_vl_utils import process_vision_info
import numpy as np
import argparse
import re, json, os
from tqdm import tqdm
from model.qwen2_5_vl_model import CustomQwen2_5_VLForConditionalGeneration, wrap_model
from model.qwen2_5_vl_processor import CustomQwen2_5_VLProcessor
from model.utils import generate_mask
import pandas as pd

def prepare_question(item, frames, processor):
    # prefix = f"Answer the question according to the video.\n"
    prefix = "Respond with only the letter (A, B, C, D or E) of the correct option.\n"
    question = item["question"] + "\n"
    option = ""
    for i in range(5):
        key = f"a{i}"
        option += f"{chr(i + ord('A'))}. {item[key]}\n"
    # sufix = "The best answer is:\n"
    sufix = ""
    prompt = prefix + question + option + sufix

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
    return text, prompt


def prepare_frames(item, video_path, processor, model, sample_frames=8, method="qwen", save_path=None, interval=20):
    video_name = item["video"]
    video_path = os.path.join(video_path, f'{video_name}.mp4')
    print(video_path)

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
        "max_pixels": 512 * 512,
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

    if method == "qwen" or method == "qwen-base":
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


def test_con(model, processor, inputs, layer_idx, mask_type, **params):
    # reset mask and save attention path
    model.reset_mask()
    model.reset_save_attention_path()

    # generate mask
    mask = generate_mask(model, inputs, "cuda:0", inputs["video_embeds"].dtype, mask_type, inputs["video_grid_thw"])
    for idx in range(layer_idx[0], layer_idx[1]):
        model.set_mask(mask, idx, 1)
    # model.set_save_attention_path(os.path.join(params["attention_output_dir"], "attention_map"), layer_idx)

    # generate
    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        # output_scores=True,
        # return_dict_in_generate=True,
    )
    # logits = generated_output.scores[0][0]
    # new_score_first = torch.softmax(logits, dim=-1)[token_id].item()
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return output_text


def test_qwen(model, processor, inputs, **params):
    # reset mask and save attention path
    model.reset_mask()
    model.reset_save_attention_path()

    # generate
    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        temperature=0,
        max_new_tokens=params.get("max_new_tokens"),
        # output_scores=True,
        # return_dict_in_generate=True,
    )
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    # print(output_text)
    return output_text


def test_item(item, frames, model, processor, args, **params):
    mask_type = args.mask_type
    layer_idx = args.layer_idx.split(",")
    layer_idx = [int(idx) for idx in layer_idx]
    prompt, question_prompt = prepare_question(item, frames, processor)
    inputs = prepare_inputs(processor, frames, prompt, **params)

    # predicted_answer, token_id, base_score_first = test_qwen(model, processor, inputs, item["answer"], args.type, **params)
    if args.method == 'qwen':
        predicted_answer = test_con(model, processor, inputs, layer_idx, mask_type, **params)
    elif args.method == 'qwen-base':
        predicted_answer =  test_qwen(model, processor, inputs, **params)
    else:
        print("No such method.")
    return predicted_answer, question_prompt


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", type=str, default="qwen", choices=["qwen", "qwen-base"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--attention", type=str, default="eager")
    parser.add_argument("--dataset", type=str, default="lmms-lab/NExTQA")
    parser.add_argument("--video_path", type=str, default="/path/to/NExTQA/NExTVideo")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=str, default="exp_log")
    parser.add_argument("--max_new_tokens", type=int, default=1)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--mask_type", type=str, default="Frame_Query")
    parser.add_argument("--layer_idx", type=str, default="20,28")
    args = parser.parse_args()

    return args


def main():
    args = parse_arguments()

    # load dataset
    dataset = load_dataset(args.dataset, "MC", split="test")
    if args.end != 0:
        dataset = dataset.select(range(args.start, args.end))
    dataset = dataset.sort("video") 
    print(f"Test dataset len is {len(dataset)}, start from {args.start}, end at {args.end}")

    # load model & tokenizer
    model, processor = load_model(args.model, args.attention)

    # modify attention layers
    modify_attention_layers(model, args.frames)

    # create output folder
    output_folder = os.path.join(args.output, f'nextqa', f'{args.frames}')
    os.makedirs(output_folder, exist_ok=True)
    output_file_name = f"{args.method}_{args.start}_{args.end}.json"
    output_file_path = os.path.join(output_folder, output_file_name)
    print(f"File saved to: {output_file_path}")

    # set decode params for video
    params = {}
    params["use_image_id"] = False
    params["max_slice_nums"] = 1
    params["max_new_tokens"] = args.max_new_tokens
    params["num_beams"] = 1
    params["attention_output_dir"] = output_folder

    result = {}
    last_video_id = None
    question_idx = args.start
    for item in tqdm(dataset):
        question_idx += 1
        video_id = item["video"]
        question_name = question_idx
        if video_id != last_video_id:
            frames = prepare_frames(item, args.video_path, processor, model, args.frames, args.method, save_path=None, interval=args.interval)

        response, question_prompt = test_item(item, frames, model, processor, args, **params)
        result[question_name] = {
            "video": video_id,
            "type": item["type"],
            "question": question_prompt,
            "answer": chr(item["answer"] + ord('A')),
            "response": response,
        }

        if question_idx % 10 == 0:
            with open(output_file_path, "w") as f:
                json.dump(result, f, indent=4)
        last_video_id = video_id

    with open(output_file_path, "w") as f:
        json.dump(result, f, indent=4)


if __name__ == "__main__":
    main()