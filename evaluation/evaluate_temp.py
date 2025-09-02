import argparse
import json
import os
from typing import Dict, Any


def parse_args():
    parser = argparse.ArgumentParser(description='Analyze TempCompass results')
    parser.add_argument('--root_dir', type=str, default="/path/to/exp_log")
    parser.add_argument('--type', type=str, default='multi-choice,yes_no,captioning,caption_matching')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--method', type=str, default='qwen', choices=['qwen', 'qwen-con'])
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=0)
    return parser.parse_args()


def load_json_results(file_path: str) -> Dict[str, Any]:
    """Load and parse a JSON result file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def analyze_acc(task_file: str, task_type: str) -> Dict[str, Any]:
    """Analyze results for a specific task type."""
    correct = 0
    total = 0
    with open(task_file, 'r') as f:
        results = json.load(f)
        for key, result in results.items():
            total += 1
            if task_type == 'multi-choice' or task_type == 'captioning':
                answer = result['answer'][0]
                pred = result['response'][0]
                if answer == pred:
                    correct += 1
            elif task_type == 'yes_no':
                answer = result['answer']
                pred = result['response'].lower()
                if answer == pred:
                    correct += 1
            elif task_type == 'caption_matching':
                answer = result['answer'].split(' ')[1][0]
                pred = result['response'][0]
                if answer == pred:
                    correct += 1
            else:
                raise ValueError(f"Invalid task type: {task_type}")

    acc = round(correct / total, 4)
    return acc


def main():
    args = parse_args()

    results = {}

    task_list = args.type.split(',')
    file_name = f'{args.method}.json'
    for task in task_list:
        task_file = os.path.join(args.root_dir, task, str(args.frames), file_name)
        if not os.path.exists(task_file):
            print(f"Error: Task file {task_file} does not exist")
            return
        acc = analyze_acc(task_file, task)
        results[task] = acc
    
    # Save results
    output_file = os.path.join(args.root_dir, f'accuracy_{args.frames}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Accuracy calculation complete. Results saved to {output_file}")

if __name__ == '__main__':
    main() 