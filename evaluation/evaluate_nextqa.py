import json

with open("/path/to/exp_log/qwen_0_0.json", "r") as f:
    pred_file = json.load(f)

total = 0
correct = 0
for key in pred_file:
    item = pred_file[key]
    total += 1
    if item['answer'] == item['response']:
        correct += 1

print(correct, total, correct / total)