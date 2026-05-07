import os
import json

path = "results/3rd"

all_metrics = {}

for filename in os.listdir(path):
    if filename.__contains__("."):
        continue
    tmp_path = path + "/" + filename
    with open(tmp_path + "/metrics.json", "r") as f:
        metrics = json.load(f)
        print(f"{filename} => mae: {metrics['mae']}, rmse: {metrics['rmse']}")
        all_metrics[filename] = {
            "mae": metrics['mae'],
            "rmse": metrics['rmse']
        }

print()
print("="*80)
print()

print(f"Total strategies: {len(all_metrics)}")

sorted_metrics = dict(sorted(all_metrics.items(), key=lambda item: item[1]['mae']))
print("\nSorted by MAE:")
for strategy, metric in sorted_metrics.items():
    print(f"{strategy} => mae: {metric['mae']}, rmse: {metric['rmse']}")

sorted_metrics = dict(sorted(all_metrics.items(), key=lambda item: item[1]['rmse']))
print("\nSorted by RMSE:")
for strategy, metric in sorted_metrics.items():
    print(f"{strategy} => mae: {metric['mae']}, rmse: {metric['rmse']}")