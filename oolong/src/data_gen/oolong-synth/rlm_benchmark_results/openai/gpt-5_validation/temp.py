import json

pathh = "all_results.json"

with open(pathh, "r") as f:
    data = json.load(f)
    count = len(data)

print(count)