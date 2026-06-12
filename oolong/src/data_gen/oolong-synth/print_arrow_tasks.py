import os
import json
from datasets import load_from_disk

# Set up path to the subsampled dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(script_dir, "subsampled_oolong_synth")

if not os.path.exists(dataset_path):
    print(f"Error: Dataset not found at {dataset_path}")
    exit(1)

# Load the split names from the dictionary file
with open(os.path.join(dataset_path, "dataset_dict.json"), "r") as f:
    splits = json.load(f)["splits"]

for split_name in splits:
    split_dir = os.path.join(dataset_path, split_name)
    
    # Check if there are actually arrow files in the directory
    arrow_files = [f for f in os.listdir(split_dir) if f.endswith(".arrow")]
    
    if not arrow_files:
        print(f"\n{'='*20} SPLIT: {split_name} (Empty) {'='*20}")
        continue

    # Load only this specific split
    try:
        split_data = load_from_disk(split_dir)
        print(f"\n{'='*20} SPLIT: {split_name} ({len(split_data)} tasks) {'='*20}")
        
        # Sort by context length and window id for readability
        tasks = sorted(list(split_data), key=lambda x: (x['context_len'], x['context_window_id']))
        
        current_len = None
        for i, task in enumerate(tasks):
            if task['context_len'] != current_len:
                current_len = task['context_len']
                print(f"\n--- Context Length: {current_len} ---")
                
            print(f"Task #{i+1}")
            print(f"Window ID: {task['context_window_id']}")
            print(f"Group: {task['task_group']}")
            print(f"Task Type: {task['task']}")
            print(f"Question: {task['question']}")
            print(f"Gold Answer: {task['answer']}")
            print("Context Preview:")
            print(f"{task['context_window_text'][:500]}...")
            print("...")
            print(f"{task['context_window_text'][-500:]}")
            print("-" * 40)
    except Exception as e:
        print(f"Could not load split {split_name}: {e}")

print("\nFinished printing all tasks from Arrow dataset.")
