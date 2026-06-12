import os
from datasets import load_from_disk
import textwrap

# Configuration matching the notebook
DATASET_PATH = "subsampled_oolong_synth"
SPLIT = "validation"
CONTEXT_LEN_TO_SHOW = 16384

def show_tasks():
    # 1. Setup path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_full_path = os.path.join(script_dir, DATASET_PATH, SPLIT)
    
    if not os.path.exists(dataset_full_path):
        print(f"Error: Dataset not found at {dataset_full_path}")
        return
    
    # 2. Load dataset
    print(f"Loading {SPLIT} split from {dataset_full_path}...\n")
    ds = load_from_disk(dataset_full_path)
    
    # 3. Filter tasks
    filtered_tasks = [x for x in ds if x['context_len'] == CONTEXT_LEN_TO_SHOW]
    
    print(f"Found {len(filtered_tasks)} tasks with context length {CONTEXT_LEN_TO_SHOW}\n")
    print("="*80)
    
    for i, task in enumerate(filtered_tasks):
        print(f"TASK {i+1} (ID: {task['id']})")
        print(f"Group: {task['task_group']} | Type: {task['task']}")
        print("-" * 40)
        
        # Context Preview (First 500 and Last 500 chars)
        ctx = task['context_window_text']
        print(f"CONTEXT (Total {len(ctx)} chars):")
        if len(ctx) > 1000:
            print(ctx[:500] + "\n\n... [TRUNCATED] ...\n\n" + ctx[-500:])
        else:
            print(ctx)
            
        print("-" * 40)
        print(f"QUESTION:")
        print(textwrap.fill(task['question'], width=80))
        
        print("-" * 40)
        print(f"GOLD ANSWER (Original Object): {task['answer']}")
        
        print("="*80 + "\n")

if __name__ == "__main__":
    show_tasks()
