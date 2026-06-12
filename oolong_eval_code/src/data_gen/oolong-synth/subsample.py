import pickle
import os
import random
import datasets
from datasets import Dataset, Features, DatasetDict

# Set up paths relative to the script location
script_dir = os.path.dirname(os.path.abspath(__file__))
prefix = os.path.join(script_dir, "oolong-synth-datagen/")
output_dir = os.path.join(script_dir, "subsampled_oolong_synth")

# Set seed for reproducibility in balancing logic
random.seed(42)

all_short_data = []

# Logic for 2-label datasets (skipped since we are focusing on trec_coarse)
for file in []: 
    pass

# Logic for multi-label datasets (TREC Coarse)
for multilabel_dataset in ['trec_coarse.pkl']:
    file_path = os.path.join(prefix, multilabel_dataset)
    if not os.path.exists(file_path):
        print(f"Warning: {file_path} not found. Skipping.")
        continue
        
    with open(file_path, 'rb') as f:
        this_long_data = pickle.load(f)

    list_of_dicts = []
    for i in range(len(this_long_data['id'])):
        new_dict = {key: value_list[i] for key, value_list in this_long_data.items()}
        list_of_dicts.append(new_dict)
        
    for context_len in sorted(set(this_long_data['context_len'])):
        these_qs = -1
        trials = 10

        def typename(item):
            t_name = item['task'].name if hasattr(item['task'], 'name') else item['task']
            return f"{item['task_group']}: {t_name}"

        def cut_to_ten(datasplit):
            tasks = list(set(typename(i) for i in datasplit))
            for droptype in tasks:
                new_data = []
                cut_data = []
                for item in datasplit:
                    if typename(item) == droptype:
                        cut_data.append(item)
                    else:
                        new_data.append(item)
                random.shuffle(cut_data)
                new_data.extend(cut_data[:14])
                datasplit = new_data
            return new_data

        def filter_type(datasplit, droptype, drop_percent):
            new_data = []
            for item in datasplit:
                if typename(item) == droptype:
                    if random.randint(1, 100) > drop_percent:
                        new_data.append(item)
                else:
                    new_data.append(item)
            return new_data

        while these_qs < 60:
            if trials > 100: # Safety break
                print(f"Reached max trials for length {context_len}. Proceeding with {these_qs} tasks.")
                break
                
            these_dicts = [i for i in list_of_dicts if i['context_len'] == context_len]
            data_to_filter = sorted(these_dicts, key=lambda x: x['context_window_id'])
            
            data_to_filter = cut_to_ten(data_to_filter)
            # Replicating the balancing logic from the original script
            data_to_filter = filter_type(data_to_filter, "user: TASK_TYPE.NUMERIC_ONE_CLASS", 70 - trials)
            data_to_filter = filter_type(data_to_filter, "counting: TASK_TYPE.NUMERIC_ONE_CLASS", 50 - trials)
            data_to_filter = filter_type(data_to_filter, "timeline: TASK_TYPE.NUMERIC_ONE_CLASS", 50 - trials)
            data_to_filter = filter_type(data_to_filter, "user: TASK_TYPE.MOST_FREQ", 10 - trials)
            data_to_filter = filter_type(data_to_filter, "timeline: TASK_TYPE.MOST_FREQ", 50 - trials)
            data_to_filter = filter_type(data_to_filter, "counting: TASK_TYPE.RELATIVE_FREQ", 50 - trials)
            data_to_filter = filter_type(data_to_filter, "timeline: TASK_TYPE.RELATIVE_FREQ", 50 - trials)
            data_to_filter = filter_type(data_to_filter, "user: TASK_TYPE.RELATIVE_FREQ", 50 - trials)
            
            these_qs = len(data_to_filter)
            trials += 1

        total_added = 0
        window_ids = sorted(list(set(i['context_window_id'] for i in these_dicts)))
        for context_window_id in window_ids:
            this_window = [i for i in these_dicts if i['context_window_id'] == context_window_id]
            if len(this_window) < 25:
                continue
            
            random.shuffle(this_window)
            all_short_data.extend(this_window[:25])
            total_added += 25
            if total_added == 50:
                break

print(f"Total samples collected: {len(all_short_data)}")

# Prepare for Hugging Face Dataset format
schema = {
    "id": datasets.Value("int64"),
    "context_len": datasets.Value("int64"),
    "dataset": datasets.Value("string"),
    "context_window_text": datasets.Value("string"),
    "context_window_text_with_labels": datasets.Value("string"),
    "question": datasets.Value("string"),
    "task_group": datasets.Value("string"),
    "task": datasets.Value("string"),
    "answer": datasets.Value("string"),
    "answer_type": datasets.Value("string"),
    "input_subset": datasets.Value("string"),
    "num_labels": datasets.Value("int64"),
    "context_window_id": datasets.Value("int64"),
}

# trec_coarse goes into validation split per original logic
val_data = [i for i in all_short_data if i['dataset'] in ['trec_coarse', 'spam']]
test_data = [i for i in all_short_data if i['dataset'] not in ['trec_coarse', 'spam']]

def convert_to_hf(data_list):
    if not data_list:
        return Dataset.from_dict({k: [] for k in schema.keys()}, features=Features(schema))
    dict_of_lists = {key: [] for key in schema.keys()}
    for item in data_list:
        for key in schema.keys():
            val = item.get(key, "")
            # Convert Task/Answer Enums to strings
            if key in ["task", "answer_type"] and hasattr(val, "name"):
                val = val.name
            dict_of_lists[key].append(val)
    return Dataset.from_dict(dict_of_lists, features=Features(schema))

final_new_data = DatasetDict({
    "validation": convert_to_hf(val_data),
    "test": convert_to_hf(test_data)
})

final_new_data.save_to_disk(output_dir)
print(f"Successfully saved balanced dataset to {output_dir}")
