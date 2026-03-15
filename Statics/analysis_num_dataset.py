import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
import matplotlib.pyplot as plt
from config import *


def count_labels_in_dataset(data_path, target_classes):
    count_dict = {cls_name : 0 for cls_name in target_classes}
    
    if not os.path.isdir(data_path):
        print(f"Error: The provided data path '{data_path}' is not a valid directory.")
        return count_dict
    
    for file_name in os.listdir(data_path):
        if file_name.endswith('.txt'):
            file_p = os.path.join(data_path, file_name)
            try: 
                with open(file_p, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) < 1:
                            continue
                        class_name = parts[0]
                        if class_name in target_classes:
                            count_dict[class_name] += 1

            except Exception as e:
                print(f"Error reading file '{file_p}': {e}")
                continue


    return count_dict

def plot_label(count_dict, title):
    classes = list(count_dict.keys())
    counts = list(count_dict.values())

    _, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(classes, counts, color=['blue', 'orange', 'green'])

    
    ax.set_title(title, fontsize=16)
    ax.set_ylabel('Number (Count)', fontsize=12)
    ax.set_xlabel('Class', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
        








if __name__ == "__main__":
    
    dt_p = os.path.abspath(os.path.join(current_dir, '..',"Data_7"))
    print(f"Data_7 path: {dt_p}")

    train_label_dir = os.path.join(dt_p, 'training', 'label_2')
    dict_count_trainset = count_labels_in_dataset(train_label_dir, target_classes=TARGET_CLASSES)

    test_label_dir = os.path.join(dt_p, 'testing', 'label_2')
    dict_count_testset = count_labels_in_dataset(test_label_dir, target_classes=TARGET_CLASSES)

    plot_label(dict_count_trainset, title='Number of Labels per Class in Training Set')
    plot_label(dict_count_testset, title='Number of Labels per Class in Testing Set')
    plt.show()