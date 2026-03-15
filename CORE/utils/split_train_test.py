import os
import numpy as np
import shutil
from tqdm import tqdm

data_dir = '/home/truong/Downloads/Data_vehicles/training/'
dir_final = '/home/truong/Downloads/Data/'
dict_types = {'velodyne': '.bin', 'calib': '.txt', 'label_2': '.txt', 'image_2': '.png'}

def get_idxs(datadir):
    return sorted([int(file.split('.')[0]) for file in os.listdir(datadir)])

def split_dataset(data_dir, n_training = 6481):

    all_samples = get_idxs(data_dir+ 'velodyne/')

    np.random.shuffle(all_samples)

    training_samples = all_samples[:n_training]
    testing_samples = all_samples[n_training:]
    print(len(training_samples), len(testing_samples))
    print(training_samples[:10], testing_samples[:10])
    for split in ['training', 'testing']:
        split_dir = os.path.join(dir_final, split)
        for subdir in dict_types.keys():
            subdir_path = os.path.join(split_dir, subdir)
            if not os.path.exists(subdir_path):
                os.makedirs(subdir_path)
                print(f"Created directory: {subdir_path}")
            
            samples_of_split = training_samples if split == 'training' else testing_samples
            for idx in tqdm(samples_of_split, desc = f'Moving files for {split} in {subdir}'):
                src_file = os.path.join(data_dir, subdir, f"{idx:06d}{dict_types[subdir]}")
                dst_file = os.path.join(subdir_path, f"{idx:06d}{dict_types[subdir]}")
                if os.path.exists(src_file) and not os.path.exists(dst_file):
                    shutil.move(src_file, dst_file)
                    # print(f"Moved {src_file} to {dst_file}") 
                    # continue

            if len(os.listdir(subdir_path)) != len(samples_of_split):
                print(f"Warning: Not all files moved for {split} in {subdir}." +
                        f"Expected {len(samples_of_split)} files, found {len(os.listdir(subdir_path))}.")
                return
            
    print("\n==============================================")
    print("Toàn bộ file đã được di chuyển thành công.")
    print(f"Bây giờ sẽ xóa thư mục gốc: {data_dir}")
    try:
        shutil.rmtree(data_dir)
        print("Đã xóa thư mục gốc thành công!")
    except OSError as e:
        print(f"Lỗi khi xóa thư mục: {e}")
    print("==============================================")

if __name__ == "__main__":

    np.random.seed(42)
    split_dataset(data_dir, n_training=6481)
   