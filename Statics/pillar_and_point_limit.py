import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import numpy as np
from tqdm import tqdm
import math
from torch.utils.data import DataLoader
from CORE.dataloader.DATASET import KITTIDataset, my_collate_train_Pillar
from CORE.utils.pillarization_ import Pillarization


class PillarAndPointLimit(Pillarization):
    def __init__(self):
        super().__init__(max_points_per_pillar=32, max_pillars=12000)

        self.num_points_dict = {}
        self.num_pillars_dict = {}
        

    def count_points_and_pillars(self, point_clouds):
        pillar_in_range = self.filter_points(point_clouds)
        pillar_dict = self.assign_points_to_pillars(pillar_in_range)

        pillar_keys = list(pillar_dict.keys())
        num_pillar_in_sample = len(pillar_keys)
        if num_pillar_in_sample not in self.num_pillars_dict:
            self.num_pillars_dict[num_pillar_in_sample] = 0

        self.num_pillars_dict[num_pillar_in_sample] += 1

        for key in pillar_keys:
            num_pts_in_pillar = len(pillar_dict[key])
            if num_pts_in_pillar not in self.num_points_dict:
                self.num_points_dict[num_pts_in_pillar] = 0
            self.num_points_dict[num_pts_in_pillar] += 1
        

    def statictics_group(self, count_dict, stride= 10, name = ''):
        if not count_dict:
            print("No data to analyze.")
            return
        print(f"--- {name} Statistics ---")
        max_key = max(count_dict.keys())
        min_key = min(count_dict.keys())

        num_gr = math.ceil((max_key + 1)/stride)
        groups = {i: 0 for i in range(num_gr)}

        total = 0
        for k, count in count_dict.items():
            group_idx = k // stride
            groups[group_idx] += count
            total += count

        print(f"Total samples: {total}")
        print(f"Min: {min_key}------> Max: {max_key}")
        
        cumulative_c = 0
        for bin_idx, count_ in groups.items():
            cumulative_c += count_
            percentage = (count_ / total) * 100
            percentage_cum = (cumulative_c / total) * 100

            lower_bound = bin_idx * stride
            upper_bound = lower_bound + stride - 1
            bar = '█' * int(percentage / 2)
            print(f"{lower_bound:6d} - {upper_bound:6d}: {count_:8d} ({percentage:5.2f}%) |{bar}| Cumulative: ({percentage_cum:6.2f}%)")

if __name__ == '__main__':
    pillar_Statics = PillarAndPointLimit()
    
    dataset = KITTIDataset(root_dir= 'Data_7/', task='training', mode= 'train_eval', used_vki= True)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn= my_collate_train_Pillar,
        num_workers=16,
        prefetch_factor=2,
        pin_memory=True
    )
    

    tqdm_bar = tqdm(dataloader, total=len(dataloader), desc="Analyzing Dataset")
    for lidar_batch, _ in tqdm_bar:
        
        points = lidar_batch[0]
        pillar_Statics.count_points_and_pillars(points)
        

    # pillar_Statics.statictics_group(pillar_Statics.num_points_dict, stride=4, name = 'Points per Pillar')
    pillar_Statics.statictics_group(pillar_Statics.num_pillars_dict, stride=500 , name = 'Pillars per Sample')

