import os 
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import json 

path_ = '/home/minh/Documents/LIDAR_CAR_Detection/RESULTS/ViMoNet_lr0003-6_36_600_600-pillar_pn_noVKI-VIMO_OSBLOCK_TripSE_V2_11-8-2025/evaluation_results_40_epoch_last.json'

with open(path_, 'r') as f:
    file = json.load(f)

for key in file.keys():
    print(15*'-' + f' {key} ' + 15*'-')
    for clss, v in file[key].items():
        print(f'Class: {clss}')
        if 'Difficulty' in key.split('_'):
            for diff, val in v.items():
                print(f'  {diff}: {val["ap"]:.4f}')
        elif 'Distance' in key.split('_'):
            for dist, val in v.items():
                print(f'  {dist}: {val["ap"]:.4f}')
        else:
            print(f"No subcategories found, AP: {v['ap']:.4f}")
