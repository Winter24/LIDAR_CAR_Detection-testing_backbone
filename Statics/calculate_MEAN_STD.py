import os
import numpy as np
from tqdm import tqdm
from CORE.dataloader.DATASET import *
from CORE.utils.KITTI_utils import * 

 

downsample_ratio_Z = INPUT_DIM_0 / OUTPUT_DIM_0
downsample_ratio_X = INPUT_DIM_1 / OUTPUT_DIM_1

height_pixel  = VOX_Z_DIVISION * downsample_ratio_Z
width_pixel = VOX_X_DIVISION * downsample_ratio_X

# Create coordinate grid of pixel centers in camera coordinates for output map
x_grid_m = np.arange(OUTPUT_DIM_1) *  width_pixel  + VOX_X_MIN + (width_pixel  /2)
y_grid_m = VOX_Z_MAX - np.arange(OUTPUT_DIM_0) * height_pixel - (height_pixel / 2)

cols_grid, rows_grid = np.meshgrid(x_grid_m, y_grid_m) # (OUTPUT_DIM_0, OUTPUT_DIM_1)


def calculate_mean_std(dataset_path, split='train'):
    
    dataset = KITTIDataset(dataset_path, task=split, used_vki=False)
    
    # dataloader = DataLoader(
    #     dataset=dataset,
    #     batch_size=1,
    #     shuffle=False,
    #     num_workers=4,
    #     pin_memory=True,
    #     drop_last=False,
    #     collate_fn= my_collate_visualize
    # )

    all_regression_values = []

    # for _, label_batch , calib_batch, _ in tqdm(dataloader):
        # label_objects = label_batch[0]
        # calib = calib_batch[0]

    c_next = 0
    for sample, sample_id in tqdm(dataset):
        label_objects = sample['label_objects']
        calib = sample['calib']

        label_objects_of_interest = [obj for obj in label_objects if obj.class_ in TARGET_CLASSES]
        if not label_objects_of_interest:
            c_next += 1
            print(f'Sample {sample_id}: {c_next} in ERROR 1')
            continue
        
        for obj_ in label_objects_of_interest:
            _, corners_3d_box = compute_box_3d(obj_, calib.P)
            if corners_3d_box is None:
                c_next += 1
                print(f'Sample {sample_id}: {c_next} in ERROR 2')
                continue

            corners_2d_lower = corners_3d_box[4:8, :]
            x_corners_world = corners_2d_lower[:, 0]
            z_corners_world = corners_2d_lower[:, 2]
            
            x_corner_pixels = ((x_corners_world - VOX_X_MIN) / width_pixel).astype(np.int32) # cols 
            y_corner_pixels = (OUTPUT_DIM_0 - 1 - ((z_corners_world - VOX_Z_MIN) / height_pixel)).astype(np.int32) # rows
            bbox_corners_pixels = np.vstack((x_corner_pixels, y_corner_pixels)).T  # (4, 2)
            
            classification_mask = np.zeros((OUTPUT_DIM_0, OUTPUT_DIM_1), dtype = np.uint8)
            hull = cv2.convexHull(bbox_corners_pixels)
            cv2.fillPoly(classification_mask, [hull], 1)
                
            mask_boolean = (classification_mask == 1)
            num_positive_pixels = np.sum(mask_boolean)
            if num_positive_pixels == 0:
                c_next +=1
                # print(f'Sample {sample_id}: {c_next} in ERROR 3')
                continue

            values = np.zeros((num_positive_pixels, 8), dtype=np.float32)

            dx_raw = obj_.t[0] - cols_grid[mask_boolean]
            dy_raw = obj_.t[2] - rows_grid[mask_boolean]
            values[:, 0] = dx_raw
            values[:, 1] = dy_raw
            values[:, 2] = obj_.t[1] # center_y
            values[:, 3] = np.log(obj_.width)
            values[:, 4] = np.log(obj_.length)
            values[:, 5] = np.log(obj_.height) # log(height)
            values[:, 6] = np.cos(obj_.ry)
            values[:, 7] = np.sin(obj_.ry)


            all_regression_values.append(values) 

    final_values = np.vstack(all_regression_values)
    print(final_values.shape)
    mean = np.mean(final_values, axis=0)
    std = np.std(final_values, axis= 0)

    print(f'REG_MEAN = np.array({mean.tolist()})')
    print(f'REG_STD = np.array({std.tolist()})')

if __name__ == '__main__':

    calculate_mean_std(dataset_path='./Data_7', split='training')
       
