import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
import numpy as np 
import pandas as pd
import time
import random
from config import *




class Pillarization():
    def __init__(self, max_points_per_pillar = MAX_POINTS_PER_PILLAR, max_pillars = MAX_PILLARS):
        self.MAX_POINTS_PER_PILLAR = max_points_per_pillar
        self.MAX_PILLARS = max_pillars
        self.GRID_X_SIZE = INPUT_DIM_0
        self.GRID_Y_SIZE = INPUT_DIM_1
        print(f'(GRID_X_SIZE, GRID_Y_SIZE): ({self.GRID_X_SIZE}, {self.GRID_Y_SIZE})')

    def pillarize(self, point_clouds_in_camera):

        pts_in_range = self.filter_points(point_clouds_in_camera)
        
        pillars_dict = self.assign_points_to_pillars(pts_in_range)

        pillar_features, xy_discrete_pillars, num_valid_pillars, pillar_point_counts_ = self.augment_and_encode(
            pillars_dict, pts_in_range)

        return pillar_features, xy_discrete_pillars, num_valid_pillars, pillar_point_counts_


    def filter_points(self, point_clouds_rect):
        mask_x = (point_clouds_rect[:, 0] >= VOX_X_MIN) & (point_clouds_rect[:, 0] < VOX_X_MAX)
        mask_y = (point_clouds_rect[:, 1] >= VOX_Y_MIN) & (point_clouds_rect[:, 1] < VOX_Y_MAX)
        mask_z = (point_clouds_rect[:, 2] >= VOX_Z_MIN) & (point_clouds_rect[:, 2] < VOX_Z_MAX)

        mask = mask_x & mask_y & mask_z
        return point_clouds_rect[mask]



    def assign_points_to_pillars(self, approved_point):
        px = np.floor((approved_point[:, 0] - VOX_X_MIN) / VOX_X_DIVISION).astype(np.int32) # Bien countinues values to discrete values in grid
        py = (self.GRID_X_SIZE - 1 - np.floor((approved_point[:, 2] - VOX_Z_MIN) / VOX_Z_DIVISION)).astype(np.int32)

        px = np.clip(px, 0, self.GRID_Y_SIZE - 1)
        py = np.clip(py, 0, self.GRID_X_SIZE - 1)

        df = pd.DataFrame(
            {
                'px': px,
                'py': py,
                'point_idx': np.arange(approved_point.shape[0])
            }
        )
        pillars_dict = df.groupby(['py', 'px'])['point_idx'].apply(list).to_dict()
        
        return pillars_dict


    def augment_and_encode(self, pillars_dict, approved_point):
        pillar_keys = list(pillars_dict.keys())
       
        pillar_keys = random.sample(pillar_keys, self.MAX_PILLARS) if len(pillar_keys) > self.MAX_PILLARS else pillar_keys 
        # if len(pillar_keys) > self.MAX_PILLARS:
        #     pillar_keys = sorted(pillar_keys, key = lambda k: len(pillars_dict[k]), reverse = True)[:self.MAX_PILLARS] 
        
        num_valid_pillars = len(pillar_keys)
        
        pillar_keys_array = np.array(pillar_keys, dtype = np.int32)
        pys = pillar_keys_array[:, 0]
        pxs = pillar_keys_array[:, 1]

        center_x_cam = VOX_X_MIN + (pxs + 0.5) * VOX_X_DIVISION
        center_z_cam = VOX_Z_MAX - (pys + 0.5) * VOX_Z_DIVISION

        pillar_idxs = np.zeros((self.MAX_PILLARS, 2), dtype= np.int32)
        pillar_idxs[:num_valid_pillars, :] = pillar_keys_array
        
        pillar_point_counts = np.zeros((self.MAX_PILLARS,), dtype= np.int32)
        pillar_features = np.zeros((self.MAX_PILLARS, self.MAX_POINTS_PER_PILLAR, approved_point.shape[1] + 5), dtype= np.float32)
        for i, key in enumerate(pillar_keys):
            
            point_idxs_in_pillar = pillars_dict[key]
            point_in_pillar = approved_point[point_idxs_in_pillar] # (N_points_in_pillar, 8): x, y, z, intensity, car_score, pedestrian_score, cyclist_score
            
            pillar_point_counts[i] = point_in_pillar.shape[0]

            centroid = np.mean(point_in_pillar[:, :3], axis= 0)
            x_c = point_in_pillar[:, 0] - centroid[0]
            y_c = point_in_pillar[:, 1] - centroid[1]
            z_c = point_in_pillar[:, 2] - centroid[2]

            x_p = point_in_pillar[:, 0] - center_x_cam[i]
            z_p = point_in_pillar[:, 2] - center_z_cam[i]

            enhanced_feature = np.hstack((
                point_in_pillar, 
                x_c[:, np.newaxis], 
                y_c[:, np.newaxis], 
                z_c[:, np.newaxis],
                x_p[:, np.newaxis], 
                z_p[:, np.newaxis]
            ))

            if len(enhanced_feature) > self.MAX_POINTS_PER_PILLAR:
                idxs  = np.random.choice(len(enhanced_feature), self.MAX_POINTS_PER_PILLAR, replace=False)
                enhanced_feature = enhanced_feature[idxs, :]
                
            else:
                num_to_pad = self.MAX_POINTS_PER_PILLAR - len(enhanced_feature)
                enhanced_feature = np.pad(enhanced_feature, ((0, num_to_pad),(0,0)), 'constant')
            
            pillar_features[i] = enhanced_feature

        # assert np.sum(pillar_point_counts > 0) == num_valid_pillars
        # assert (pillar_point_counts[:num_valid_pillars] > 0).all()
        # assert pillar_point_counts[num_valid_pillars:].sum() == 0

        if not np.all(pillar_point_counts[:num_valid_pillars] > 0):
            raise AssertionError("Some valid pillars have zero point counts")
        if np.any(pillar_point_counts[num_valid_pillars:] != 0):
            pillar_point_counts[num_valid_pillars:] = 0

        return pillar_features, pillar_idxs, num_valid_pillars, pillar_point_counts



if __name__ == "__main__":
    
    np.random.seed(42)
    test_points = np.random.rand(1600000,4)
    pillarization = Pillarization()
    start_time = time.time()
    pillar_features, xy_discrete_pillars, num_valid_pillars, pillar_point_counts = pillarization.pillarize(test_points)
    print(f'Number of valid pillars: {num_valid_pillars}')
    print(f'Pillar features shape: {pillar_features.shape}')
    print(f'XY discrete pillars shape: {xy_discrete_pillars.shape}')
    print(f'Pillar point counts shape: {pillar_point_counts.shape}')

    print(f'Execution time: {time.time() - start_time} seconds')



































