import os
import numpy as np
import torch 
from torch.utils.data import Dataset, DataLoader, random_split
from CORE.utils.KITTI_utils import * 
from config import * 
from tqdm import tqdm
from CORE.utils.pillarization_ import Pillarization
import cv2
import random


pillar_instance = Pillarization(max_pillars=MAX_PILLARS, max_points_per_pillar=MAX_POINTS_PER_PILLAR)

def worker_init_fn(worker_id):
    
    seed = np.random.get_state()[1][0] + worker_id
    np.random.seed(seed)

    seed = random.getstate()[1][0] + worker_id
    random.seed(seed)


def my_collate_train_Voxel(batch):
    lidar_voxels = []
    vki_voxels = []
    labels = []
    all_sample_ids = []
    all_raw_objects_of_label = []
    for dict_raw_data, samp_id in batch:
        
        lidar_pts_rect = lidar_points_to_rect(dict_raw_data['point_clouds_origin'], dict_raw_data['calib'])

        voxel_point_cloud = torch.from_numpy(voxelize(point_cloud_rect=lidar_pts_rect)).float().permute(2, 0, 1)
        lidar_voxels.append(voxel_point_cloud)
        
        if 'vki_points' in dict_raw_data:
            vki_pts_rect = lidar_points_to_rect(dict_raw_data['vki_points'], dict_raw_data['calib'])
            vki_pts_for_voxel = np.zeros((vki_pts_rect.shape[0], 4), dtype=np.float32)
            vki_pts_for_voxel[:, :3] = vki_pts_rect[:, :3]
            vki_pts_for_voxel[:, 3] =  vki_pts_rect[:, 3]  # car score

            voxel_vki_point_cloud = torch.tensor(voxelize(point_cloud_rect=vki_pts_for_voxel)).float().permute(2, 0, 1)
            vki_voxels.append(voxel_vki_point_cloud)


        labels.append(torch.from_numpy(processing_label_vectorized(dict_raw_data['label_objects'], dict_raw_data['calib'])))
        all_raw_objects_of_label.append(dict_raw_data['label_objects'])
        all_sample_ids.append(samp_id)

    batch_lidar_voxels = torch.stack(lidar_voxels, dim=0) # (B, C, D, H, W)
    batch_vki_voxels = torch.stack(vki_voxels, dim=0) if len(vki_voxels) > 0 else None
    batch_labels = torch.stack(labels, dim=0)

    return  (batch_lidar_voxels, batch_vki_voxels, 
            batch_labels, 
            all_raw_objects_of_label, all_sample_ids)





def my_collate_train_Pillar(batch):
    """
    Collate function for training dataset. How to concatenate individual samples to a batch.
    Point Clouds and labels will be stacked along first dimension
    :param batch: list containing a dict of items for each sample
    {   
        'point_clouds_origin': point_clouds_origin, 
        'vki_points': vki_points, 
        'label_objects': label_objects, 
        'calib': calib, 
        'rgb': rgb
    }
    :return: batch data in desired form
    """
    
    all_lidar_pillar_features = []
    all_lidar_pillar_idxs = []
    all_lidar_num_valid = []
    all_lidar_point_counts = []

    all_vki_pillar_features = []
    all_vki_pillar_idxs = []
    all_vki_num_valid = []
    all_vki_point_counts = []

    all_labels = []
    sample_id_batch = []
    all_raw_objects_of_label= []

    for dict_raw_data , sample_id in batch:
        lidar_pts_rect = lidar_points_to_rect(dict_raw_data['point_clouds_origin'], dict_raw_data['calib'])

        lidar_feats, lidar_idxs, lidar_num, lidar_point_counts = pillar_instance.pillarize(lidar_pts_rect)

        all_lidar_pillar_features.append(torch.from_numpy(lidar_feats).float()) # (MAX_PILLARS, MAX_POINTS_PER_PILLAR, TOTAL_FEATURES + 5)
        all_lidar_pillar_idxs.append(torch.from_numpy(lidar_idxs).long()) # (MAX_PILLARS, 2)
        all_lidar_num_valid.append(int(lidar_num)) # int
        all_lidar_point_counts.append(torch.from_numpy(lidar_point_counts).long()) # (MAX_PILLARS,)

        if 'vki_points' in dict_raw_data:
 
            vki_pts_rect = lidar_points_to_rect(dict_raw_data['vki_points'], dict_raw_data['calib']) 
            vki_feats, vki_idxs, vki_num, vki_point_counts = pillar_instance.pillarize(vki_pts_rect)

            all_vki_pillar_features.append(torch.from_numpy(vki_feats).float()) # (P, N, 11)
            all_vki_pillar_idxs.append(torch.from_numpy(vki_idxs).long())
            all_vki_num_valid.append(int(vki_num))
            all_vki_point_counts.append(torch.from_numpy(vki_point_counts).long())


        all_labels.append(torch.from_numpy(processing_label_vectorized(dict_raw_data['label_objects'], dict_raw_data['calib'])).float())
        all_raw_objects_of_label.append(dict_raw_data['label_objects'])
        sample_id_batch.append(sample_id)

    batch_lidar_feats = torch.stack(all_lidar_pillar_features, dim=0) # (B, MAX_PILLARS, MAX_POINTS_PER_PILLAR, 4 + 5)
    batch_lidar_idxs = torch.stack(all_lidar_pillar_idxs, dim=0) # (B, MAX_PILLARS, 2)
    batch_lidar_nums = torch.tensor(all_lidar_num_valid, dtype=torch.long) # (B,)
    batch_lidar_point_counts = torch.stack(all_lidar_point_counts, dim=0).long() # (B, MAX_PILLARS)

    if len(all_vki_pillar_features) > 0:
        batch_vki_feats = torch.stack(all_vki_pillar_features, dim=0)
        batch_vki_idxs  = torch.stack(all_vki_pillar_idxs, dim=0)
        batch_vki_nums  = torch.tensor(all_vki_num_valid, dtype=torch.long)
        batch_vki_point_counts = torch.stack(all_vki_point_counts, dim=0).long()
    else:
        batch_vki_feats = None
        batch_vki_idxs = None
        batch_vki_nums = None
        batch_vki_point_counts = None

    batch_labels = torch.stack(all_labels, dim=0)

    return (batch_lidar_feats, batch_lidar_idxs, batch_lidar_nums, batch_lidar_point_counts,
            batch_vki_feats, batch_vki_idxs, batch_vki_nums, batch_vki_point_counts,
            batch_labels, 
            all_raw_objects_of_label, sample_id_batch)
    



def inference_collate_fn(batch):

    images = []
    calibs = []
    sample_ids = []
    lidar_points = []
    for dict_raw_data, _sample_id in batch:
        
        lidar_points.append(dict_raw_data['point_clouds_origin'])
        # lidar_points.append(xyzi_combined_points(dict_raw_data['point_clouds_origin'], dict_raw_data['vki_points']))
        images.append(torch.from_numpy(cv2.resize(dict_raw_data['rgb'], (INPUT_IMAGE_WIDTH, INPUT_IMAGE_HEIGHT))).permute(2, 0, 1).float()) # C, H, W
        calibs.append(dict_raw_data['calib'])
        sample_ids.append(_sample_id)

    images_batch = torch.stack(images, dim=0) # B, C, H, W
    return lidar_points ,images_batch, calibs, sample_ids
 

def my_collate_visualize_with_vki(batch):

    calibs = []
    sample_ids = []
    lidar_points = []
    vki_points = [] 
    labels = []

    for dict_raw_data, sample_id in batch:
        lidar_points.append(dict_raw_data['point_clouds_origin'])
        
        if 'vki_points' in dict_raw_data:
            vki_points.append(dict_raw_data['vki_points'])
        else:
            try:
                n_features = 3 + NUM_VKI_FEATURES
            except NameError:
                n_features = 4 # Dự phòng an toàn
            vki_points.append(np.array([]).reshape(0, n_features))
        
        calibs.append(dict_raw_data['calib'])
        labels.append(dict_raw_data['label_objects'])
        sample_ids.append(sample_id)

    return lidar_points, vki_points, labels, calibs, sample_ids


def my_collate_visualize(batch):
    
    calibs = []
    sample_ids = []
    lidar_points = []
    vki_points = []
    labels = []

    for dict_raw_data, sample_id in batch:
        lidar_points.append(dict_raw_data['point_clouds_origin'])
        vki_points.append(dict_raw_data['vki_points'])
        calibs.append(dict_raw_data['calib'])
        labels.append(dict_raw_data['label_objects'])
        sample_ids.append(sample_id)

    return lidar_points, vki_points, labels, calibs, sample_ids
    


class KITTIDataset(Dataset):
    def __init__(self, root_dir = 'Data/', task = 'training', mode = 'train_eval', 
                 num_samples_limit = None, fixed_calib=False, used_vki = True):
        '''
        Task : 'training' or 'testing'
        mode : 'train_eval' or 'inference'
        - Inference: return point clouds, image, calib, sample_idx for:
                    + Pre run creating VKI 
                    + Run inference or calculate FPS

        - Training or Validation or Testing: return point clouds, vki points, label objects, calib for
                    + training and validation in training
                    + Testing in evaluation to calculate mAP, AP
        '''
        self.root_dir = root_dir
        self.task = task
        self.mode = mode
        self.task_dir = os.path.join(self.root_dir, self.task)
        if not os.path.isdir(self.task_dir):
            raise FileNotFoundError(f'Cannot find {self.task_dir}')
        
        self.fixed_calib = fixed_calib
        self.used_vki = used_vki

        self.point_cloud_dir = os.path.join(self.task_dir, 'velodyne')
        self.calib_dir = os.path.join(self.task_dir, 'calib')
        self.label_dir = os.path.join(self.task_dir, 'label_2')
        self.image_dir = os.path.join(self.task_dir, 'image_2')
        self.vki_point_dir = os.path.join(self.task_dir, 'vki')

        self.all_idx_samples = sorted([f.split('.')[0] for f in os.listdir(self.point_cloud_dir)])
        self.all_idx_samples = self.all_idx_samples[:num_samples_limit] if num_samples_limit is not None else self.all_idx_samples 

    def __len__(self):
        return len(self.all_idx_samples)
    
    def __getitem__(self, index):

        sample_idx = self.all_idx_samples[index]
        samples = {}

        calib_path = os.path.join(self.calib_dir, '%06d.txt' % int(sample_idx))
        if self.fixed_calib:
            calib_path = os.path.join('/home/truong/Downloads/Data_7/training/calib/000001.txt')
        samples['calib'] = Calibration(calib_path)
        

        point_cloud_path = os.path.join(self.point_cloud_dir, '%06d.bin' % int(sample_idx))
        samples['point_clouds_origin'] = read_velo_file(point_cloud_path)


        if self.mode == 'inference':
            image_path = os.path.join(self.image_dir, '%06d.png' % int(sample_idx))
            samples['rgb'] = read_image(image_path)
            
            return samples, sample_idx
        
        elif self.mode == 'train_eval':
            
            label_path = os.path.join(self.label_dir, '%06d.txt' % int(sample_idx))
            samples['label_objects'] = read_label(label_path)

            if self.used_vki:
                vki_path = os.path.join(self.vki_point_dir, '%06d.bin' % int(sample_idx))
                samples['vki_points'] = read_velo_file(vki_path, n_per_point= 3 + NUM_VKI_FEATURES) # (N, 3 + NUM_VKI_FEATURES)
            
            # if self.get_sample_idx:
            #     return samples, sample_idx
            return samples, sample_idx
        
        else:
            raise ValueError(f'Invalid mode {self.mode}. Supported modes are "inference" and "train_eval".')        
    




def load_dataset(root='Data/', batch_size=1, train_val_split=0.9, test_set=False, used_vki = True, used_voxel = True, num_workers = 12, prefetch_factor = 4, seed=42):
    
    collage_fn =  my_collate_train_Voxel if used_voxel else  my_collate_train_Pillar

    if test_set:
        test_dataset = KITTIDataset(root_dir=root, task='testing', used_vki= used_vki, mode='train_eval')
        data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collage_fn,
                                 num_workers=num_workers, prefetch_factor=prefetch_factor, pin_memory=True, 
                                 worker_init_fn=worker_init_fn) # worker_init_fn=worker_init_fn
        return data_loader
    
    else:
        dataset = KITTIDataset(root_dir=root, task='training', used_vki= used_vki, mode='train_eval')

        n_images = dataset.__len__()
        n_train = int(train_val_split * n_images)
        n_val = n_images - n_train

        g = torch.Generator()
        g.manual_seed(seed)

        train_dataset, val_dataset = random_split(dataset, [n_train, n_val], generator=g)

        data_loader = {
            'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collage_fn,
                                num_workers=num_workers, prefetch_factor=prefetch_factor, pin_memory=True, 
                                worker_init_fn=worker_init_fn, generator=g),
            'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collage_fn,
                            num_workers=num_workers, prefetch_factor=prefetch_factor, pin_memory=True, 
                            worker_init_fn=worker_init_fn)
        }

        return data_loader


if __name__ == '__main__':
    dir = 'Data_7/'
    dataloader = load_dataset(root=dir, batch_size=6, test_set=False, used_vki= False, used_voxel= False, num_workers=8, prefetch_factor=None)
    # d = next(iter(dataloader))
    # print([t.shape if t is not None else None for t in d[:8]])
    # print([t.dtype if t is not None else None for t in d[:8]])

    for batch_id,(batch_lidar_feats, batch_lidar_idxs, batch_lidar_nums, batch_lidar_point_counts,
            batch_vki_feats, batch_vki_idxs, batch_vki_nums, batch_vki_point_counts,
            batch_labels, 
            all_raw_objects_of_label, sample_id_batch) in tqdm(enumerate(dataloader['train']), total = len(dataloader['train'])):
        
        assert batch_lidar_point_counts.shape == (batch_lidar_feats.shape[0], MAX_PILLARS)
        assert batch_lidar_idxs.shape == (batch_lidar_feats.shape[0], MAX_PILLARS, 2)
        assert batch_lidar_feats.dtype == torch.float32
        assert batch_lidar_idxs.dtype == torch.long
        assert batch_lidar_point_counts.dtype == torch.long
        
        computed_num_valid = (batch_lidar_point_counts > 0).sum(dim=1)   # or dim=-1

        assert torch.all(computed_num_valid >= batch_lidar_nums), "some num_valid_pillars seem larger than counts indicate"

        