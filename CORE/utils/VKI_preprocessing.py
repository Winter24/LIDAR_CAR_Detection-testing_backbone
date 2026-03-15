import numpy as np
import os
import sys 
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
import torch 
from CORE.utils.KITTI_utils import *
from CORE.dataloader.DATASET import KITTIDataset, inference_collate_fn
from torch.utils.data import DataLoader
from config import * 
from tqdm import tqdm
from Depth_part.main import DepthInference
from Bisenet.main_infer import Inference

config_seg = {
	"weight_path": "./Bisenet/weight/trial_0_miou_0.991178.pth",
    "config_path": "./Bisenet/configs/bisenetv2_city.py",
    "device" : "cuda",
}

config_depth = {
        "network_model": "e", 
        "checkpoint_path": "./Depth_part/models/e.pth.tar",
        "use_cpu": False
}


class SKIS:
    def __init__(self, device = 'cuda'):
        self.device = device
        self.load_model()
       

    def load_model(self):
        self.seg_model = Inference(**config_seg)
        self.depth_model = DepthInference(config_depth)


    def generate_VKI(self, batch_lidar, batch_image, batch_calib, thresh_hold=0.39):
        """
        batch_lidar: list of numpy arrays [(N1,4), (N2,4), ...] 
        batch_image: tensor (B,3,H,W) , not normalized
        batch_calib: list of Calibration instances (length B)
        
        Returns:
            vki_points_list: list of tensors [(N1,3), (N2,3), ...] cho từng sample trong batch
            [x, y, z, score_car, score_pedestrian, score_cyclist]
        """
        # print('SUM:', torch.sum(batch_image[0]))
        # exit()
        cls_seg_mask, prob_map = self.seg_model(batch_image) # cls_seg_mask: (B,H,W) 
                                                             # prob_map: (B,4,H,W)
        # img_test = batch_image.permute(0,2,3,1).cpu().numpy()[0]  # (B,H,W,3) , numpy
        # cv2.imwrite('debug_image.png', cv2.cvtColor(img_test, cv2.COLOR_RGB2BGR))
        # exit()
        mask_depth = self.depth_model(batch_lidar, batch_image, batch_calib)
       
        B = len(batch_calib)
        vki_points_list = []

        SEG_ID_to_VKI_CHANNEL = {
            1: 0,  # BiSeNet 'Car' (ID=2) -> VKI 'Vehicle' (channel 0)
            # 1: 1,  # BiSeNet 'Person' (ID=1) -> VKI 'Pedestrian' (channel 1)
            # 3: 2,  # BiSeNet 'bike' (ID=3) -> VKI 'Cyclist' (channel 2)
        }

        
        for b in range(B):
            calib = batch_calib[b]              # instance Calibration
            cls_seg_mask_b = cls_seg_mask[b]    # shape (H,W)
            prob_map_b = prob_map[b]            # shape (4,H,W) , 4 is num classes
            mask_depth_b = mask_depth[b,0]      # shape (H,W)

           
            combined_mask = torch.zeros_like(cls_seg_mask_b, dtype=torch.bool, device=self.device)

            for id_seg in SEG_ID_to_VKI_CHANNEL.keys():
                prob_for_id = prob_map_b[id_seg, :, :]
                mask = (cls_seg_mask_b == id_seg) & (prob_for_id > thresh_hold)
                combined_mask |= mask #.cpu().numpy()  

            number_valid_pixels = combined_mask.sum()
            if number_valid_pixels == 0:
                vki_points_list.append(torch.zeros((0,3 + NUM_VKI_FEATURES), dtype=torch.float32)) # 3 include:  x, y, z
                continue

            row_inds, col_inds = torch.where(combined_mask) # rows, cols --DEBUG 1
            
            depth_vals = mask_depth_b[combined_mask]
           
            final_scores = torch.zeros((number_valid_pixels, NUM_VKI_FEATURES), device=self.device) # (N, 3), 3 classes
            
            for seg_id, vki_channel in SEG_ID_to_VKI_CHANNEL.items():
        
                scores_for_id = prob_map_b[seg_id, combined_mask]
                final_scores[:, vki_channel] = scores_for_id
                
           
            uv_depth = torch.stack([col_inds.float(), row_inds.float(), depth_vals.float()], axis=1).cpu().numpy()  # shape (N,3)
            
            pts_velo = calib.project_IMAGE_to_VELO(uv_depth)          # numpy (N,3)
            pts_velo_tensor = torch.from_numpy(pts_velo).float()
            vki_enhanced = torch.cat([pts_velo_tensor, final_scores.cpu()], dim=1)
            
            vki_points_list.append(vki_enhanced)

        return vki_points_list




def save_point_to_bin(points, path):
    points.astype(np.float32).tofile(path)


if __name__ == '__main__':

    dataset_path = './Data_7/'
    VKI_OUTPUT_DIR = os.path.join(dataset_path, 'training', 'vki')
    if not os.path.exists(VKI_OUTPUT_DIR):
        os.makedirs(VKI_OUTPUT_DIR, exist_ok= True)

    skis_processor = SKIS()
    dataset = KITTIDataset(root_dir= dataset_path, task='training', mode= 'inference', used_vki= False)
    dataloader = DataLoader(
        dataset,
        batch_size=6,
        shuffle=False,
        collate_fn= inference_collate_fn,
        num_workers=12,
        pin_memory=True
    )

    for lidar_points_batch, images_batch, calibs_batch, sample_indices_batch in tqdm(dataloader,
                                                             total=len(dataloader),
                                                             desc = 'Generating VKI'):
        images_batch = images_batch.to(skis_processor.device)
        
        # print(f'Sample Indices Batch: {sample_indices_batch}')
        vki_points_list = skis_processor.generate_VKI(lidar_points_batch, images_batch ,calibs_batch)

        for vki_points_tensor, samples_idx in zip(vki_points_list, sample_indices_batch):
            
            vki_output_path = os.path.join(VKI_OUTPUT_DIR, '%06d.bin' % int(samples_idx))
            save_point_to_bin(vki_points_tensor.cpu().numpy(), vki_output_path)

    print("-----------VKI Generation Done!------------------------------------")












