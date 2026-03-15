import numpy as np
import matplotlib.pyplot as plt
import os 
from tqdm import tqdm
import cv2
from torch.utils.data import DataLoader

# Import từ các file của bạn
from config import *
from CORE.dataloader.DATASET import KITTIDataset , my_collate_visualize_with_vki
from CORE.utils.KITTI_utils import *



# --------------------------------------------------
#

# Hàm này giữ nguyên từ file visual_input_output.py
def create_gt_mask_at_input_res(label_objects, input_h, input_w):
    """
    Tạo ground truth mask (nhãn) trên lưới BEV có độ phân giải INPUT.
    (Hàm này giữ nguyên, copy từ file visual_input_output.py)
    """
    gt_mask = np.zeros((input_h, input_w), dtype=np.uint8)
    
    label_objs = [obj for obj in label_objects if obj.class_ in TARGET_CLASSES]
    if len(label_objs) == 0:
        return gt_mask

    locations_np = np.array([obj.t for obj in label_objs], dtype=np.float32) # (N, 3)
    dimensions_np = np.array([[obj.length, obj.width, obj.height] for obj in label_objs], dtype=np.float32) # (N, 3)
    rys_np = np.array([obj.ry for obj in label_objs], dtype=np.float32) # (N,)
    corners_of_boxes_3d = compute_boxes_3d_vectorized(dimensions_np, rys_np, locations_np, scale=1.0) # (N, 8, 3)
    num_objects = corners_of_boxes_3d.shape[0]

    for i in range(num_objects):
        corners_lower_plane_2d_camera = corners_of_boxes_3d[i, 4:8, :]
        x_corners_world = corners_lower_plane_2d_camera[:, 0] # (4,)
        z_corners_world = corners_lower_plane_2d_camera[:, 2] # (4,)
        
        # Công thức chuyển đổi từ mét sang pixel (giống hệt voxelize)
        x_corner_pixels = ((x_corners_world - VOX_X_MIN) // VOX_X_DIVISION).astype(np.int32) # cols 
        y_corner_pixels = (INPUT_DIM_0 - 1 - ((z_corners_world - VOX_Z_MIN) // VOX_Z_DIVISION)).astype(np.int32) # rows
        
        bbox_corners_pixels = np.vstack((x_corner_pixels, y_corner_pixels)).T  # (4, 2)
        hull = cv2.convexHull(bbox_corners_pixels)
        cv2.fillPoly(gt_mask, [hull], 1)
        
    return gt_mask


def project_raw_points_to_bev_grid(points_velo, calib, h, w):
    """
    Hàm mới: Chiếu các điểm thô (velo) lên lưới BEV (h, w).
    Sử dụng logic từ hàm 'voxelize'
    """
    if points_velo.shape[0] == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    # 1. Chuyển sang RECT
    points_rect = lidar_points_to_rect(points_velo.copy(), calib) # (N, 4)

    # 2. Lọc FOV (giống hệt voxelize)
    mask = (points_rect[:, 0] > VOX_X_MIN) & (points_rect[:, 0] < VOX_X_MAX) & \
           (points_rect[:, 1] > VOX_Y_MIN) & (points_rect[:, 1] < VOX_Y_MAX) & \
           (points_rect[:, 2] > VOX_Z_MIN) & (points_rect[:, 2] < VOX_Z_MAX)
    points_rect_fov = points_rect[mask]
    
    if points_rect_fov.shape[0] == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    # 3. Lấy tọa độ x, z
    pxs = points_rect_fov[:, 0] # Tọa độ X (mét)
    pzs = points_rect_fov[:, 2] # Tọa độ Z (mét)

    # 4. Tính toán chỉ số pixel (giống hệt voxelize)
    qxs_rows = (INPUT_DIM_0 - 1 - ((pzs - VOX_Z_MIN) // VOX_Z_DIVISION)).astype(np.int32) # rows
    qys_cols = ((pxs - VOX_X_MIN) // VOX_X_DIVISION).astype(np.int32) # cols
    
    # 5. Lọc các điểm nằm ngoài lưới (phòng trường hợp tính toán sai)
    valid_mask = (qxs_rows >= 0) & (qxs_rows < h) & (qys_cols >= 0) & (qys_cols < w)
    
    return qxs_rows[valid_mask], qys_cols[valid_mask]


# ----- HÀM VISUALIZE ĐÃ SỬA ĐỔI HOÀN TOÀN -----
def visualize_raw_points_and_label(data_loader, save_dir='./Visualizations', n_samples=5):
    """
    Vẽ CÁC ĐIỂM THÔ (LiDAR, VKI) và GT Boxes lên một lưới BEV 2D.
    """

    print("Starting BEV raw point visualization. Press on plot window:")
    print("  'n' -> Next image (Next)")
    print("  's' -> Save image (Save)")
    print("  'q' -> Quit (Quit)")

    running_stats = {'running': True}

    def on_key(event, save_dir, batch_id, fig):
        if event.key == 'n': plt.close(fig)
        if event.key == 'q':
            running_stats['running'] = False
            plt.close(fig)
        if event.key == 's':
            save_path = os.path.join(save_dir, f'vis_sample_{batch_id}.png')
            fig.savefig(save_path)
            print(f'Saved visualization to {save_path}')
            plt.close(fig)
    
    os.makedirs(save_dir, exist_ok=True)

    # Lấy kích thước BEV từ config
    input_h, input_w = INPUT_DIM_0, INPUT_DIM_1

    for i, (batch_lidar, batch_vki, batch_labels, batch_calibs, batch_ids) in enumerate(tqdm(data_loader, total=min(n_samples, len(data_loader)))):
        if i >= n_samples: break

        sample_id_str = batch_ids[0]
        print(f'Visualizing sample {i+1}/{n_samples}, Batch ID: {sample_id_str}')

        # 1. Lấy dữ liệu thô từ batch (batch_size=1)
        lidar_pts_velo = batch_lidar[0]   # (N, 4) - Velo frame
        vki_pts_velo = batch_vki[0]     # (M, 3 + k) - Velo frame
        raw_labels_for_sample = batch_labels[0]
        calib = batch_calibs[0]

        # 2. Tạo ảnh nền ĐEN
        background_rgb = np.zeros((input_h, input_w, 3), dtype=np.float32)

        # 3. Chiếu LiDAR thô (Màu Trắng)
        lidar_rows, lidar_cols = project_raw_points_to_bev_grid(lidar_pts_velo, calib, input_h, input_w)
        if lidar_rows.size > 0:
            background_rgb[lidar_rows, lidar_cols, :] = [1.0, 1.0, 1.0] # Màu Trắng
            print(f"  > Vẽ {len(lidar_rows)} điểm LiDAR (Trắng)")

        # 4. Chiếu VKI thô (Màu Xanh)
        vki_rows, vki_cols = project_raw_points_to_bev_grid(vki_pts_velo, calib, input_h, input_w)
        if vki_rows.size > 0:
            background_rgb[vki_rows, vki_cols, :] = [0.0, 0.0, 1.0] # Màu Xanh
            print(f"  > Vẽ {len(vki_rows)} điểm VKI (Xanh)")

        # 5. Lấy Ground Truth Mask (Màu Đỏ) (Giống file gốc)
        gt_mask_full_res = create_gt_mask_at_input_res(
            label_objects= raw_labels_for_sample,
            input_h= input_h,
            input_w= input_w
        )
        gt_bool_mask = gt_mask_full_res.astype(bool)
        
        color_overlay_gt = np.array([1.0, 0.0, 0.0]) # Màu đỏ cho GT
        alpha_gt = 0.3
        
        # Áp dụng overlay GT
        background_rgb[gt_bool_mask] = (
            background_rgb[gt_bool_mask] * (1.0 - alpha_gt) + 
            color_overlay_gt * alpha_gt
        )
        print(f'  > Vẽ {np.sum(gt_bool_mask)} pixels GT (Đỏ)')
        
        # 6. Vẽ
        fig,ax = plt.subplots(figsize=(12,12))
        ax.imshow(background_rgb) # Vẽ ảnh đã được tô màu
        
        ax.set_title(f'Raw Points BEV - Sample {sample_id_str}\nWhite=LiDAR, Blue=VKI, Red=GT')
        ax.set_xlabel('X-rect (m)')
        ax.set_ylabel('Z-rect (m)- reversed')

        fig.canvas.mpl_connect(
            'key_press_event',
            lambda event: on_key(event, save_dir, sample_id_str, fig)
        )
        
        plt.show()

        if not running_stats['running']:
            print('Visualization terminated by user.')
            break

if __name__ == '__main__':

    batch_size = 1 
    root_dir = './Data_7' 
    
    print(f"Loading dataset từ: {root_dir}")
    
    try:
        
        test_dataset = KITTIDataset(
            root_dir=root_dir, 
            task='training',
            used_vki=True,      
            mode='train_eval'  
        )
        print(f"Tìm thấy {len(test_dataset)} samples.")

        
        data_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            collate_fn=my_collate_visualize_with_vki, # <--- DÙNG HÀM COLLATE THÔ
            num_workers=0,
            pin_memory=True
        )

        visualize_raw_points_and_label(data_loader, save_dir='./Visualize_/Visualizations_Raw_Points_BEV', n_samples=200)

    except FileNotFoundError as e:
        print(f"\n[LỖI] Không tìm thấy thư mục dữ liệu: {e}")
    except Exception as e:
        print(f"\n[LỖI] Đã xảy ra lỗi: {e}")