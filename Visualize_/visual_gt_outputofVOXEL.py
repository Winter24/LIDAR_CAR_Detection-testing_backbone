import numpy as np
import matplotlib.pyplot as plt
import os 
from config import *
from CORE.dataloader.DATASET import load_dataset
from CORE.utils.KITTI_utils import *
import cv2

def create_gt_mask_at_input_res(label_objects, input_h, input_w):
    """
    Tạo ground truth mask (nhãn) trên lưới BEV có độ phân giải INPUT.
    Sử dụng logic rời rạc hóa y hệt như hàm voxelize để đảm bảo
    sự nhất quán tuyệt đối khi so sánh.
    
    Args:
        label_objects (list): Danh sách các đối tượng Object3D thô.
        calib_obj (Calibration): Đối tượng Calibration đã được tải.
        input_h (int): Chiều cao lưới BEV (INPUT_DIM_0).
        input_w (int): Chiều rộng lưới BEV (INPUT_DIM_1).
        
    Returns:
        np.ndarray: Một mask (input_h, input_w) với giá trị 1 tại các vị trí có đối tượng.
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

        x_corner_pixels = ((x_corners_world - VOX_X_MIN) // VOX_X_DIVISION).astype(np.int32) # cols 
        y_corner_pixels = (INPUT_DIM_0 - 1 - ((z_corners_world - VOX_Z_MIN) // VOX_Z_DIVISION)).astype(np.int32) # rows
        
        bbox_corners_pixels = np.vstack((x_corner_pixels, y_corner_pixels)).T  # (4, 2)
        
        hull = cv2.convexHull(bbox_corners_pixels)
        cv2.fillPoly(gt_mask, [hull], 1)
        
    return gt_mask


def visualize_input_and_label(data_loader, save_dir='./Visualizations', n_samples=5):

    print("Starting visualization. Press on plot window:")
    print("  'n' -> Next image (Next)")
    print("  's' -> Save image (Save)")
    print("  'q' -> Quit (Quit)")

    running_stats = {'running': True}

    def on_key(event, save_dir, batch_id, fig):
        if event.key == 'n':
            plt.close(fig)

        if event.key == 'q':
            running_stats['running'] = False
            plt.close(fig)

        if event.key == 's':
            save_path = os.path.join(save_dir, f'vis_sample_{batch_id}.png')
            fig.savefig(save_path)
            print(f'Saved visualization to {save_path}')
            plt.close(fig)
    
    os.makedirs(save_dir, exist_ok=True)

    for i, (batch_voxel, _, batch_label, batch_raw_object, batch_id) in enumerate(data_loader):
        if i >= n_samples:
            break

        print(f'Visualizing sample {i+1}/{n_samples}, Batch ID: {batch_id[0]}')

        input_voxel = batch_voxel[0].permute(1, 2, 0).cpu().numpy()  # (H, W, C)
        label_map = batch_label[0].cpu().numpy()    # (H, W, C)
        raw_labels_for_sample = batch_raw_object[0]
        print(f'Input voxel shape: {input_voxel.shape}, Label map shape: {label_map.shape}')
        
        input_h, input_w, _ = input_voxel.shape
        reflectance_map = input_voxel[:, :, -1]  
        # clsif_map = label_map[:, :, OUTPUT_DIM_REG:]  

        # combined_clsif = np.max(clsif_map, axis=-1)
        # resized_label_mask = cv2.resize(combined_clsif, (input_w, input_h), interpolation=cv2.INTER_NEAREST)
        # background_rgb = np.dstack([reflectance_map] * 3)
        # label_bool_mask = resized_label_mask.astype(bool)

        gt_mask_full_res = create_gt_mask_at_input_res(
            label_objects= raw_labels_for_sample,
            input_h= input_h,
            input_w= input_w
        )
        print('GT Mask Full Res Shape:', gt_mask_full_res.shape)
        label_bool_mask = gt_mask_full_res.astype(bool)

        background_rgb = np.dstack([reflectance_map] * 3)
        

        color_overlay = np.array([1.0, 0.0, 0.0]) 
        
        alpha = 0.3
        background_rgb[label_bool_mask] = (
            background_rgb[label_bool_mask] * (1.0 - alpha) + 
            color_overlay * alpha
        )
        
        
        fig,ax = plt.subplots(figsize=(12,12))
        ax.imshow(background_rgb)

        # fig,ax = plt.subplots(figsize=(12,12))

        # ax.imshow(reflectance_map, cmap='gray', vmin= 0, vmax=1)

        # masked_overlay = np.ma.masked_where(resized_label_mask == 0, resized_label_mask)
        # ax.imshow(masked_overlay, cmap = 'Reds', alpha = 0.5)
        ax.set_title(f'Alignment Check {i}/{n_samples} - Sample {batch_id[0]} , CameraRect)')
        ax.set_xlabel('X-rect (m)')
        ax.set_ylabel('Z-rect (m)- reversed')

        fig.canvas.mpl_connect(
            'key_press_event',
            lambda event: on_key(event, save_dir, batch_id[0], fig)
        )

        
        plt.show()

        if not running_stats['running']:
            print('Visualization terminated by user.')
            break

    




if __name__ == '__main__':

    # device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    batch_size = 1
    root_dir = './Data_7'
    data_loader = load_dataset(root=root_dir, batch_size=batch_size, used_vki=False, used_voxel=True,
                               num_workers=0, prefetch_factor=None, test_set= True) 

    visualize_input_and_label(data_loader, save_dir='./Visualize_/Visualizations_cam', n_samples=200)