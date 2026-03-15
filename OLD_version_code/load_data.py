from torch.utils.data import Dataset, DataLoader, random_split
import torch
import os
import cv2
import kitti_utils
from config import *
import time



############################
# custom collate functions #
############################

def my_collate_test(batch):
    """
    Collate function for test dataset. How to concatenate individual samples to a batch.
    Point Clouds will be stacked along first dimension, labels and calibration objects will be returned as a list
    :param batch: list containing a tuple of items for each sample
    :return: batch data in desired form
    """
    point_clouds = []
    labels = []
    calibs = []
    for tuple_id, tuple in enumerate(batch):
        point_clouds.append(tuple[0])
        labels.append(tuple[1])
        calibs.append(tuple[2])

    point_clouds = torch.stack(point_clouds)
    return point_clouds, labels, calibs


def my_collate_train(batch):
    """
    Collate function for training dataset. How to concatenate individual samples to a batch.
    Point Clouds and labels will be stacked along first dimension
    :param batch: list containing a tuple of items for each sample
    :return: batch data in desired form
    """
    point_clouds = []
    labels = []
    # print('Shape of batch: ', len(batch))
    for tuple_id, tuple in enumerate(batch):
        point_clouds.append(tuple[0])
        labels.append(tuple[1])
    # print('Shape of point cloude: ', len(point_clouds))
    # print('Shape of firts batch point cloud: ', point_clouds[0].shape)
    # print('Demo:', point_clouds[0])
    point_clouds = torch.stack(point_clouds)
    labels = torch.stack(labels)
    # print('Shape of point cloude stacked: ', point_clouds.shape)
    # print('Shape of labels stacked: ', labels.shape)
    # print('Demo: ', point_clouds[0])
    return point_clouds, labels


########################
# compute pixel labels #
########################

def compute_pixel_labels(regression_label, classification_label, label, bbox_corners_camera_coord):

    angle_rad = label.ry  # rotation of bounding box
    center_x_m = label.t[0]
    center_y_m = label.t[2]
    length_m = label.length
    width_m = label.width
   
    bbox_corners_x = bbox_corners_camera_coord[:4, 0]
    bbox_corners_y = bbox_corners_camera_coord[:4, 2]
    
    corners_x_px = ((bbox_corners_x - VOX_Y_MIN) // VOX_Y_DIVISION).astype(np.int32)
    corners_y_px = (INPUT_DIM_0 - ((bbox_corners_y - VOX_X_MIN) // VOX_X_DIVISION)).astype(np.int32)
    bbox_corners = np.vstack((corners_x_px, corners_y_px)).T
    
    canvas = np.zeros((INPUT_DIM_0, INPUT_DIM_1, 3))
    canvas = cv2.fillPoly(canvas, pts=[bbox_corners], color=(255, 255, 255))
    # cv2.imwrite('Canvas.png', canvas)
    # sys.exit()
    canvas_resized = cv2.resize(canvas, (OUTPUT_DIM_1, OUTPUT_DIM_0), interpolation=cv2.INTER_NEAREST) # (OUTPUT_DIM_1, OUTPUT_DIM_0, 3)
    bbox_mask = np.where(np.sum(canvas_resized, axis=2) == 765, 1, 0).astype(np.uint8)[:, :, np.newaxis] # (h,w) -> (h,w,1)
    
    # x_lin la W (width) trong BEV grid (tuong ung truc X cua camera), y_lin la H (height) trong BEV grid (tuong ung truc Z cua camera)
    x_lin = np.linspace(VOX_Y_MIN, VOX_Y_MAX-0.4, OUTPUT_DIM_1) # 0.4 la so tinh chinh giup tao mot chuoi cac toa do ung voi canh cua moi Pixel tren ban do output
    y_lin = np.linspace(VOX_X_MAX, VOX_X_MIN+0.4, OUTPUT_DIM_0) # => 0.4 chinh la buoc nhay cua moi o => moi o pixel ung voi o (0.4m x 0,4m) ngoai thuc te 
    px_x, px_y = np.meshgrid(x_lin, y_lin)
    
    #                            [cos(ry),           sin(ry),          dx,          dy,          log(w),           log(l)]
    target = np.array([[np.cos(angle_rad), np.sin(angle_rad), -center_x_m, -center_y_m, np.log(width_m), np.log(length_m)]])
    target = np.tile(target, (OUTPUT_DIM_0, OUTPUT_DIM_1, 1))
    
    target[:, :, 2] += px_x # -center_x_m + px_x = dx
    target[:, :, 3] += px_y # -center_y_m + px_y = dy
    
    target = (target - REG_MEAN) / REG_STD
    
    # Chi giu lay nhung gia tri cua pixel trong bounding box(pixel = 1)
    target *= bbox_mask

    # Update thong tin vao trong ban do tong trong moi lan lap qua 1 label
    regression_label += target
    classification_label += bbox_mask

    return regression_label, classification_label



class PointCloudDataset(Dataset):
    def __init__(self, root_dir, split='training', device=torch.device('cuda'), show_times=True, get_image=False):

        self.show_times = show_times  # debug
        self.get_image = get_image  # load camera image
        self.device = device
        self.root_dir = root_dir
        self.split = split
        self.split_dir = os.path.join(root_dir, 'training')

        if split == 'training':
            self.num_samples = 6481 #6481
        elif split == 'testing':
            self.num_samples = 1000
        else:
            print('Unknown split: %s' % split)
            exit(-1)

        self.lidar_dir = os.path.join(self.split_dir, 'velodyne')
        self.calib_dir = os.path.join(self.split_dir, 'calib')
        self.label_dir = os.path.join(self.split_dir, 'label_2')
        self.image_dir = os.path.join(self.split_dir, 'image_2')

        self.sample_idxs = sorted([int( fname.split('.')[0]) for fname in os.listdir(self.lidar_dir)])
        # self.num_samples =  #len(self.sample_idxs)

    def __len__(self):
      
        return self.num_samples

    def __getitem__(self, index):
        
        sample_id = self.sample_idxs[index]
        lidar_filename = os.path.join(self.lidar_dir, '%06d.bin' % sample_id)
        
        lidar_data = kitti_utils.load_velo_scan(lidar_filename)

        voxel_point_cloud = torch.tensor(kitti_utils.voxelize(point_cloud=lidar_data)).float()
        # print(voxel_point_cloud.shape)
        # sys.exit()
        voxel_point_cloud = voxel_point_cloud.permute([2, 0, 1])
        # print('Point cloud shape: ', voxel_point_cloud.shape)
        if self.get_image:
            image_filename = os.path.join(self.image_dir, '%06d.png' % sample_id)
            image = kitti_utils.get_image(image_filename)
        
        calib_filename = os.path.join(self.calib_dir, '%06d.txt' % sample_id)
        calib = kitti_utils.Calibration(calib_filename)
        # calib.project_velo_to_rect(lidar_data[:2, :3])
        
        label_filename = os.path.join(self.label_dir, '%06d.txt' % sample_id)
        labels = kitti_utils.read_label(label_filename)

        if self.split == 'training':
           
            regression_label = np.zeros((OUTPUT_DIM_0, OUTPUT_DIM_1, OUTPUT_DIM_REG)) # h,w, c
            classification_label = np.zeros((OUTPUT_DIM_0, OUTPUT_DIM_1, OUTPUT_DIM_CLA)) # h, w, 1 

            for label in labels:
                if label.type == 'Car':
                    _, bbox_corners_camera_coord = kitti_utils.compute_box_3d(label, calib.P, scale=1.0)
                    regression_label, classification_label = compute_pixel_labels\
                        (regression_label, classification_label, label, bbox_corners_camera_coord)
            
            regression_label = torch.tensor(regression_label).float()
            classification_label = torch.tensor(classification_label).float()
            training_label = torch.cat((regression_label, classification_label), dim=2)

            return voxel_point_cloud, training_label
        else:
            if self.get_image:
                return image, voxel_point_cloud, labels, calib
            else:
                return voxel_point_cloud, labels, calib



def load_dataset_(root='Data/', batch_size=1, train_val_split=0.9, test_set=False,
                 device=torch.device('cuda'), show_times=False):
        
    dataset = PointCloudDataset(root_dir=root, device=device, split='training' if not test_set else 'testing', show_times=show_times)

    n_images = dataset.__len__()
    n_train = int(train_val_split * n_images)
    n_val = n_images - n_train

    train_dataset, val_dataset = random_split(dataset, [n_train, n_val])

    data_loader = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=my_collate_train,
                            num_workers=8, pin_memory=True),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=my_collate_train,
                          num_workers=8, pin_memory=True)
    }

    if test_set:
        test_dataset = PointCloudDataset(root_dir=root, device=device, split='testing')
        data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=my_collate_test,
                                 num_workers=8, drop_last=True, pin_memory=True) 

    return data_loader


if __name__ == '__main__':
    
    root_dir = '/home/truong/Downloads/Data/'
    batch_size = 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_loader = load_dataset_(root=root_dir, batch_size=batch_size, device=device, show_times=True)['train']

    for batch_id, (batch_data, batch_labels) in enumerate(data_loader):
        print('Batch ID:', batch_id)
        pass
    print('Finished loading dataset')
