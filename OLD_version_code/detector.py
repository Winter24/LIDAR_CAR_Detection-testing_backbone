import torch
import numpy as np
import cv2
from OLD_version_code.evaluate_model import *  
import kitti_utils  
from CORE.backbone.PIXORMobileNet import PIXORMobileNet
from load_data import PointCloudDataset 
from OLD_version_code.evaluate_model import *



def show_legend(image, ground_truth_color, prediction_color, idx):


    text1 = 'Ground Truth'
    text2 = 'Prediction'
    text3 = 'Point Cloud Index: {:d}'.format(idx)
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.7
    thickness = 1
    size1 = cv2.getTextSize(text1, font, font_scale, thickness)
    size2 = cv2.getTextSize(text2, font, font_scale, thickness)
    size3 = cv2.getTextSize(text3, font, font_scale, thickness)
    rectangle = cv2.rectangle(image, (20, 20),
                              (20 + max(size1[0][0], size2[0][0], size3[0][0]) + 10,
                               20 + size1[0][1] + size2[0][1] + size3[0][1] + 20),
                              (200, 200, 200), 1)
    cv2.putText(rectangle, text3, (25, 25 + size3[0][1]), font, font_scale, (100, 100, 100), 1)
    cv2.putText(rectangle, text1, (25, 30 + size1[0][1] + size3[0][1]), font, font_scale, ground_truth_color, 1)
    cv2.putText(rectangle, text2, (25, 35 + size1[0][1] + size2[0][1] + size3[0][1]), font, font_scale, prediction_color, 1)

    return image




if __name__ == '__main__':

    root_dir = '/home/truong/Downloads/Data_7/'   
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dataset = PointCloudDataset(root_dir, split='testing', get_image=True)
    # ids = np.arange(0, dataset.__len__()) 
    ids = [29]
    # pixor = PIXORMobileNet().to(device)
    # model_path = '/home/truong/LIDAR_Vehicles_detection/autonomous_vehicle/Models/PIXORMobileNet_lr0005_36_700_800/11_epoch.pt'
    # pixor.load_state_dict(torch.load(model_path, map_location=device))
    # pixor.eval()
    # dir_model, _, _ = get_backbone_name(model_path)

    # if not os.path.exists(f'Images/Detections/{dir_model}'):
    #     os.makedirs(f'Images/Detections/{dir_model}')
    #     print(f'Create directory Images/Detections/{dir_model}:', os.path.exists(f'Images/Detections/{dir_model}'))

    for id in ids:

        camera_image, point_cloud, labels, calib = dataset.__getitem__(id)
        point_cloud = point_cloud.to(device)
        point_cloud = point_cloud.unsqueeze(0)
        # predictions = pixor(point_cloud)
        # predictions = np.transpose(predictions.detach().cpu().numpy(), (0, 2, 3, 1))
        # # Get final bounding box predictions
        # final_box_predictions = process_predictions(predictions, confidence_threshold=0.5)
        ground_truth_color = (80, 127, 255)
        prediction_color = (255, 127, 80)
        point_cloud = point_cloud[0].detach().cpu().numpy().transpose((1, 2, 0))
        bev_image = kitti_utils.draw_bev_image(point_cloud)
        for i, label in enumerate(labels):
            if label.type != 'DontCare':
                bbox_corners_image_coord, bbox_corners_camera_coord = kitti_utils.compute_box_3d(label, calib.P)
                # print(f'{i}: ', 0 if bbox_corners_camera_coord is None else bbox_corners_camera_coord.shape)
                bev_image = kitti_utils.draw_projected_box_bev(bev_image, bbox_corners_camera_coord, color=ground_truth_color)
                if bbox_corners_image_coord is not None:
                    camera_image = kitti_utils.draw_projected_box_3d(camera_image, bbox_corners_image_coord, color=ground_truth_color)
       
        # if final_box_predictions is not None:
        #     for prediction in final_box_predictions:
        #         bbox_corners_camera_coord = np.reshape(prediction[2:], (2, 4)).T
            
        #         bbox_corners_camera_coord = np.tile(bbox_corners_camera_coord, (2, 1))
        #         bbox_y_camera_coord = np.array([[0., 0., 0., 0., 1.65, 1.65, 1.65, 1.65]]).T
        #         bbox_corners_camera_coord = np.hstack((bbox_corners_camera_coord, bbox_y_camera_coord))
        #         switch_indices = np.argsort([0, 2, 1])
        #         bbox_corners_camera_coord = bbox_corners_camera_coord[:, switch_indices]
        #         bbox_corners_image_coord = kitti_utils.project_to_image(bbox_corners_camera_coord, calib.P)

                
        #         bev_img = kitti_utils.draw_projected_box_bev(bev_image, bbox_corners_camera_coord, color=prediction_color, confidence_score=prediction[1])
                
        #         if bbox_corners_image_coord is not None:
        #             camera_image = kitti_utils.draw_projected_box_3d(camera_image, bbox_corners_image_coord, color=prediction_color)

      
        # bev_image = show_legend(bev_image, ground_truth_color, prediction_color, id)

        print('Index: ', id)
        cv2.imwrite(f'Images/Detections/detection_id_{id}.png', bev_image) # {dir_model}


