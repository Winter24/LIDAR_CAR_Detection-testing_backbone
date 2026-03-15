import cv2
import numpy as np
from config import * 

#------------------------ READ FILE --------------------
def read_velo_file(path, dtype = np.float32, n_per_point= 4):
    points = np.fromfile(path, dtype= dtype)
    points = points.reshape(-1, n_per_point)
    return points

def read_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def read_label(path):
    labels = [line.rstrip() for line in open(path)]
    labels = [l for l in labels if l.split(' ')[0] != 'DontCare']
    labels_Object = [Object3D(line) for line in labels]
    return labels_Object


# ------------------------ 3D BOX UTILITIES --------------------

# rotation around y-axis
def rot_y(t):
    c = np.cos(t)
    s = np.sin(t)
    N = t.shape[0]
    rot_matrix = np.zeros((N, 3, 3), dtype=np.float32)

    rot_matrix[:, 0, 0] = c
    rot_matrix[:, 0, 2] = s
    rot_matrix[:, 1, 1] = 1
    rot_matrix[:, 2, 0] = -s
    rot_matrix[:, 2, 2] = c
    return rot_matrix
    
def rot_y_old(t):
    c = np.cos(t)
    s = np.sin(t)
    R = np.array([[c, 0, s],
                  [0, 1, 0],
                  [-s, 0, c]])
    return R

# project 3D points to image plane
def project_to_image(pts_3d, P):
    """
    Project 3d points to image plane.
    :param pts_3d: nx3 matrix
    :param P: 3x4 projection matrix
    :return: nx2 matrix
    """
    n = pts_3d.shape[0]
    pts_3d_extend = np.hstack((pts_3d, np.ones((n, 1))))
    pts_2d = np.dot(pts_3d_extend, np.transpose(P))  # nx3
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    return pts_2d[:, 0:2]



def compute_box_3d(label, P, scale=1.0):
    """
    Takes an object and a projection matrix (P) and projects the 3d bounding box into the image plane.
    :param label: 3d label object
    :param P: projection matrix
    :param scale: scale the bounding box
    :return: corners_2d: (8,2) array in left image coord.
             corners_3d: (8,3) array in in rect camera coord.
    """

    # compute rotational matrix around yaw axis
    R = rot_y_old(label.ry)

    # 3d bounding box dimensions in camera coordinates
    l = label.length * scale
    w = label.width * scale
    h = label.height * scale

    # 3d bounding box corners,   
    #             A     B      C      D     A'    B'     C'     D' 
    x_corners = [ l/2,  l/2,  -l/2,  -l/2,  l/2,  l/2,  -l/2,  -l/2]
    y_corners = [  -h,   -h,    -h,    -h,    0,    0,     0,     0]
    z_corners = [-w/2,  w/2,   w/2,  -w/2, -w/2,  w/2,   w/2,  -w/2]
    # print('Rotation matrix: \n',R)
    # print('vstack xyz: \n', np.vstack([x_corners, y_corners, z_corners]))
    # sys.exit()

    # rotate theo y-axis of local coordinate 
    corners_3d = np.dot(R, np.vstack([x_corners, y_corners, z_corners])) 
    # and translate 3d bounding box to camera coordinate 
    corners_3d[0, :] = corners_3d[0, :] + label.t[0]
    corners_3d[1, :] = corners_3d[1, :] + label.t[1]
    corners_3d[2, :] = corners_3d[2, :] + label.t[2]

    # only draw 3d bounding box for objects in front of the camera
    if np.any(corners_3d[2, :] < 0.1):
        corners_2d = None
        return corners_2d, np.transpose(corners_3d)

    # project the 3d bounding box into the image plane
    corners_2d = project_to_image(np.transpose(corners_3d), P)
    return corners_2d, np.transpose(corners_3d)



# ---------------------------- NEW Processing LABELs -----------------------------

def processing_label_vectorized(label_objects: list, calib) -> np.ndarray:
    '''
    Args:
        label_objects (list): List of Object3D
        calib (Calibration): Calibration object
    return:
        target_map (np.ndarray): shape [OUTPUT_DIM_0, OUTPUT_DIM_1, OUTPUT_DIM_REG + OUTPUT_DIM_CLA]
                                       
    '''
    target_map = np.zeros((OUTPUT_DIM_0, OUTPUT_DIM_1, OUTPUT_DIM_REG + OUTPUT_DIM_CLA), dtype=np.float32) # h,w, c

    
    label_objs = [obj for obj in label_objects if obj.class_ in TARGET_CLASSES]
    if len(label_objs) == 0:
        return target_map
    
    locations_np = np.array([obj.t for obj in label_objs], dtype=np.float32) # (N, 3)
    dimensions_np = np.array([[obj.length, obj.width, obj.height] for obj in label_objs], dtype=np.float32) # (N, 3)
    rys_np = np.array([obj.ry for obj in label_objs], dtype=np.float32) # (N,)

    corners_of_boxes_3d = compute_boxes_3d_vectorized(dimensions_np, rys_np, locations_np, scale=1.0) # (N, 8, 3)
    
    encode_boxes_to_bev_grid(target_map, corners_of_boxes_3d, locations_np, dimensions_np, rys_np, label_objs)
 
    return target_map


def compute_boxes_3d_vectorized(dimensions_lwh: np.ndarray, rys: np.ndarray, location_tx_y_z: np.ndarray ,scale=1.0) -> np.ndarray:
    '''
    Calculate 3D bounding box 8 corners for multiple objects in a vectorized manner.
    Args:
        dimensions_lwh (np.ndarray): shape (N, 3) with columns (length, width, height)
        rys (np.ndarray): shape (N,) yaw angles in radians
        location_tx_y_z (np.ndarray): shape (N, 3) with columns (tx, ty, tz)
        scale (float): Scaling factor for box dimensions

    Return:
        boxes_3d (np.ndarray): shape (N, 8, 3) where N is number of labels, in camera coordinates
    '''
    rot_y_matrices = rot_y(rys)  # (N, 3, 3)

    dimensions_lwh = dimensions_lwh * scale
    l, w, h = dimensions_lwh[:, 0], dimensions_lwh[:, 1], dimensions_lwh[:, 2]

    N = dimensions_lwh.shape[0]
    corners_3d = np.zeros((N, 8, 3), dtype=np.float32)
    # Y-down: y_local = 0 (đáy), y_local = -h (đỉnh)
    corners_3d[:, 0, :] = np.vstack([l/2, -h, -w/2]).T  # A top
    corners_3d[:, 1, :] = np.vstack([l/2, -h, w/2]).T   # B top
    corners_3d[:, 2, :] = np.vstack([-l/2, -h, w/2]).T  # C top
    corners_3d[:, 3, :] = np.vstack([-l/2, -h, -w/2]).T # D top
    corners_3d[:, 4, :] = np.vstack([l/2, np.zeros(N), -w/2]).T   # A' bottom
    corners_3d[:, 5, :] = np.vstack([l/2, np.zeros(N), w/2]).T    # B' bottom
    corners_3d[:, 6, :] = np.vstack([-l/2, np.zeros(N), w/2]).T   # C' bottom
    corners_3d[:, 7, :] = np.vstack([-l/2, np.zeros(N), -w/2]).T  # D' bottom

    rotated_corners_3d = rot_y_matrices @ corners_3d.transpose(0, 2, 1)  # (N, 3, 3) @ (N, 3, 8) -> (N, 3, 8)
    corners_3d = rotated_corners_3d.transpose(0, 2, 1)  # (N, 8, 3)
    
    location_tx_y_z = location_tx_y_z[:, np.newaxis, :]  # (N, 1, 3)
    corners_3d += location_tx_y_z  # (N, 8, 3) + (N, 1, 3) -> (N, 8, 3)
    return corners_3d 


def encode_boxes_to_bev_grid(target_map: np.ndarray, corners_3d: np.ndarray, locations: np.ndarray, dimensions: np.ndarray, rys: np.ndarray, label_objects: list) -> np.ndarray:
    '''
    Args:
        target_map (np.ndarray): shape [OUTPUT_DIM_0, OUTPUT_DIM_1, OUTPUT_DIM_REG + OUTPUT_DIM_CLA]
                                       (H, W, 7)
        corners_3d (np.ndarray): shape (N, 8, 3) in camera coordinates
        locations (np.ndarray): shape (N, 3) with columns (tx, ty, tz)
        dimensions (np.ndarray): shape (N, 3) with columns (length, width, height)
        rys (np.ndarray): shape (N,) yaw angles in radians
        label_objects (list): List of Object3D
    '''
    
    num_objects = corners_3d.shape[0]
    downsample_ratio_Z = INPUT_DIM_0 / OUTPUT_DIM_0
    downsample_ratio_X = INPUT_DIM_1 / OUTPUT_DIM_1

    height_pixel  = VOX_Z_DIVISION * downsample_ratio_Z
    width_pixel = VOX_X_DIVISION * downsample_ratio_X

    # Create coordinate grid of pixel centers in camera coordinates for output map
    x_grid_m = np.arange(OUTPUT_DIM_1) *  width_pixel  + VOX_X_MIN + (width_pixel  /2)
    y_grid_m = VOX_Z_MAX - np.arange(OUTPUT_DIM_0) * height_pixel - (height_pixel / 2)
    
    cols_grid, rows_grid = np.meshgrid(x_grid_m, y_grid_m) # (OUTPUT_DIM_0, OUTPUT_DIM_1)
    
    for i in range(num_objects):
        class_name = label_objects[i].class_
        class_id = TARGET_CLASSES.index(class_name)
        ry_i = rys[i]
        loca_i = locations[i]
        dim_i = dimensions[i]
        
        corners_lower_plane_2d_camera = corners_3d[i, 4:8, :]
        x_corners_world = corners_lower_plane_2d_camera[:, 0]
        z_corners_world = corners_lower_plane_2d_camera[:, 2]

        # Convert world coordinates(meters) to pixel coordinates in BEV map
        x_corner_pixels = ((x_corners_world - VOX_X_MIN) / width_pixel).astype(np.int32) # cols 
        y_corner_pixels = (OUTPUT_DIM_0 - 1 - ((z_corners_world - VOX_Z_MIN) / height_pixel)).astype(np.int32) # rows
        bbox_corners_pixels = np.vstack((x_corner_pixels, y_corner_pixels)).T  # (4, 2)
        
        classification_mask = np.zeros((OUTPUT_DIM_0, OUTPUT_DIM_1), dtype = np.uint8)
        hull = cv2.convexHull(bbox_corners_pixels)
        cv2.fillPoly(classification_mask, [hull], 1)
        channel_idx = OUTPUT_DIM_REG + class_id
        target_map[:, :, channel_idx] = np.maximum(target_map[:, :, channel_idx], classification_mask)

        center_x_cam = loca_i[0]
        center_z_cam = loca_i[2]

        dx = center_x_cam - cols_grid
        dz = center_z_cam - rows_grid

        mask_boolean = (classification_mask == 1)
        
        regression_values = np.zeros((np.sum(mask_boolean), OUTPUT_DIM_REG), dtype=np.float32)
        
        regression_values[:, 0] = dx[mask_boolean]
        regression_values[:, 1] = dz[mask_boolean]
        regression_values[:, 2] = loca_i[1]  # y center
        regression_values[:, 3] = np.log(dim_i[1]) # w
        regression_values[:, 4] = np.log(dim_i[0]) # l
        regression_values[:, 5] = np.log(dim_i[2]) # h 
        regression_values[:, 6] = np.cos(ry_i)
        regression_values[:, 7] = np.sin(ry_i)

        target_map[mask_boolean, :OUTPUT_DIM_REG] = regression_values 

    pos_reg_mask = np.sum(target_map[:, :, OUTPUT_DIM_REG:], axis= -1) > 0
    target_map[pos_reg_mask, :OUTPUT_DIM_REG] = (target_map[pos_reg_mask, :OUTPUT_DIM_REG] - REG_MEAN) / REG_STD




def inver_matrix(RT_matrix):
    inv_RT = np.zeros((3, 4), dtype=RT_matrix.dtype)
    inv_RT[0:3, 0:3] = np.transpose(RT_matrix[0:3, 0:3])
    inv_RT[0:3, 3] = np.dot(-np.transpose(RT_matrix[0:3, 0:3]), RT_matrix[0:3, 3])
    return inv_RT

class Object3D(object):
    def __init__(self, label_line):
        data = label_line.split(' ')
        data[1:] = [float(x) for x in data[1:]]

        # extract label, truncation, occlusion
        self.class_ = data[0]  # 'Car', 'Pedestrian', ...
        self.truncation = data[1]  # truncated pixel ratio [0..1] 
        self.occlusion = int(data[2])  # 0=visible, 1=partly occluded, 2=fully occluded, 3=unknown
        self.alpha = data[3]  # object observation angle [-pi..pi]

        # extract 2d bounding box in 0-based coordinates
        self.xmin = data[4]  # left
        self.ymin = data[5]  # top
        self.xmax = data[6]  # right
        self.ymax = data[7]  # bottom
        self.box2d = np.array([self.xmin, self.ymin, self.xmax, self.ymax])

        # extract 3d bounding box information
        self.height = data[8]  # box height
        self.width = data[9]  # box width
        self.length = data[10]  # box length (in meters)
        self.t = (data[11], data[12], data[13])  # location (x,y,z) in camera coord.
        self.ry = data[14]  # yaw angle (around Y-axis in camera coordinates) [-pi..pi]
        self.difficult = self.get_difficulty_lv()

    def get_difficulty_lv(self):
        height = float(self.ymax) - float(self.ymin) + 1 

        if height >= 40 and self.truncation <= 0.15 and self.occlusion == 0: #
            return 0  # Easy
        elif height >= 25 and self.truncation <= 0.3 and self.occlusion <= 1: #
            return 1  # Moderate
        elif height >= 25 and self.truncation <= 0.5 and self.occlusion <= 2: #
            return 2  # Hard
        else:
            return -1 # Unknown

    def print_object(self):
        print('Type, truncation, occlusion, alpha: %s, %d, %d, %f' % \
              (self.class_, self.truncation, self.occlusion, self.alpha))
        print('2d bbox (x0,y0,x1,y1): %f, %f, %f, %f' % \
              (self.xmin, self.ymin, self.xmax, self.ymax))
        print('3d bbox h,w,l: %f, %f, %f' % \
              (self.height, self.width, self.length))
        print('3d bbox location, ry: (%f, %f, %f), %f' % \
              (self.t[0], self.t[1], self.t[2], self.ry))

class Calibration(object):
    def __init__(self, path):
        calibs = self.read_calib_file(path)
        self.P = calibs['P2']
        self.Velo2Cam = calibs['Tr_velo_to_cam']
        self.Cam2Velo = inver_matrix(self.Velo2Cam)
        self.R0 = calibs['R0_rect']

        # Camera intrinsics and extrinsics
        self.c_u = self.P[0, 2]
        self.c_v = self.P[1, 2]
        self.f_u = self.P[0, 0]
        self.f_v = self.P[1, 1]
        self.b_x = self.P[0, 3] / (-self.f_u)  # relative
        self.b_y = self.P[1, 3] / (-self.f_v)

    @staticmethod
    def read_calib_file(path):
        matrixes = {}
        with open(path, 'r') as f:
            for line in f.readlines():
                if ':' in line:
                    key, value = line.split(':', 1)
                    try:
                        if key == 'R0_rect':
                            matrixes[key] = np.array([float(x) for x in value.split()]).reshape(3, 3)
                        else:
                            matrixes[key] = np.array([float(x) for x in value.split()]).reshape(3, 4)
                    except ValueError:
                        print('ERROR calib')
                        continue
        return matrixes


# ----------------------------- Transfor Matrix -----------------------------
    # Preprocessing points for Depth Completion Model
    def homo(self, points):
        n = points.shape[0]
        return np.hstack((points, np.ones((n,1))))
    

    def project_VELO_to_CAM(self,pts_3d_velo):
        pts_3d_velo = self.homo(pts_3d_velo)
        return pts_3d_velo @ self.Velo2Cam.T
    
    def project_CAM_to_RECT(self, pts_3d_ref):
        return pts_3d_ref @ self.R0.T
    
    def project_VELO_to_RECT(self, pts_3d_velo):
        pts_3d_ref = self.project_VELO_to_CAM(pts_3d_velo)
        return self.project_CAM_to_RECT(pts_3d_ref)

    def project_RECT_to_IMAGE(self, pts_3d_rect):
        pts_3d_rect = self.homo(pts_3d_rect)
        pts_2d_homo = pts_3d_rect @ self.P.T

        depth = pts_2d_homo[:, 2]
        pts_2d= pts_2d_homo[:, 0:2] / depth[:, np.newaxis]
        valid_idxs = depth > 0
        return pts_2d[valid_idxs], depth[valid_idxs]

    def project_VELO_to_IMAGE(self, pts_3d_velo):
        pts_3d_rect = self.project_VELO_to_RECT(pts_3d_velo)
        return self.project_RECT_to_IMAGE(pts_3d_rect)
    


    # Postprocessing points for Depth Completion output
    def project_IMAGE_to_RECT(self, uv_depth):
        '''
        uv_depth (N,3): with 3 column u, v(of Seg branch), and Depth(of Depth Completion)

        
        P2_rect = [f2_u,  0,      c2_u,  -f2_u b2_x;
                    0,    f2_v,   c2_v,  -f2_v b2_y;
                    0,    0,         1,           0]
                 = K * [1|t]

        f2_u, f2_v: focal length in u(Ngang) and v(Doc) direction
        c2_u, c2_v: principal point in u(Ngang) and v(Doc) direction
        b2_x, b2_y: baseline in u(Ngang) and v(Doc) direction


        return : (N, 3) array in rect camera coord.
        '''
        u = uv_depth[:, 0]
        v = uv_depth[:, 1]
        depth = uv_depth[:, 2]

        x_cam_rect = (u - self.c_u) * depth / self.f_u + self.b_x
        y_cam_rect = (v - self.c_v) * depth / self.f_v + self.b_y

        return np.vstack((x_cam_rect, y_cam_rect, depth)).T

    def project_RECT_to_CAM(self, pts_3d_rect):
        '''
        Converts (N, 3) points from Rectified coordinates (X_rect) to Camera 0 coordinates (X_cam0).

        Logical Explanation:
        1. The FORWARD transformation (Cam 0 -> Rect) using column vectors (3x1) is:
           X_rect_col = R0 * X_cam0_col

        2. The REVERSE transformation (Rect -> Cam 0) we need is:
           X_cam0_col = (R0^-1) * X_rect_col

        3. Since R0 is an orthogonal rotation matrix, its inverse is its transpose:
           R0^-1 = R0.T

        4. Therefore, the REVERSE transformation with column vectors is:
           X_cam0_col = R0.T * X_rect_col  <--- Mathematical logic

        5. HOWEVER, our NumPy code uses row vectors (N, 3).
           The conversion rule from column-vector math to row-vector code is:
           If   [Y_col = A * X_col]  (Math notation)
           Then [Y_row = X_row @ A.T] (NumPy notation)

        6. Applying this rule to our transformation from Step 4:
           - Math:    X_cam0_col = (R0.T) * X_rect_col
           - Here:    A = R0.T
           - And:     X_row = pts_3d_rect
           - NumPy:   Y_row = X_row @ A.T
           - Becomes: X_cam0_row = pts_3d_rect @ (R0.T).T

        7. Since (R0.T).T = R0, the final correct NumPy implementation is:
           return pts_3d_rect @ self.R0

        :param pts_3d_rect: (N, 3) array of rectified camera coordinates.
        :return: (N, 3) array of camera 0 coordinates.
        '''
        return pts_3d_rect @ self.R0


    def project_CAM_to_VELO(self, pts_3d_cam):
        '''
        return : (N, 3) array in velodyne coord.
        '''
        pts_3d_cam = self.homo(pts_3d_cam)
        return pts_3d_cam @ self.Cam2Velo.T 


    def project_IMAGE_to_VELO(self, uv_depth):
        '''
        return : (N, 3) array in velodyne coord.
        '''
        pts_3d_rect = self.project_IMAGE_to_RECT(uv_depth)
        pts_3d_cam = self.project_RECT_to_CAM(pts_3d_rect)

        return self.project_CAM_to_VELO(pts_3d_cam)



########################
# Voxelize Point Cloud #
########################
def voxelize(point_cloud_rect):
    """
    :param point_cloud_rect: (N, 4) với [x_rect, y_rect, z_rect, intensity]
    :return: voxelized grid
    """
    # print('Before FOV: ', point_cloud_rect.shape)
    # remove all points outside the pre-specified FOV
    mask = (point_cloud_rect[:, 0] > VOX_X_MIN) & (point_cloud_rect[:, 0] < VOX_X_MAX) & \
           (point_cloud_rect[:, 1] > VOX_Y_MIN) & (point_cloud_rect[:, 1] < VOX_Y_MAX) & \
           (point_cloud_rect[:, 2] > VOX_Z_MIN) & (point_cloud_rect[:, 2] < VOX_Z_MAX)
    point_cloud_rect = point_cloud_rect[mask]

    # print('after FOV: ',point_cloud_rect.shape)
    # create separate vectors for x, y, z coordinates and the reflectance value
    pxs = point_cloud_rect[:, 0]
    pys = point_cloud_rect[:, 1] # day la cac toa do thuc , co the do bang met
    pzs = point_cloud_rect[:, 2]
    prs = point_cloud_rect[:, 3]
    
    # convert CAM-RECT coordinates to voxel indices
    qxs = (INPUT_DIM_0 - 1 - ((pzs - VOX_Z_MIN) // VOX_Z_DIVISION)).astype(np.int32) # rows
    qys = ((pxs - VOX_X_MIN) // VOX_X_DIVISION).astype(np.int32) # cols
    qzs = ((pys - VOX_Y_MIN) // VOX_Y_DIVISION).astype(np.int32) # heights
    # quantized = np.dstack((qxs, qys, qzs, prs)).squeeze() # qxs , qys, qzs, prs la 4 cot , shape la (1, N, 4) sau do squeeze thanh (N, 4)

    # create empty voxel grid and reflectance image
    voxel_grid = np.zeros(shape=(INPUT_DIM_0, INPUT_DIM_1, INPUT_DIM_2-1), dtype=np.float32)
    reflectance_image = np.zeros(shape=(INPUT_DIM_0, INPUT_DIM_1), dtype=np.float32)
    reflectance_count = np.zeros(shape=(INPUT_DIM_0, INPUT_DIM_1), dtype=np.float32)

    # iterate over each point to fill occupancy grid and compute reflectance image
    for i in range(len(qxs)):
        qx, qy, qz, pr = qxs[i], qys[i], qzs[i], prs[i]

        if (0 <= qx < INPUT_DIM_0) and (0 <= qy < INPUT_DIM_1):  
            if 0 <= qz < INPUT_DIM_2 - 1:  # ensure voxel index is within bounds
                voxel_grid[qx, qy, qz] = 1      # o voxel nao co IT NHAT 1 pothoc ve se co gia tri = 1
        
        reflectance_image[qx, qy] += pr # accumulate reflectance values for each xy position of voxels    
        reflectance_count[qx, qy] += 1        # count numbers of point for each xy position of voxels

    # take average over reflection of xy position
    reflectance_count = np.where(reflectance_count == 0, 1, reflectance_count)
    reflectance_image /= reflectance_count

    voxel_output = np.dstack((voxel_grid, reflectance_image))

    return voxel_output



# ---------------------------- VKI GENERATION -----------------------------







def lidar_points_to_rect(pts, calib):
    # print("before: ",pts[:5, :3])
    pts_rect = calib.project_VELO_to_RECT(pts[:, :3])
    pts[:, :3] = pts_rect
    # print("after: ",pts[:5, :3])
    
    return pts


def format_xyzi_pts(pts):
    num_points = pts.shape[0]
    pts_formatted = np.zeros((num_points, 4), dtype= np.float32)
    if pts.shape[1] == 4:
        pts_formatted[:, :4] = pts[:, :4]
    else:
        pts_formatted[:, :3] = pts[:, :3]
    return pts_formatted


def xyzi_combined_points__to_rect(lidar_pts, vki_pts, calib):
    '''
    lidar_pts: shape [N, 4] -> (x, y, z, intensity)
    vki_pts: shape [M, 3 + n_score_class] -> (x, y, z, + n_score_class)
    Combine two point clouds with the same format [x, y, z, intensity]
    '''
    lidar_pts_formatted = format_xyzi_pts(lidar_pts)
    vki_pts_formatted = format_xyzi_pts(vki_pts)
    combined_points = np.vstack((lidar_pts_formatted, vki_pts_formatted))
    
    pts_rect = calib.project_VELO_to_RECT(combined_points[:, :3])
    combined_points[:, :3] = pts_rect

    return combined_points


if __name__ == '__main__':
    label_path = './Data_7/training/label_2/000002.txt'
    calib_path = './Data_7/training/calib/000002.txt'
    label_objects = read_label(label_path)
    calib_object = Calibration(calib_path)
    
    target_map = processing_label_vectorized(label_objects, calib_object)
    print(target_map.shape)
    # target_map = processing_labels(label_objects, calib_object)

   