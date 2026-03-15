import numpy as np
import pickle
import torch
from tqdm import tqdm
from typing import List, Tuple, Dict
from CORE.utils.KITTI_utils import * 
from CORE.dataloader.DATASET import load_dataset
from CORE.backbone.VIMONet import VoxelViMoNet, ViMoNet
from OLD_version_code.evaluate_model import param_model
from config import * 

from shapely.geometry import Polygon
from shapely.errors import GEOSException
from pytorch3d.ops import box3d_overlap
from scipy.optimize import linear_sum_assignment

import random
import json
import os 

class Evaluate:
	def __init__(self):
		self.config()
		"""
		flow:
		model output
		-> box extraction:
			*input: tensor (b, reg+clss, h, w)
			*output: numpy [(l, 9)] * b where l is number box for each batch
		-> nms 
			*input: [(l, 9)] * b
			2d/3d iou caculate: get (1, l, 9) * b and delivery [(1, j, j)] * clss
			*output: [(h, 9)] * b where h is number box after nms
		-> box matching
			*input: [(h, 9)] * b and [(k, 9)] * b
			2d/3d iou caculate: get (1, h, 9) * b and  (1, k, 9) * b and delivery [(1, h, k)] * clss
			hungarian: get (1, h, k) and delivery (1, max(h, k), 4)
			range caculate: get (1, z, 4) and delivery (1, z, 4)
			*output: [(m, 2, 11)] * batch
		-> mAP calculation (precision, recall)
		"""

	def config(self, coor_sys = 3, p_threshold = 0.5, nms_threshold = 0.01, iou_threshold = 0.5, hungarian_beta = 0.0):
		self.coor_system = coor_sys 
		self.p_threshold = p_threshold
		self.nms_threshold = nms_threshold
		self.iou_threshold = iou_threshold
		self.hungarian_beta = hungarian_beta

	def boxs_extraction(self, input_tensor: torch.Tensor) -> List[np.ndarray]: 
		"""
		Get the output of the model with shape (B, C, H, W) and process to get the sorces, classes, and bouding boxes of the object with return values (p, c, x, y, z, l, h, w, y)  
		
		INPUT:  
			input_tensor: a logic list take from model (b, OUTPUT_DIM_REG + OUTPUT_DIM_CLA , h, w)  
		OUTPUT:  
			box_list: a list of extracted boxes [(l, 9)] * b, where l is number of box for each batch  
		"""
		if input_tensor.ndim != 4:
			raise ValueError("Input tensor must be 4D (B, C, H, W).")
		if input_tensor.shape[1] != OUTPUT_DIM_REG + OUTPUT_DIM_CLA:
			raise ValueError(f"Input tensor channel dimension must be {OUTPUT_DIM_REG + OUTPUT_DIM_CLA}.")

		input_np = input_tensor.permute(0, 2, 3, 1).cpu().numpy()
		batch_size = input_tensor.shape[0]

		downsample_ratio_Z = INPUT_DIM_0 / OUTPUT_DIM_0
		downsample_ratio_X = INPUT_DIM_1 / OUTPUT_DIM_1

		height_pixel  = VOX_Z_DIVISION * downsample_ratio_Z
		width_pixel = VOX_X_DIVISION * downsample_ratio_X

		# Create coordinate grid of pixel centers in camera coordinates for output map
		x_grid_m = np.arange(OUTPUT_DIM_1) *  width_pixel  + VOX_X_MIN + (width_pixel  /2)
		y_grid_m = VOX_Z_MAX - np.arange(OUTPUT_DIM_0) * height_pixel - (height_pixel / 2)
		
		cols_grid, rows_grid = np.meshgrid(x_grid_m, y_grid_m) # (OUTPUT_DIM_0, OUTPUT_DIM_1)

		batch_boxes_list = []

		for b in range(batch_size):
			frame_data = input_np[b]
			
			pos_mask = np.any(frame_data[:, :, OUTPUT_DIM_REG:] > self.p_threshold * 0.6, axis=-1)
			frame_data[pos_mask, :OUTPUT_DIM_REG] = frame_data[pos_mask, :OUTPUT_DIM_REG] * REG_STD + REG_MEAN

			class_scores = frame_data[:,:, OUTPUT_DIM_REG:]
			scores = np.max(class_scores, axis=-1)
			classes = np.argmax(class_scores, axis=-1)

			positive_mask = scores > self.p_threshold
			
			if not np.any(positive_mask):
				batch_boxes_list.append(np.empty((0, 9)))
				continue 

			ys, xs = np.where(positive_mask)

			dx = frame_data[ys, xs, 0]
			dz = frame_data[ys, xs, 1]
			y_cen = frame_data[ys, xs, 2]
			w = np.exp(frame_data[ys, xs, 3])
			l = np.exp(frame_data[ys, xs, 4])
			h = np.exp(frame_data[ys, xs, 5])
			cos_ry = frame_data[ys, xs, 6]
			sin_ry = frame_data[ys, xs, 7]

			x_cen = cols_grid[ys, xs] + dx 
			z_cen = rows_grid[ys, xs]+ dz 
			ry = np.arctan2(sin_ry, cos_ry)

			box_scores = scores[ys, xs]
			box_classes = classes[ys, xs]

			boxes = np.vstack([box_scores,
							   box_classes,
							   x_cen, y_cen, z_cen, 
							   l, w, h, 
							   ry]).T
			
			batch_boxes_list.append(boxes)

		return batch_boxes_list # [(l, 9)] * b

	def iou_calculate(self, A_set: np.ndarray, B_set: np.ndarray) -> List[np.ndarray]: 
		"""
		Calculate the IoU matrix of two set A_set and B_set with number of box k and l expectively, return a maxtrix for each class
		
		INPUT:  
			A_set: the array of A set (1, k, 9), 9 is (p, clss, x, y, z, l, w, h, ry)
			B_set: the array of B set (1, l, 9)  
		OUTPUT:  
			iou_matrix: the list matrix IoU of A_set (row) and B_set (col) for all classes, [(1, n, m)] * OUTPUT_DIM_CLA(uni_class)
			uni_class: array of class have in sample
		"""
		uni_class = np.union1d(A_set[..., 1].ravel(), B_set[..., 1].ravel())
		
		iou_matrix = []
		for clss in uni_class: 
			A = A_set[A_set[..., 1] == clss]
			B = B_set[B_set[..., 1] == clss]
			
			if self.coor_system == 2:
				
				boxes_a = self._get_polygon(A[:, :])  # (1, n, 4, 2)
				boxes_b = self._get_polygon(B[:, :])  # (1, m, 4, 2)

				if boxes_a.shape[1] == 0 or boxes_b.shape[1] == 0:
					iou_matrix.append(np.zeros((1, boxes_a.shape[1], boxes_b.shape[1]), dtype=np.float64))
					continue

				iou_2d = self._iou_2(boxes_a, boxes_b)  # (1, n, m)
				iou_matrix.append(iou_2d)
				
			else:
				boxes_a = self._get_polygon(A[:, :])  # (1, n, 8, 3)
				boxes_b = self._get_polygon(B[:, :])  # (1, m, 8, 3)

				if boxes_a.shape[1] == 0 or boxes_b.shape[1] == 0:
					iou_matrix.append(np.zeros((1, boxes_a.shape[1], boxes_b.shape[1]), dtype=np.float64)) 
					continue

				tensor_a = torch.from_numpy(boxes_a[0]).to("cuda" if torch.cuda.is_available() else "cpu").float()
				tensor_b = torch.from_numpy(boxes_b[0]).to("cuda" if torch.cuda.is_available() else "cpu").float()
				
				iou_3d = box3d_overlap(tensor_a, tensor_b)[1].unsqueeze(0)  # (1, n, m)
				iou_3d = iou_3d.cpu().numpy()
				iou_matrix.append(iou_3d)
		
		return iou_matrix, uni_class  # [(1, n, m)] * uni_class
	
	def _iou_2(self, boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray: 
		"""
		Calculate 2D IoU, the return a matrix that combine from boxes1 and boxes2  
		
		INPUT:  
			boxes1: the list of box corner for one class, n boxes, 4 corners, 2 values x,y (b, n, 4, 2)
			boxes2: the list of box corner for one class, m boxes, 4 corners, 2 values x,y (b, m, 4, 2)
		OUTPUT:  
			iou_2_m: the matrix of the combine IoU for two boxes list (b, n, m), each values is IoU
		"""
		if boxes_a.ndim != 4 or boxes_b.ndim != 4:
			raise ValueError("Inputs must be 4D arrays.")
		if boxes_a.shape[0] != boxes_b.shape[0] or boxes_a.shape[2:] != (4, 2) or boxes_b.shape[2:] != (4, 2):
			raise ValueError(f"Input shapes are incompatible. Got a={boxes_a.shape} and b={boxes_b.shape}")

		b, n, _, _ = boxes_a.shape
		m = boxes_b.shape[1]
		iou_matrix = np.zeros((b, n, m), dtype=np.float64)  # (b, n, m)

		for i in range(b):
			for j in range(n):
				poly_a = Polygon(boxes_a[i, j]) # shape :(4,2)
				area_a = poly_a.area

				for k in range(m):
					poly_b = Polygon(boxes_b[i, k])
					area_b = poly_b.area
					try:
						intersection_area = poly_a.intersection(poly_b).area
						union_area = area_a + area_b - intersection_area
						iou_matrix[i, j, k] = intersection_area / union_area if union_area > 1e-6 else 0.0
					except GEOSException:
						iou_matrix[i, j, k] = 0.0

		return iou_matrix  # (b, n, m)


	def _get_polygon(self, box_9_params: np.ndarray) -> np.ndarray: 
		"""
		Decode the box with 9 values to the bb vertices  

		INPUT: 
			box_9_params: the box with 9 values (j, 9)  
		OUTPUT:  
			polygon: the box with it vertices (1, j, 8, 3) if 3D else is (1, j, 4, 2)
		"""
		_, _, x, y, z, l, w, h, ry = box_9_params.T  # Each has shape (j,)

		if self.coor_system == 2:
			x_corners = np.array([ l/2,  l/2, -l/2, -l/2]).T
			z_corners = np.array([ -w/2, w/2, w/2,  -w/2]).T # shape (num_boxes, 4)
			
			cos_r = np.cos(ry)
			sin_r = np.sin(ry)
			
			x_rot = cos_r[..., None] * x_corners + sin_r[..., None] * z_corners # None to add new axis for broadcasting in final
			z_rot = -sin_r[..., None] * x_corners + cos_r[..., None] * z_corners
			
			corners = np.stack([x_rot + x[..., None], z_rot + z[..., None]], axis=-1)
			corners = np.expand_dims(corners, axis=0)
			
			# shape (b, j, 4, 2)
			return corners

		else:
			zero_j = np.zeros_like(h)
			x_corners = np.array([-l/2,  l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2])
			z_corners = np.array([-w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2,  w/2])
			y_corners = np.array([zero_j, zero_j, zero_j, zero_j,   -h,   -h,   -h,   -h])
			
			cos_r = np.cos(ry)
			sin_r = np.sin(ry)

			x_rot =  cos_r[None, :]*x_corners + sin_r[None, :]*z_corners
			z_rot = -sin_r[None, :]*x_corners + cos_r[None, :]*z_corners
			
			corners = np.stack([
				x_rot.T + x[..., None],
				y_corners.T + y[..., None],
				z_rot.T + z[..., None]
			], axis=-1)  # (b, j, 8, 3)
			corners = np.expand_dims(corners, axis=0)
			
			return corners
		
	def sort_clss_p(self, boxes: np.ndarray) -> np.ndarray: 
		# Sort the boxes by CLSS and P
		score = boxes[..., 0]
		clss = boxes[..., 1].astype(int)
		order = np.lexsort((-score, clss))
		return boxes[order] # (l, 9)
	
	def non_max_suppression(self, boxes_list: List[np.ndarray]) -> List[np.ndarray]:
		"""
		Get the boxes list with shape [(l, 9)] * b and perform non max suppresion for 3D or 2D box, the return values is a list of filtered boxes  
		
		INPUT:  
			boxes_list: a list of boxes that need to be processed [(l, 9)] * b
		OUTPUT:
			boxes: a list of filtered boxes [(h, 9)] * b, h is number of box after nms, and class is sorted continuously
		"""
		filtered_boxes_list = []
		for boxes_in_one_sample in tqdm(boxes_list, desc="Step 2/6: Non-Max Suppression", unit="batch"):
			if boxes_in_one_sample.shape[0] == 0:
				filtered_boxes_list.append(boxes_in_one_sample)
				continue	
			
			boxes = self.sort_clss_p(boxes_in_one_sample) # Sort increasingly by class and decreasingly by score
			boxes_ = np.expand_dims(boxes, axis=0)  # Shape: (1, l, 9)
			
			iou_matrix_list, uni_class = self.iou_calculate(boxes_, boxes_)  # [(1, n, n)] * OUTPUT_DIM_CLA where n=number box of same class 
			
			all_keep_indices = []
			for i, clss in enumerate(uni_class):
				class_mask = (boxes[..., 1] == clss) 
				class_indices = np.where(class_mask)[0]
	
				if len(class_indices) == 0:
					continue
				
				# class_boxes = boxes[class_indices]

				iou_matrix = iou_matrix_list[i].squeeze(0)
				np.fill_diagonal(iou_matrix, 0)

				suppressed = set()
				keep_indices = []

				for iou_indice, original_idx in enumerate(class_indices): # iou_indice: box idx(row) in iou matrix
					if original_idx in suppressed:						  # original_idx: box idx real in class_indices of class considering....
						continue

					keep_indices.append(original_idx)

					iou_row = iou_matrix[iou_indice, :] # Shape: (n,)
					# iou_col = iou_matrix[..., iou_indice]
					
					overlap_indices = np.where(iou_row > self.nms_threshold)[0]  # shape: (k,)
					overlap_indices = class_indices[overlap_indices]
					suppressed.update(overlap_indices)

				all_keep_indices.extend(keep_indices)
			
			all_keep_indices = sorted(set(all_keep_indices))
			filtered_boxes_list.append(boxes[all_keep_indices]) # done for one sample : (h,9)
			
		return filtered_boxes_list

	def boxes_matching(self, label_boxes: List, prediction_boxes: List[np.ndarray], iou=0.5, beta=0.0) -> List[np.ndarray]:
		"""
		Get the label Object and prediction data and conver format label, handle matching, return list of batch, each box containt (p, clss, iou, range)
		
		INPUT:  
			label_boxes: a unprocessed label Object with format [List[Object3D] * num_sample]
			prediction_boxes: a predicted output take from model with format [(k, 9)] * b
		OUTPUT:  
			formatted_pred_matches: Dict{class_id: np.array(num_predictions, 4) * num_classes}
													4 include: score(np.float32), iou(np.float32), range(np.float32), difficulty_level(np.float32)
			formatted_gtruths_info: Dict{class_id: np.array(num_gt, 2) * num_classes}
													2 include: z_coordinate_of_gt(np.float32), difficulty_level(np.float32)
		""" 

		
		label_boxes_11_cols = self._convert_labels_to_array_11_cols(label_boxes)
		parsed_list = self.hungarian_matching(label_full=label_boxes_11_cols, predict_set=prediction_boxes, iou_thres=0.15, beta=beta)  
		# parsed_set: is the list of parsed pair for each batch [(m, 2, 11)] * batch including 11 values : score,     class, x, y, z, l, w, h, ry, iou,       range for PREDICT
		#  																				   and 11 values : score(=1), class, x, y, z, l, w, h, ry, occlution, difficult for LABEL
		formatted_pred_matches, formatted_gtruths_info = self._format_box_matches_for_metrics(parsed_list)

		return formatted_pred_matches, formatted_gtruths_info  # Dict{class_id: np.array(num_predictions, 4) * num_classes}
																# Dict{class_id: np.array(num_gt, 2) * num_classes}



	def _convert_labels_to_array_11_cols(self, list_List_Object: List):
		'''
		INPUT:
				List of List of Object in one sample * total_sampple

		OUTPUT: [(k, 11)] * num_data with k is num boxes of one sample, 
										  11 include [score, class, x, y, z, l, w, h, ry, difficulty_level, occlution]
		'''
		all_boxes_list_of_samples = []
		for list_object_sample in tqdm(list_List_Object, desc="Step 3/6: Converting Labels to Array", unit="batch"):
			list_objects = [obj for obj in list_object_sample if obj.class_ in TARGET_CLASSES]

			if not list_objects:
				all_boxes_list_of_samples.append(np.empty((0,11)))
				continue

			data_list = []
			for obj in list_objects:
				data_list.append((
					1.0,  
					TARGET_CLASSES.index(obj.class_),
					obj.t[0],  
					obj.t[1],  
					obj.t[2],  
					obj.length, 
					obj.width,  
					obj.height, 
					obj.ry,
					obj.occlusion,
					obj.difficult
				))

			boxes = np.array(data_list, dtype= np.float32)
			all_boxes_list_of_samples.append(boxes)

		return all_boxes_list_of_samples



	def hungarian_matching(self, label_full: List[np.ndarray], predict_set: List[np.ndarray], iou_thres=0.0, beta=0.0) -> List[np.ndarray]:
		"""
		Perform the Hungarian matching alogrithm to enhance overall value and return 1-1 matching  

		INPUT:  
			label_full: the array set of label data [(h, 11)] * b , 11 is (p, clss, x, y, z, l, w, h, ry, occlution, difficult)
			predict_set: the array set of predict dat [(k, 9)] * b  
			beta: the value allow the contribute of center disparity  
		OUTPUT:  
			pair_set: is the list of parsed pair for each batch [(m, 2, 11)] * batch including 11 values of label (include 9 values, occlution, difficult) and predict (9 values, iou, range)
		"""
		match_list = []
		range_list = self._range_calculate(predict_set)  # [(l)] * b

		for b in tqdm(range(len(label_full)), desc="Step 4/6: Hungarian Matching", unit="batch"):
			label_11 = label_full[b]
			label_set = label_11[..., :9]
			out_array = []

			label_boxes = label_set
			predict_boxes = predict_set[b]
			range_values = range_list[b]

			if label_boxes.shape[0] == 0 or predict_boxes.shape[0] == 0:
				# fa = np.full((max(label_set.shape[0], predict_set[b].shape[0]),2, 11), -1.0)
				# match_list.append(fa)
				out_clss = []
				for k, unpre_idx in enumerate(range(predict_boxes.shape[0])):
					pred_info = np.concatenate((predict_boxes[unpre_idx], [np.nan, range_values[unpre_idx]]))
					out_clss.append([np.full(11, np.nan), pred_info])
				
				for j, ul_idx in enumerate(range(label_11.shape[0])):
					out_clss.append([label_11[ul_idx], np.full(11, np.nan)])
                
				if out_clss:
					match_list.append(np.array(out_clss))
				else:
					match_list.append(np.empty((0, 2, 11))) 
				continue

			label_boxes_ = np.expand_dims(label_boxes, axis=0)  # Shape: (1, h, 9)
			predict_boxes_ = np.expand_dims(predict_boxes, axis=0)  # Shape: (1, k, 9)
			iou_matrix_list, uni_classes = self.iou_calculate(label_boxes_, predict_boxes_)  # [(1, h, k)] * OUTPUT_DIM_CLA

			for i, clss in enumerate(uni_classes):
				class_mask_label = (label_boxes[:,1] == clss) #     (num_box_gt,  1)
				class_mask_predict = (predict_boxes[:,1] == clss) # (num_box_pred,1)

				label_indices = np.where(class_mask_label)[0]     # idx of box in label_boxes (row)
				predict_indices = np.where(class_mask_predict)[0]

				# if len(label_indices) == 0 or len(predict_indices) == 0:
				# 	continue	

				iou_ori = iou_matrix_list[i][0]  # Shape: (h, k)
				
				# if np.all(iou_ori < iou_thres):    
				# 	# match_list.append(out_array)
				# 	# print(f"Sample {b}, Class {clss}: skip, no IoU > threshold")
				# 	continue

				out_clss = []
				iou_matrix = iou_ori.copy()
				
				if beta > 0.0:
					label_centers = label_boxes[label_indices, 2:5]  # (n, 3)
					predict_centers = predict_boxes[predict_indices, 2:5]  # (m, 3)

					center_dists = np.linalg.norm(
						label_centers[:, None, :] - predict_centers[None, :, :], axis=-1
					)  # (n, m)

					cost_matrix = (1-beta) * iou_matrix + beta * center_dists
				else:
					cost_matrix = iou_matrix
					
				rows, cols = cost_matrix.shape
				row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=True)

				# mask = cost_matrix[row_ind, col_ind] > iou_thres     # pop or check  !!!
				original_label_idx = label_indices[row_ind]
				original_predict_idx = predict_indices[col_ind] # idx of box in predict_boxes

				unmatched_label_idx = label_indices[np.setdiff1d(np.arange(rows), row_ind)]
				unmatched_predict_idx = predict_indices[np.setdiff1d(np.arange(cols), col_ind)]

				iou = iou_matrix[row_ind, col_ind]
				
				# ---------------------------
				# 1. Fill matched pairs
				# ---------------------------
				for i, (l_idx, p_idx) in enumerate(zip(original_label_idx, original_predict_idx)):
					# Left: label (already 11 dim)   # shape (9 + (score/class?) assumed 11)

					# Right: predict (9 values) + iou + range
					pred_info = np.concatenate((predict_boxes[p_idx], [iou[i], range_values[p_idx]]))
					out_clss.append([label_11[l_idx] , pred_info])


				# ---------------------------
				# 2. Fill unmatched labels
				# ---------------------------
				for j, ul_idx in enumerate(unmatched_label_idx):
					out_clss.append([label_11[ul_idx], np.full(11, np.nan)])           # right = NaN


				# ---------------------------
				# 3. Fill unmatched predictions
				# ---------------------------
				for _, up_idx in enumerate(unmatched_predict_idx):
					pred_info = np.concatenate((predict_boxes[up_idx], [np.nan, range_values[up_idx]]))
					out_clss.append([np.full(11, np.nan), pred_info])
				
				if out_clss:
					nparr = np.array(out_clss) # (n, 2, 11)
					out_array.append(nparr)  # [(n, 2, 11)* num_CLASS]
			
			match_list.append(np.concatenate(out_array, axis = 0) if out_array else np.empty((0, 2, 11)))
		
		return match_list
	


	def _range_calculate(self, pred: List[np.ndarray]) -> List[np.ndarray]: 
		"""
		Calculate the range of centroid of predicted box and origin  

		INPUT:  
			pred: get the raw boxes [(l, 9)] * b
		OUTPUT:  
			pre_ran: is the set of predicted value and range value [(l)] * b
		"""
		pre_ran = []
		for boxes in pred:
			if boxes.shape[0] == 0:
				pre_ran.append(np.empty((0, 5)))
				continue

			centers = boxes[:, 2:5]  # (l, 3)
			ranges = np.linalg.norm(centers, axis=1)  # (l,)

			pre_ran.append(ranges)  # (l, 1)
		return pre_ran  # [(l)] * b



	def _format_box_matches_for_metrics(self, output_matching):
		'''
		Format the output matching results for metric calculations.
		INPUT:
			output_matching: List of np.ndarray with shape (m, 2, 11) * b, m is num of matches in sample
		OUTPUT:
			formatted_matches_of_pred: Dict{class_id: np.array(num_predictions, 4) * num_classes} 
			formatted_gtruths_info: Dict{class_id: np.array(num_gt, 2) * num_classes}
		'''
		formatted_matches_of_pred = {clss_id: [] for clss_id in range(len(TARGET_CLASSES))}
		formatted_gtruths_info = {clss_id: [] for clss_id in range(len(TARGET_CLASSES))}

		for sample_matches in tqdm(output_matching, desc="Step 5/6: Formatting Matches for Metrics", unit="batch"):
			if sample_matches.shape[0] == 0:
				continue

			gts_data = sample_matches[:, 0, :]  # (m, 11)
			preds_data = sample_matches[:, 1, :]  # (m, 11)

			valid_gts_mask = ~np.isnan(gts_data[:, 1])
			valid_gts= gts_data[valid_gts_mask]

			if valid_gts.shape[0] > 0:
				class_ids_gts = valid_gts[:, 1].astype(int)
				gt_z_coords = valid_gts[:, 2:5] 
				distances_gt = np.linalg.norm(gt_z_coords, axis=1)  
				gt_difficulties = valid_gts[:, 10]

				gt_info_to_stack = np.stack([distances_gt, gt_difficulties], axis=1)  # (num_valid_gts, 2)

				for clss_id in np.unique(class_ids_gts):
					clss_mask = (class_ids_gts == clss_id)
					clss_gt_info = gt_info_to_stack[clss_mask]
					formatted_gtruths_info[clss_id].append(clss_gt_info)



			valid_preds_mask = ~np.isnan(preds_data[:, 1])
			valid_preds = preds_data[valid_preds_mask]

			if valid_preds.shape[0] > 0:

				corresponding_gts = gts_data[valid_preds_mask]
				corr_gt_coords = corresponding_gts[:, 2:5]

				class_ids_preds = valid_preds[:, 1].astype(int)

				pred_scores = valid_preds[:, 0]
				pred_ious = valid_preds[:, 9]

				distances_pred = np.linalg.norm(corr_gt_coords, axis=1)
				corr_gt_difficulties = corresponding_gts[:, 10]

				pred_info_to_stack = np.stack([pred_scores, pred_ious, distances_pred, corr_gt_difficulties], axis=1)  # (num_valid_preds, 4)

				pred_info_to_stack[:,1] = np.nan_to_num(pred_info_to_stack[:,1], nan=0.0)
				pred_info_to_stack[:,2] = np.nan_to_num(pred_info_to_stack[:,2], nan=np.inf)
				pred_info_to_stack[:,3] = np.nan_to_num(pred_info_to_stack[:,3], nan=-1.0)

				for clss_id in np.unique(class_ids_preds):
					clss_mask = (class_ids_preds == clss_id)
					clss_pred_info = pred_info_to_stack[clss_mask]
					formatted_matches_of_pred[clss_id].append(clss_pred_info)

		final_preds_dict = {}
		for clss_id, pred_list in formatted_matches_of_pred.items():
			if pred_list:
				final_preds_dict[clss_id] = np.concatenate(pred_list, axis=0)
			else:
				final_preds_dict[clss_id] = np.empty((0, 4))

		final_gts_dict = {}
		for clss_id, gt_list in formatted_gtruths_info.items():
			if gt_list:
				final_gts_dict[clss_id] = np.concatenate(gt_list, axis=0)
			else:
				final_gts_dict[clss_id] = np.empty((0, 2))

		return final_preds_dict, final_gts_dict




class MetricCalculate:
	def __init__(self, ranges: List[float], iou_thresholds: List[float],
			     class_map: Dict[int, str] = {0: 'Car', 1: 'Pedestrian', 2: 'Cyclist'}
				 ):
		
		self.ranges = [(ranges[i], ranges[i + 1]) for i in range(len(ranges) - 1)]
		self.iou_thresholds = iou_thresholds
		
		self.class_map = class_map
	
		self.iou_of_KITTI = {0: 0.7,  # Car
		                     1: 0.5,  # Pedestrian
		                     2: 0.5}  # Cyclist
		
		self.difficulties = {0: 'Easy', 1: 'Moderate', 2: 'Hard'} # height , oclusion , truncation
		self.occlusion_levels = {0: 'Fully_visible', 1: 'Partly_occluded', 2: 'Largely_occluded'}

	def _compute_ap_from_flags(self, tp_fp_flags: np.ndarray, total_gts: int) -> float:
		'''
		INPUT:
			tp_fp_flags: np.array(num_points) of bool
			total_gts: int
		OUTPUT:
			ap_value: float
		'''
		recall_levels = np.linspace(1/40, 1.0, 40)
		empty_precision_interpolated = np.zeros(40)
		default_return = (0.0, empty_precision_interpolated, recall_levels)
	
		if total_gts == 0:
			return default_return
		if tp_fp_flags.shape[0] == 0:
			return default_return
		
		tp_cumsum = np.cumsum(tp_fp_flags)
		fp_cumsum = np.cumsum(~tp_fp_flags)

		precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
		recall = tp_cumsum / total_gts

		# print(f"Final Precision: {precision[-1]:.4f}, Final Recall: {recall[-1]:.4f}")

		ap, precision_40, recall_40 = self.cal_ap_R40(precision, recall)

		return ap, precision_40, recall_40
	

	def cal_ap_R40(self, precisions: np.ndarray, recalls: np.ndarray) -> float:
		'''
        INPUT:
            precisions: np.array(num_points)
            recalls: np.array(num_points)
        OUTPUT:
            ap_value: float
            precision_interpolated: np.array(40,)
            recall_levels: np.array(40,)
        '''
		recall_levels = np.linspace(1/40, 1.0, 40)
		precision_interpolated = np.zeros(40)

		for i, r_level in enumerate(recall_levels):
			precisions_at_recall_r = precisions[recalls >= r_level]
			if precisions_at_recall_r.size > 0:
				precision_interpolated[i] = np.max(precisions_at_recall_r)
			else:
				precision_interpolated[i] = 0.0	

		return np.mean(precision_interpolated), precision_interpolated, recall_levels



	def calculate_overall_ap(self, all_predictions_results_after_matching, all_gtruths_info,
						     only_for_classes: List[int] = [0, 1, 2]):
		'''
		INPUT:
			all_predictions_results_after_matching: Dict{class_id: np.array(num_predictions, 3) * num_classes} 
			                                        where 3 include: 
																	score(np.float32), 
																	matched_iou(np.float32), 
																	z_coordinate_of_matched_gt(np.float32)
			all_gtruths_info: Dict{class_id: np.array(num_gtruths of class_id) * num_classes}
		OUTPUT:
			overall_ap:Dict{clss_name: Dict{range: Dict{iou_threshold: ap_value}}}
		'''
		interested_classes = {clss_id: clss_name for clss_id, clss_name in self.class_map.items() if clss_id in only_for_classes}
		overall_ap = {
							cls_name: {
										f'{r[0]}-{r[1]}': {iou_thresh: {'ap': 0.0, 'precision_array': np.zeros(40), 'recall': np.linspace(1/40, 1.0, 40)} for iou_thresh in self.iou_thresholds} 
										for r in self.ranges
						 	           } 
					 	    for cls_name in interested_classes.values()
						}
		for clss_id, clss_name in interested_classes.items():
			gt_info = all_gtruths_info.get(clss_id, np.array([]))
			if gt_info.shape[0] == 0:
				continue

			gt_distances = gt_info[:, 0]

			pred_info = all_predictions_results_after_matching.get(clss_id, np.array([]))
			if pred_info.shape[0] == 0:
				continue

			sort_idx = np.argsort(-pred_info[:, 0])
			pred_info = pred_info[sort_idx]
			pred_ious = pred_info[:, 1]
			pred_z_coords = pred_info[:, 2]
			for (min_range, max_range) in self.ranges:
				total_gts_in_range = np.sum((gt_distances >= min_range) & (gt_distances < max_range))
				# if total_gts_in_range == 0:
				# 	continue


				for iou_thresh in self.iou_thresholds:
					tp_fp_flags = ((pred_ious >= iou_thresh) &
								   (pred_z_coords >= min_range) &
								   (pred_z_coords < max_range))
					ap_value, precision, recall = self._compute_ap_from_flags(
						tp_fp_flags,
						total_gts_in_range
					)
					overall_ap[clss_name][f'{min_range}-{max_range}'][iou_thresh] = {	
																				'ap': ap_value,
																				'precision_array': precision,
																				'recall': recall
																				}

		return overall_ap

	def calculate_overall_ap_by_difficulty_KITTI_for_each_class(self, all_predictions_results_after_matching, all_gtruths_info, only_for_classes=[0, 1, 2]):
		'''
		INPUT:
			all_predictions_results_after_matching: Dict{class_id: np.array(num_predictions, 4) * num_classes} 
			                                        where 5 include: 	score(np.float32), 
																		matched_iou(np.float32), 
																		z_coordinate_of_matched_gt(np.float32), 
																		matched_gt_difficulty(np.int32), 
																		# matched_gt_occlusion(np.int32)
																		
			all_gtruths_info: Dict{class_id: np.array(num_gtruths of class_id, 2) * num_classes}
							where 3 include: z_coordinate(np.float32), 
											 difficulty(np.int32), 
							# occlusion(np.int32)

			iou_threshold: float
		OUTPUT:
			overall_ap: Dict{clss_name: Dict{difficulty: ap_value}}
		'''

		interested_classes = {clss_id: clss_name for clss_id, clss_name in self.class_map.items() if clss_id in only_for_classes}
		ap_by_difficulty = {clss_name: {diff_levels: {'ap': 0.0, 'precision_array': np.zeros(40), 'recall': np.linspace(1/40, 1.0, 40)} for diff_levels in self.difficulties.values()} for clss_name in interested_classes.values()}

		for clss_id, clss_name in interested_classes.items():

			gt_info = all_gtruths_info.get(clss_id, np.array([]))
			if clss_id not in all_gtruths_info or gt_info.shape[0] == 0:
				continue
			
			gt_difficulties = gt_info[:, 1]

			pred_info = all_predictions_results_after_matching.get(clss_id, np.array([]))
			if pred_info.shape[0] == 0:
				continue

			sort_idx = np.argsort(-pred_info[:, 0])
			pred_info = pred_info[sort_idx]
			
			pred_ious = pred_info[:, 1]
			pred_matched_gt_difficulties = pred_info[:, 3].astype(int)

			iou_thresh = self.iou_of_KITTI[clss_id]
			
			for diff_level_id, diff_level_name in self.difficulties.items():
				total_gts_in_diff = np.sum(gt_difficulties == diff_level_id)

				# print(f"Class {clss_name}, Difficulty {diff_level_name}, Total GTs: {total_gts_in_diff}")
				# print(f"GT Difficulties: {gt_difficulties[gt_difficulties == diff_level_id]}")
				# if total_gts_in_diff == 0:
				# 	continue

			
				valid_idx = ((pred_matched_gt_difficulties == diff_level_id) | (pred_matched_gt_difficulties == -1))
				pred_matched_gt_considered_difficulties  = pred_matched_gt_difficulties[valid_idx]

				# print(f"  Pred IoUs (for this class): \n{pred_ious[valid_idx]}, [shape: {pred_ious[valid_idx].shape}]")
				# print(f"  Pred Matched GT Difficulties (for this class): \n{pred_matched_gt_difficulties}, [shape: {pred_matched_gt_difficulties.shape}]")
				# print(f"  Pred Matched GT considered for this difficulty level: \n{pred_matched_gt_considered_difficulties}, [shape: {pred_matched_gt_considered_difficulties.shape}]")
				# print(f"  IoU Threshold: {iou_thresh}")

				tp_fp_flags = ((pred_ious[valid_idx] >= iou_thresh) &
							   (pred_matched_gt_considered_difficulties == diff_level_id))
				

				ap_value, precision, recall = self._compute_ap_from_flags(
					tp_fp_flags,
					total_gts_in_diff
				)
				ap_by_difficulty[clss_name][diff_level_name] = {
															'ap': ap_value,
															'precision_array': precision,
															'recall': recall
														}

		return ap_by_difficulty


	def calculate_overall_ap_by_distance_KITTI_for_each_class(self, all_predictions_results_after_matching, all_gtruths_info, only_for_classes=[0, 1, 2]):
		interested_classes = {clss_id: clss_name for clss_id, clss_name in self.class_map.items() if clss_id in only_for_classes}
		ap_by_distance = {clss_name: {f'{r[0]}-{r[1]}': {'ap': 0.0, 'precision_array': np.zeros(40), 'recall': np.linspace(1/40, 1.0, 40)} for r in self.ranges} for clss_name in interested_classes.values()}

		for class_id, class_name in interested_classes.items():
			gt_info = all_gtruths_info.get(class_id, np.array([]))
			if class_id not in all_gtruths_info or gt_info.shape[0] == 0:
				continue

			gt_distances = gt_info[:, 0]

			pred_info = all_predictions_results_after_matching.get(class_id, np.array([]))
			if pred_info.shape[0] == 0:
				continue

			sort_idx = np.argsort(-pred_info[:, 0])
			pred_info = pred_info[sort_idx]
			
			pred_ious = pred_info[:, 1]
			pred_matched_gt_z_coords = pred_info[:, 2]

			iou_thresh = self.iou_of_KITTI[class_id]

			for (min_range, max_range) in self.ranges:
				total_gts_in_range = np.sum((gt_distances >= min_range) & (gt_distances < max_range))
				# if total_gts_in_range == 0:
				# 	continue
				
				valid_idx = ((pred_matched_gt_z_coords >= min_range) & (pred_matched_gt_z_coords < max_range) | (pred_matched_gt_z_coords == np.inf))

				tp_fp_flags = ( (pred_ious[valid_idx] >= iou_thresh) &
								(pred_matched_gt_z_coords[valid_idx] >= min_range) &
								(pred_matched_gt_z_coords[valid_idx] < max_range) )

				ap_value, precision, recall = self._compute_ap_from_flags(
					tp_fp_flags,
					total_gts_in_range
				)
				ap_by_distance[class_name][f'{min_range}-{max_range}'] = {
																			'ap': ap_value,
																			'precision_array': precision,
																			'recall': recall
																		}
		return ap_by_distance

class NumpyEncoder(json.JSONEncoder):
	def default(self, obj):
		if isinstance(obj, np.ndarray):
			return obj.tolist()
		if isinstance(obj, np.integer):
			return int(obj)
		if isinstance(obj, np.floating):
			return float(obj)
		return json.JSONEncoder.default(self, obj)

def save_results_to_json(results: dict, model_path: str, filename = "evaluation_results.json"):
	'''
	Save the evaluation results to a JSON file.

	INPUT:
		results: dict
		model_path: str
		filename: str
	OUTPUT:
		None
	'''
	try:
		model_info_name = os.path.basename(os.path.dirname(model_path))
		if not model_info_name  or model_info_name == '':
			model_info_name = 'default_model'

		out_dir = os.path.join('RESULTS', model_info_name)
		os.makedirs(out_dir, exist_ok= True)

		file_name, extension = os.path.splitext(filename)
		save_path = os.path.join(out_dir, filename)

		c=1 
		while os.path.exists(save_path):
			new_filename = f'{file_name}_v{c}{extension}'
			save_path = os.path.join(out_dir, new_filename)
			c += 1

		with open(save_path, 'w') as f:
			json.dump(results, f, cls=NumpyEncoder, indent=4)
		print(f"Results saved to {save_path}")

	except Exception as e:
		print(f"Error saving results to JSON: {e}")
	
def read_info_from_model_path(path_model: str) -> Tuple[str, str]:
	'''
	Extract model information from the given model path

	input : path_model: str

	output: model_name: str
			input_mobilepixor_shape: Tuple[int, int, int, int] = (batch_size, input_channels, h_bev, w_bev)
			used_voxel: bool
			used_vki: bool
	'''
	parts = path_model.split('/')
	epoch_state = parts[-1].split('.')[0]  # e.g., '18_epoch_best.pt'
	idx_model = parts.index('Models')
	model_info = parts[idx_model + 1].split('-')

	model_name = model_info[0].split('_')[0]
	shape_info = model_info[1].split('_')
	
	use_ = model_info[2].split('_')
	used_voxel = use_[0] == 'voxel'
	fpn_type = use_[1].lower() 
	_gca = use_[2].lower() == 'gca'  # currently not used in
	_use_att = use_[3].lower()
	# os_blk_in = use_[4].lower() 
	used_vki = use_[4].lower() == 'vki'

	input_mobilepixor_shape = (int(shape_info[0]), int(shape_info[1]), int(shape_info[2]), int(shape_info[3]))
	return model_name, input_mobilepixor_shape, used_voxel, fpn_type, _gca, _use_att, used_vki, epoch_state

if __name__ == "__main__":

	SEED = 42  
	random.seed(SEED)
	np.random.seed(SEED)
	torch.manual_seed(SEED)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(SEED)
		
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False

	device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
	print(f"Using device: {device}")

	path_model = './Models/ViMoNet_lr0003-6_36_600_600-pillar_lmv3_noGCA_ca_noVKI-MobilePixor_IRB_TripCA_ECA/44_epoch_last.pt'
	data_path = './Data_7/'

	model_name, input_mobilepixor_shape, used_voxel, _fpn_type, _gca, _use_att, used_vki, epoch_state = read_info_from_model_path(path_model)
	print(f"Model Name: {model_name} | Used Voxel: {used_voxel} | Used VKI: {used_vki} | FPN Type: {_fpn_type} | GCA: {_gca} | Use ATT: {_use_att} ")
	
	dataloader = load_dataset(data_path, test_set= True, 
							batch_size= 4, 
							used_vki=False, used_voxel= used_voxel, num_workers=6, prefetch_factor= None)
	
	if model_name == 'VoxelViMoNet':
		model = VoxelViMoNet(backbone_channels= input_mobilepixor_shape[1], use_vki= used_vki)

	elif model_name == 'ViMoNet':

		pfn_lidar_out_channels = input_mobilepixor_shape[1] //2 if used_vki else input_mobilepixor_shape[1]
		pfn_vki_out_channels = input_mobilepixor_shape[1] // 2 if used_vki else 0

		model = ViMoNet(pfn_lidar_out_channels= pfn_lidar_out_channels, pfn_vki_out_channels= pfn_vki_out_channels,
				   		h_bev= input_mobilepixor_shape[2], w_bev= input_mobilepixor_shape[3], 
						use_vki= used_vki, 
						pfn_type= _fpn_type,
						use_GCA= _gca,
						use_att= _use_att
						)

	_ = param_model(model)
	# exit()
	model.load_state_dict(torch.load(path_model, map_location=device))
	model.to(device)

	evaluator = Evaluate()
	evaluator.config(coor_sys=2)

	metric_ = MetricCalculate(ranges= [0, 20, 40, 60], iou_thresholds= [0.5, 0.7])
	only_for_classes_to_calc= [0]  # 0: Car, 1: Pedestrian, 2: Cyclist

	# stop_at = 5
	# count = 0
	all_pred_boxes_9col_list = [] # [np.ndarray() * n_data] with each array is (num_boxes, 9) of one sample
	all_gt_objects_raw_list = []  #  [List[Object]       * n_data]
	with torch.no_grad():
		for batch_items in tqdm(dataloader, desc="Step 1/6: Extracting Boxes", unit="batch"):
			
			if used_voxel:
				batch_lidar_voxels = batch_items[0].to(device)
				batch_vki_voxels = batch_items[1]

				if batch_vki_voxels is not None:
					batch_vki_voxels = batch_vki_voxels.to(device)

				model_outputs = model(batch_lidar_voxels, batch_vki_voxels)
			
			else:
				lidar_features = batch_items[0].to(device)
				lidar_idxs = batch_items[1].to(device)
				lidar_nums = batch_items[2].to(device)
				lidar_pts_count = batch_items[3].to(device)

				vki_features = batch_items[4]
				vki_idxs = batch_items[5]
				vki_nums = batch_items[6]
				vki_pts_count = batch_items[7]

				if used_vki:
					vki_features = vki_features.to(device)
					vki_idxs = vki_idxs.to(device)
					vki_nums = vki_nums.to(device)
					vki_pts_count = vki_pts_count.to(device)

				model_outputs = model(lidar_features, lidar_idxs, lidar_nums, lidar_pts_count,
						  			  vki_features, vki_idxs, vki_nums, vki_pts_count)

			boxes_raw_list = evaluator.boxs_extraction(model_outputs)  # [(num_boxes, 9)] * b, b is num batch of one sample
			all_pred_boxes_9col_list.extend(boxes_raw_list)
			all_gt_objects_raw_list.extend(batch_items[-2])
			# count += 1
			# if count >= stop_at:
			# 	break

		print('Extraction Done !')
		boxes_raw_list_after_nms = evaluator.non_max_suppression(all_pred_boxes_9col_list)
		print("NMS Done !") 
		predictions_results_after_matching, gtruths_info = evaluator.boxes_matching(label_boxes=all_gt_objects_raw_list, prediction_boxes=boxes_raw_list_after_nms)
		print("Matching Done !")

	print("Step 6/6: Calculating Overall AP...")


	
	# overall_ap = metric_.calculate_overall_ap(predictions_results_after_matching, gtruths_info, only_for_classes=only_for_classes_to_calc)

	# print(15 * '-' + "Overall AP Results:" + 15 * '-')
	# if not overall_ap:
	# 	print("   No AP results calculated.")
	# else:
	# 	for clss_name, range_dict in overall_ap.items():
	# 		print(f"Class: {clss_name}")
	# 		if not range_dict:
	# 			print("   No results for this class.")
	# 			continue
				
	# 		for range_key, iou_dict in range_dict.items():
	# 			if not iou_dict:
	# 				print(f"   Range: {range_key} - No results.")
	# 				continue
					
	# 			print(f"  Range: {range_key}")
	# 			for iou_thresh, results_dict in iou_dict.items():
	# 				print(f"    IoU Threshold: {iou_thresh:.2f}, AP: {results_dict['ap']:.4f}")
					
	# 		print("-" * 50)




	overall_ap_by_difficulty = metric_.calculate_overall_ap_by_difficulty_KITTI_for_each_class(predictions_results_after_matching, gtruths_info, only_for_classes=only_for_classes_to_calc)
	
	print(15 * '-' + "Overall AP by Difficulty (KITTI) Results:" + 15 * '-')
	if not overall_ap_by_difficulty:
		print("   No AP by Difficulty results calculated.")
	else:
		for clss_name, diff_dict in overall_ap_by_difficulty.items():
			print(f"Class: {clss_name}")
			if not diff_dict:
				print("   No results for this class.")
				continue
				
			for diff_level, results_dict in diff_dict.items():
				print(f"    Difficulty Level: {diff_level}, AP: {results_dict['ap']:.4f}")
					
			print("-" * 50)


	overall_ap_by_distance = metric_.calculate_overall_ap_by_distance_KITTI_for_each_class(predictions_results_after_matching, gtruths_info, only_for_classes=only_for_classes_to_calc)
	print(15 * '-' + "Overall AP by Distance (KITTI) Results:" + 15 * '-')
	if not overall_ap_by_distance:
		print("   No AP by Distance results calculated.")
	else:
		for clss_name, range_dict in overall_ap_by_distance.items():
			print(f"Class: {clss_name}")
			if not range_dict:
				print("   No results for this class.")
				continue
				
			for range_key, results_dict in range_dict.items():
				print(f"    Distance Range: {range_key}, AP: {results_dict['ap']:.4f}")
					
			print("-" * 50)

	final_results_to_save = {
		# "AP_by_Range_and_IoU": overall_ap,
		"AP_by_Difficulty_KITTI": overall_ap_by_difficulty,
		"AP_by_Distance_KITTI": overall_ap_by_distance
	}

save_results_to_json(final_results_to_save, path_model, filename=f"evaluation_results_{epoch_state}.json")




































