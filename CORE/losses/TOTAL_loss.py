import torch
import torch.nn as nn
from config import *
from CORE.losses.focal_loss import FocalLoss

def calc_loss(batch_predictions, batch_labels):
    """
    Computes a multi-class loss function for both multi-class classification and 3D box regression.
        :param batch_predictions: Model predictions for the current batch | shape: [B, H, W, 8+3]
        :param batch_labels: True labels for the current batch | shape: [B, H, W, 8+3]
    
    Return: Aggregate loss value.
    """
    
    regression_prediction = batch_predictions[:, :, :, :OUTPUT_DIM_REG]
    classification_prediction = batch_predictions[:, :, :, OUTPUT_DIM_REG:]
    
    regression_label      = batch_labels[:, :, :, :OUTPUT_DIM_REG]
    classification_label  = batch_labels[:, :, :, OUTPUT_DIM_REG:]

    # classification loss
    focal_loss = FocalLoss(gamma=2)
    classification_loss = focal_loss(classification_prediction.contiguous().flatten(),
                                     classification_label.contiguous().flatten())
    
    # regression loss
    regression_prediction_flat = regression_prediction.contiguous().view(-1, OUTPUT_DIM_REG)
    regression_label_flat = regression_label.contiguous().view(-1, OUTPUT_DIM_REG)

    positive_mask = torch.sum(classification_label, dim = -1).flatten() > 0
    pos_regression_prediction = regression_prediction_flat[positive_mask]
    pos_regression_label = regression_label_flat[positive_mask]

    if positive_mask.sum() > 0:
        smooth_l1 = nn.SmoothL1Loss(reduction='sum')
        regression_loss = smooth_l1(pos_regression_prediction, pos_regression_label)

    else:
        regression_loss = torch.tensor(0.0, device=batch_predictions.device)

    return classification_loss + regression_loss

