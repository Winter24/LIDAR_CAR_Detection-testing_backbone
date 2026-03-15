import torch.optim as optim
from CORE.dataloader.DATASET import *
from CORE.backbone.VIMONet import VoxelViMoNet
from CORE.losses.TOTAL_loss import calc_loss
from CORE.utils.EARLY_stop import EarlyStopping
import torch.nn as nn
import time
import numpy as np
from tqdm import tqdm
from OLD_version_code.evaluate_model import param_model, create_dir
from config import *


def train_model(model, optimizer, scheduler, data_loaders, n_epochs=25, patience_early_stopping=5, backbone_version = 'PIXOR_MobileNet'):

    metrics = {'train_loss': [], 'val_loss': [], 'lr': []}
    create_dir(backbone_version)

    early_stopping = EarlyStopping(patience=patience_early_stopping, n_epochs = n_epochs, verbose=True, model_name=backbone_version)

    for epoch in range(n_epochs):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        metrics['lr'].append(current_lr)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train() 
            else:
                model.eval() 

            running_loss = 0.0
            tqdm_bar = tqdm(data_loaders[phase], total=len(data_loaders[phase]), desc=f"Epoch {epoch + 1}/{n_epochs} | {phase.upper()}")
            for batch_lidar_data, batch_vki_data, batch_labels, _, _ in tqdm_bar:

                batch_lidar_data = batch_lidar_data.to(device)

                if batch_vki_data is not None:
                    batch_vki_data = batch_vki_data.to(device)

                batch_labels = batch_labels.to(device)
                
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):  
                    batch_predictions = model(batch_lidar_data, batch_vki_data) # B, C, H, W
                    batch_predictions = batch_predictions.permute([0, 2, 3, 1]) # B, H, W, C
                    
                    loss = calc_loss(batch_predictions, batch_labels)

                    if phase == 'train':
                        loss.backward()
                        # nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0)
                        optimizer.step()

                # Neu loss cua Batch trong ham calc_loss tinh bang reduction = 'sum' 
                running_loss += loss.item() # * batch_features.size(0)

            epoch_loss = running_loss / len(data_loaders[phase]) # .dataset
            if phase == 'train':
                metrics['train_loss'].append(epoch_loss)
                # scheduler.step()
            else:
                metrics['val_loss'].append(epoch_loss)
                scheduler.step(epoch_loss)

        
        total_time = time.time() - start_time

        print('###########################################################')
        print('Epoch: ' + str(epoch + 1) + '/' + str(n_epochs))
        print('Learning Rate: ', current_lr)
        print('Training Loss: %.4f' % metrics['train_loss'][-1]) # loss cua Batch cuoi cung trong Epoch
        print('Validation Loss: %.4f' % metrics['val_loss'][-1])
        # print('Epoch %d Time: %.2f seconds' % (epoch, total_time))
        print(f'Epoch Time: {total_time / 60.0:.2f} Minutes')


        np.savez(f'./Metrics/{backbone_version}/metrics_{epoch+1}.npz', history=metrics)

        early_stopping(val_loss=metrics['val_loss'][-1], epoch=epoch, model=model)
        if early_stopping.early_stop:
            print('Early Stopping!')
            break

    print('Training Finished!')
    print('Final Model was trained for ' + str(early_stopping.best_epoch) + ' epochs and achieved minimum loss of '
                                                                            '%.4f!' % early_stopping.val_loss_min)

    return metrics




if __name__ == '__main__':

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    n_epochs = 40
    batch_size = 6
    initial_learning_rate = 3e-4 # 1e-4 - 1e-3
    lr_str = str(initial_learning_rate).replace('0.', '')

    used_vki = False
    used_voxel = True

    root_dir = './Data_7'
    data_loader = load_dataset(root=root_dir, batch_size=batch_size, used_vki=used_vki, used_voxel=used_voxel) 

    w_bev = int((VOX_X_MAX - VOX_X_MIN) / VOX_X_DIVISION)
    h_bev = int((VOX_Z_MAX - VOX_Z_MIN) / VOX_Z_DIVISION)
    input_channels = int((VOX_Y_MAX - VOX_Y_MIN) / VOX_Y_DIVISION) + 1

    print(f'Input channels of BEV: ({input_channels}, {h_bev}, {w_bev})')

    pixor = VoxelViMoNet(backbone_channels=input_channels, use_vki=used_vki).to(device)
    namebackbone_version = (param_model(pixor)+
                            f'_lr{lr_str}-{batch_size}_{input_channels}_{h_bev}_{w_bev}-'
                            f'{"voxel" if used_voxel else "pillar"}_'
                            f'{ "VKI" if used_vki else "noVKI"}-'
                            f'VoxelVi_base_v1'
                            )
                            

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, pixor.parameters()), lr=initial_learning_rate, weight_decay= 1e-4) # 1e-5 -> 1e-4
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [11, 17, 23], gamma=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                                                            optimizer,
                                                            mode='min',
                                                            factor = 0.2, # 0.5 - 0.1
                                                            patience=2,   # 
                                                            min_lr = 1e-6, 
                                                            threshold= 12.0, # 12.0 -> 50.00
                                                            threshold_mode= 'abs'
                                                        )
    
    history = train_model(pixor, optimizer, scheduler, data_loader, 
                          n_epochs=n_epochs, patience_early_stopping=12,
                          backbone_version=namebackbone_version)

    np.savez(f'Models/{namebackbone_version}/history.npz', history=history)

    # Check where the model weights are located (CPU or GPU)
    model_device = next(pixor.parameters()).device
    print(f"The model is located on: {model_device}")
