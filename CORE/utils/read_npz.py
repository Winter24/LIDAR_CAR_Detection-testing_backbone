import numpy as np 


path_npz_file = '/home/truong/LIDAR_Vehicles_detection/autonomous_vehicle/Models/PIXORMobileNet_lr0005_16_700_800/history.npz'

history = np.load(path_npz_file, allow_pickle = True)
# print(f'key of history: {history.files}')
history_dict = history['history'].item()
# print(f'key of history_dict: {history_dict.keys()}')
history_training_loss = history_dict['train_loss']
history_val_loss = history_dict['val_loss']
history_lr = history_dict['lr']
n_epoch= len(history_lr)
# print(history_lr)
num_train_batch_per_epoch = len(history_training_loss) // n_epoch
num_val_batch_per_epoch = len(history_val_loss) // n_epoch
n_epoch_best= n_epoch - 5
print(f'Number of epoch: {n_epoch}\
       \nEpoch best: {n_epoch_best}\
       \nnumber of training batches per epoch: {num_train_batch_per_epoch}\
       \nnumber of val batches per epoch: {num_val_batch_per_epoch}')

for epoch in range(1, n_epoch_best+1):
    print(f'Epoch {epoch}: training loss: {history_training_loss[epoch * num_train_batch_per_epoch -1]:.4f}\
            |   val loss: {history_val_loss[epoch * num_val_batch_per_epoch -1]:.4f}')

