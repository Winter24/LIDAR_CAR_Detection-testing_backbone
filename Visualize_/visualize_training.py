import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import os

def old_plot_history(metrics):

    _, axs = plt.subplots(1, 2, figsize = (15, 5))
    plt.subplots_adjust(top=0.75, bottom=0.25, wspace=0.4)

    train_loss = metrics['train_loss']
    val_loss = metrics['val_loss']

    batch_size = 2
    epochs = batch_size * (len(train_loss) + len(val_loss)) // 2880

    for ax_id, ax in enumerate(axs):
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Loss')
        ax.set_yscale('log')
        ax.grid(True)

        if ax_id == 0:
            ax.set_ylim([0.5 * min(train_loss), max(train_loss)])
            ax.set_xlim([0.0, len(train_loss)])
            ax.set_title('Training Loss')
            step_size = 1
            ticks = np.arange(0, len(train_loss), step_size * len(train_loss) // (epochs))
            labels = np.arange(1, epochs + 1, step_size)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.plot(train_loss)
        else:
            ax.set_ylim([0.5 * min(val_loss), max(val_loss)])
            ax.set_xlim([0.0, len(val_loss)])
            ax.set_title('Validation Loss')
            step_size = 3
            ticks = np.arange(0, len(val_loss), step_size * len(val_loss) // (epochs))
            labels = np.arange(1, epochs + 1, step_size)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.plot(val_loss)

    plt.show()



def v2_plot_history(metrics, dir_save):
    _, axs = plt.subplots(1, 2, figsize = (18, 8))
    plt.subplots_adjust(top=0.75, bottom=0.25, wspace=0.4)

    train_loss = metrics['train_loss']
    val_loss = metrics['val_loss']
    
    num_epochs = len(train_loss)
    for i, ax in enumerate(axs):
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Loss')
        ax.set_yscale('log')
        ax.grid(True)

        if i == 0:
            ax.set_ylim([0.9 * min(train_loss), max(train_loss)])
            ax.set_xlim([0.0, num_epochs])
            ax.set_title('Training Loss')
            step_size = 1
            ticks = np.arange(0, num_epochs, step_size)
            labels = np.arange(1, num_epochs + 1, step_size)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.plot(train_loss)
        else:
            ax.set_ylim([0.9 * min(val_loss), max(val_loss)])
            ax.set_xlim([0.0, num_epochs])
            ax.set_title('Validation Loss')
            step_size = 1
            ticks = np.arange(0, num_epochs, step_size)
            labels = np.arange(1, num_epochs + 1, step_size)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.plot(val_loss)
    plt.savefig(dir_save)
    # plt.show()

def get_dir_from_path(path):
    items = path.split('/')
    idx = items.index('VEHICLES_detection')
    dir_path = '/'.join(items[:idx + 1] + ['Evals'] + [items[-2]] + [''])
    
    return dir_path

if __name__ == '__main__':
    path = '/home/truong/VEHICLES_detection/Metrics/PIXORMobileNet_lr001_4-36_400_400-voxel_noVKI/metrics_13.npz'
    dir = get_dir_from_path(path)

    metrics = np.load(path, allow_pickle=True)['history'].item()
    v2_plot_history(metrics, dir_save = dir + 'Loss_Curve.png')


