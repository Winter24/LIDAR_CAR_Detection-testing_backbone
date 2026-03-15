import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from visualize_training import get_dir_from_path


def plot_precision_recall_curve(eval_dicts, dir_save=None):

    max_distance_ranges = np.max([len([key for key in eval_dict.keys() if not isinstance(key, str)][::-1]) for eval_dict in eval_dicts])
    fig, axs = plt.subplots(1, max_distance_ranges, figsize = (18, 8))
    
    if max_distance_ranges == 1:
        axs = [axs]  

    for ax in axs:
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_ylim([0.0, 1.05])
        ax.set_xlim([0.0, 1.05])
        ax.grid(True)
        ax.set_aspect(0.8)

    colors = plt.cm.get_cmap('tab10', 10).colors  
    description = ['-', '--', '-.', ':']
    plt.subplots_adjust(wspace=0.4)

    for eval_id, eval_dict in enumerate(eval_dicts):

        distance_ranges = [key for key in eval_dict.keys() if not isinstance(key, str)][::-1]
     
        for range_id, distance_range in enumerate(distance_ranges):

            distance_dict = eval_dict[distance_range]
     
            plots = []
            
            thresholds = [key for key in distance_dict.keys() if not isinstance(key, str)]
            
            for i, threshold in enumerate(thresholds):
                recall = distance_dict[threshold]['recall']
                precision = distance_dict[threshold]['precision']                
               
                plot = axs[range_id].plot(recall, precision, 
                                          linewidth=1, linestyle=description[eval_id], 
                                          color=colors[i % len(colors)], 
                                          label=f'IoU={threshold} AP={distance_dict[threshold]["AP"]:.3f}')[0]
                plots.append(plot)

            # Set subplot title and display legend
            axs[range_id].set_title(f'Range 0-{distance_range}m')
            labels = [plot.get_label() for plot in plots]
            axs[range_id].legend(plots, labels, loc='lower right')
    
    plt.savefig(dir_save)
    plt.tight_layout()
    


if __name__ == '__main__':
    path = '/home/truong/VEHICLE_detection/Evals/PIXORMobileNet_lr001_4-36_400_400-/eval_dict_epoch_13.npz'
    eval_dict = np.load(path, allow_pickle=True)['eval_dict'].item()
    dir = get_dir_from_path(path)
    eval_dicts = [eval_dict]
    plot_precision_recall_curve(eval_dicts, dir_save = dir + 'PR_curve.png')
