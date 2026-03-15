import numpy as np
import torch
import os

class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience.
    """

    def __init__(self, patience=7, verbose=False, model_name='PIXOR_MobileNet',n_epochs=25):
        """
        :param patience: How many epochs wait after the last validation loss improvement
        :param verbose: If True, prints a message for each validation loss improvement.
        """
        self.n_epochs = n_epochs
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.best_epoch = None 
        self.early_stop = False # Giong nhu 1 flags 
        self.val_loss_min = np.inf
        self.model_name = model_name
        self.save_dir = f'Models/{self.model_name}'
        self.best_model_path = None
        os.makedirs(self.save_dir, exist_ok=True)

    def __call__(self, val_loss, epoch, model): 

        score = -val_loss

        # first epoch
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch + 1
            self.save_checkpoint(val_loss, model)

        # validation loss increased
        elif score < self.best_score:

            # increase counter
            self.counter += 1

            print('Validation loss did not decrease ({:.6f} --> {:.6f})'.format(self.val_loss_min, val_loss))
            print('EarlyStopping counter: {} out of {}'.format(self.counter, self.patience))
            print('###########################################################')

            # stop training if patience is reached
            if self.counter >= self.patience or epoch + 1 == self.n_epochs:
                self.early_stop = True

                last_model_path = f'{self.save_dir}/{epoch + 1}_epoch_last.pt'
                print(f'Early stopping. Saving last model (epoch {epoch + 1}) to {last_model_path}')
                torch.save(model.state_dict(), last_model_path)
                print('###########################################################')

        # validation loss decreased
        else:
            self.best_score = score
            self.best_epoch = epoch + 1
            self.save_checkpoint(val_loss, model)

            # reset counter
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """
        Saves model when validation loss decreased.
        """

        if self.verbose:
            print('Validation loss decreased ({:.6f} --> {:.6f}).  '
                  'Saving model ...'.format(self.val_loss_min, val_loss))
            print('###########################################################')


        new_best_path = f'{self.save_dir}/{str(self.best_epoch)}_epoch_best.pt'

        if self.best_model_path and os.path.exists(self.best_model_path):
            try:
                os.remove(self.best_model_path)
                print(f'Removed previous best model: {self.best_model_path}')
            except OSError as e:
                print(f'Error removing previous best model {self.best_model_path}: {e}')


        torch.save(model.state_dict(), new_best_path)

        self.best_model_path = new_best_path
        
        self.val_loss_min = val_loss

