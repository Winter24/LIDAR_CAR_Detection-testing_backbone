import torch
import numpy as np

print('Numpy version: ', np.__version__)

if torch.cuda.is_available():
    print("CUDA is available! Using GPU.")
else:
    print("CUDA is not available. Using CPU.")
