import os 
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
import torch, numpy as np
import random
from config import *
from CORE.dataloader.DATASET import load_dataset
from CORE.backbone.PIXORMobileNet import ViMoNet   

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)   
random.seed(SEED)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# batch_size = 4
data_loader = load_dataset(root='./Data_7', batch_size=2, used_vki=False, used_voxel=False, num_workers=0, prefetch_factor=None)


m_pn = ViMoNet(pfn_type='pn', pfn_lidar_out_channels=36, pfn_vki_out_channels=0,
                h_bev=600, w_bev=600, use_vki=False).to(device)
m_lm = ViMoNet(pfn_type='lm', pfn_lidar_out_channels=36, pfn_vki_out_channels=0,
                h_bev=600, w_bev=600, use_vki=False).to(device)


dl = iter(data_loader['val'])
batch = next(dl)
(batch_lidar_feats, batch_lidar_idxs, batch_lidar_nums, batch_lidar_point_counts,
 batch_vki_feats, batch_vki_idxs, batch_vki_nums, batch_vki_point_counts,
 batch_labels, _, _) = batch

model = m_lm  
model.eval()
with torch.no_grad():
    
    lm = model.pfn_lidar

    pf = batch_lidar_feats.to(device)
    counts = batch_lidar_point_counts.to(device)

    out_lm = lm(pf, counts)  # normal forward

    out_pn = m_pn.pfn_lidar(batch_lidar_feats.to(device))   # shape (B, P, C)

    if out_pn.shape != out_lm.shape:
        print("WARNING: output shapes differ:", out_pn.shape, out_lm.shape)
        # try to reshape/flatten to (B*P, C) for L2
        o1 = out_pn.reshape(-1, out_pn.shape[-1]).cpu()
        o2 = out_lm.reshape(-1, out_lm.shape[-1]).cpu()
    else:
        o1 = out_pn.reshape(-1, out_pn.shape[-1]).cpu()
        o2 = out_lm.reshape(-1, out_lm.shape[-1]).cpu()
    

mean_pn = o1.mean(dim=0)
std_pn  = o1.std(dim=0)
mean_lm = o2.mean(dim=0)
std_lm  = o2.std(dim=0)

print("PN per-channel mean (first 8):", mean_pn[:8].numpy())
print("LM per-channel mean (first 8):", mean_lm[:8].numpy())
print("PN per-channel std  (first 8):", std_pn[:8].numpy())
print("LM per-channel std  (first 8):", std_lm[:8].numpy())
print("overall mean/std PN:", mean_pn.mean().item(), std_pn.mean().item())
print("overall mean/std LM:", mean_lm.mean().item(), std_lm.mean().item())


scale = mean_pn.mean()/ (mean_lm.mean() + 1e-6)
# or per-channel:
scale_c = (std_pn / (std_lm + 1e-6))
bias_c  = mean_pn - mean_lm * scale_c

# apply to out_lm for diagnostic:
o2_aligned = o2 * scale_c.view(1,-1) + bias_c.view(1,-1)
# compute L2 now
diff_aligned = ((o1 - o2_aligned)**2).mean(dim=1).sqrt().mean().item()
print("L2 after affine-align:", diff_aligned)
