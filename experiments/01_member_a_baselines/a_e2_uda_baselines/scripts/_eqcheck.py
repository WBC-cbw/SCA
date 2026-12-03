
import torch, numpy as np
from uda_common import UDANet, load_domain_data, seed_everything
import train_uda_ab as ab
torch.manual_seed(0)
seed_everything(42)
m1 = UDANet("dann", map_seed=1042)
seed_everything(42)
m2 = ab.ABUDANet("dann", map_seed=1042)
s1, s2 = m1.state_dict(), m2.state_dict()
diff = [(k, float((s1[k]-s2[k]).abs().max())) for k in s1 if k in s2 and s1[k].shape==s2[k].shape]
bad = [d for d in diff if d[1] > 0]
print("param diffs:", bad[:5], "n_diff", len(bad))
d = load_domain_data("D:/sca_project/ASCAD_data/ASCAD.h5", "D:/sca_project/ASCAD_data/ASCAD_desync50.h5", n_source_train=45000, n_target_adapt=45000)
xt, xs = d["target_adapt_x"], d["source_train_x"]
print("xt shape", xt.shape, "xs", xs.shape, "equal_first1000", bool(np.array_equal(xt[:1000], xs[:1000])))
print("xt mean/std", float(xt.mean()), float(xt.std()), "xs", float(xs.mean()), float(xs.std()))
