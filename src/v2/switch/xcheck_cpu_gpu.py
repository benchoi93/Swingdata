"""Cross-check: GPU estimator on the exact re-implementation sample (A_reimpl) must match the CPU fit
(CPU: TUB +0.742/+0.827, sigma_TUB 0.668/0.699, TUB x log exp -0.060/-0.078)."""
import numpy as np
from rp_gpu import RPLogitGPU
d = np.load("/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/xcheck_sample.npz")
names = list(d["names"])
for y in ["any_acc", "any_dec"]:
    m = RPLogitGPU(d["X"], d[y], d["rider"], names.index("TUB"), names.index("ECO"))
    m.fit(np.r_[np.zeros(d["X"].shape[1]), 0.5, 0.5], verbose=False)
    c = dict(zip(names + ["sigma_TUB", "sigma_ECO"], zip(m.p, m.se)))
    print(y, "ll", round(m.ll, 1), {k: (round(c[k][0], 3), round(c[k][1], 3)) for k in ["const", "TUB", "ECO", "sigma_TUB", "TUB_x_log_exp"]}, flush=True)
