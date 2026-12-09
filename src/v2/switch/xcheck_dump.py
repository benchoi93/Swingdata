import sys; sys.path.insert(0, "..")
import numpy as np, r2_phase1_rplogit as p1
df, W = p1.build()
samp = df.sample(frac=1, random_state=p1.SEED).groupby(["mode", "month"]).head(p1.PER_CELL)
cities, months = sorted(samp.city.unique()), sorted(samp.month.unique())
samp = samp.sort_values("user_id", kind="stable")
X, names = p1.design(samp, W, cities, months)
np.savez("/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/xcheck_sample.npz", X=X, names=np.array(names), rider=samp.user_id.factorize()[0],
         any_acc=samp.any_acc.to_numpy(float), any_dec=samp.any_dec.to_numpy(float))
print("dumped", X.shape)
