import pickle, os, sys
from run_all import _load_prep, _group_exog
from models_arima import walk_forward
pr = _load_prep(); logp, n_train = pr["logp"], pr["n_train"]
done = True
for tag, g in [("r010_arima_G0", None), ("r010_ax_G2_ind", "G2_ind"), ("r010_ax_G3_all", "G3_all")]:
    st = walk_forward(tag, logp, n_train, (0, 1, 0), X_exog=None if g is None else _group_exog(pr, g), chunk_sec=25)
    if st is None: done = False; break
print("DONE010" if done else "MORE")
