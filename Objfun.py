import numpy as np
from Evaluation import net_evaluation
from Global_Vars import Global_Vars
from Model_GRU import Model_GRU


def objfun(Soln):
    data = Global_Vars.Data
    Tar = Global_Vars.Target
    Fitn = np.zeros(Soln.shape[0]) if len(Soln.shape) == 2 else np.zeros(1)
    if len(Soln.shape) == 2:
        sols = Soln
    else:
        sols = np.expand_dims(Soln, axis=0)
    for idx, soln in enumerate(sols):
        sol = np.round(soln).astype(np.int16)
        # Use the prepared dataset features directly for GRU
        Eval, pred = Model_GRU(data, Tar, sol, image_dir="./Dataset")
        # Eval = [accuracy, Sensitivity, precision, F1_score, MAP]; minimize error (100-accuracy)
        accuracy = Eval[0]
        Fitn[idx] = 100.0 - accuracy
    return Fitn if len(Fitn) > 1 else Fitn[0]
