import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

def get_data()->tuple[np.ndarray,float]:
    X,y= load_breast_cancer(return_X_y=True)
    return [X,y]