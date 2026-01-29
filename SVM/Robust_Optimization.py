import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from data_loader import get_data

def robust_svm()->tuple[np.ndarray,float]:
    X,y= get_data()
    scale=StandardScaler()
    X_scaled=scale.fit_transform(X)
    Xi=X_scaled[y==0]
    Yi=X_scaled[y==1]
    Xi.shape
    print(Yi.shape)
    a=cp.Variable(X.shape[1])
    b=cp.Variable()
    ui=cp.Variable(Xi.shape[0])
    vi=cp.Variable(Yi.shape[0])
    rho=1.0
    objective=cp.Minimize(0.5*cp.sum_squares(a)+rho*(cp.sum(ui)+cp.sum(vi)))
    constrain=[]
    for i in range(Xi.shape[0]):
        constrain.append(((a.T)@Xi[i]+b>=1-ui[i]))
    for i in range(Yi.shape[0]):
        constrain.append(((a.T)@Yi[i]+b<=-1+vi[i]))
    constrain+=[ui>=0,vi>=0]
    problem=cp.Problem(objective,constrain)
    problem.solve()
    a_opt=a.value
    b_opt=b.value
    return [a_opt,b_opt]
    