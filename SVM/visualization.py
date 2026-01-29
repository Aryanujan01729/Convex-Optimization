import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from Robust_Optimization import robust_svm
from data_loader import get_data


def plot_graph():
    X,y=get_data()
    scaler=StandardScaler()
    a,b=robust_svm()
    X_scaled=scaler.fit_transform(X)
    pca=PCA(n_components=2)
    Xpca=pca.fit_transform(X_scaled)
    X0=Xpca[y==0]
    X1=Xpca[y==1]
    a_pca=pca.components_@ a
    b_pca=float(b)
    plt.figure(figsize=(8,6))
    plt.scatter(X0[:,0],X0[:,1],label="Class 0",alpha=0.6)
    plt.scatter(X1[:,0],X1[:,1],label="Class 1", alpha=0.6)
    x_val= np.linspace(Xpca[:,0].min(),Xpca[:,0].max(),200)
    y_val=-(a_pca[0]*x_val+b_pca)/a_pca[1]
    plt.plot(x_val,y_val,label="linear Classifier", linewidth=2)
    plt.title('Robust Optimization Based SVM')
    plt.show()


    svm=SVC(kernel="linear",C=1.0)
    svm.fit(Xpca,y)
    w=svm.coef_[0]
    b=svm.intercept_[0]
    plt.scatter(X0[:,0],X0[:,1],label="Class 0",alpha=0.6)
    plt.scatter(X1[:,0],X1[:,1],label="Class 1",alpha=0.6)
    x_val1=np.linspace(Xpca[:,0].min(),Xpca[:,0].max(),200)
    y_val1=-(w[0]*x_val1+b)/w[1]
    plt.plot(x_val1,y_val1,label="linear classifier",linewidth=2)
    plt.title('ML based SVM')
    plt.show()

    