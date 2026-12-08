import numpy as np
def accuracy(y,yh): return np.mean(y==yh)
def mse(y,yh): return np.mean((y-yh)**2)
def r2_score(y,yh):
    return 1-(np.sum((y-yh)**2)/np.sum((y-y.mean())**2))
