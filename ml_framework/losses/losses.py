import numpy as np
class MSELoss:
    def forward(self,y,yh): return np.mean((y-yh)**2)
class CrossEntropyLoss:
    def forward(self,y,p):
        p=np.clip(p,1e-15,1-1e-15)
        return -np.mean(np.sum(y*np.log(p),axis=1))
