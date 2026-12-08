import numpy as np
class ReLU:
    def forward(self,x): return np.maximum(0,x)
class Sigmoid:
    def forward(self,x): return 1/(1+np.exp(-x))
class Tanh:
    def forward(self,x): return np.tanh(x)
class Softmax:
    def forward(self,x):
        e=np.exp(x-np.max(x,axis=1,keepdims=True))
        return e/np.sum(e,axis=1,keepdims=True)
