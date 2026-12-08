import numpy as np
class Dense:
    def __init__(self,inp,out):
        self.weights=np.random.randn(inp,out)*0.01
        self.bias=np.zeros((1,out))
    def forward(self,x):
        self.input=x
        return x@self.weights+self.bias
