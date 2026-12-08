class NeuralNetwork:
    def __init__(self): self.layers=[]
    def add(self,layer): self.layers.append(layer)
    def forward(self,x):
        for l in self.layers: x=l.forward(x)
        return x
