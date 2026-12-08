class GradientDescent:
    def __init__(self,lr=0.01): self.lr=lr
class Momentum(GradientDescent): pass
class RMSProp(GradientDescent): pass
class Adam(GradientDescent): pass
