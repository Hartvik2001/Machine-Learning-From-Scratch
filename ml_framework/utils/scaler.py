import numpy as np
class StandardScaler:
    def fit(self,X): self.mean=X.mean(0); self.std=X.std(0)
    def transform(self,X): return (X-self.mean)/(self.std+1e-8)
    def fit_transform(self,X): self.fit(X); return self.transform(X)
