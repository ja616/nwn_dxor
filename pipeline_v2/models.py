"""
Pipeline V2 -- Online Learning Models
OnlineRLS (classification) and OnlineRLS_Regression (regression).
These are the ONLY readout models used in the entire pipeline.
"""
import numpy as np
from sklearn.metrics import r2_score


class OnlineRLS:
    """Online Recursive Least Squares -- multi-class classification."""

    def __init__(self, n_features, n_classes, lambda_init=1000):
        self.W = np.zeros((n_features, n_classes))
        self.P = np.eye(n_features) * lambda_init

    def update(self, x, y_oh):
        x = x.reshape(-1, 1)
        y_oh = y_oh.reshape(-1, 1)
        Px = self.P @ x
        denom = 1.0 + (x.T @ Px)[0, 0]
        K = Px / denom
        error = y_oh - self.W.T @ x
        self.W += K @ error.T
        self.P -= K @ x.T @ self.P

    def predict(self, X):
        return np.argmax(X @ self.W, axis=1)

    def evaluate(self, X, y):
        return float(np.mean(self.predict(X) == y))


class OnlineRLS_Regression:
    """Online Recursive Least Squares -- scalar regression."""

    def __init__(self, n_features, lambda_init=1000):
        self.W = np.zeros(n_features)
        self.P = np.eye(n_features) * lambda_init

    def update(self, x, y_true):
        Px = self.P @ x
        denom = 1.0 + x @ Px
        K = Px / denom
        error = y_true - self.W @ x
        self.W += K * error
        self.P -= np.outer(K, x @ self.P)

    def predict(self, X):
        return X @ self.W

    def evaluate(self, X, y):
        preds = self.predict(X)
        return float(r2_score(y, preds))


class IncrementalKernelRidge:
    """
    Simplified kernel learning with incremental batch updates
    Used exclusively to test decoder expressiveness vs electrode selection.
    """
    
    def __init__(self, kernel_type='rbf', kernel_params=None, 
                 lambda_reg=0.1, batch_size=100, max_samples=800):
        self.kernel_type = kernel_type
        self.kernel_params = kernel_params or {}
        self.lambda_reg = lambda_reg
        self.batch_size = batch_size
        self.max_samples = max_samples
        
        self.X_train = []
        self.y_train = []
        self.alpha = None
        self.X_support = None
        self.n_updates = 0
    
    def _kernel(self, X, Z):
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if Z.ndim == 1:
            Z = Z.reshape(1, -1)
            
        if self.kernel_type == 'rbf':
            sigma = self.kernel_params.get('sigma', 1.0)
            dists = np.sum((X[:, None, :] - Z[None, :, :]) ** 2, axis=2)
            return np.exp(-dists / (2 * sigma ** 2))
            
        elif self.kernel_type == 'poly':
            degree = self.kernel_params.get('degree', 2)
            c = self.kernel_params.get('c', 1.0)
            return (X @ Z.T + c) ** degree
    
    def _recompute_model(self):
        if len(self.X_train) == 0:
            return
        
        if len(self.X_train) > self.max_samples:
            self.X_support = np.array(self.X_train[-self.max_samples:])
            y_support = np.array(self.y_train[-self.max_samples:])
        else:
            self.X_support = np.array(self.X_train)
            y_support = np.array(self.y_train)
        
        K = self._kernel(self.X_support, self.X_support)
        n = len(self.X_support)
        
        try:
            self.alpha = np.linalg.solve(K + self.lambda_reg * np.eye(n), y_support)
        except:
            self.alpha = np.linalg.lstsq(K + self.lambda_reg * np.eye(n), y_support, rcond=None)[0]
    
    def update(self, x, y_true):
        self.X_train.append(x.copy())
        self.y_train.append(float(y_true))
        self.n_updates += 1
        
        if self.n_updates % self.batch_size == 0:
            self._recompute_model()
    
    def predict(self, X):
        if self.alpha is None or self.X_support is None:
            return np.zeros(len(X))
        K = self._kernel(X, self.X_support)
        return K @ self.alpha
    
    def evaluate(self, X, y):
        preds = self.predict(X)
        return float(r2_score(y, preds))
