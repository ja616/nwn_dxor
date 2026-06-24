import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from . import config


class BaseRLS:
    def __init__(self, n_features, lambda_factor=None, epsilon=None):
        self.n_features = n_features
        self.lambda_factor = lambda_factor or config.RLS_LAMBDA
        self.epsilon = epsilon or config.RLS_EPSILON
        self.w = np.zeros(n_features)
        self.P = np.eye(n_features) * self.epsilon
        self.sample_count = 0
        self.training_history = {
            'predictions': [],
            'targets': [],
            'accuracies': [],
            'weight_changes': []
        }
    
    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    
    def _predict_raw(self, x):
        """Raw prediction without preprocessing"""
        score = self.w @ x
        prob = self._sigmoid(score)
        return 1 if prob >= 0.5 else 0

    def predict(self, x):
        return self._predict_raw(x)
    
    def update(self, x, y):
        # x is ALREADY preprocessed when called from subclass
        prediction = self._predict_raw(x)
        
        target = float(y)
        projected = self.w @ x
        error = target - projected
        g = self.P @ x
        theta = self.lambda_factor + x.T @ g
        weight_delta = (error * g) / theta
        self.w = self.w + weight_delta
        self.P = (1.0 / self.lambda_factor) * (self.P - np.outer(g, g) / theta)
        
        weight_change = np.linalg.norm(weight_delta)
        self.training_history['predictions'].append(prediction)
        self.training_history['targets'].append(y)
        self.training_history['weight_changes'].append(weight_change)
        
        correct = np.sum(np.array(self.training_history['predictions']) == np.array(self.training_history['targets']))
        accuracy = correct / len(self.training_history['predictions'])
        self.training_history['accuracies'].append(accuracy)
        self.sample_count += 1
        
        return prediction
    
    def evaluate(self, X, y):
        predictions = np.array([self.predict(x) for x in X])
        accuracy = np.mean(predictions == y)
        return accuracy
    
    def _compute_convergence(self, threshold=None):
        accs = self.training_history['accuracies']
        threshold = threshold or config.CONVERGENCE_THRESHOLD
        for i, acc in enumerate(accs):
            if acc >= threshold:
                return i + 1
        return -1


class LinearRLS(BaseRLS):
    def __init__(self, n_electrodes, **kwargs):
        super().__init__(n_features=n_electrodes, **kwargs)
        self.n_electrodes = n_electrodes
    
    def preprocess(self, x):
        return x


class PolynomialRLS(BaseRLS):
    def __init__(self, n_electrodes, degree=2, **kwargs):
        self.n_electrodes = n_electrodes
        self.degree = degree
        self.poly = PolynomialFeatures(degree=degree, include_bias=True)
        # Dummy fit to get number of features
        dummy_x = np.zeros((1, n_electrodes))
        n_poly_features = self.poly.fit_transform(dummy_x).shape[1]
        super().__init__(n_features=n_poly_features, **kwargs)
    
    def preprocess(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        phi = self.poly.transform(x).ravel()
        return phi
    
    def predict(self, x):
        phi = self.preprocess(x)
        return self._predict_raw(phi)
    
    def update(self, x, y):
        phi = self.preprocess(x)
        return super().update(phi, y)


class TemporalPolyRLS(BaseRLS):
    def __init__(self, n_electrodes, delay, degree=2, **kwargs):
        self.n_electrodes = n_electrodes
        self.delay = delay
        self.degree = degree
        self.history = []
        # In the original TemporalPolyRLS, features were x, x_delayed, x^2, x_delayed^2, bias
        n_poly_features = 4 * n_electrodes + 1
        super().__init__(n_features=n_poly_features, **kwargs)
    
    def preprocess(self, x):
        if x.ndim == 2:
            x = x.ravel()
        self.history.append(x.copy())
        if len(self.history) > self.delay:
            x_delayed = self.history[-self.delay - 1]
        else:
            x_delayed = np.zeros_like(x)
        x_squared = x ** 2
        x_delayed_squared = x_delayed ** 2
        bias = np.array([1.0])
        phi = np.concatenate([x, x_delayed, x_squared, x_delayed_squared, bias])
        return phi
    
    def predict(self, x):
        phi = self.preprocess(x)
        return self._predict_raw(phi)
    
    def update(self, x, y):
        phi = self.preprocess(x)
        return super().update(phi, y)
    
    def evaluate(self, X, y):
        self.history = []
        predictions = []
        for x in X:
            pred = self.predict(x)
            predictions.append(pred)
        accuracy = np.mean(np.array(predictions) == y)
        return accuracy

