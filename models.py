"""
Module chứa các mô hình dự báo giá cổ phiếu

Bao gồm 3 mô hình:
1. ANFIS (Adaptive Neuro-Fuzzy Inference System)
2. MLP (Multi-Layer Perceptron)
3. ARIMA (AutoRegressive Integrated Moving Average)
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.arima.model import ARIMA
import skfuzzy as fuzz
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge


class ANFISModel:
    """
    ANFIS (Adaptive Neuro-Fuzzy Inference System) Model
    
    Kết hợp fuzzy logic và neural network theo kiến trúc Takagi-Sugeno-Kang.
    Sử dụng Fuzzy C-Means clustering và Ridge Regularization.
    
    Parameters:
        n_clusters: Số lượng fuzzy rules (default=3)
        sigma_scale: Hệ số scale cho độ rộng Gaussian membership (default=1.8)
        alpha: Hệ số Ridge regularization (default=5.0)
    """
    
    def __init__(self, n_clusters=3, sigma_scale=1.8, alpha=5.0):
        """
        Khởi tạo mô hình ANFIS
        
        Args:
            n_clusters: Số lượng fuzzy rules
            sigma_scale: Hệ số scale độ rộng Gaussian membership
            alpha: Hệ số Ridge regularization (L2 penalty)
        """
        self.n_clusters = n_clusters
        self.sigma_scale = sigma_scale
        self.alpha = alpha
        
        self.centers = None  # Tâm clusters từ FCM
        self.sigmas = None   # Độ rộng Gaussian
        self.coeffs = None   # Trọng số TSK consequents
        
    def fit(self, X, y):
        """
        Training ANFIS model
        
        Args:
            X: Input features, shape (n_samples, n_features)
            y: Target values, shape (n_samples,)
        """
        # Validation split (10%)
        val_size = max(int(0.1 * len(X)), 1)
        X_train = X[:-val_size]
        
        # Bước 1: Fuzzy C-Means clustering
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            X_train.T,
            self.n_clusters,
            2,
            error=0.01,
            maxiter=500
        )
        self.centers = cntr
        
        # Bước 2: Tính sigma cho Gaussian membership functions
        self.sigmas = []
        cluster_labels = np.argmax(u, axis=0)
        
        for i in range(self.n_clusters):
            points_in_cluster = X_train[cluster_labels == i]
            if len(points_in_cluster) > 1:
                sigma = np.std(points_in_cluster, axis=0).mean() * self.sigma_scale
                self.sigmas.append(max(sigma, 0.5))
            else:
                self.sigmas.append(1.0)
        
        self.sigmas = np.array(self.sigmas)
        
        # Bước 3: Transform features theo TSK rules
        features_aug = self._transform_features(X)
        
        # Bước 4: Ridge Regression với L2 regularization
        ridge = Ridge(alpha=self.alpha, fit_intercept=False)
        ridge.fit(features_aug, y)
        self.coeffs = ridge.coef_
        
    def _calculate_membership(self, X):
        """
        Tính membership degrees sử dụng Gaussian function
        
        Formula: μ_i(x) = exp(-||x - c_i||² / (2σ_i²))
        
        Returns: Normalized membership matrix (mỗi hàng sum = 1)
        """
        dists = cdist(X, self.centers, metric='sqeuclidean')
        sigmas_sq = 2 * (self.sigmas ** 2)
        membership = np.exp(-dists / sigmas_sq[None, :])
        
        # Normalize
        row_sums = membership.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1e-8
        return membership / row_sums
    
    def _transform_features(self, X):
        """
        Transform features theo Takagi-Sugeno-Kang rules
        
        Mỗi rule: f_i = w_i * (a_i·x + b_i)
        Output: Σ(w_i * f_i) với w_i là membership degree
        """
        membership = self._calculate_membership(X)
        n_samples, n_features = X.shape
        
        X_aug = np.hstack([X, np.ones((n_samples, 1))])  # Thêm bias
        
        features_list = []
        for i in range(self.n_clusters):
            w_i = membership[:, i:i+1]
            features_list.append(w_i * X_aug)
        
        return np.hstack(features_list)
    
    def predict(self, X):
        """
        Dự báo với ANFIS model
        
        Args:
            X (ndarray): Input features - shape (n_samples, n_features)
            
        Returns:
            ndarray: Predictions - shape (n_samples,)
        """
        features_aug = self._transform_features(X)
        return features_aug @ self.coeffs  # Matrix multiplication

class MLPModel:
    """
    Mô hình MLP (Multi-Layer Perceptron) - Mạng nơ-ron truyền thống
    
    Kiến trúc:
    - Input layer: n_features neurons (5 cho lookback=5)
    - Hidden layer 1: 50 neurons (ReLU activation)
    - Hidden layer 2: 25 neurons (ReLU activation)
    - Output layer: 1 neuron (linear - regression)
    
    Thuật toán: Backpropagation với Adam optimizer
    
    Baseline model để so sánh với ANFIS và ARIMA
    """
    
    def __init__(self):
        """Khởi tạo MLP với architecture cố định"""
        self.model = MLPRegressor(
            hidden_layer_sizes=(50, 25),  # 2 hidden layers
            activation='relu',             # ReLU activation
            max_iter=500,                  # Số epochs
            random_state=42                # Reproducibility
        )
    
    def fit(self, X, y):
        """
        Training MLP model
        
        Args:
            X (ndarray): Features - shape (n_samples, n_features)
            y (ndarray): Target - shape (n_samples,)
        """
        self.model.fit(X, y)
    
    def predict(self, X):
        """
        Dự báo với MLP
        
        Args:
            X (ndarray): Input features
            
        Returns:
            ndarray: Predictions
        """
        return self.model.predict(X)


class ARIMAModel:
    """
    ARIMA (AutoRegressive Integrated Moving Average) Model
    
    Mô hình thống kê chuỗi thời gian với order (p, d, q):
    - p: AR order (số lag values)
    - d: Differencing order (để đạt stationarity)
    - q: MA order (số residual errors)
    
    Default: ARIMA(5,1,0)
    """
    
    def __init__(self, order=(5, 1, 0)):
        """
        Khởi tạo ARIMA model
        
        Args:
            order: (p, d, q) parameters
        """
        self.order = order
        self.model = None
        self.model_fit = None
        
    def fit(self, y_train):
        """
        Training ARIMA model
        
        Args:
            y_train: Chuỗi thời gian 1D array
        """
        self.model = ARIMA(y_train, order=self.order)
        self.model_fit = self.model.fit()
    
    def predict(self, steps):
        """
        Dự báo nhiều bước tương lai
        
        Args:
            steps: Số bước cần forecast
        """
        return self.model_fit.forecast(steps=steps)


def evaluate_model(y_true, y_pred):
    """
    Đánh giá mô hình với 4 metrics
    
    Args:
        y_true: Giá trị thực tế
        y_pred: Giá trị dự báo
        
    Returns:
        dict: {'MSE', 'RMSE', 'MAE', 'MAPE'}
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    # MAPE: Tránh chia 0, chỉ tính với giá trị > 0.01
    mask = np.abs(y_true) > 0.01
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = 0.0
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }
