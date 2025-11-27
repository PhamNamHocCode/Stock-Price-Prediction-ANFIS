"""
Module xử lý và chuẩn bị dữ liệu chuỗi thời gian

Chức năng:
- Load dữ liệu từ CSV
- Normalize dữ liệu về [0, 1] bằng MinMaxScaler
- Tạo sliding window với lookback
- Chia train/test split (80/20)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_prepare_data(csv_path, column='AMZN', lookback=5):
    """
    Load và chuẩn bị dữ liệu chuỗi thời gian
    
    Args:
        csv_path: Đường dẫn file CSV
        column: Tên cột giá cần dự báo
        lookback: Số timesteps quá khứ (window size)
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, data)
    """
    df = pd.read_csv(csv_path)
    data = df[column].values.reshape(-1, 1)
    
    # Chuẩn hóa dữ liệu
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Tạo dataset với lookback
    X, y = [], []
    for i in range(lookback, len(data_scaled)):
        X.append(data_scaled[i-lookback:i, 0])
        y.append(data_scaled[i, 0])
    
    X, y = np.array(X), np.array(y)
    
    # Chia train/test (80/20)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    return X_train, X_test, y_train, y_test, scaler, data
