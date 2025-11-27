"""
Stock Price Prediction - ANFIS vs MLP vs ARIMA

Chương trình chính để:
1. Load và tiền xử lý dữ liệu giá cổ phiếu
2. Training 3 mô hình: ANFIS, MLP, ARIMA
3. Đánh giá và so sánh hiệu suất
4. Visualization kết quả

"""
import warnings
warnings.filterwarnings('ignore')

from data_loader import load_and_prepare_data
from models import ANFISModel, MLPModel, ARIMAModel, evaluate_model
from visualize import plot_comparison, plot_metrics_comparison
import matplotlib.pyplot as plt
import numpy as np

def main():
    print("=" * 60)
    print("DU BAO GIA CO PHIEU: ANFIS vs MLP vs ARIMA")
    print("=" * 60)
    
    # 1. Load và chuẩn bị dữ liệu
    print("\n[1/4] Dang load du lieu...")
    csv_path = 'portfolio_data.csv'
    X_train, X_test, y_train, y_test, scaler, data = load_and_prepare_data(
        csv_path, column='AMZN', lookback=5
    )
    print(f"  ✓ Train: {len(X_train)} mau")
    print(f"  ✓ Test: {len(X_test)} mau")
    
    # 2. Training các mô hình
    print("\n[2/4] Dang training cac mo hinh...")
    
    # ANFIS
    print("  → Training ANFIS...")
    anfis = ANFISModel(n_clusters=3)
    anfis.fit(X_train, y_train)
    pred_anfis = anfis.predict(X_test)
    print("  ✓ ANFIS hoan thanh")
    
    # MLP
    print("  → Training MLP...")
    mlp = MLPModel()
    mlp.fit(X_train, y_train)
    pred_mlp = mlp.predict(X_test)
    print("  ✓ MLP hoan thanh")
    
    # ARIMA (cần dữ liệu gốc)
    print("  → Training ARIMA...")
    lookback = 5
    train_size = int(0.8 * (len(data) - lookback))
    y_train_arima = data[lookback:lookback + train_size].flatten()
    
    arima = ARIMAModel(order=(5, 1, 0))
    arima.fit(y_train_arima)
    pred_arima_orig = arima.predict(steps=len(X_test))
    # Chuẩn hóa để so sánh
    pred_arima = scaler.transform(pred_arima_orig.reshape(-1, 1)).flatten()
    print("  ✓ ARIMA hoan thanh")
    
    # 3. Đánh giá mô hình
    print("\n[3/4] Dang danh gia ket qua...")
    predictions = {
        'ANFIS': pred_anfis,
        'MLP': pred_mlp,
        'ARIMA': pred_arima
    }
    
    metrics = {}
    for model_name, pred in predictions.items():
        metrics[model_name] = evaluate_model(y_test, pred)
    
    # In kết quả
    print("\n" + "=" * 60)
    print("KET QUA DANH GIA:")
    print("=" * 60)
    for model_name, m in metrics.items():
        print(f"\n{model_name}:")
        print(f"  RMSE: {m['RMSE']:.6f}")
        print(f"  MAE:  {m['MAE']:.6f}")
        print(f"  MAPE: {m['MAPE']:.2f}%")
    
    # Tìm mô hình tốt nhất
    best_model = min(metrics.items(), key=lambda x: x[1]['RMSE'])
    print("\n" + "=" * 60)
    print(f"MO HINH TOT NHAT: {best_model[0]} (RMSE: {best_model[1]['RMSE']:.6f})")
    print("=" * 60)
    
    # 4. Vẽ biểu đồ
    print("\n[4/4] Dang ve bieu do...")
    fig1 = plot_comparison(y_test, predictions, metrics, scaler)
    fig2 = plot_metrics_comparison(metrics)
    
    print("\n✓ Hoan thanh! Dang hien thi bieu do...")
    plt.show()

if __name__ == '__main__':
    main()
