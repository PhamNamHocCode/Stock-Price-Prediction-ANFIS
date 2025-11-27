"""
Module visualization để so sánh kết quả các mô hình

Chức năng:
- Vẽ biểu đồ so sánh predictions vs actual values
- Vẽ biểu đồ so sánh metrics (RMSE, MAE, MAPE)
- Highlight mô hình tốt nhất
"""
import matplotlib.pyplot as plt
import numpy as np

# Cấu hình font
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def plot_comparison(y_test, predictions, metrics, scaler):
    """
    Vẽ biểu đồ so sánh 3 mô hình
    
    Args:
        y_test: Giá trị thực tế
        predictions: Dict chứa predictions của các mô hình
        metrics: Dict chứa metrics của các mô hình
        scaler: MinMaxScaler để inverse transform
    """
    # Inverse transform về giá gốc
    y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('So sanh du bao gia co phieu: ANFIS vs MLP vs ARIMA', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    colors = {'ANFIS': '#2E86AB', 'MLP': '#A23B72', 'ARIMA': '#F18F01'}
    
    # Plot 1: So sánh tất cả mô hình
    ax1 = axes[0, 0]
    ax1.plot(y_test_orig, label='Gia thuc te', color='black', 
             linewidth=2, marker='o', markersize=3, alpha=0.7)
    
    for model_name, pred in predictions.items():
        pred_orig = scaler.inverse_transform(pred.reshape(-1, 1)).flatten()
        ax1.plot(pred_orig, label=f'Du bao {model_name}', 
                color=colors[model_name], linewidth=1.5, alpha=0.8)
    
    ax1.set_title('So sanh tat ca mo hinh', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Thoi gian (ngay)', fontsize=10)
    ax1.set_ylabel('Gia (USD)', fontsize=10)
    ax1.legend(loc='best', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2, 3, 4: Chi tiết từng mô hình
    positions = [(0, 1), (1, 0), (1, 1)]
    for idx, (model_name, pred) in enumerate(predictions.items()):
        ax = axes[positions[idx]]
        pred_orig = scaler.inverse_transform(pred.reshape(-1, 1)).flatten()
        
        ax.plot(y_test_orig, label='Gia thuc te', color='black', 
                linewidth=2, marker='o', markersize=3, alpha=0.7)
        ax.plot(pred_orig, label=f'Du bao {model_name}', 
                color=colors[model_name], linewidth=2, alpha=0.8)
        
        # Thêm metrics vào title
        m = metrics[model_name]
        title = f'{model_name} - RMSE: {m["RMSE"]:.4f}, MAE: {m["MAE"]:.4f}, MAPE: {m["MAPE"]:.2f}%'
        ax.set_title(title, fontweight='bold', fontsize=10)
        ax.set_xlabel('Thoi gian (ngay)', fontsize=10)
        ax.set_ylabel('Gia (USD)', fontsize=10)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_metrics_comparison(metrics):
    """Vẽ biểu đồ so sánh metrics"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('So sanh chi so danh gia cac mo hinh', 
                 fontsize=14, fontweight='bold')
    
    models = list(metrics.keys())
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    metric_names = ['RMSE', 'MAE', 'MAPE']
    metric_labels = ['RMSE (Thap hon = Tot hon)', 
                     'MAE (Thap hon = Tot hon)', 
                     'MAPE (%) (Thap hon = Tot hon)']
    
    for idx, (metric, label) in enumerate(zip(metric_names, metric_labels)):
        values = [metrics[model][metric] for model in models]
        bars = axes[idx].bar(models, values, color=colors, alpha=0.7, edgecolor='black')
        
        # Thêm giá trị lên trên cột
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                          f'{val:.3f}',
                          ha='center', va='bottom', fontweight='bold')
        
        axes[idx].set_title(label, fontweight='bold', fontsize=11)
        axes[idx].set_ylabel('Gia tri', fontsize=10)
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Highlight mô hình tốt nhất
        best_idx = values.index(min(values))
        bars[best_idx].set_edgecolor('green')
        bars[best_idx].set_linewidth(3)
    
    plt.tight_layout()
    return fig
