# Stock Price Prediction - ANFIS vs MLP vs ARIMA

Dự án dự báo giá cổ phiếu sử dụng 3 mô hình Machine Learning và so sánh hiệu suất.

## 📊 Các mô hình

1. **ANFIS** (Adaptive Neuro-Fuzzy Inference System): Kết hợp mạng nơ-ron và fuzzy logic
2. **MLP** (Multi-Layer Perceptron): Mạng nơ-ron truyền thống
3. **ARIMA** (AutoRegressive Integrated Moving Average): Mô hình thống kê chuỗi thời gian

## 📁 Cấu trúc thư mục

```
Stock-Price-Prediction-ANFIS/
│
├── app.py                 # File chính để chạy chương trình
├── data_loader.py         # Module load và xử lý dữ liệu
├── models.py              # Module chứa các mô hình
├── visualize.py           # Module vẽ biểu đồ
├── portfolio_data.csv     # Dữ liệu giá cổ phiếu
├── requirements.txt       # Các thư viện cần thiết
└── README.md             # File này
```

## 🚀 Cài đặt

1. Clone hoặc download project
2. Cài đặt các thư viện:
```bash
pip install -r requirements.txt
```

## ▶️ Chạy chương trình

```bash
python app.py
```

## 📈 Kết quả

Chương trình sẽ:
1. Load và xử lý dữ liệu giá cổ phiếu AMZN
2. Training 3 mô hình (ANFIS, MLP, ARIMA)
3. Đánh giá hiệu suất với các metrics: RMSE, MAE, MAPE
4. Hiển thị 2 biểu đồ:
   - Biểu đồ so sánh dự báo vs giá thực tế
   - Biểu đồ so sánh các chỉ số đánh giá

## 📊 Metrics đánh giá

- **RMSE** (Root Mean Squared Error): Đo sai số bình phương trung bình
- **MAE** (Mean Absolute Error): Đo sai số tuyệt đối trung bình  
- **MAPE** (Mean Absolute Percentage Error): Đo sai số phần trăm trung bình

➡️ **Giá trị càng thấp = mô hình càng tốt**

## 🎯 Tính năng

✅ Code ngắn gọn, dễ đọc  
✅ Cấu trúc modular rõ ràng  
✅ Biểu đồ đẹp, dễ hiểu với chú thích tiếng Việt  
✅ So sánh chi tiết 3 mô hình  
✅ Metrics đánh giá đầy đủ

## 📝 Tham khảo

- ANFIS: https://pythonhosted.org/scikit-fuzzy/
- MLP: https://scikit-learn.org/
- ARIMA: https://www.statsmodels.org/
