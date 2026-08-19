import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# 1) Test verilerini yükle.
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# 2) Eğitilmiş modeli ve ölçekleyiciyi yükle.
model = load_model("D:\\LSTM\\lstm_model.h5")
scaler = joblib.load("scaler.save")

# 3) Modelden tahmin al.
#    Çıktı ölçeklenmiş olarak gelir; bunu geri orijinal ölçeğe çevirmek gerekir.
y_pred_scaled = model.predict(X_test, verbose=0)

# 4) Orijinal ölçekteki tahmin ve gerçek değerleri elde et.
y_pred = scaler.inverse_transform(y_pred_scaled)
y_true = scaler.inverse_transform(y_test)

# 5) Performans metriklerini hesapla.
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"mae: {mae}")
print(f"rmse: {rmse}")

# 6) Gerçek ve tahmini aynı skalada çiz.
plt.figure(figsize=(12, 5))
plt.plot(y_true[:200], label="Gerçek", linewidth=2, color="blue")
plt.plot(y_pred[:200], label="Tahmin", linestyle="--", color="red")
plt.title("Gerçek vs Tahmin")
plt.xlabel("Saat")
plt.ylabel("Tüketim")
plt.legend()
plt.tight_layout()
plt.show()

