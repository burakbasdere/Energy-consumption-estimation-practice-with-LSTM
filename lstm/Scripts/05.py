import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
import joblib

# 1) Eğitilmiş modeli ve ölçekleyiciyi yükle.
#    H5 formatı ile Keras 3 arasında uyumsuzluk olabiliyor; compile=False ile yüklemek gerekir.
model = load_model("D:\\LSTM\\lstm_model.h5", compile=False)
scaler = joblib.load("D:\\LSTM\\scaler.save")

# 2) Sonraki 48 saati al; ilk 24 saat giriş, sonraki 24 saat gerçek gelecek değer olacak.
df_hourly = pd.read_csv("D:\\LSTM\\df_hourly_csv", index_col=0, parse_dates=True)
last_48 = df_hourly.iloc[-48:].copy()
last_24_real = last_48.iloc[:24].values
real_next_24 = last_48.iloc[24:].values

# 3) Test setindeki son pencereyi kullanarak tahmin için başlangıç girişini hazırla.
X_test = np.load("X_test.npy")
forecast_input = X_test[-1].copy()

# 4) Gelecek 24 saat için tahminleri sırayla üret.
future_predictions = []
for _ in range(24):
    # LSTM girişini 3D'ye çevir.
    input_3d = forecast_input.reshape(1, forecast_input.shape[0], 1)

    # Ölçeklenmiş tahmini üret.
    next_scaled = model.predict(input_3d, verbose=0)[0]

    # Tahmini orijinal ölçeğe çevir.
    next_value = scaler.inverse_transform(next_scaled.reshape(1, -1))[0][0]

    # Gelecek değer listesine orijinal ölçekli değeri ekle.
    future_predictions.append(next_value)

    # Sonraki adım için pencereyi güncelle.
    forecast_input = np.vstack((forecast_input[1:], next_scaled.reshape(1, 1)))

# 5) Gerçek ve tahmin serilerini çiz.
plt.figure()
plt.plot(real_next_24.flatten(), label="gerçek(gelecek 24 saat)", linewidth=2)
plt.plot(future_predictions, label="tahmin(gelecek 24 saat)", linewidth=2, linestyle="--")
plt.title("gelecek 24 saat: gerçek vs tahmin")
plt.xlabel("saat")
plt.ylabel("kwh")
plt.legend()
plt.grid(True)
plt.show()