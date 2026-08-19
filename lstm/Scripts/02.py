import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

# 1) Daha önce hazırlanmış saatlik veriyi yükle.
df_hourly = pd.read_csv("df_hourly_csv", index_col=0, parse_dates=True)

# 2) Eksik değerleri temizle.
df_hourly = df_hourly.dropna()

# 3) Modelin öğrenmesi kolay olsun diye tek sütunluk diziyi oluştur.
#    LSTM modeline göre boyut: (örnek_sayısı, zaman_adımı, özellik_sayısı)
values = df_hourly.values.reshape(-1, 1)

# 4) MinMaxScaler ile veriyi 0-1 aralığına ölçekle.
#    Bu, LSTM öğrenimini hızlı ve kararlı hale getirir.
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

# 5) Ölçekleyiciyi sonraki adımlarda tekrar kullanmak için kaydet.
joblib.dump(scaler, "scaler.save")

# 6) Sliding window fonksiyonu:
#    her örnekte önceki 24 saat giriş, sonraki 1 saat hedef olacak şekilde hazırlıyoruz.
def create_sliding_window(data, window_size=24):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

# 7) 24 saatlik pencere ile giriş-çıktı örnekleri oluştur.
window_size = 24
X, y = create_sliding_window(scaled, window_size)

# 8) Veriyi eğitim/test olarak ayır.
#    80% eğitim, 20% test.
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"X_train shape:  {X_train.shape}")
print(f"y_train shape:  {y_train.shape}")

# 9) Sonraki adımlarda yeniden kullanılmak üzere .npy dosyaları kaydet.
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)