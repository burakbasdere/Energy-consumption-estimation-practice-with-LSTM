import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import LSTM, Dense, Input, Dropout
from keras.callbacks import EarlyStopping
from keras.losses import MeanSquaredError

import matplotlib.pyplot as plt

# 1) Önceden hazırlanmış eğitim/test verilerini yükle.
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# 2) Basit LSTM modeli kur.
#    Input: (zaman_adımı, özellik_sayısı)
#    LSTM katmanı, ardından tek çıkışlı Dense katmanı.
model = Sequential()
model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
model.add(LSTM(256, activation="tanh"))
model.add(Dense(1))

# 3) Modeli derle.
#    Amaç: bir sonraki değer için en yakın tahmin üretmek.
model.compile(optimizer="adam", loss=MeanSquaredError())

# 4) Erken durdurma (early stopping): overfitting'i önlemek için val_loss izlenir.
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# 5) Modeli eğit.
#    validation_data=(X_test, y_test) burada test setini doğrulama için kullanıyoruz.
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1,
)

# 6) Test seti üzerinde tahmin yap.
y_pred = model.predict(X_test)

# 7) Gerçek ve tahmin değerlerini ilk 200 örnek için çiz.
plt.figure(figsize=(12, 5))
plt.plot(y_test[:200], label='Gerçek Değerler (Actual)', color='blue')
plt.plot(y_pred[:200], label='Model Tahminleri (Predicted)', color='red', linestyle='--')
plt.title('Test Verisi Üzerinde Gerçek vs Tahmin')
plt.xlabel('Zaman Adımı')
plt.ylabel('Değer')
plt.legend()
plt.show()

# 8) Eğitilmiş modeli kaydet.
model.save("lstm_model01.h5")