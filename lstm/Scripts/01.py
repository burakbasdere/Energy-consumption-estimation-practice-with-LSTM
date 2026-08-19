import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

# 1) Ham veriyi okuyup ayrıştırıyoruz.
# Elektrik tüketim dosyası ; ile ayrılmış olduğu için sep=";" kullanıyoruz.
# "?" işaretleri eksik veri olarak kabul ediliyor.
df = pd.read_csv(
    "D:\\LSTM\\household_power_consumption.txt",
    sep=";",
    na_values="?",
    low_memory=False,
)

# 2) Tarih ve saat sütunlarını birleştirip tek datetime sütununa çeviriyoruz.
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True, errors='coerce')

# 3) Tarih bilgisi index olarak alınır; gereksiz Date/Time sütunları kaldırılır.
df.set_index("datetime", inplace=True)
df = df.drop(columns=["Date", "Time"])

# 4) Elektrik tüketim değeri sayısal formata çevrilir ve NaN değerler temizlenir.
df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
df = df.dropna(subset=["Global_active_power"])

# 5) Saatlik ortalama tüketimi hesaplıyoruz.
# Modelin girişine daha düzgün bir zaman serisi vermek için saatlik veri kullanılır.
df_hourly = df["Global_active_power"].resample("h").mean()

print(df_hourly.head())

# 6) Verinin görselini çiziyoruz; bu adım sadece kontrol amacıyla yapılır.
plt.figure()
plt.plot(df_hourly, label="saatlik guc tuketimi")
plt.title("enerji tuketimi")
plt.xlabel("time")
plt.ylabel("KW")
plt.legend()
plt.show()

# 7) Hazırlanan saatlik veri, sonraki adımlarda kullanılmak üzere CSV olarak kaydedilir.
df_hourly.to_csv("df_hourly_csv")