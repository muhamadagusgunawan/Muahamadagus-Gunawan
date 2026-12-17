import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================
# Membaca Dataset
# ==========================

print("Membaca dataset...")

df = pd.read_csv("student-por.csv", sep=";")

print("\n5 Data Pertama")
print(df.head())

print("\nUkuran Dataset :", df.shape)

# ==========================
# Mengubah Data Kategori Menjadi Angka
# ==========================

print("\nMelakukan Encoding Data...")

encoder = LabelEncoder()

for kolom in df.select_dtypes(include=["object"]).columns:
    df[kolom] = encoder.fit_transform(df[kolom])

print("\nTipe Data Setelah Encoding")
print(df.dtypes)

# ==========================
# Feature dan Target
# ==========================

X = df.drop(columns=["G3"])
y = df["G3"]

# ==========================
# Split Data
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nJumlah Data Training :", len(X_train))
print("Jumlah Data Testing  :", len(X_test))

# ==========================
# Membuat Model
# ==========================

print("\nTraining Model Random Forest...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Training Selesai")

# ==========================
# Prediksi
# ==========================

prediksi = model.predict(X_test)

# ==========================
# Evaluasi
# ==========================

mae = mean_absolute_error(y_test, prediksi)
mse = mean_squared_error(y_test, prediksi)
rmse = mse ** 0.5
r2 = r2_score(y_test, prediksi)

print("\n==============================")
print("HASIL EVALUASI MODEL")
print("==============================")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# ==========================
# Simpan Model
# ==========================

joblib.dump(model, "model.pkl")

print("\nModel berhasil disimpan sebagai model.pkl")
print("Proses selesai.")