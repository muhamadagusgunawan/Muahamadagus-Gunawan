import pandas as pd

# Membaca dataset
df = pd.read_csv("student-por.csv", sep=";")

# Menampilkan 5 data pertama
print(df.head())

# Menampilkan nama kolom
print("\nNama Kolom:")
print(df.columns)

# Menampilkan ukuran data
print("\nJumlah Data:")
print(df.shape)