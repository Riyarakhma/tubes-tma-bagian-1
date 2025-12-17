"""
Download Dataset Harga Rumah (California Housing)
Versi: Fix SSL Certificate untuk MacBook
"""

import ssl
import pandas as pd
import numpy as np

# Fix SSL
ssl._create_default_https_context = ssl._create_unverified_context

print("🔄 Downloading dataset...")

try:
    from sklearn.datasets import fetch_california_housing
    
    # Download dataset
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['Price'] = housing.target
    
    # Simpan ke CSV
    df.to_csv('../data/california_housing.csv', index=False)
    
    print("="*60)
    print("✅ Dataset berhasil didownload dan disimpan!")
    print("="*60)
    print(f"📍 Lokasi: data/california_housing.csv")
    print(f"📊 Jumlah data: {len(df)} rumah")
    print(f"📋 Jumlah fitur: {len(df.columns)-1}")
    print(f"\n📌 Kolom dataset:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i}. {col}")
    print("="*60)
    
    # Preview data
    print("\n👀 Preview 5 data pertama:")
    print(df.head())
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\n💡 Solusi: Pastikan koneksi internet aktif!")