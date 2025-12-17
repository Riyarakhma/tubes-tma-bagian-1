"""
🏠 PREDIKSI HARGA RUMAH - REGRESI LINEAR BERGANDA
Metode Numerik 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
import os
warnings.filterwarnings('ignore')

# Pastikan folder output ada
os.makedirs('../output', exist_ok=True)

class RegresiLinearBerganda:
    """
    Implementasi Regresi Linear Berganda dari NOL
    Menggunakan Normal Equation (tanpa library machine learning)
    """
    
    def __init__(self):
        self.koefisien = None
        self.intercept = None
        self.r_squared = None
        
    def fit(self, X, y):
        """
        Melatih model menggunakan Normal Equation
        Formula: β = (X^T * X)^(-1) * X^T * y
        """
        print("\n🔧 PROSES TRAINING MODEL...")
        print("-"*60)
        
        # Tambahkan kolom 1 untuk intercept
        X_with_intercept = np.c_[np.ones(X.shape[0]), X]
        print(f"   Dimensi X: {X.shape}")
        print(f"   Dimensi X + intercept: {X_with_intercept.shape}")
        
        # Normal Equation
        XtX = X_with_intercept.T @ X_with_intercept
        print(f"   ✓ X^T * X dihitung")
        
        XtX_inv = np.linalg.inv(XtX)
        print(f"   ✓ (X^T * X)^(-1) dihitung")
        
        Xty = X_with_intercept.T @ y
        print(f"   ✓ X^T * y dihitung")
        
        beta = XtX_inv @ Xty
        print(f"   ✓ Koefisien β dihitung")
        
        # Simpan koefisien
        self.intercept = beta[0]
        self.koefisien = beta[1:]
        
        # Hitung R-squared
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        self.r_squared = 1 - (ss_res / ss_tot)
        
        print("-"*60)
        print("✅ MODEL BERHASIL DILATIH!")
        print("="*60)
        print(f"📊 Intercept (β0): {self.intercept:.4f}")
        print(f"📊 R-squared: {self.r_squared:.4f} ({self.r_squared*100:.2f}%)")
        print("="*60)
        
    def predict(self, X):
        """Prediksi nilai y dari X"""
        return X @ self.koefisien + self.intercept
    
    def print_equation(self, feature_names):
        """Cetak persamaan regresi"""
        print("\n" + "="*60)
        print("📐 PERSAMAAN REGRESI LINEAR BERGANDA:")
        print("="*60)
        
        equation = f"Harga = {self.intercept:.4f}"
        for coef, name in zip(self.koefisien, feature_names):
            sign = "+" if coef >= 0 else ""
            equation += f"\n        {sign} {coef:.4f} × {name}"
        
        print(equation)
        print("="*60)
        
        print("\n💡 INTERPRETASI KOEFISIEN:")
        print("-"*60)
        for coef, name in zip(self.koefisien, feature_names):
            effect = "meningkatkan" if coef > 0 else "menurunkan"
            print(f"   • {name}: Setiap kenaikan 1 unit {effect}")
            print(f"     harga sebesar ${abs(coef)*100:.2f}k")
        print("-"*60)


def load_and_prepare_data():
    """Load dan persiapkan dataset"""
    print("\n" + "="*60)
    print("📂 MEMUAT DATASET...")
    print("="*60)
    
    file_path = '../data/california_housing.csv'
    if not os.path.exists(file_path):
        print("❌ File dataset tidak ditemukan!")
        print("💡 Jalankan dulu: python3 download_data.py")
        exit(1)
    
    df = pd.read_csv(file_path)
    
    features = ['MedInc', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']
    X = df[features].values
    y = df['Price'].values
    
    print(f"✅ Dataset berhasil dimuat!")
    print(f"   📊 Jumlah data: {len(df)} rumah")
    print(f"   📋 Jumlah fitur: {len(features)}")
    print(f"   📍 Fitur yang digunakan:")
    for i, feat in enumerate(features, 1):
        print(f"      {i}. {feat}")
    
    print(f"\n📈 STATISTIK DATASET:")
    print(f"   Harga rata-rata: ${np.mean(y)*100:.2f}k")
    print(f"   Harga minimum: ${np.min(y)*100:.2f}k")
    print(f"   Harga maksimum: ${np.max(y)*100:.2f}k")
    print("="*60)
    
    return X, y, features, df


def visualisasi_hasil(y_test, y_pred, model, X_test, feature_names):
    """Buat visualisasi hasil prediksi"""
    
    print("\n📈 Membuat visualisasi...")
    
    plt.style.use('seaborn-v0_8-darkgrid')
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('🏠 Hasil Prediksi Harga Rumah - Regresi Linear Berganda', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # Grafik 1: Prediksi vs Aktual
    axes[0, 0].scatter(y_test, y_pred, alpha=0.6, s=50, 
                       color='dodgerblue', edgecolors='navy', linewidth=0.5)
    axes[0, 0].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 
                    'r--', lw=3, label='Garis Prediksi Sempurna')
    axes[0, 0].set_xlabel('Harga Aktual ($100k)', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Harga Prediksi ($100k)', fontsize=12, fontweight='bold')
    axes[0, 0].set_title(f'Prediksi vs Aktual (R² = {model.r_squared:.4f})', 
                         fontsize=13, fontweight='bold', pad=10)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    
    # Grafik 2: Residual Plot
    residuals = y_test - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6, s=50,
                       color='mediumseagreen', edgecolors='darkgreen', linewidth=0.5)
    axes[0, 1].axhline(y=0, color='red', linestyle='--', lw=3, label='Residual = 0')
    axes[0, 1].set_xlabel('Harga Prediksi ($100k)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Residual (Error)', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Plot Residual (Error)', fontsize=13, fontweight='bold', pad=10)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')
    
    # Grafik 3: Koefisien Regresi
    colors = ['crimson' if c < 0 else 'forestgreen' for c in model.koefisien]
    bars = axes[1, 0].barh(feature_names, model.koefisien, color=colors, 
                           alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_xlabel('Nilai Koefisien (β)', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Fitur', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Koefisien Setiap Fitur', fontsize=13, fontweight='bold', pad=10)
    axes[1, 0].axvline(x=0, color='black', linestyle='-', lw=2)
    axes[1, 0].grid(True, alpha=0.3, axis='x', linestyle='--')
    
    for bar, coef in zip(bars, model.koefisien):
        width = bar.get_width()
        axes[1, 0].text(width, bar.get_y() + bar.get_height()/2, 
                       f' {coef:.3f}', ha='left' if width > 0 else 'right',
                       va='center', fontsize=10, fontweight='bold')
    
    # Grafik 4: Histogram Error
    axes[1, 1].hist(residuals, bins=60, color='mediumpurple', 
                   alpha=0.8, edgecolor='indigo', linewidth=1)
    axes[1, 1].set_xlabel('Error (Residual)', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Frekuensi', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Distribusi Error Prediksi', fontsize=13, fontweight='bold', pad=10)
    axes[1, 1].axvline(x=0, color='red', linestyle='--', lw=3, 
                      label=f'Mean Error = {np.mean(residuals):.4f}')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3, linestyle='--')
    
    textstr = f'Mean: {np.mean(residuals):.4f}\nStd: {np.std(residuals):.4f}'
    axes[1, 1].text(0.05, 0.95, textstr, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    
    output_path = '../output/hasil_regresi.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Visualisasi disimpan: {output_path}")
    
    plt.show()
    print("   ✅ Grafik ditampilkan!")


def evaluasi_model(y_test, y_pred):
    """Evaluasi performa model"""
    
    mae = np.mean(np.abs(y_test - y_pred))
    mse = np.mean((y_test - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print("\n" + "="*60)
    print("📊 EVALUASI PERFORMA MODEL:")
    print("="*60)
    print(f"   MAE  : ${mae*100:.2f}k")
    print(f"   MSE  : {mse:.4f}")
    print(f"   RMSE : ${rmse*100:.2f}k")
    print(f"   MAPE : {mape:.2f}%")
    print("="*60)
    
    if mape < 10:
        interpretasi = "EXCELLENT 🌟"
    elif mape < 20:
        interpretasi = "GOOD ✅"
    elif mape < 30:
        interpretasi = "FAIR ⚠️"
    else:
        interpretasi = "POOR ❌"
    
    print(f"\n💡 Interpretasi: {interpretasi}")
    print(f"   Error rata-rata: {mape:.2f}%")
    
    print("\n" + "="*60)
    print("🔍 CONTOH PREDIKSI (10 Data):")
    print("="*60)
    print(f"{'No':<5} {'Aktual':<15} {'Prediksi':<15} {'Error':<12}")
    print("-"*60)
    
    indices = np.random.choice(len(y_test), min(10, len(y_test)), replace=False)
    
    for i, idx in enumerate(indices, 1):
        actual = y_test[idx]
        pred = y_pred[idx]
        error = abs(actual - pred)
        print(f"{i:<5} ${actual*100:<14.2f}k ${pred*100:<14.2f}k ${error*100:<11.2f}k")
    print("="*60)


def simpan_hasil_csv(y_test, y_pred):
    """Simpan hasil prediksi ke CSV"""
    results_df = pd.DataFrame({
        'Harga_Aktual': y_test * 100,
        'Harga_Prediksi': y_pred * 100,
        'Error': np.abs(y_test - y_pred) * 100,
        'Error_Persen': np.abs((y_test - y_pred) / y_test) * 100
    })
    
    output_path = '../output/hasil_prediksi.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n💾 Hasil disimpan: {output_path}")


def main():
    """Fungsi utama"""
    
    print("\n" + "="*60)
    print("🏠 PREDIKSI HARGA RUMAH")
    print("   REGRESI LINEAR BERGANDA")
    print("="*60)
    
    X, y, feature_names, df = load_and_prepare_data()
    
    print("\n⚙️  MEMBAGI DATA...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   ✓ Training: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"   ✓ Testing: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    print("\n⚙️  NORMALISASI DATA...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ Data dinormalisasi")
    
    model = RegresiLinearBerganda()
    model.fit(X_train_scaled, y_train)
    
    model.print_equation(feature_names)
    
    print("\n🎯 PREDIKSI...")
    y_pred = model.predict(X_test_scaled)
    print(f"   ✓ {len(y_pred)} prediksi dibuat")
    
    evaluasi_model(y_test, y_pred)
    simpan_hasil_csv(y_test, y_pred)
    visualisasi_hasil(y_test, y_pred, model, X_test_scaled, feature_names)
    
    print("\n" + "="*60)
    print("✨ PROGRAM SELESAI!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()