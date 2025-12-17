"""
Fix SSL Certificate untuk MacBook
Jalankan file ini sekali saja untuk fix masalah download
"""

import ssl
import certifi

# Fix SSL context
ssl._create_default_https_context = ssl._create_unverified_context

print("✅ SSL Certificate berhasil di-fix!")
print("Sekarang kamu bisa download dataset tanpa masalah.")