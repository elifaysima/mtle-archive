# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 14:55:05 2026

@author: Lenovo
"""

import os

# Kontrol edilecek ana klasörler (kendi bilgisayarındaki yollar)
DOSYA_YOLLARI = {
    "Epilepsi (ds003029)": r"C:\Users\Lenovo\Desktop\ds003029",
    "Kontrol B(RAIN)2": r"C:\Users\Lenovo\Desktop\ds004993",
    "Kontrol Amigdala (ds003374)": r"C:\Users\Lenovo\Desktop\ds003374",
}

MIN_KATILIMCI_SAYISI = 2  # her veri setinde en az 2 kişi olması idealdir

print("=== Veri Seti Sağlık Taraması ===\n")
toplam_kontrol_birey = 0
toplam_hasta_birey = 0

for isim, yol in DOSYA_YOLLARI.items():
    durum = "✅ VAR"
    birey_sayisi = 0
    
    if not os.path.exists(yol):
        durum = "❌ YOK (klasör bulunamadı)"
    else:
        # sub-* ile başlayan klasörleri say
        alt_dizinler = [d for d in os.listdir(yol) if os.path.isdir(os.path.join(yol, d)) and d.startswith('sub-')]
        birey_sayisi = len(alt_dizinler)
        
        if birey_sayisi == 0:
            durum = "⚠️ VAR ama içi boş (hiç katılımcı yok)"
        elif birey_sayisi < MIN_KATILIMCI_SAYISI:
            durum = f"⚠️ VAR ama çok az katılımcı ({birey_sayisi} kişi)"
        
        # İstatistik için say
        if "Epilepsi" in isim:
            toplam_hasta_birey += birey_sayisi
        else:
            toplam_kontrol_birey += birey_sayisi
    
    print(f"{isim}: {durum} ({birey_sayisi} katılımcı)")

print("\n--- Sonuç ---")
print(f"Toplam hasta birey: {toplam_hasta_birey}")
print(f"Toplam kontrol birey: {toplam_kontrol_birey}")

if toplam_hasta_birey >= 1 and toplam_kontrol_birey >= 1:
    print("\n🎉 En az 1 hasta ve 1 kontrol bireyi var, kod çalıştırılabilir!")
else:
    print("\n❌ Yeterli birey yok! Lütfen eksik veri setini indir.")
    if toplam_kontrol_birey == 0:
        print("   → Kontrol grubu tamamen eksik. En az birini indir:")
        print("     openneuro-py download --dataset=ds004993 --include=sub-01   (B(RAIN)2)")
        print("     openneuro-py download --dataset=ds003374 --include=sub-01   (Amigdala)")