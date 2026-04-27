# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 01:01:17 2026

@author: Lenovo
"""

B) Gerçek Veriyle Çalışmak
MNE kütüphanesini yükle:
Anaconda Prompt'ta mtle_env aktifken:

bash
pip install mne
Bir .edf dosyası edin. Örneğin iEEG.org’dan "Study 001" gibi bir hastanın 
.edf dosyasını indirip masaüstüne koy.

Kodun başındaki ayarları düzenle:

python
KULLANIM_TURU = "gercek"
GERCEK_EDF_DOSYASI = "C:/Users/Lenovo/Desktop/hasta.edf"   # Kendi dosya yolun
DURATION_SN = 60   # Analiz için kaç saniye alınacak
N_KANAL = 25       # Kullanılacak kanal sayısı
Çalıştır:

bash
python mtle_ieeg_dual.py
Gerçek veride tek bir hasta olduğu için sağlıklı/patolojik kıyaslaması yapamayız
 diye düşünme: kod şu an gerçek dosyayı sağlıklı, yapay bir patolojiyi de sentetik o
 larak ekleyip VQE karşılaştırması yapıyor. Eğer elinde hem hasta hem kontrol .edf dosyaları
 varsa, kodun ilgili bölümünü iki ayrı dosya okuyacak şekilde genişletebiliriz.