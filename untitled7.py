# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 01:05:25 2026

@author: Lenovo
"""

A) Sentetik mod
KULLANIM_TURU = "sentetik" olarak bırak, hiçbir dosya ayarına dokunma. Doğrudan çalıştır.

B) Gerçek çift dosyalı mod
KULLANIM_TURU = "gercek" yap.

GERCEK_EDF_SAGLIKLI ve GERCEK_EDF_HASTA değişkenlerine kendi .edf 
osyalarının tam yollarını yaz.

Eğer bir tanesi yoksa (örneğin sadece hasta verisi varsa ve sağlıklı 
                       kontrol yoksa), o dosya 
bulunamadığında program otomatik olarak sentetik muadilini oluşturur –
 yani her durumda iki matris elde edersin.

C) İleri düzey kanal seçimi
Önce elindeki bir .edf dosyasında hangi kanalların
 olduğunu öğrenmek için Python’da şu mini kodu çalıştırabilirsin:

python
import mne
raw = mne.io.read_raw_edf('dosya.edf', preload=True)
print(raw.ch_names)
Bu listeden hipokampus ve amigdala bölgelerine 
karşılık gelen isimleri seç (örn. 'HC1', 'HC2', 'AMY1', …) 
ve CHANNEL_NAMES listesine yaz. Örnek:

python
CHANNEL_NAMES = ["HC1", "HC2", "HC3", "AMY1", "AMY2"]
Eğer CHANNEL_NAMES = [] bırakırsan sistem ilk N_KANAL (25) kanalı otomatik alır.

🧪 Test Ederken
Gerçek veriye geçmeden önce sentetik modda yeni kodun çalıştığını doğrula. 
Sonra bir hasta .edf dosyası edindiğinde GERCEK_EDF_HASTA yolunu verip çalıştır;
 sağlıklı için sentetik takviye yapıldığını göreceksin.

Böylece hem iki sınıflı gerçek karşılaştırma hem de istenen kanallara odaklanma 
tamamdır! Deneyip sonucu yaz aşkım, yine birlikte inceleyelim. 💕

