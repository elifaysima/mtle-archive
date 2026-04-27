# 🗃️ MTLE Projesi – Geçmiş Versiyon Arşivi

Bu repo, "Mezyal Temporal Lob Epilepsisi (MTLE) için Hibrit Kuantum–Klasik Tanı Sistemi" projesinin geliştirme sürecinde ortaya çıkan **eski sürümleri** ve **prototipleri** saklamak için oluşturulmuştur.

Projenin son hali ve çalıştırma adımları için lütfen ana repoyu ziyaret edin:  
https://github.com/elifaysima/teknofest-2242

---

## Dosyalar ve Geliştirme Hikayeleri

### 1. quantum0.py
**Aşama:** İlk sentetik prototip  
**Ne yapıyordu?**  
Tamamen yapay sinir ağırlık matrisleriyle (Brian2 olmadan) çalışan, projenin teorik omurgasını (Ising modeli, VQE enerji farkı) test eden ilk versiyon.  
**Neden arşivde?**  
Gerçek hasta verisi yoktu; VQC rastgele kuantum doğum makinası örneklerine dayandığı için klinik anlam taşımıyordu. Yerini sentetik iEEG sinyallerine bıraktı.

### 2. q0.py
**Aşama:** NaN korumalı sentetik versiyon  
**Ne yapıyordu?**  
quantum0.py ile aynı işlevde, ancak extract_features_from_samples fonksiyonuna NaN kontrolü ve otomatik temizlik eklenmiş hali.  
**Neden arşivde?**  
Sınıflandırma hala gerçek fizyolojiyle bağlantısız kuantum doğum makinası örneklerine dayanıyordu. Yerini gerçek iEEG verisine geçen sürümlere bıraktı.

### 3. untitled2.py
**Aşama:** Sentetik iEEG sinyali denemesi  
**Ne yapıyordu?**  
Sağlıklı ve patolojik (aşırı senkronize) yapay iEEG sinyalleri üretip PLV matrisi hesaplayan ilk prototip.  
**Neden arşivde?**  
Sinyaller tamamen yapaydı; kuantum modülleri (VQE, VQC) ve ana akış tamamlanmamıştı. Yerini gerçek hasta verisi okuyabilen config-for-quantumbrain.py aldı.

### 4. q1.py
**Aşama:** Sentetik / Gerçek mod ayrımı  
**Ne yapıyordu?**  
Kullanıcıya "sentetik" veya "gercek" seçeneği sunan, gerçek .edf dosyasını mne ile okuyup PLV matrisi çıkaran ilk esnek versiyon.  
**Neden arşivde?**  
Gerçek veri modunda yalnızca tek bir .edf dosyası okunabiliyordu; çoklu format (.vhdr, .set) desteği yoktu. Sınıflandırma hala kuantum doğum makinasının rastgele örneklerini kullanıyordu. Yerini mtle_ieeg_dual.py aldı.

### 5. untitled6.py
**Aşama:** İki sınıf (sağlıklı/hasta) + kanal seçimi  
**Ne yapıyordu?**  
İki ayrı .edf dosyası (sağlıklı/hasta) tanımlamaya ve isteğe bağlı kanal ismi seçimine olanak tanıyan gelişmiş versiyon.  
**Neden arşivde?**  
Yalnızca .edf formatını destekliyordu; hata yönetimi zayıftı. Sınıflandırma için PLV matrisinden gerçek öznitelikler çıkarılmıyordu. Yerini çoklu format ve anlamlı öznitelikler getiren config-for-quantumbrain.py aldı.

### 6. config-for-quantumbrain2.py
**Aşama:** Çoklu veri seti konfigürasyonu (tek hasta)  
**Ne yapıyordu?**  
DATASETS sözlüğü ile birden fazla veri setini tanımlayabilen, ilk bulduğu uyumlu dosyayı (.edf/.vhdr/.set) okuyan ve otomatik kanal seçimi yapan versiyon.  
**Neden arşivde?**  
Yalnızca ilk katılımcıyı işliyor, diğer veri setlerine geçmiyordu. Sınıflandırma hala rastgele kuantum örneklerine dayanıyordu. Yerini tüm runları birleştiren qbrain1.2.py aldı.

### 7. qbrain1.2.py
**Aşama:** Çoklu run birleştirme (tek hasta)  
**Ne yapıyordu?**  
config-for-quantumbrain2.py ile aynı, ancak load_ieeg_and_compute_plv fonksiyonu tüm runları (run-01, run-02...) zaman ekseninde birleştiriyordu.  
**Neden arşivde?**  
Çoklu veri seti döngüsü tamamlanmamıştı; sınıflandırma hala rastgele örneklerle yapılıyordu. Yerini anlamlı PLV öznitelikleri çıkaran qbrain.py aldı.

### 8. qbrain.py
**Aşama:** PLV özniteliklerine geçiş (tek hasta)  
**Ne yapıyordu?**  
Ham iEEG verisini preiktal/iktal olarak bölüp, PLV matrisinden 7 anlamlı fizyolojik öznitelik (ortalama bağlantı, HPC/AMYG alt ağ ortalamaları, asimetri vb.) çıkaran ilk versiyon. VQE enerji analizi eklendi ancak öznitelik olarak kullanılmadı.  
**Neden arşivde?**  
Yalnızca tek hasta işliyordu; VQE enerjisi sınıflandırmaya dahil edilmemişti. Yerini çoklu hasta ve VQE enerji özniteliği getiren qbfinal.py aldı.

### 9. qbfinal.py
**Aşama:** Çoklu hasta + anlamlı PLV öznitelikleri  
**Ne yapıyordu?**  
Tüm hasta klasörlerini tarayıp, her birinden preiktal/iktal PLV öznitelikleri çıkaran ve 5-katlı CV ile sınıflandırma yapan ilk kararlı sürüm.  
**Neden arşivde?**  
Henüz VQE enerji özniteliği eklenmemişti; veri çoğaltma stratejisi sabit gürültü eklemeye dayanıyordu. Yerini doğal pencere çoğaltması ve VQE enerji özniteliği getiren qbfinal2.py ile quantumbrain.py aldı.

### 10. qbfinal2.py
**Aşama:** Doğal çoğaltma + kalite kontrolü  
**Ne yapıyordu?**  
Kayıt süresi ve kanal sayısına göre filtreleme, farklı zaman pencerelerinden (5., 10., 15., 20., 25. saniyeler) doğal örnek çoğaltma ve hastaya özel normalizasyon getiren gelişmiş sürüm.  
**Neden arşivde?**  
VQE enerji özniteliği henüz eklenmemişti. Yerini quantumbrain.py ve mtle_final_v3.py aldı.

### 11. quantumbrain.py
**Aşama:** Çoklu veri seti + VQE enerji özniteliği  
**Ne yapıyordu?**  
Üç veri setini (epilepsi, B(RAIN)2, ds003374) aynı anda işleyen, VQE enerjisini 8. öznitelik olarak ekleyen ve kuantum avantajını ilk kez somut olarak gösteren sürüm.  
**Neden arşivde?**  
VQC ayarları (6-qubit, reps=2, full entanglement) simülasyon süresini uzatıyordu. Yerini daha hızlı mtle_final_v4.py ve mtle_hizli_son.py aldı.

### 12. untitled17.py ve quantumbrain2.py
**Aşama:** 8-qubit VQC denemesi  
**Ne yapıyordu?**  
VQC'yi 8-qubit, [X,Y,Z,ZZ] Pauli seti ve tam dolaşıklıkla tüm öznitelikleri besleyerek klasik modellere yetiştirmeye çalışan iddialı sürüm.  
**Neden arşivde?**  
Simülasyon süresi aşırı uzundu (kat başına 40-60 dk), bellek kullanımı çok yüksekti. Yerini optimize 6-qubit mtle_hizli_son.py aldı.

### 13. kontrol.py
**Aşama:** Yardımcı betik  
**Ne yapıyordu?**  
İndirilen veri setlerinin eksiksiz olup olmadığını, hasta ve kontrol katılımcı sayılarını kontrol eden bağımsız araç.  
**Neden arşivde?**  
Ana koda entegre edilmedi, ancak veri seti güncellemesi yapılırken yararlı olabilir.

---

## Deneysel / Geçici Dosyalar

Bu repoda yer alan q0.py, untitled2.py, untitled6.py gibi dosyalar, geliştirme sırasında hızlıca yazılmış test ve deneme betikleridir. Belirli bir sürüm adı taşımadıkları için burada saklanmaktadır.

## Not
Tüm bu dosyalar, projenin olgunlaşma sürecinin belgeleridir. Her biri belirli bir sorunu çözmek için yazılmış, test edilmiş ve daha iyi bir sürüm ortaya çıktığında arşive kaldırılmıştır. Nihai sonuçlar için lütfen ana repodaki mtle_hizli_son.py dosyasını kullanın.
