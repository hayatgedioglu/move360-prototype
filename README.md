R&D proof-of-concept for Move360, a moving-services coordination platform. Compares ML, Monte Carlo scheduling, MILP matching and Bayesian ratings against classical baselines on synthetic data

# Move360 – Ar-Ge Kavram Kanıtı Prototipi

Move360, taşınma sürecindeki birbirine bağımlı hizmetleri (tadilat, temizlik, paketleme, nakliye, montaj) tek takvimde planlayan ve tedarikçileri optimizasyonla eşleştiren bir koordinasyon platformudur.

Bu depo, platformun dört Ar-Ge bileşeninin **sentetik veri** üzerinde çalışan kavram kanıtını içerir. Her bileşen, bugün piyasada kullanılan klasik yaklaşımla karşılaştırılır.

> **Not:** Veriler gerçek değildir. Amaç, yöntemlerin çalıştığını ve klasik yaklaşıma göre fark yarattığını göstermektir. Gerçek parametreler pilot aşamasında kullanıcı ve tedarikçi verisiyle kalibre edilecektir.

## Bileşenler ve sonuçlar

| # | Ar-Ge bileşeni | Yöntem | Klasik yaklaşım | Sonuç (sentetik veri) |
|---|---|---|---|---|
| 1 | Görev süresi tahmini | Gradyan artırma (makine öğrenmesi) + %80 kantil tahmini | Hizmet türünün ortalama süresi | Ortalama mutlak hata 4,58 → 1,77 saat (**%61 iyileşme**) |
| 2 | Stokastik çizelgeleme | Monte Carlo simülasyonu (20.000 senaryo), tahmine dayalı tampon süreler | Statik takvim (Gantt, ortalama süre) | Taşınma başına kayan randevu 2,49 → 1,12; planlanan bitişi aşma olasılığı %78 → %34 |
| 3 | Tedarikçi eşleştirme | Karma tamsayılı programlama (MILP) | "En ucuz tedarikçiyi seç" kuralı | Kapasite/takvim ihlali 14/20 → **0/20**; ort. itibar 3,44 → 4,53; ort. mesafe 26,2 → 14,3 km |
| 4 | İtibar puanı | Bayes ortalaması | Basit yıldız ortalaması | 1 yorumlu 5 yıldızlı profil, 200 yorumlu 4,7 yıldızlı profilin önüne **geçemez** |

Stokastik takvimde toplam plan süresi 40 saatten 49 saate çıkar. Bu, tamponların bedelidir: takvim biraz daha uzun ama çok daha güvenilirdir. Tamponun en uygun büyüklüğünü bulmak, projenin Ar-Ge sorularından biridir.

## Çalıştırma

```bash
pip install numpy pandas scipy scikit-learn
python move360_prototype.py
```

Sonuçlar `sonuclar.txt` dosyasında da yer alır.

## Sonraki adımlar (BİGG Ar-Ge iş paketleri)

1. **Veri:** Kullanıcı anketi ve tedarikçi görüşmeleriyle gerçek görev süresi verisinin toplanması.
2. **Tahmin modeli:** Gerçek veriyle yeniden eğitim; ek maliyet riski (ör. dış cephe asansörü ihtiyacı) tahmini.
3. **Optimizasyon:** Tampon büyüklüğünün ve eşleştirme ağırlıklarının optimize edilmesi; gecikme anında yeniden planlama.
4. **Pilot:** İstanbul'da gerçek tedarikçi ve hanelerle doğrulama.

Proje yürütücüsü: Uğur Hayat Gedioğlu · Akademik danışman: Dr. Emre Akadal (İstanbul Üniversitesi, YBS)
