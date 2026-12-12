# Yemek Analizi: Tanıma, Kalori ve Sağlık Önerisi

Görüntü işleme ve derin öğrenme ile yemek fotoğraflarını tanıyan, tabağı referans alarak porsiyonu ölçen, kaloriyi tahmin eden ve sağlıklı alternatif öneren bir sistem.

**Görüntü İşleme** dersi final projesi.

![Tanıma sonucu](screenshots/analiz_1.png)

## Özellikler

- **Yemek tanıma:** 5 yemek türü (hamburger, pizza, makarna, mercimek çorbası, salata); MobileNetV2 ve SVM karşılaştırmalı
- **Porsiyon ölçümü:** Hough çember dönüşümü ile tabak tespiti, GrabCut ile yemek segmentasyonu
- **Kalori tahmini:** porsiyona göre gram ve kalori, günlük ihtiyaca oranı, yakmak için gereken yürüyüş süresi
- **Sağlık önerisi:** sağlık değerlendirmesi (sağlıksız / dikkatli / sağlıklı) ve sağlıklı alternatif
- **Açıklanabilirlik:** Grad-CAM ile modelin fotoğrafta baktığı bölge
- **Fotoğraf kalite kontrolü:** netlik, parlaklık ve kontrast ölçümü
- **Sesli anlatım:** sonucun Türkçe okunması

## Sonuçlar

Modeller, eğitimde hiç kullanılmamış 30 test görseli üzerinde değerlendirilmiştir.

| Yöntem | Test başarısı |
|---|---|
| SVM (renk histogramı + HOG + LBP) | %66.7 |
| MobileNetV2 (transfer öğrenme + ince ayar) | **%93.3** |
| MobileNetV2 – TensorFlow Lite (2.4 MB) | %93.3 |

SVM, renkleri benzer olan soslu makarna ile pizzayı karıştırmıştır; MobileNetV2 bu karışıklığı büyük ölçüde gidermiştir.

![Kalori ve sağlık kartları](screenshots/analiz_2.png)

![Porsiyon ölçümü ve Grad-CAM](screenshots/analiz_3.png)

## Kullanılan Yöntemler

| Aşama | Teknikler |
|---|---|
| Veri hazırlama | dHash ile kopya ayıklama, yeniden boyutlandırma, katmanlı eğitim / doğrulama / test ayrımı (%70 / %15 / %15) |
| Renk analizi | HSV kanalları, ton dağılımı |
| İyileştirme | Histogram eşitleme, CLAHE |
| Filtreleme | Gauss, medyan, bilateral (PSNR ile karşılaştırma), keskinleştirme |
| Kenar bulma | Sobel, Canny |
| Segmentasyon | Hough çember dönüşümü, Otsu eşikleme, GrabCut, morfolojik işlemler |
| Klasik sınıflandırma | HSV histogramı + HOG + LBP özellikleri, RBF çekirdekli SVM (GridSearchCV) |
| Derin öğrenme | MobileNetV2, veri çoğaltma, transfer öğrenme ve ince ayar |
| Açıklanabilirlik | Grad-CAM |
| Mobil | TensorFlow Lite dönüşümü ve ağırlık küçültme |

## Veri Seti

Pexels, Unsplash ve Google Görseller'den toplanan, her yemekten yaklaşık 40 görsel (toplam 196). Ham görseller repoya eklenmemiştir; temizlenmiş ve yeniden boyutlandırılmış hâlleri `dataset/` klasöründedir.

## Proje Yapısı

```
food-nutrition-analysis/
├── food_nutrition_analysis.ipynb   # tüm analiz, eğitim ve değerlendirme
├── app.py                          # Gradio arayüzü
├── split.csv                       # eğitim / doğrulama / test ayrımı
├── dataset/                        # temizlenmiş görseller
├── models/                         # food_cnn.keras, food_model.tflite, svm.joblib, labels.txt, nutrition.json
└── screenshots/                    # arayüz ekran görüntüleri
```

## Kurulum ve Çalıştırma

Python 3.11 önerilir.

```bash
pip install tensorflow opencv-python scikit-image scikit-learn pandas matplotlib pillow joblib notebook gradio
```

Notebook'u çalıştırmak için:

```bash
jupyter notebook food_nutrition_analysis.ipynb
```

Arayüzü başlatmak için:

```bash
python app.py
```

Arayüz tarayıcıda `http://127.0.0.1:7860` adresinde açılır.

## Sınırlılıklar

- Veri seti küçüktür; test grubunda 30 görsel bulunduğundan her hata başarıyı yaklaşık 3 puan değiştirir.
- Hough dönüşümü yalnızca tam çemberleri bulur; eğik açıyla çekilmiş fotoğraflarda tabak tespit edilemez ve standart porsiyon kullanılır.
- Kalori değerleri yaklaşıktır ve tıbbi tavsiye yerine geçmez.

## Kullanılan Teknolojiler

Python · OpenCV · scikit-image · scikit-learn · TensorFlow / Keras · Gradio
