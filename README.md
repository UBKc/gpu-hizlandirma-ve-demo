# Modellerimi Ekran Kartında Hızlandırma ve Demo

*GPU inference benchmark of my brain tumor detection and crack segmentation models on an RTX 3050 Ti Laptop: PyTorch FP32/FP16, ONNX Runtime (CUDA) and TensorRT FP32/FP16. TensorRT FP16 is about 7x faster than PyTorch with no meaningful accuracy loss. Plus a Gradio app that serves three of my models in one interface.*

Önceki projelerimde ([beyin tümörü](https://github.com/UBKc/beyin-tumoru-tespiti), [çatlak](https://github.com/UBKc/catlak-segmentasyonu), [atık](https://github.com/UBKc/atik-siniflandirma-modeli)) modelleri sadece işlemcide ONNX ve INT8 ile karşılaştırmıştım. Bu projede iki şey yaptım:

1. Aynı modelleri **kendi ekran kartımda** (RTX 3050 Ti Laptop, 4 GB) farklı yöntemlerle çalıştırıp hız ve doğruluk ölçtüm.
2. Üç modeli tek bir **Gradio** arayüzünde topladım.

## Sonuçlar

Hepsi test setinde. Doğruluk için tüm test seti batch 1 ile değerlendirildi. Süre için aynı görüntü 30 kez ısıtma turunda çalıştırıldı, sonra 200 kez ölçüldü; tabloda ortanca ve %90'lık dilim var. Süreler sadece modelin kendisi, ön işleme ve son işleme dahil değil.

**Beyin tümörü tespiti (YOLO11n, 121 test görüntüsü)**

| Yöntem | mAP50 | mAP50-95 | Ortanca (ms) | %90 dilim (ms) | Dosya (MB) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0,976 | 0,707 | 10,58 | 11,93 | 5,3 |
| PyTorch FP16 | 0,965 | 0,705 | 11,19 | 12,44 | 5,3 |
| ONNX Runtime (CUDA) | 0,973 | 0,711 | 6,35 | 7,06 | 10,2 |
| TensorRT FP32 | 0,974 | 0,712 | 3,03 | 3,38 | 73,5 |
| **TensorRT FP16** | **0,973** | **0,709** | **1,54** | **1,80** | 56,9 |

**Çatlak segmentasyonu (YOLO11n-seg, 112 test görüntüsü, maske metrikleri)**

| Yöntem | Maske mAP50 | Maske mAP50-95 | Ortanca (ms) | %90 dilim (ms) | Dosya (MB) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0,591 | 0,208 | 12,78 | 15,81 | 5,8 |
| PyTorch FP16 | 0,591 | 0,208 | 13,18 | 14,95 | 5,8 |
| ONNX Runtime (CUDA) | 0,589 | 0,205 | 7,39 | 8,43 | 11,1 |
| TensorRT FP32 | 0,588 | 0,205 | 3,75 | 4,28 | 75,8 |
| **TensorRT FP16** | **0,589** | **0,204** | **1,82** | **2,05** | 57,6 |

## Çıkardığım sonuçlar

- **TensorRT FP16, PyTorch'tan yaklaşık 7 kat hızlı** (beyin 10,58 → 1,54 ms, çatlak 12,78 → 1,82 ms). Doğruluk kaybı en fazla 0,5 puan (çatlakta maske mAP50-95: 0,208 → 0,204). TensorRT modeli bu karta özel derliyor: katmanları birleştiriyor ve en hızlı çekirdekleri seçiyor.
- **PyTorch'ta FP16 hiç hızlandırmadı.** Model çok küçük ve tek görüntü işleniyor. Bu durumda süreyi hesaplama değil, Python ve çekirdek başlatma yükü belirliyor olabilir. TensorRT'de ise FP16 süreyi yarıya indirdi.
- **PyTorch FP16'da beyin modelinin mAP50'si 0,976'dan 0,965'e düştü**, mAP50-95 ise neredeyse aynı kaldı. TensorRT FP16'da böyle bir düşüş yok. Sebebini ayrıca araştırmadım.
- **TensorRT dosyaları büyük** (57-76 MB, PyTorch'ta 5-6 MB). Bu dosyalar sadece aynı ekran kartı ve aynı TensorRT sürümünde çalışıyor; başka bir makinede yeniden oluşturmak gerekiyor. Beyin modelinin FP16 dosyasını oluşturmak yaklaşık 2 dakika sürdü.
- **ONNX Runtime ekran kartında 1,7 kat hızlı.** Kurulumu TensorRT'den çok daha kolay ve dosya taşınabilir. Gerçekten ekran kartında çalıştığını kontrol ettim: `CUDAExecutionProvider` kullanılmış.

## Yaptığım hatalar

- **İlk ölçümde Ultralytics'in doğrulama sırasında verdiği süreleri kullandım.** Rakamlar tutarsız çıktı: PyTorch FP16, FP32'den 4 kat yavaş (69 ms), ONNX GPU da PyTorch'tan yavaş görünüyordu. Her görüntü tek bir kez işlendiği için ısınma etkisi ortalamaya karışıyordu. Bu yüzden ısıtma turu ve 200 tekrarın ortancasıyla ölçen `tek_olcum.py`'yi yazdım, ilk rakamları kullanmadım. ONNX'in yavaş görünmesinin sebebi ise başkaydı: ONNX Runtime 1.32 CUDA 13 istiyor, bende CUDA 12.8 olduğu için ekran kartını kullanamayıp işlemciye düşmüş. 1.22 ile ekran kartında çalıştı, `requirements.txt`'e de bu sürümü yazdım.
- **Bütün ölçümleri tek süreçte yaparken çatlak modelinin TensorRT dönüşümü çöktü** (Windows'ta bellek erişim hatası). Her ölçümü ayrı süreçte çalıştırınca (`olc.py`) aynı dönüşüm sorunsuz tamamlandı. Asıl sebebi bulamadım, ama ayrı süreç hem bunu çözdü hem de bir çökme diğer ölçümleri etkilemiyor.

## Demo

`demo.py` üç modeli tek arayüzde topluyor: atık sınıflandırma, beyin tümörü tespiti ve çatlak segmentasyonu. Çatlak sekmesi çatlak alanının yüzdesini de yazıyor. Aşağıdaki ekran görüntülerini `ekran_goruntusu.py` aldı: demoyu açıyor, Playwright ile her sekmeye bir test görüntüsü yükleyip butona basıyor.

| Atık | Beyin tümörü | Çatlak |
|---|---|---|
| ![atık](sonuclar/demo_atik.png) | ![beyin](sonuclar/demo_beyin.png) | ![çatlak](sonuclar/demo_catlak.png) |

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `tek_olcum.py` | bir model ve bir yöntem için doğruluk ve süre ölçüyor |
| `olc.py` | bütün ölçümleri ayrı süreçlerde sırayla çalıştırıyor |
| `demo.py` | Gradio arayüzü |
| `ekran_goruntusu.py` | demonun ekran görüntülerini otomatik alıyor |
| `model/` | atık, beyin tümörü ve çatlak modelleri |
| `beyin.yaml`, `catlak.yaml` | test verisinin yeri (diğer iki reponun `veri_hazirla.py` çıktısı) |
| `sonuclar/` | ölçümler ve ekran görüntüleri |

## Çalıştırma

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python demo.py
python olc.py
```

PyTorch'un CUDA sürümünü ilk sırada kurmak gerekiyor, yoksa Windows'ta pip işlemci sürümünü kuruyor ve `olc.py` çalışmıyor. `ekran_goruntusu.py` için bir kere `playwright install chromium` çalıştırmak lazım.

`olc.py` için beyin tümörü ve çatlak repolarının bu reponun yanında olması ve içlerinde `veri_hazirla.py`'nin çalıştırılmış olması gerekiyor. TensorRT için NVIDIA ekran kartı şart. Ben Windows'ta Python 3.13, PyTorch 2.11 (CUDA 12.8), ONNX Runtime GPU 1.22 ve TensorRT 11.5 kullandım.

## Lisans

AGPL-3.0 (Ultralytics AGPL-3.0 lisanslı). `ornekler/` klasöründeki üç görüntü veri setlerinden: beyin MR'ı Ultralytics Brain Tumor (AGPL-3.0), çatlak Ultralytics Crack Segmentation (kamu malı), atık TrashNet (MIT).
