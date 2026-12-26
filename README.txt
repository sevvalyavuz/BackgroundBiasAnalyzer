BACKGROUND BIAS ANALYZER

Amaç
----
Bu Streamlit uygulaması, ImageNet üzerinde önceden eğitilmiş ResNet-50 ve
ViT-B/16 modellerinin kontrollü, düz arka plan rengi değişikliklerine verdiği
tepkiyi inceler. Deney, çıkarım sırasındaki duyarlılığı ölçer; modellerin
eğitim sırasında arka plan yanlılığı öğrendiğini tek başına kanıtlamaz.

Gereksinimler ve Python sürümü
-----------------------------
Projenin doğrulandığı ortam Windows 64-bit ve Python 3.13.13'tür. Bu ortamda
torch 2.14.1+cu126 ve torchvision 0.29.1+cu126 eşleşmiş CUDA 12.6 paketleriyle
çalışır. requirements.txt, bu kurulumu değiştirmemek için torch ve torchvision
paketlerini içermez; PyTorch'u aşağıdaki gibi ayrı kurun.

CUDA 12.6 kullanan mevcut ortam için eşleşmiş kurulum:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

CPU kurulumu gerekiyorsa aynı sürüm çiftini CPU indeksinden kurun:

    python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

Farklı GPU, sürücü veya Python ortamında uygun PyTorch/torchvision komutunu
resmî kurulum tablosundan seçin:
https://pytorch.org/get-started/previous-versions/

PyTorch çiftini kurduktan sonra uygulamanın kalan doğrudan bağımlılıklarını
yükleyin:

    python -m pip install -r requirements.txt

CUDA durumunu kontrol etmek için:

    python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"

İlk kullanımda torchvision model ağırlıkları ve rembg Silueta modeli
indirilebilir. Torch GPU kullanırken rembg CPU ONNX Runtime kullanır.

Imagenette veri kümesi
---------------------
Veri kümesi depoya eklenmez. Imagenette doğrulama görsellerini aşağıdaki
klasör yapısında yerel olarak bulundurun:

    dataset/imagenette2-320/val/<sınıf-klasörü>/<görsel-dosyası>

.gitignore dataset/ yolunu hariç tutar. Uygulama bu sabit yolu kullanır.

Uygulamayı çalıştırma
--------------------
Proje kök klasöründe:

    python -m streamlit run app.py

Uygulama özellikleri
--------------------
- Tek görüntüyü ResNet-50 ve ViT-B/16 ile sınıflandırma ve ilk üç tahmini
  görüntüleme.
- rembg ile arka planı ayırıp altı düz renkte deney yapma.
- Imagenette doğrulama örnekleriyle model, renk ve sınıf sonuçlarını
  karşılaştırma.
- Accuracy, Instability Rate ve gerçek sınıf Confidence Drop özetleri.
- Görsel ID'sini örnekleme birimi alan Bootstrap, eşleştirilmiş ve sınıf
  tabakalı analizler; altı renk × üç metrik için MaxT eşzamanlı aralıkları.
- Maske oranı tanıları ve sınıf başına iki örnekli görsel maske denetimi.
- ResNet-50 Grad-CAM ve ViT Attention Rollout görselleştirmeleri.
- Dataset ve tek görüntü sonuçlarını CSV olarak indirme.

Confidence Drop, dataset deneyinde gerçek sınıfın orijinal ve değiştirilmiş
görüntü olasılıklarının işaretli yüzde puan farkıdır. Ham değerler DataFrame ve
dataset CSV'sinde korunur; Streamlit sonuç tablosunda iki ondalık gösterilir.

Bootstrap aralıkları başarılı görsel örneklemesindeki belirsizliği gösterir.
Sınıf başına yalnızca bir başarılı görsel olduğunda sınıf tabakalı yeniden
örnekleme değişkenlik üretemez; bu durumda Stratified Bootstrap ve MaxT aralıkları
gösterilmez. İki görselde hesaplama yapılır, ancak küçük örneklem nedeniyle
dikkatli yorumlanmalıdır. MaxT aralıkları yaklaşık eşzamanlı kapsama hedefler;
kesin kapsama garantisi değildir.

Testler
-------
Windows sanal ortamında:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

Python sözdizimini kontrol etmek için:

    .\.venv\Scripts\python.exe -m py_compile app.py experiments\dataset_experiment.py experiments\metrics.py tests\test_stratified_bootstrap.py
