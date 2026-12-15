BACKGROUND BIAS ANALYZER - MODÜLER SÜRÜM

1. ZIP dosyasını çıkarın.
2. Mevcut proje klasörünüzün tamamını silmeden önce yedeklediğinizden emin olun.
3. Bu klasörün içindeki app.py, models, processing, experiments ve visualization
   öğelerini proje klasörünüze kopyalayın.
4. Mevcut sanal ortamınızı (.venv) kullanabilirsiniz.
5. VS Code terminalinde proje ana klasöründeyken çalıştırın:

   python -m streamlit run app.py

Notlar:
- ResNet-50 ve ViT-B/16 sınıflandırması bulunur.
- Çoklu arka plan deneylerinin iki model sonucu session_state içinde saklanır.
- Grad-CAM yalnızca ResNet-50 için uygulanmıştır.
- ViT için transformer'a uygun dikkat görselleştirmesi henüz eklenmemiştir.
- Misclassification Rate için gerçek etiketli veri gerekir; bu sürüm bu metriği
  hesapladığını iddia etmez.
