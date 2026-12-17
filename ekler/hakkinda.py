# -*- coding: utf-8 -*-
"""Hakkında: proje, veri, yöntem ve kullanılan araçlar."""
import streamlit as st

st.set_page_config(page_title="Hakkında", page_icon="ℹ️", layout="centered")

st.markdown("""
<div class="baslik-karti">
  <h2>ℹ️ Proje Hakkında</h2>
  <p>İnşaat Mühendisliğinde Yapay Zekâ Uygulamaları dersi dönem projesi · Güz 2026–2027</p>
  <div class="imza">Hazırlayan: Alican Yetiş · 2022232079 · Çukurova Üniversitesi İnşaat Mühendisliği Bölümü</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
Bu uygulama, derste görülen yedi tahmin problemini tek bir araçta toplar. Her modülün kendi sayfası vardır:
kullanıcı formu doldurur, **Tahmin et** düğmesine basar ve modelin tahminini görür.
""")

kartlar = [
    ("💰 Maliyet ve 📅 Süre", "Alan, kat sayısı, yıl, zemin sınıfı ve şehre göre proje maliyeti ve yapım süresi."),
    ("📐 Kiriş Sehimi", "Malzeme, kesit ve yüklere göre kirişin orta nokta sehimi."),
    ("🏚️ Bina Hasarı", "Yapı bilgisi, deprem ve hasar gözlemlerine göre beş seviyeli hasar sınıfı."),
    ("🌊 Sıvılaşma Riski", "SPT ve deprem verisine göre kumlu tabakada sıvılaşma olup olmayacağı."),
    ("🧱 Beton Dayanımı", "Karışım bileşenleri ve yaşa göre basınç dayanımı (yapay sinir ağı)."),
    ("⚡ Enerji (örnek)", "Derste verilen örnek modül: yıllık enerji tüketimi ve enerji sınıfı."),
]
for i in range(0, len(kartlar), 2):
    kolonlar = st.columns(2)
    for kolon, (baslik, metin) in zip(kolonlar, kartlar[i:i + 2]):
        kolon.markdown(f'<div class="bilgi-karti"><b>{baslik}</b><br>{metin}</div>', unsafe_allow_html=True)

st.subheader("Nasıl yapıldı?")
st.markdown("""
1. **Veri:** Her modül, öğrenciye özel yapay (simüle) bir eğitim verisiyle gelir (283–400 satır).
2. **Ön işleme:** Kategorik girdiler one-hot kodlandı, sayısal girdiler ölçeklendi. Gerektiğinde
   logaritma alındı (çarpımsal ilişkiler: maliyet, sehim; yaşa bağlı dayanım).
3. **Model seçimi:** Her modülde 3–4 aday model 5 katlı çapraz doğrulamayla karşılaştırıldı ve hiçbir şey
   öğrenmeyen bir taban modelle kıyaslandı. Sıvılaşmada doğrulama sondaja göre gruplu yapıldı.
4. **Kontrol:** Her model, ders için hazırlanan `tools/test_modul.py` betiğiyle denetlendi (hata yok).
5. **Yayın:** Uygulama Streamlit Community Cloud'da Python 3.12 ile çalışır.

Ayrıntılar ve bütün sonuçlar **📊 Yöntem ve Sonuçlar** sayfasındadır.
""")

st.subheader("Kullanılan araçlar")
st.markdown("Python 3.12 · scikit-learn 1.6.1 · pandas · NumPy · Streamlit · Altair · GitHub · "
            "eğitim kodunun yazımında yapay zekâ asistanı")

st.subheader("Bağlantılar")
st.markdown("- GitHub deposu: https://github.com/yetisalican0-alt/yz-insaat-arac\n"
            "- Uygulama: https://alican-yz-insaat.streamlit.app/")

st.warning("Bu araç eğitim amaçlıdır. Modeller yapay verilerle eğitildi; tahminler gerçek bir mühendislik "
           "kararında, yönetmelik hesabı ya da laboratuvar deneyi yerine kullanılamaz.")
