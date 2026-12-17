# -*- coding: utf-8 -*-
"""Ana sayfa: modüllerin durumunu gösterir. Menü ve görünüm app.py'de tanımlıdır."""
import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from core.arac import meta_oku, model_hazir_mi
from core.moduller import MODULLER

st.set_page_config(page_title="İnşaat Yapay Zekâ Aracı", page_icon="🏗️", layout="centered")

GORSELLER = Path(__file__).parent / "gorseller"


def gorsel(dosya, tur):
    """Logoyu sayfaya gömülebilir (base64) hâle getirir; dosya yoksa boş döner."""
    yol = GORSELLER / dosya
    if not yol.exists():
        return ""
    veri = base64.b64encode(yol.read_bytes()).decode()
    return f'<img class="logo" src="data:{tur};base64,{veri}" alt="">'


st.markdown(f"""
<div class="baslik-karti">
  <div class="logo-satiri">
    {gorsel("cu_logo.svg", "image/svg+xml")}
    <div class="kurum">Çukurova Üniversitesi<br><span>İnşaat Mühendisliği Bölümü</span></div>
    {gorsel("insaat_logo.png", "image/png")}
  </div>
  <h1>İnşaat Mühendisliğinde Yapay Zekâ Aracı</h1>
  <p>Yedi tahmin modülü tek çatı altında: maliyetten beton dayanımına kadar.
     Soldaki menüden bir modül seçin, değerleri girin ve <b>Tahmin et</b> düğmesine basın.</p>
  <div class="imza">Dönem Projesi · Alican Yetiş · 2022232079</div>
</div>
""", unsafe_allow_html=True)

OLCUT_ADI = {"r2": "R²", "accuracy": "Doğruluk"}
GOREV_ADI = {"regresyon": "Regresyon", "siniflandirma": "Sınıflandırma"}

satirlar, hazir = [], 0
for ad, m in sorted(MODULLER.items(), key=lambda kv: kv[1]["sira"]):
    if model_hazir_mi(ad):
        hazir += 1
        meta = meta_oku(ad)
        sonuc = meta["cv"].get(m["olcut"])
        durum = "✅ Hazır"
        basari = (f"{OLCUT_ADI.get(m['olcut'], m['olcut'])} = {sonuc:.3f}".replace(".", ",")
                  if sonuc is not None else "")
        algoritma = meta.get("algoritma", "")
    else:
        durum, basari, algoritma = "⏳ Henüz eklenmedi", "", ""
    satirlar.append({"Modül": m["baslik"], "Tür": GOREV_ADI.get(m["gorev"], m["gorev"]),
                     "Durum": durum, "Çapraz doğrulama": basari, "Model": algoritma})

sol, orta, sag = st.columns(3)
sol.metric("Hazır modül", f"{hazir} / {len(MODULLER)}")
orta.metric("Regresyon", sum(m["gorev"] == "regresyon" for m in MODULLER.values()))
sag.metric("Sınıflandırma", sum(m["gorev"] == "siniflandirma" for m in MODULLER.values()))

k1, k2, k3 = st.columns(3)
k1.page_link("ekler/yontem.py", label="Yöntem ve Sonuçlar", icon="📊")
k2.page_link("ekler/duyarlilik.py", label="Duyarlılık Analizi", icon="🎚️")
k3.page_link("ekler/hakkinda.py", label="Proje Hakkında", icon="ℹ️")

st.subheader("Modüller")
st.dataframe(pd.DataFrame(satirlar), hide_index=True, use_container_width=True)
st.info("Bu araç eğitim amaçlıdır. Tahminler yapay (simüle) verilerle eğitilmiş modellerden gelir; "
        "gerçek bir mühendislik kararında kullanılamaz.")
