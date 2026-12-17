# -*- coding: utf-8 -*-
"""
Duyarlılık analizi: diğer girdiler sabitken tek bir girdi eğitim aralığında değiştirilir ve
modelin tahmini çizilir. Modelin mühendislik açısından mantıklı davranıp davranmadığını gösterir.
"""
import joblib
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core.arac import meta_oku, model_hazir_mi
from core.moduller import MODULLER, model_yolu

st.set_page_config(page_title="Duyarlılık Analizi", page_icon="🎚️", layout="wide")

st.markdown("""
<div class="baslik-karti">
  <h2>🎚️ Duyarlılık Analizi</h2>
  <p>Bir girdiyi eğitim aralığı boyunca değiştirip diğerlerini sabit tutarak modelin tahmininin nasıl değiştiğini
     görün. Örneğin açıklık arttıkça sehim artmalı, beton yaşlandıkça dayanım artmalı.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def model_yukle(ad, damga):
    return joblib.load(model_yolu(ad))


ORNEKLER = {
    "sehim": "aciklik_m", "beton": "yas_gun", "maliyet": "alan_m2", "sure": "alan_m2",
    "hasar": "catl_yogunluk", "zemin": "N1_60", "enerji": "yalitim_kalinlik_cm",
}

hazir = [a for a, _ in sorted(MODULLER.items(), key=lambda kv: kv[1]["sira"]) if model_hazir_mi(a)]
if not hazir:
    st.info("Henüz hazır modül yok.")
    st.stop()

sol, sag = st.columns([1, 2])
with sol:
    ad = st.selectbox("Modül", hazir, format_func=lambda a: MODULLER[a]["baslik"])
    m, meta = MODULLER[ad], meta_oku(ad)
    model = model_yukle(ad, model_yolu(ad).stat().st_mtime)
    sayisal = [g for g in meta["girdiler"] if g["tip"] == "sayi"]
    adlar = [g["ad"] for g in sayisal]
    varsayilan = adlar.index(ORNEKLER[ad]) if ORNEKLER.get(ad) in adlar else 0
    degisken = st.selectbox("Değiştirilecek girdi", adlar, index=varsayilan, key=f"dk_{ad}")

    sabitler = {}
    with st.expander("Diğer girdilerin sabit değerleri", expanded=False):
        st.caption("Varsayılan olarak eğitim verisinin ortanca (medyan) değerleri kullanılır.")
        for g in meta["girdiler"]:
            if g["ad"] == degisken:
                continue
            anahtar = f"sb_{ad}_{g['ad']}"
            if g["tip"] == "kategori":
                v = g.get("varsayilan", g["secenekler"][0])
                sabitler[g["ad"]] = st.selectbox(g["ad"], g["secenekler"], index=g["secenekler"].index(v), key=anahtar)
            elif g.get("tamsayi"):
                sabitler[g["ad"]] = int(st.number_input(g["ad"], value=int(g["medyan"]), min_value=int(g["min"]),
                                                        max_value=int(g["max"]), step=1, key=anahtar))
            else:
                sabitler[g["ad"]] = float(st.number_input(g["ad"], value=float(g["medyan"]), min_value=float(g["min"]),
                                                          max_value=float(g["max"]), format="%g", key=anahtar))

g = next(x for x in sayisal if x["ad"] == degisken)
if g.get("tamsayi"):
    izgara = np.arange(int(g["min"]), int(g["max"]) + 1)
else:
    izgara = np.linspace(g["min"], g["max"], 80)
satirlar = pd.DataFrame([{**sabitler, degisken: v} for v in izgara])[[x["ad"] for x in meta["girdiler"]]]

with sag:
    if meta["gorev"] == "regresyon":
        gos = m.get("gosterim") or {"carpan": 1.0, "birim": m.get("birim", ""), "ondalik": 2}
        tahmin = model.predict(satirlar) / gos["carpan"]
        if m.get("negatif_olamaz"):
            tahmin = np.maximum(tahmin, 0)
        cizim = pd.DataFrame({degisken: izgara, "Tahmin": tahmin})
        grafik = alt.Chart(cizim).mark_line(strokeWidth=3, color="#3A7BC8").encode(
            x=alt.X(f"{degisken}:Q", title=degisken, scale=alt.Scale(zero=False, nice=False)),
            y=alt.Y("Tahmin:Q", title=f"Tahmin ({gos['birim']})", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip(f"{degisken}:Q", format=".3g"),
                     alt.Tooltip("Tahmin:Q", format=f".{gos['ondalik']}f", title=gos["birim"])])
        st.altair_chart(grafik.properties(height=420), use_container_width=True, theme="streamlit")
        degisim = tahmin[-1] - tahmin[0]
        yon = "artıyor" if degisim > 0 else "azalıyor"
        st.markdown(f"**{degisken}** {g['min']:g} → {g['max']:g} aralığında değişirken tahmin "
                    f"**{tahmin[0]:,.{gos['ondalik']}f} → {tahmin[-1]:,.{gos['ondalik']}f} {gos['birim']}** "
                    f"({yon}).".replace(",", " "))
    else:
        olas = model.predict_proba(satirlar)
        siniflar = [meta["siniflar"][str(int(c))] for c in model.classes_]
        cizim = pd.DataFrame(olas, columns=siniflar)
        cizim[degisken] = izgara
        uzun = cizim.melt(id_vars=degisken, var_name="Sınıf", value_name="Olasılık")
        grafik = alt.Chart(uzun).mark_line(strokeWidth=3).encode(
            x=alt.X(f"{degisken}:Q", title=degisken, scale=alt.Scale(zero=False, nice=False)),
            y=alt.Y("Olasılık:Q", title="Olasılık", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Sınıf:N", sort=siniflar, title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["Sınıf", alt.Tooltip(f"{degisken}:Q", format=".3g"), alt.Tooltip("Olasılık:Q", format=".2f")])
        st.altair_chart(grafik.properties(height=420), use_container_width=True, theme="streamlit")
        bas, son = siniflar[int(np.argmax(olas[0]))], siniflar[int(np.argmax(olas[-1]))]
        st.markdown(f"**{degisken}** {g['min']:g} → {g['max']:g} aralığında değişirken en olası sınıf "
                    f"**{bas} → {son}**.")

st.info("Bu grafik modelin ne öğrendiğini gösterir, gerçeği değil. Eğri fiziksel beklentiyle çelişiyorsa "
        "(örneğin açıklık arttıkça sehim azalıyorsa) model o bölgede güvenilir değildir.")
