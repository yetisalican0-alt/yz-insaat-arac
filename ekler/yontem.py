# -*- coding: utf-8 -*-
"""Yöntem ve Sonuçlar: her modülde denenen modeller, seçilen model ve geçme eşikleri."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from core.arac import meta_oku, model_hazir_mi
from core.moduller import MODULLER

st.set_page_config(page_title="Yöntem ve Sonuçlar", page_icon="📊", layout="wide")

KOK = Path(__file__).resolve().parents[1]
ADAYLAR = json.loads((KOK / "ekler" / "aday_sonuclari.json").read_text(encoding="utf-8"))
ESIKLER = json.loads((KOK / "tools" / "esikler.json").read_text(encoding="utf-8"))
OLCUT_ADI = {"r2": "R²", "accuracy": "Doğruluk"}

NEDEN = {
    "maliyet": "Maliyet, alan ve kat sayısıyla **çarpımsal** büyür: alan iki katına çıkınca maliyet de yaklaşık iki "
               "katına çıkar. Hedefin ve bu girdilerin logaritması alınınca ilişki doğrusala dönüşüyor ve basit bir "
               "lineer model, ağaç tabanlı modellerden daha iyi genelliyor.",
    "sure": "Süre, girdilerle büyük ölçüde **doğrusal** değişiyor. Bu yüzden en basit model (Ridge) rastgele orman ve "
            "gradient boosting'den daha iyi çıktı. Maliyette işe yarayan logaritmik hedef burada sonucu kötüleştirdi.",
    "sehim": "Sehim formülü (örn. 5wL⁴/384EI) **çarpım ve üslerden** oluşur. İki tarafın logaritması alınınca formül "
             "toplamaya dönüşür. Düz lineer model ve rastgele orman R² ≈ 0,69'da kalırken log-log model 0,94'e çıktı: "
             "mühendislik bilgisinin model seçimini doğrudan belirlediği modül.",
    "hasar": "Hasar seviyeleri arasındaki sınırlar doğrusal değil; **rastgele orman** bu karmaşık sınırları en iyi "
             "öğrendi. Az örnekli Ağır ve Yıkık sınıfları için sınıf ağırlıkları dengelendi (class_weight = balanced).",
    "zemin": "Sıvılaşan tabakayı kaçırmamak (duyarlılık) da şart. Seçim kuralı: duyarlılığı en az 0,80 olan adaylar "
             "içinde en yüksek doğruluk. Aynı sondajın tabakaları birbirine benzediği için doğrulama **sondaja göre "
             "gruplu** (GroupKFold) yapıldı.",
    "beton": "Dayanım yaşla önce hızlı, sonra yavaş artar (Hafta 12). Yaşın logaritması alınıp hedef ölçeklenince "
             "**yapay sinir ağı (MLP)** bu eğriyi en iyi öğrendi ve gradient boosting'i geride bıraktı.",
    "enerji": "Derste verilen örnek modül: logaritmik hedefli lineer model.",
}

st.markdown("""
<div class="baslik-karti">
  <h2>📊 Yöntem ve Sonuçlar</h2>
  <p>Her modülde birkaç aday model 5 katlı çapraz doğrulamayla karşılaştırıldı; en iyisi seçilip tüm veriyle
     eğitildi. Taban model hiçbir şey öğrenmeyen kıyas modelidir (ortalamayı ya da en sık sınıfı tahmin eder).</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- genel tablo
satirlar = []
for ad, m in sorted(MODULLER.items(), key=lambda kv: kv[1]["sira"]):
    if not model_hazir_mi(ad) or ad not in ESIKLER:
        continue
    meta, es = meta_oku(ad), ESIKLER[ad]
    deger = meta["cv"][es["olcut"]]
    durum = "🏆 Ek puan" if deger >= es["hedef"] else ("✅ Geçer" if deger >= es["gecer"] else "❌ Eşiğin altında")
    for olcut, ek in es.get("ek_kosullar", {}).items():
        d = meta["cv"].get(olcut, 0)
        if d < ek["gecer"]:
            durum = "❌ Eşiğin altında"
        elif d < ek["hedef"] and durum.startswith("🏆"):
            durum = "✅ Geçer"
    satirlar.append({
        "Modül": m["baslik"] + (" (örnek)" if ad == "enerji" else ""),
        "Seçilen model": meta["algoritma"],
        "Ölçüt": OLCUT_ADI.get(es["olcut"], es["olcut"]),
        "Çapraz doğrulama": round(deger, 3),
        "Taban": round(meta["taban"][es["olcut"]], 3),
        "Geçme eşiği": es["gecer"],
        "Ek puan eşiği": es["hedef"],
        "Durum": durum,
    })
genel = pd.DataFrame(satirlar)

proje = genel[~genel["Modül"].str.endswith("(örnek)")]   # enerji örnek modülü sayılmaz
ust = st.columns(3)
ust[0].metric("Eşiği geçen modül", f"{sum(~proje['Durum'].str.startswith('❌'))} / {len(proje)}")
ust[1].metric("Ek puan sınırını geçen", f"{proje['Durum'].str.startswith('🏆').sum()} / {len(proje)}")
ust[2].metric("Denenen aday model", sum(len(v["adaylar"]) - 1 for a, v in ADAYLAR.items() if a != "enerji"))

st.subheader("Bütün modüller")
st.dataframe(genel, hide_index=True, use_container_width=True)
st.caption("Değerler eğitim verisindeki çapraz doğrulamadan gelir. Asıl not, öğretim üyesinin gizli test verisiyle "
           "ölçülür; orada değerler biraz farklı çıkabilir. Sıvılaşmada duyarlılık (recall) şartı da ayrıca aranır.")

# ---------------------------------------------------------------- modül ayrıntısı
st.subheader("Modül ayrıntısı: adaylar nasıl karşılaştırıldı?")
secenekler = [a for a in sorted(ADAYLAR, key=lambda a: MODULLER[a]["sira"]) if a in ESIKLER]
secim = st.selectbox("Modül", secenekler, format_func=lambda a: MODULLER[a]["baslik"])
es, veri = ESIKLER[secim], ADAYLAR[secim]
olcut = es["olcut"]

tablo = pd.DataFrame(veri["adaylar"])
tablo["Rol"] = tablo.apply(lambda r: "Taban" if r["taban"] else
                           ("Seçilen" if r["ad"] == veri["secilen"] else "Diğer aday"), axis=1)
tablo["Model"] = tablo["ad"].replace({"Taban": "Taban (öğrenmeyen)"})
tablo["Değer"] = tablo[olcut]

sol, sag = st.columns([3, 2])
with sol:
    cubuk = alt.Chart(tablo).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Değer:Q", title=OLCUT_ADI[olcut], scale=alt.Scale(domain=[min(0, tablo["Değer"].min()), 1])),
        y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("Rol:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Seçilen", "Diğer aday", "Taban"],
                                        range=["#2E7D32", "#5B8DB8", "#9AA5B1"])),
        tooltip=["Model", alt.Tooltip("Değer:Q", format=".3f", title=OLCUT_ADI[olcut])],
    )
    esik = pd.DataFrame({"Değer": [es["gecer"], es["hedef"]], "Eşik": ["Geçme eşiği", "Ek puan eşiği"]})
    cizgi = alt.Chart(esik).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(
        x="Değer:Q", color=alt.Color("Eşik:N", title=None,
                                     scale=alt.Scale(domain=["Geçme eşiği", "Ek puan eşiği"],
                                                     range=["#E0A800", "#D9534F"])),
        tooltip=["Eşik", alt.Tooltip("Değer:Q", format=".2f")])
    st.altair_chart(alt.layer(cubuk, cizgi).resolve_scale(color="independent").properties(height=60 * len(tablo) + 40),
                    use_container_width=True, theme="streamlit")
with sag:
    secilen = tablo[tablo["Rol"] == "Seçilen"].iloc[0]
    taban = tablo[tablo["Rol"] == "Taban"].iloc[0]
    k1 = k2 = st.container()
    k1.metric(f"Seçilen · {OLCUT_ADI[olcut]}", f"{secilen['Değer']:.3f}",
              f"{secilen['Değer'] - taban['Değer']:+.3f} tabana göre")
    hata = "mae" if "mae" in tablo else ("recall_pozitif" if "recall_pozitif" in tablo else None)
    if hata == "mae":
        g = MODULLER[secim].get("gosterim") or {"carpan": 1.0, "ondalik": 2, "birim": ""}
        bicim = lambda v: f"{v / g['carpan']:.{g['ondalik']}f} {g['birim']}".replace(".", ",")
        k2.metric("Ortalama mutlak hata", bicim(secilen["mae"]),
                  f"{bicim(secilen['mae'] - taban['mae'])} tabana göre", delta_color="inverse")
    elif hata == "recall_pozitif":
        k2.metric("Duyarlılık (recall)", f"{secilen['recall_pozitif']:.3f}")
    st.markdown(f"**Neden bu model?** {NEDEN.get(secim, '')}")

goster = tablo[["Model", "Rol"] + [c for c in ["r2", "mae", "rmse", "accuracy", "recall_pozitif",
                                               "precision_pozitif", "bir_sinif_dogrulugu"] if c in tablo]]
st.dataframe(goster.rename(columns={"r2": "R²", "mae": "MAE", "rmse": "RMSE", "accuracy": "Doğruluk",
                                    "recall_pozitif": "Duyarlılık", "precision_pozitif": "Kesinlik",
                                    "bir_sinif_dogrulugu": "±1 sınıf doğruluk"}).round(4),
             hide_index=True, use_container_width=True)
