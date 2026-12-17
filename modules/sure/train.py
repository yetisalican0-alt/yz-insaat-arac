# -*- coding: utf-8 -*-
"""
YAPIM SÜRESİ MODÜLÜ — eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/sure/train.py
Üretir:  modules/sure/model/model.joblib  ve  modules/sure/model/meta.json
Sonra:   python tools/test_modul.py sure
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada.
# ============================================================================
PARAMETRELER = {
    "ridge": {"alpha": 1.0},                 # Ridge düzenlileştirme gücü (0'a yakınsa düz lineer regresyon)
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 2,
                          "subsample": 0.8, "min_samples_leaf": 1},
    "ridge_log_hedef": True,                 # "Ridge + log hedef" adayı denensin mi?
}

MODUL = "sure"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()


def on_isleme():
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), sayi),
    ])


adaylar = {
    "Ridge (lineer)": Pipeline([("on", on_isleme()), ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=0))]),
    "Gradient Boosting": Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=0))]),
}
if PARAMETRELER["ridge_log_hedef"]:
    adaylar["Ridge + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme()), ("model", Ridge(**PARAMETRELER["ridge"]))]),
        func=np.log, inverse_func=np.exp)

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

ayarlar = {"Ridge (lineer)": PARAMETRELER["ridge"], "Ridge + log hedef": PARAMETRELER["ridge"],
           "Rastgele orman": PARAMETRELER["rastgele_orman"],
           "Gradient Boosting": PARAMETRELER["gradient_boosting"]}[secilen]
model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler",
                  "hedef_donusumu": "log" if "log" in secilen else "yok",
                  "cv": "KFold(5, shuffle, random_state=42)", **ayarlar},
    sinirlar=[
        "Model 400 yapay projeyle eğitildi; gerçek şantiyelerde hava koşulları, malzeme gecikmeleri ve "
        "işçilik sorunları süreyi modelin göremediği biçimde uzatabilir.",
        "Eğitim aralığı dışındaki projelerde (örneğin 3500 m²'den büyük alan ya da 15'ten fazla kat) "
        "lineer model eğilimi düz bir çizgiyle uzatır ve süreyi hatalı tahmin edebilir.",
        "Tahminlerin ortalama hatası birkaç aydır; kısa süreli küçük projelerde bu hata oransal olarak büyüktür.",
    ],
)
