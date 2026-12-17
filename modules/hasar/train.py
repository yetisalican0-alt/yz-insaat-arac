# -*- coding: utf-8 -*-
"""
BİNA HASARI MODÜLÜ — eğitim betiği (sınıflandırma, 0 = Hasarsız ... 4 = Yıkık).

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretir:  modules/hasar/model/model.joblib  ve  modules/hasar/model/meta.json
Sonra:   python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada.
# ============================================================================
PARAMETRELER = {
    "lojistik": {"C": 1.0, "max_iter": 2000},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt",
                       "class_weight": "balanced"},   # az örnekli sınıflara (Ağır, Yıkık) daha fazla ağırlık
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()   # yapi_turu, deprem_bolgesi
sayi = X.select_dtypes(include="number").columns.tolist()


def on_isleme():
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), sayi),
    ])


adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme()), ("model", LogisticRegression(**PARAMETRELER["lojistik"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestClassifier(
        **PARAMETRELER["rastgele_orman"], random_state=0))]),
    "Gradient Boosting": Pipeline([("on", on_isleme()), ("model", GradientBoostingClassifier(
        **PARAMETRELER["gradient_boosting"], random_state=0))]),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# En yüksek çapraz doğrulama doğruluğuna sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

ayarlar = {"Lojistik regresyon": PARAMETRELER["lojistik"], "Rastgele orman": PARAMETRELER["rastgele_orman"],
           "Gradient Boosting": PARAMETRELER["gradient_boosting"]}[secilen]
model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler",
                  "cv": "StratifiedKFold(5, shuffle, random_state=42)", **ayarlar},
    sinirlar=[
        "Eğitim verisinde Ağır (48) ve Yıkık (25) sınıflarında az örnek vardır; model en çok bu üst hasar "
        "seviyelerinde yanılır ve komşu sınıfla karıştırır.",
        "Model komşu seviyeleri (örneğin Orta ile Ağır) ayırt etmekte zorlanabilir; hatalı tahminlerin büyük "
        "kısmı gerçek seviyenin bir altı ya da bir üstüdür.",
        "Çatlak yoğunluğu ve deformasyon ölçümleri hatalıysa tahmin de hatalı olur; bu araç yerinde uzman "
        "incelemesinin yerini tutmaz.",
    ],
)
