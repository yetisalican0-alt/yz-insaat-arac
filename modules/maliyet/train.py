# -*- coding: utf-8 -*-
"""
MALİYET MODÜLÜ — eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretir:  modules/maliyet/model/model.joblib  ve  modules/maliyet/model/meta.json
Sonra:   python tools/test_modul.py maliyet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada.
# ============================================================================
PARAMETRELER = {
    # Maliyet, alan ve kat sayısıyla çarpımsal büyür (alan iki katına çıkınca maliyet de yaklaşık
    # iki katına çıkar). Bu yüzden hem hedefin hem de bu sayısal girdilerin logaritmasını alan
    # "log-log" lineer model ana adaydır.
    "log_girdiler": ["alan_m2", "kat_sayisi"],
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
}

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()          # sehir, zemin_sinifi
sayi = X.select_dtypes(include="number").columns.tolist()              # alan_m2, kat_sayisi, insaat_yili
log_sayi = [c for c in PARAMETRELER["log_girdiler"] if c in sayi]
duz_sayi = [c for c in sayi if c not in log_sayi]


def on_isleme(log_girdi=False):
    """Metin -> one-hot, sayı -> standartlaştırma. log_girdi=True ise seçili sayıların önce log'u alınır."""
    if not log_girdi:
        return ColumnTransformer([
            ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
            ("sayi", StandardScaler(), sayi),
        ])
    return ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
        ("sayi", StandardScaler(), duz_sayi),
        ("log_sayi", Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())]), log_sayi),
    ])


def log_hedef(regresor):
    """Model log(maliyet) öğrenir, tahmini exp ile TL'ye çevirir (negatif tahmin üretmez)."""
    return TransformedTargetRegressor(regressor=regresor, func=np.log, inverse_func=np.exp)


adaylar = {
    "Lineer": Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=0))]),
    "Gradient Boosting + log hedef": log_hedef(Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=0))])),
    "Lineer + log hedef + log girdi (log-log)": log_hedef(
        Pipeline([("on", on_isleme(log_girdi=True)), ("model", LinearRegression())])),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# En yüksek çapraz doğrulama R²'sine sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

ayarlar = {"Lineer": {}, "Rastgele orman": PARAMETRELER["rastgele_orman"],
           "Gradient Boosting + log hedef": PARAMETRELER["gradient_boosting"],
           "Lineer + log hedef + log girdi (log-log)": {"log_girdiler": log_sayi}}[secilen]
model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler" + (" (+ log girdi)" if "log-log" in secilen else ""),
                  "hedef_donusumu": "log" if "log hedef" in secilen else "yok",
                  "cv": "KFold(5, shuffle, random_state=42)", **ayarlar},
    sinirlar=[
        "Model yalnızca 400 yapay projeyle eğitildi; gerçek projelerde, özellikle enflasyonun hızlı değiştiği "
        "dönemlerde, maliyet tahmini büyük ölçüde sapabilir.",
        "Eğitim aralığının dışındaki projelerde (örneğin 3500 m²'den büyük alan, 15'ten fazla kat ya da 2015–2024 "
        "dışındaki yıllar) tahmin güvenilmezdir; log-log model bu bölgede eğilimi sınırsız uzatır.",
        "Model yalnızca tablodaki beş özelliği görür; malzeme kalitesi, mimari detay, arsa ve yüklenici farkları "
        "gibi maliyeti etkileyen diğer etkenler modelde yoktur.",
    ],
)
