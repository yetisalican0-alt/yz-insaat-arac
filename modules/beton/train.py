# -*- coding: utf-8 -*-
"""
BETON DAYANIMI MODÜLÜ — eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretir:  modules/beton/model/model.joblib  ve  modules/beton/model/meta.json
Sonra:   python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada.
# ============================================================================
PARAMETRELER = {
    # Dayanım yaşla önce hızlı, sonra yavaş artar (Hafta 12). Yaşın logaritması bu eğriyi düzleştirir.
    "log_yas": True,
    "yapay_sinir_agi": {"hidden_layer_sizes": (32, 16), "alpha": 0.01, "learning_rate_init": 0.01,
                        "max_iter": 3000, "early_stopping": False, "random_state": 0},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

sayi = X.columns.tolist()   # bütün girdiler sayısal
log_sayi = ["yas_gun"] if PARAMETRELER["log_yas"] else []
duz_sayi = [c for c in sayi if c not in log_sayi]


def on_isleme():
    donusumler = [("sayi", StandardScaler(), duz_sayi)]
    if log_sayi:
        donusumler.append(("log_yas", Pipeline([("log", FunctionTransformer(np.log1p)),
                                                 ("olcek", StandardScaler())]), log_sayi))
    return ColumnTransformer(donusumler)


adaylar = {
    "Lineer": Pipeline([("on", on_isleme()), ("model", LinearRegression())]),
    "Rastgele orman": Pipeline([("on", on_isleme()), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=0))]),
    # GB, logaritmik hedefle: oransal hatayı küçültür, negatif dayanım üretmez.
    "Gradient Boosting + log hedef": TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme()), ("model", GradientBoostingRegressor(
            **PARAMETRELER["gradient_boosting"], random_state=0))]),
        func=np.log, inverse_func=np.exp),
    # Sinir ağı: hedef standartlaştırılır (TALIMAT: MPa mertebesindeki hedefle ağ öğrenemeyebilir).
    "Yapay sinir ağı (MLP) + ölçeklenmiş hedef": TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme()), ("model", MLPRegressor(**PARAMETRELER["yapay_sinir_agi"]))]),
        transformer=StandardScaler()),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

ayarlar = {"Lineer": {}, "Rastgele orman": PARAMETRELER["rastgele_orman"],
           "Gradient Boosting + log hedef": PARAMETRELER["gradient_boosting"],
           "Yapay sinir ağı (MLP) + ölçeklenmiş hedef": PARAMETRELER["yapay_sinir_agi"]}[secilen]
model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler" + (" (yas_gun için önce log)" if log_sayi else ""),
                  "hedef_donusumu": "log" if "log hedef" in secilen else
                                    ("standartlaştırma" if "MLP" in secilen else "yok"),
                  "cv": "KFold(5, shuffle, random_state=42)", **ayarlar},
    sinirlar=[
        "Model 400 yapay numuneyle eğitildi; çimento tipi, agrega kalitesi ve kür koşulları gibi etkileri "
        "görmez, bu yüzden gerçek bir karışımda dayanım farklı çıkabilir.",
        "Yüksek dayanımlı (70 MPa üstü) ve çok erken yaştaki numunelerde örnek az olduğu için hata büyür; "
        "eğitim aralığı dışındaki karışımlarda tahmin güvenilmezdir.",
        "Sinir ağı parçalı doğrusal bir eğri öğrenir; yaşa göre dayanım eğrisinin ince ayrıntıları hatalı "
        "olabilir, bu araç laboratuvar deneyinin yerini tutmaz.",
    ],
)
