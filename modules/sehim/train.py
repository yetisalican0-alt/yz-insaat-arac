# -*- coding: utf-8 -*-
"""
KİRİŞ SEHİMİ MODÜLÜ — eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretir:  modules/sehim/model/model.joblib  ve  modules/sehim/model/meta.json
Sonra:   python tools/test_modul.py sehim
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
    # Sehim formülü (örn. 5wL^4 / 384EI) çarpım ve üslerden oluşur. Her iki tarafın logaritması
    # alınınca bu ilişki toplama dönüşür ve lineer model onu iyi öğrenir.
    # noktasal_yuk_kN 0 olabildiği için log(1 + x) kullanılır.
    "log_girdiler": ["aciklik_m", "yayili_yuk_kNm", "noktasal_yuk_kN", "kesit_genislik_m", "kesit_yukseklik_m"],
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()          # malzeme, kesit_tipi
sayi = X.select_dtypes(include="number").columns.tolist()
log_sayi = [c for c in PARAMETRELER["log_girdiler"] if c in sayi]
duz_sayi = [c for c in sayi if c not in log_sayi]


def on_isleme(log_girdi=False):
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
    """Model log(sehim) öğrenir, tahmini exp ile mm'ye çevirir (negatif sehim üretmez)."""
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
        "Model 400 yapay kirişle eğitildi; mesnet koşulu, malzeme kalitesi ve sünme gibi etkileri görmez, "
        "bu yüzden gerçek bir kirişte sehim farklı çıkabilir.",
        "Çok küçük sehimlerde (birkaç mm) yüzde hata büyüktür; çok uzun açıklık ya da çok narin kesit gibi "
        "eğitim aralığının dışındaki durumlarda tahmin güvenilmezdir.",
        "Model yayılı ve noktasal yükün aynı anda etkidiği durumu yaklaşık olarak öğrenir; bu tahmin "
        "yönetmelik kontrolü yerine kullanılamaz.",
    ],
)
