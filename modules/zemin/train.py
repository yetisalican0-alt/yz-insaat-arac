# -*- coding: utf-8 -*-
"""
SIVILAŞMA RİSKİ MODÜLÜ — eğitim betiği (sınıflandırma, 1 = sıvılaşma riski var).

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretir:  modules/zemin/model/model.joblib  ve  modules/zemin/model/meta.json
Sonra:   python tools/test_modul.py zemin

Not: Çapraz doğrulama sondaj_no'ya göre GRUPLU yapılır (GroupKFold); aynı sondajın tabakaları
hem eğitimde hem doğrulamada yer almaz. Bunu core/yardimci.py kendisi ayarlar.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada.
# ============================================================================
PARAMETRELER = {
    # Sıvılaşan sınıfı kaçırmamak (recall) da şart olduğu için sınıf ağırlığı "balanced" seçildi:
    # model az görülen "sıvılaşır" sınıfındaki hataları daha ağır cezalandırır.
    "lojistik": {"C": 1.0, "max_iter": 2000, "class_weight": None},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt",
                       "class_weight": "balanced"},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3,
                          "subsample": 0.8, "min_samples_leaf": 1},
    "min_recall": 0.80,   # bu duyarlılığın altında kalan aday seçilmez (geçme eşiği 0.65, ek puan 0.80)
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

sayi = X.columns.tolist()   # bu modülün bütün girdileri sayısal


def on_isleme():
    return ColumnTransformer([("sayi", StandardScaler(), sayi)])


adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme()), ("model", LogisticRegression(**PARAMETRELER["lojistik"]))]),
    "Rastgele orman (dengeli)": Pipeline([("on", on_isleme()), ("model", RandomForestClassifier(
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

# Duyarlılığı yeterli olanlar arasından en yüksek doğruluğu seç; hiçbiri yeterli değilse en yüksek duyarlılığı.
uygun = [a for a in sonuclar if sonuclar[a]["recall_pozitif"] >= PARAMETRELER["min_recall"]]
if uygun:
    secilen = max(uygun, key=lambda a: sonuclar[a]["accuracy"])
else:
    secilen = max(sonuclar, key=lambda a: sonuclar[a]["recall_pozitif"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

ayarlar = {"Lojistik regresyon": PARAMETRELER["lojistik"],
           "Rastgele orman (dengeli)": PARAMETRELER["rastgele_orman"],
           "Gradient Boosting": PARAMETRELER["gradient_boosting"]}[secilen]
model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler", "cv": "GroupKFold(5), sondaj_no'ya göre",
                  "secim_kurali": f"recall ≥ {PARAMETRELER['min_recall']} olanlar içinde en yüksek doğruluk",
                  **ayarlar},
    sinirlar=[
        "Model yaklaşık 280 tabakalık yapay veriyle eğitildi; gerçek sahada zemin değişkenliği ve SPT ölçüm "
        "hataları tahmini bozabilir.",
        "Güvenlik faktörünün 1'e yakın olduğu sınır durumlarda model en çok yanılır; sıvılaşan bir tabakayı "
        "'beklenmiyor' olarak gösterebilir, bu nedenle sonuç tek başına tasarım kararı için kullanılamaz.",
        "Eğitim aralığının dışındaki değerlerde (örneğin PGA 0.2–0.4 g dışında ya da 15 m'den derin tabakalar) "
        "tahmin güvenilmezdir.",
    ],
)
