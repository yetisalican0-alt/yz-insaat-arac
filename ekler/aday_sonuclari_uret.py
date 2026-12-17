# -*- coding: utf-8 -*-
"""
Her modülün train.py dosyasını çalıştırır, denenen aday modellerin çapraz doğrulama sonuçlarını
ekler/aday_sonuclari.json dosyasına yazar. "Yöntem ve Sonuçlar" sayfası bu dosyayı okur.
Çalıştırma (depo klasöründen):  python ekler/aday_sonuclari_uret.py
Not: train.py model dosyalarını da yeniden yazar; ayarlar sabit olduğu için aynı modeller çıkar.
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
MODULLER = ["maliyet", "sure", "sehim", "hasar", "zemin", "beton", "enerji"]

sonuc = {}
for m in MODULLER:
    cikti = subprocess.run([sys.executable, "-W", "ignore", f"modules/{m}/train.py"], cwd=KOK,
                           capture_output=True, text=True, check=True).stdout
    adaylar, ad = [], None
    for satir in cikti.splitlines():
        baslik = re.match(r"^--- (.+) ---$", satir.strip())
        if baslik:
            ad = baslik.group(1)
            continue
        olcum = re.match(r"^(Taban model|Çapraz doğrulama):\s*(\{.*\})", satir.strip())
        if olcum and ad:
            adaylar.append({"ad": ad, "taban": ad == "Taban", **ast.literal_eval(olcum.group(2))})
            ad = None
    secilen = re.search(r"Seçilen model:\s*(.+)", cikti)
    sonuc[m] = {"adaylar": adaylar, "secilen": secilen.group(1).strip() if secilen else None}
    print(m, "->", sonuc[m]["secilen"], f"({len(adaylar)} satır)")

(KOK / "ekler" / "aday_sonuclari.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print("Yazıldı: ekler/aday_sonuclari.json")
