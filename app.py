# -*- coding: utf-8 -*-
"""
Uygulamanın giriş noktası: menüyü Türkçe adlarla kurar, ortak görünümü (pafta deseni) uygular
ve kenar çubuğuna açık/koyu tema düğmesini ekler.
Modül sayfaları değişmeden 'pages' klasöründen çalışır; ek sayfalar 'ekler' klasöründedir.
"""
import json

import streamlit as st
import streamlit.components.v1 as components

sayfa = st.navigation({
    "": [st.Page("ana_sayfa.py", title="Ana Sayfa", icon="🏠", default=True)],
    "Proje yönetimi": [
        st.Page("pages/1_Maliyet.py", title="Maliyet", icon="💰", url_path="maliyet"),
        st.Page("pages/2_Sure.py", title="Yapım Süresi", icon="📅", url_path="sure"),
    ],
    "Yapı ve deprem": [
        st.Page("pages/3_Kiris_Sehim.py", title="Kiriş Sehimi", icon="📐", url_path="sehim"),
        st.Page("pages/4_Bina_Hasar.py", title="Bina Hasarı", icon="🏚️", url_path="hasar"),
    ],
    "Zemin, malzeme ve enerji": [
        st.Page("pages/5_Sivilasma.py", title="Sıvılaşma Riski", icon="🌊", url_path="sivilasma"),
        st.Page("pages/7_Beton.py", title="Beton Dayanımı", icon="🧱", url_path="beton"),
        st.Page("pages/6_Enerji.py", title="Enerji (örnek)", icon="⚡", url_path="enerji"),
    ],
    "Analiz": [
        st.Page("ekler/yontem.py", title="Yöntem ve Sonuçlar", icon="📊", url_path="yontem"),
        st.Page("ekler/duyarlilik.py", title="Duyarlılık Analizi", icon="🎚️", url_path="duyarlilik"),
        st.Page("ekler/hakkinda.py", title="Hakkında", icon="ℹ️", url_path="hakkinda"),
    ],
})
sayfa.run()

# ----------------------------------------------------------------------------------------------
# Açık / koyu tema düğmesi. Streamlit'in kendi tema seçimini (tarayıcıda saklanan) değiştirir ve
# sayfayı yeniler; böylece tablolar ve grafikler de seçilen temaya uyar.
# ----------------------------------------------------------------------------------------------
# Streamlit tema seçimini her sayfa adresi için ayrı saklar; seçim bütün sayfalara birden yazılır.
YOLLAR = ["/", "/maliyet", "/sure", "/sehim", "/hasar", "/sivilasma", "/beton", "/enerji",
          "/yontem", "/duyarlilik", "/hakkinda"]
with st.sidebar:
    components.html("""
<style>
  html, body { margin: 0; background: transparent; font-family: "Source Sans Pro", sans-serif; }
  button {
    width: 100%; padding: 9px 12px; border-radius: 10px; cursor: pointer; font-size: 15px;
    border: 1px solid rgba(127,140,160,.45); background: rgba(127,140,160,.12); color: inherit;
  }
  button:hover { border-color: #3A7BC8; }
</style>
<button id="tema">🌗 Tema</button>
<script>
  const P = window.parent, d = document.getElementById("tema");
  const YOLLAR = __YOLLAR__;
  function koyuMu() {
    try {
      const el = P.document.querySelector(".stApp") || P.document.body;
      const m = P.getComputedStyle(el).backgroundColor.match(/\\d+/g).map(Number);
      return (0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2]) < 128;
    } catch (e) { return false; }
  }
  const koyu = koyuMu();
  document.body.style.color = koyu ? "#FAFAFA" : "#1B2733";
  d.textContent = koyu ? "☀️  Açık temaya geç" : "🌙  Koyu temaya geç";
  d.onclick = () => {
    try {
      const deger = JSON.stringify({name: koyu ? "Light" : "Dark"});
      const yol = P.location.pathname, yollar = new Set();
      // Streamlit Cloud uygulamayı "/~/+/..." altında da çalıştırabilir; her iki biçim de yazılır.
      ["", "/~/+"].forEach(on => YOLLAR.forEach(y => {
        const tam = (on + y).replace(/\\/+$/, "") || "/";
        yollar.add(tam); yollar.add(tam + "/");
      }));
      yollar.add(yol); yollar.add(yol.replace(/\\/+$/, "") || "/"); yollar.add(yol.replace(/\\/*$/, "/"));
      Object.keys(P.localStorage).forEach(k => {                 // zaten kayıtlı tema seçimleri
        if (k.startsWith("stActiveTheme-")) P.localStorage.setItem(k, deger);
      });
      yollar.forEach(y => P.localStorage.setItem("stActiveTheme-" + y + "-v1", deger));
    } catch (e) {}
    P.location.reload();
  };
</script>
""".replace("__YOLLAR__", json.dumps(YOLLAR)), height=46)
    st.caption("Dönem Projesi · Alican Yetiş")

# ----------------------------------------------------------------------------------------------
# Ortak görünüm: mühendislik paftası (milimetrik kâğıt) deseni ve kartlar. Renkler yarı saydam
# seçildi; açık ve koyu temada aynı şekilde çalışır. Bütün sayfalara uygulanır.
# ----------------------------------------------------------------------------------------------
st.markdown("""
<style>
.stApp {
  background-image:
    linear-gradient(rgba(110,140,175,.13) 1px, transparent 1px),
    linear-gradient(90deg, rgba(110,140,175,.13) 1px, transparent 1px);
  background-size: 24px 24px;
}
.baslik-karti {
  border-radius: 14px; padding: 26px 30px 22px; margin-bottom: 18px; color: #fff;
  background-color: #1F4E79;
  background-image:
    linear-gradient(rgba(255,255,255,.10) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.10) 1px, transparent 1px),
    linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
  background-size: 60px 60px, 60px 60px, 12px 12px, 12px 12px;
  box-shadow: 0 6px 18px rgba(0,0,0,.25);
}
.baslik-karti .logo-satiri {
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding-bottom: 16px; margin-bottom: 16px; border-bottom: 1px solid rgba(255,255,255,.25);
}
.baslik-karti .logo {
  width: 84px; height: 84px; border-radius: 50%; background: #fff; padding: 4px;
  box-shadow: 0 2px 8px rgba(0,0,0,.25); flex: 0 0 auto;
}
.baslik-karti .kurum { text-align: center; font-weight: 600; font-size: 1.05rem; color: #fff; line-height: 1.35; }
.baslik-karti .kurum span { font-weight: 400; font-size: .95rem; color: #DCE7F3; }
.baslik-karti h1, .baslik-karti h2 { color: #fff; margin: 0 0 6px; padding: 0; }
.baslik-karti h1 { font-size: 1.9rem; }
.baslik-karti h2 { font-size: 1.55rem; }
.baslik-karti p  { color: #DCE7F3; margin: 0; font-size: 1rem; }
.baslik-karti .imza { margin-top: 14px; font-size: .85rem; color: #B9CCE2; }
div[data-testid="stMetric"] {
  background: rgba(127,140,160,.10); border: 1px solid rgba(127,140,160,.35);
  border-radius: 12px; padding: 12px 16px;
}
.bilgi-karti {
  border: 1px solid rgba(127,140,160,.35); background: rgba(127,140,160,.08);
  border-radius: 12px; padding: 14px 18px; margin-bottom: 12px; height: 100%;
}
.bilgi-karti b { font-size: 1.02rem; }
/* Marka rengi (lacivert): birincil düğmeler ve seçili menü öğesi */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background-color: #1F4E79 !important; border-color: #1F4E79 !important; color: #fff !important;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  background-color: #2B6299 !important; border-color: #2B6299 !important;
}
</style>
""", unsafe_allow_html=True)
