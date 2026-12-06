# -*- coding: utf-8 -*-
"""
EquiSet-TFM Dashboard
Kalibrasi Conformal Kondisional Berbobot Survei pada Ensemble Tabular Foundation Model
(TabPFNv2-TabICLv2) | Global Findex 2025 | Studi kasus Indonesia

Jalankan:
    pip install streamlit plotly pandas numpy scipy
    streamlit run app.py

Sumber data (opsional, untuk fitur interaktif per responden, kalkulator, dan Shapley individu):
    - folder ./dashboard_data  (isi: hasil_per_responden.csv, kalkulator_prediksi.csv,
      shapley_per_responden.csv, metadata_dashboard.json, tabel_shapley_interaksi.csv)
    - atau unggah hasil_versi_a.zip (output Tahap 16 notebook) lewat sidebar.
Angka ringkasan (tabel & uji statistik) sudah tertanam dari hasil running final
(seed 10-14) dan paper, sehingga dashboard tetap berfungsi tanpa file tambahan.
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ----------------------------------------------------------------------------
# Konfigurasi halaman & tema
# ----------------------------------------------------------------------------
st.set_page_config(page_title="EquiSet-TFM | Inklusi Keuangan", layout="wide",
                   initial_sidebar_state="expanded")

NAVY, GOLD, TEAL, RED, GREY = "#0B2545", "#C9A227", "#1E7F6B", "#B03A2E", "#6B7A8F"
AMBER = "#D08A1E"
NAMA_KELAS = ["Tanpa rekening", "Rekening pasif", "Pengguna digital aktif"]
WARNA_KELAS = {"Tanpa rekening": AMBER, "Rekening pasif": "#8FBFB0", "Pengguna digital aktif": TEAL}
WARNA_KAT = {"Prioritas": RED, "Verifikasi": GOLD, "Terlayani": TEAL}
ALPHA = 0.10

st.markdown(f"""
<style>
html, body, [class*="css"] {{ font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
.hero {{ background: {NAVY}; color: #fff; padding: 26px 32px; border-radius: 6px; margin-bottom: 18px; }}
.hero h1 {{ color: #fff; font-size: 1.65rem; margin: 0 0 6px 0; }}
.hero p {{ color: #C9D3E0; margin: 0; font-size: 0.95rem; }}
.kpi {{ border: 1px solid #DDE3EA; border-left: 4px solid {NAVY}; padding: 12px 16px; border-radius: 4px; background: #FAFBFC; }}
.kpi .v {{ font-size: 1.6rem; font-weight: 600; color: {NAVY}; line-height: 1.2; }}
.kpi .l {{ font-size: 0.78rem; color: {GREY}; text-transform: uppercase; letter-spacing: 0.05em; }}
.kpi .s {{ font-size: 0.8rem; color: {GREY}; }}
.note {{ border-left: 3px solid {GOLD}; background: #FBF7E8; padding: 10px 14px; border-radius: 3px; font-size: 0.9rem; color: #3b3b3b; }}
.warn {{ border-left: 3px solid {RED}; background: #FBEDEB; padding: 10px 14px; border-radius: 3px; font-size: 0.9rem; }}
.tag {{ display:inline-block; padding: 2px 9px; border-radius: 3px; font-size: 0.75rem; color:#fff; background:{NAVY}; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def note(text, kind="note"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def judul(teks, sub=None):
    st.header(teks)
    if sub:
        st.caption(sub)


def tata_letak(fig, h=420, **kw):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Segoe UI, Arial", size=13, color="#26323F"),
                      title_font=dict(size=15, color=NAVY), **kw)
    return fig


# ----------------------------------------------------------------------------
# Hasil running final (tertanam; sumber: notebook Tahap 3-14 dan paper)
# ----------------------------------------------------------------------------
NEGARA_NAMA = {"BGD": "Bangladesh", "BRA": "Brasil", "IDN": "Indonesia", "IND": "India", "KEN": "Kenya",
               "KHM": "Kamboja", "MYS": "Malaysia", "NGA": "Nigeria", "PHL": "Filipina",
               "THA": "Thailand", "VNM": "Vietnam"}
# n, tanpa rekening, perempuan, miskin (40% termiskin), muda (15-24)
NEGARA_RINGKAS = pd.DataFrame({
    "BGD": [1000, .624, .573, .400, .237], "BRA": [1000, .150, .597, .368, .132],
    "IDN": [1068, .434, .522, .383, .179], "IND": [3000, .097, .509, .359, .241],
    "KEN": [1000, .085, .544, .327, .383], "KHM": [1000, .677, .614, .429, .170],
    "MYS": [1000, .124, .543, .353, .149], "NGA": [1000, .216, .447, .315, .307],
    "PHL": [1000, .511, .566, .336, .196], "THA": [1000, .084, .585, .407, .116],
    "VNM": [1000, .315, .571, .392, .215]},
    index=["n", "tanpa_rekening", "perempuan", "miskin", "muda"]).T
NEGARA_RINGKAS.index.name = "negara"

KESENJANGAN = pd.DataFrame({
    "Laki-laki − Perempuan": [20.2, 8.6, -3.4, -0.4, 7.4, 4.8, 0.9, 22.1, -14.1, -1.8, 1.4],
    "60% terkaya − 40% termiskin": [12.6, 13.8, 13.2, 4.5, 10.4, 18.2, 11.1, 27.5, 26.2, 1.1, 37.4]},
    index=["BGD", "BRA", "IDN", "IND", "KEN", "KHM", "MYS", "NGA", "PHL", "THA", "VNM"])

PROFIL_IDN = pd.Series({"Perempuan": 58.0, "Laki-laki": 54.6, "40% termiskin": 48.4, "60% terkaya": 61.6,
                        "Muda 15-24": 62.0, "Usia 25+": 54.7, "Desa": 56.0, "Kota": 56.7})

SKEMA_TAB = pd.DataFrame([
    ["Cross-conformal 5-fold", .9121, .0077, .0075, .9043, "Perempuan miskin di desa", .0135, .8901, 1.8329, 9145, 1.625],
    ["Split 45/15/25/15", .9072, .0099, .0086, .8969, "Perempuan miskin", .0245, .8736, 1.8366, 3267, 2.750],
    ["Split 50/15/20/15", .9150, .0062, .0090, .9045, "Perempuan miskin di desa", .0148, .8947, 1.8669, 2613, 2.875],
    ["Split 55/15/15/15", .9051, .0100, .0096, .8821, "Miskin muda", .0259, .8833, 1.8344, 1960, 3.000],
    ["Split 60/15/10/15", .9154, .0110, .0107, .8913, "Miskin muda", .0394, .8793, 1.9006, 1307, 4.750]],
    columns=["Skema", "Cakupan rata-rata", "SD cakupan", "SD teoretis", "Kelompok terburuk (cakupan)",
             "Kelompok terburuk", "SD kelompok terburuk", "Negara terburuk", "Ukuran set", "n kalibrasi", "Peringkat rata-rata"])
FRIEDMAN_SKEMA = pd.DataFrame({"Kriteria": ["Cakupan keseluruhan", "Cakupan kelompok terburuk", "Ukuran set"],
                               "χ²": [12.80, 10.16, 10.48], "p-value": [0.0123, 0.0378, 0.0331]})

MODEL_TAB = pd.DataFrame([
    ["Ensemble TabPFNv2–TabICLv2", .6686, .1735, 2.43, .4215, .4369, .7272, None, None],
    ["Ensemble + CatBoost", .6687, .1735, 2.65, .4210, .4364, .7266, 0.0, .104],
    ["TabICLv2", .6689, .1741, 2.73, .4240, .4381, .7272, -.00038, .276],
    ["TabPFNv2", .6705, .1730, 3.18, .4171, .4335, .7256, -.00172, .0003],
    ["LogReg", .6827, .1707, 4.24, .4204, .4338, .7226, -.00889, .0005],
    ["CatBoost", .7145, .1858, 5.84, .4335, .4404, .7093, -.04116, .0005],
    ["XGBoost", .7677, .1914, 6.96, .4469, .4463, .6982, None, .0005],
    ["HistGB", .8504, .2141, 7.98, .4510, .4467, .6847, -.18231, .0005]],
    columns=["Model", "Log-loss", "SD log-loss", "Peringkat Friedman", "Macro-F1", "Balanced acc.", "Akurasi",
             "Median selisih vs ensemble", "p Wilcoxon (satu sisi)"])
NEMENYI_URUT = ["Ensemble TabPFNv2–TabICLv2", "Ensemble + CatBoost", "TabICLv2", "TabPFNv2", "LogReg", "CatBoost",
                "XGBoost", "HistGB"]
NEMENYI = np.array([
    [1.0000, .9998, .9983, .7412, .0027, .0000, .0000, .0000],
    [.9998, 1.0000, 1.0000, .9460, .0152, .0000, .0000, .0000],
    [.9983, 1.0000, 1.0000, .9782, .0271, .0000, .0000, .0000],
    [.7412, .9460, .9782, 1.0000, .3174, .0000, .0000, .0000],
    [.0027, .0152, .0271, .3174, 1.0000, .0142, .0000, .0000],
    [.0000, .0000, .0000, .0000, .0142, 1.0000, .2346, .0001],
    [.0000, .0000, .0000, .0000, .0000, .2346, 1.0000, .3640],
    [.0000, .0000, .0000, .0000, .0000, .0001, .3640, 1.0000]])
BOBOT_PFN = pd.DataFrame({"seed": [10, 11, 12, 13, 14], "TabPFNv2": [.35, .30, .20, .55, .50]})
BOBOT_PFN["TabICLv2"] = 1 - BOBOT_PFN["TabPFNv2"]

# kelompok: n uji (gabungan 5 seed), cakupan tak-tertimbang, p binomial, cakupan tertimbang
COV = pd.DataFrame([
    ["Semua", 9805, .9120, 1.0000, .912], ["Perempuan", 5389, .9070, .9605, .908],
    ["Laki-laki", 4416, .9180, 1.0000, .916], ["40% termiskin", 3546, .9112, .9886, .913],
    ["60% terkaya", 6259, .9124, .9996, .911], ["Muda 15-24", 2165, .9159, .9948, .916],
    ["Usia 25+", 7640, .9109, .9994, .910], ["Desa", 6118, .9140, .9999, .911],
    ["Kota", 3687, .9086, .9628, .914], ["Perempuan miskin", 2110, .9057, .8174, .910],
    ["Perempuan muda", 1170, .9145, .9584, .917], ["Miskin muda", 774, .9302, .9986, .929],
    ["Perempuan miskin di desa", 1526, .9037, .6957, .903],
    ["Indonesia", 805, .8733, .0083, .886], ["Malaysia", 750, .9133, .9014, .918],
    ["Filipina", 750, .9000, .5178, .901], ["Thailand", 750, .9227, .9859, .935],
    ["Vietnam", 750, .9107, .8499, .895], ["Kamboja", 750, .9040, .6600, .884],
    ["India", 2250, .9138, .9879, .912], ["Bangladesh", 750, .9107, .8499, .919],
    ["Nigeria", 750, .9107, .8499, .906], ["Kenya", 750, .9400, 1.0000, .939],
    ["Brasil", 750, .9320, .9991, .940]],
    columns=["Kelompok", "n", "Cakupan tak-tertimbang", "p-value", "Cakupan tertimbang"])
COV["Jenis"] = ["Total"] + ["Kelompok tunggal"] * 8 + ["Irisan"] * 4 + ["Negara"] * 11

TRIASE = pd.DataFrame({
    "BGD": [7.9, 90.9, 1.1], "BRA": [0.0, 47.3, 52.7], "IDN": [0.2, 99.1, 0.7], "IND": [0.0, 89.7, 10.3],
    "KEN": [0.4, 17.0, 82.7], "KHM": [20.0, 75.5, 4.5], "MYS": [0.0, 52.4, 47.6], "NGA": [9.9, 61.9, 28.3],
    "PHL": [5.1, 88.9, 6.0], "THA": [0.0, 51.7, 48.3], "VNM": [7.0, 62.1, 30.9]},
    index=["Prioritas", "Verifikasi", "Terlayani"]).T
TRIASE_VALID = {"Prioritas": 84.8, "Verifikasi": 32.0, "Terlayani": 5.5}

SHAP_IMP = pd.Series({"Penggunaan internet": .100, "Pendidikan": .065, "Kuintil pendapatan": .042,
                      "Status kerja": .032, "Usia": .016, "Kota/desa": .002, "Gender": .002})
SHAP_INT = pd.DataFrame([
    ["Pendidikan × Internet", .0130, -.0119, "Substitutif"], ["Usia × Pendidikan", .0061, -.0056, "Substitutif"],
    ["Usia × Status kerja", .0049, .0008, "Lemah"], ["Pendapatan × Status kerja", .0048, .0027, "Sinergi lemah"],
    ["Pendidikan × Status kerja", .0048, .0001, "Dapat diabaikan"]],
    columns=["Pasangan fitur", "Rata-rata |SII|", "Rata-rata SII", "Interpretasi"])
SHAP_CONTOH = {"basis": .40, "pred": .76,
               "kontribusi": {"Penggunaan internet = 0": .205, "Pendidikan = dasar": .110,
                              "Kuintil pendapatan = 3": .060, "Gender": .003, "Usia = 48": .003,
                              "Kota/desa = desa": -.001, "Status kerja = bekerja": -.020}}

FITUR_LABEL = {"female": "Gender (perempuan)", "usia": "Usia", "pendidikan": "Pendidikan", "pendapatan": "Kuintil pendapatan",
               "kerja": "Status kerja", "kota": "Kota/desa", "internet": "Penggunaan internet"}


# ----------------------------------------------------------------------------
# Pemuatan file opsional (folder atau ZIP)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def baca_zip(isi: bytes):
    out = {}
    with zipfile.ZipFile(io.BytesIO(isi)) as z:
        for n in z.namelist():
            if n.lower().endswith((".csv", ".json")):
                out[os.path.basename(n)] = z.read(n)
    return out


@st.cache_data(show_spinner=False)
def baca_folder(path: str):
    out = {}
    if os.path.isdir(path):
        for root, _, fs in os.walk(path):
            for f in fs:
                if f.lower().endswith((".csv", ".json")):
                    with open(os.path.join(root, f), "rb") as h:
                        out[f] = h.read()
    return out


def kumpulkan_file(folder, unggahan):
    files = dict(baca_folder(folder))
    for u in unggahan or []:
        if u.name.lower().endswith(".zip"):
            files.update(baca_zip(u.getvalue()))
        else:
            files[u.name] = u.getvalue()
    return files


def csv_dari(files, nama):
    return pd.read_csv(io.BytesIO(files[nama])) if nama in files else None


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
HALAMAN = ["1. Ringkasan", "2. Eksplorasi Data", "3. Metodologi", "4. Pemilihan Skema Kalibrasi",
           "5. Kinerja Prediksi", "6. Cakupan & Keadilan", "7. Triase Kebijakan",
           "8. Kalkulator Profil", "9. Penjelasan Shapley (Indonesia)", "10. Kesimpulan"]
with st.sidebar:
    st.markdown(f"<div style='font-weight:700;color:{NAVY};font-size:1.15rem'>EquiSet-TFM</div>"
                f"<div style='color:{GREY};font-size:0.8rem;margin-bottom:10px'>Global Findex 2025 · 11 negara</div>",
                unsafe_allow_html=True)
    halaman = st.radio("Navigasi", HALAMAN, label_visibility="collapsed")
    st.divider()
    st.markdown("**Sumber data tambahan**")
    folder = st.text_input("Folder data", "dashboard_data")
    unggahan = st.file_uploader("atau unggah ZIP/CSV/JSON", type=["zip", "csv", "json"], accept_multiple_files=True)
    FILES = kumpulkan_file(folder, unggahan)
    DF_RESP = csv_dari(FILES, "hasil_per_responden.csv")
    DF_KALK = csv_dari(FILES, "kalkulator_prediksi.csv")
    DF_SHAP = csv_dari(FILES, "shapley_per_responden.csv")
    DF_SII = csv_dari(FILES, "tabel_shapley_interaksi.csv")
    st.caption(f"Per responden: {'tersedia' if DF_RESP is not None else 'belum ada'}  \n"
               f"Kalkulator: {'tersedia' if DF_KALK is not None else 'belum ada'}  \n"
               f"Shapley individu: {'tersedia' if DF_SHAP is not None else 'belum ada'}")
    st.divider()
    st.caption("Analisis Data Lanjut 2026 · Departemen Statistika, ITS. Angka ringkasan berasal dari "
               "running final (seed 10–14, cross-conformal 5-fold, α = 0,10).")


# ============================================================================
# 1. RINGKASAN
# ============================================================================
def hal_ringkasan():
    st.markdown("""<div class="hero"><h1>Profil Inklusi Keuangan dengan Himpunan Prediksi yang Adil</h1>
    <p>Ensemble tabular foundation model (TabPFNv2 + TabICLv2) dengan kalibrasi conformal kondisional
    berbobot survei, dievaluasi per kelompok demografis dan per negara, Global Findex 2025.</p></div>""",
                unsafe_allow_html=True)
    c = st.columns(5)
    kpi(c[0], "Sampel analisis", "13.068", "dewasa, 11 negara")
    kpi(c[1], "Log-loss ensemble", "0,669", "peringkat Friedman terbaik (2,43)")
    kpi(c[2], "Cakupan tertimbang", "91,2%", "target nominal 90%")
    kpi(c[3], "Ukuran set rata-rata", "1,82", "dari 3 kelas")
    kpi(c[4], "Kelompok di bawah target", "0 / 12", "kelompok demografis")
    st.write("")
    a, b = st.columns([3, 2])
    with a:
        st.subheader("Masalah")
        st.write("Indikator biner kepemilikan rekening menyembunyikan perbedaan antara orang yang belum punya rekening, "
                 "yang punya rekening tetapi tidak memakainya secara digital, dan pengguna digital aktif. Prediksi titik "
                 "juga tidak memberi tahu seberapa yakin model, dan keyakinan itu belum tentu sama andalnya bagi "
                 "perempuan, kelompok miskin, anak muda, dan warga desa.")
        st.subheader("Pendekatan")
        st.write("Probabilitas tiga kelas dihasilkan ensemble TabPFNv2 dan TabICLv2 tanpa pelatihan ulang bobot (in-context learning). "
                 "Probabilitas diubah menjadi himpunan prediksi melalui randomized APS. Ambangnya dihitung dengan regresi "
                 "kuantil berbobot survei atas indikator kelompok, irisannya, dan dummy negara, sehingga cakupan 90% dijaga "
                 "untuk banyak kelompok yang beririsan sekaligus.")
        st.subheader("Pertanyaan penelitian")
        st.markdown("""
| | Pertanyaan | Halaman |
|---|---|---|
| RQ1 | Apakah ensemble lebih baik secara probabilistik dibanding klasifier konvensional? | 5 |
| RQ2 | Apakah cakupan 90% tercapai untuk setiap kelompok demografis? | 6 |
| RQ3 | Apakah hasil bergantung pada skema pembagian data, dan apakah cakupan berlaku per negara? | 4, 6 |
| RQ4 | Fitur apa yang mendorong probabilitas tanpa rekening di Indonesia? | 9 |
""")
    with b:
        st.subheader("Tiga status inklusi (target)")
        fig = go.Figure(go.Pie(labels=NAMA_KELAS, values=[39.6, 9.0, 51.5], hole=.55, sort=False,
                               marker=dict(colors=[WARNA_KELAS[k] for k in NAMA_KELAS]),
                               textinfo="label+percent", textfont_size=12))
        fig.update_layout(showlegend=False, annotations=[dict(text="Proporsi<br>tertimbang", showarrow=False, font_size=12)])
        st.plotly_chart(tata_letak(fig, 330), use_container_width=True)
        note("Bobot Findex dijumlahkan ke ukuran sampel tiap negara, sehingga proporsi gabungan mendekati "
             "rata-rata antar-negara (71,0% punya rekening), bukan angka populasi dunia (79%).")
    st.subheader("Temuan utama")
    t = st.columns(3)
    t[0].markdown("**Probabilitas.** Ensemble terbaik pada log-loss dan signifikan lebih baik dari TabPFNv2, LogReg, dan tiga model pohon. "
                  "Secara statistik setara dengan TabICLv2 tunggal (Wilcoxon p = 0,276).")
    t[1].markdown("**Keadilan.** Seluruh 12 kelompok demografis mencapai 90%, termasuk perempuan miskin di desa (90,3%). "
                  "Selisih kelompok terbesar 2,6 poin persen.")
    t[2].markdown("**Batasan.** Cakupan Indonesia 87,3% (tak-tertimbang) dan secara signifikan di bawah target "
                  "(binomial p = 0,008). Hampir seluruh responden Indonesia jatuh ke kategori Verifikasi.")


# ============================================================================
# 2. EKSPLORASI DATA
# ============================================================================
def hal_eksplorasi():
    judul("Eksplorasi Data", "Global Findex 2025 (World Bank), microdata responden dewasa usia 15 tahun ke atas.")
    t1, t2, t3, t4 = st.tabs(["Dari data mentah ke sampel", "Variabel & kelompok sensitif",
                              "Profil per negara", "Penjelajah interaktif"])
    with t1:
        c = st.columns([3, 2])
        with c[0]:
            fig = go.Figure(go.Funnel(y=["Responden Findex 2025", "Target tiga kelas valid", "Sampel analisis (11 negara)"],
                                      x=[144090, 104909, 13068], textinfo="value+percent initial",
                                      marker=dict(color=[NAVY, "#2F5D8A", TEAL])))
            st.plotly_chart(tata_letak(fig, 330, title="Alur pembentukan sampel"), use_container_width=True)
        with c[1]:
            st.markdown("""
**Langkah pembersihan**
1. Kode jawaban dibersihkan menjadi biner/ordinal (gender, kota/desa, status kerja).
2. Target tiga kelas dibentuk dari `account` dan `anydigpayment`.
3. Responden tanpa target valid dibuang (104.909 dari 144.090 tersisa).
4. Dipilih 11 negara berkembang; sampel 1.000 per negara (Indonesia 1.068, India 3.000).
5. Bobot dinormalisasi di dalam negara (rata-rata = 1).
""")
            note("Pertanyaan yang hanya dijawab pemilik rekening (tabungan, pinjaman, penggunaan rekening) "
                 "tidak dipakai sebagai fitur untuk mencegah kebocoran target.")
        st.subheader("Definisi target")
        st.dataframe(pd.DataFrame({
            "Kelas": ["0", "1", "2"], "Status": NAMA_KELAS,
            "Definisi": ["Tidak punya rekening (bank/mobile money)",
                         "Punya rekening, tidak melakukan/menerima pembayaran digital setahun terakhir",
                         "Punya rekening dan memakainya untuk pembayaran digital"],
            "Proporsi tertimbang (11+ negara penuh)": ["39,6%", "9,0%", "51,5%"]}),
            hide_index=True, use_container_width=True)
    with t2:
        st.subheader("Tujuh fitur prediktor")
        st.dataframe(pd.DataFrame({
            "Fitur": ["female", "usia", "pendidikan", "pendapatan", "kerja", "kota", "internet"],
            "Kolom Findex": ["female", "age", "educ", "inc_q", "emp_in", "urbanicity", "internet_use"],
            "Kode": ["1 = perempuan", "15–100 tahun", "1 dasar, 2 menengah, 3 tinggi", "kuintil 1 (termiskin) – 5",
                     "1 = bekerja", "1 = kota, 0 = desa", "1 = memakai internet"]}),
            hide_index=True, use_container_width=True)
        st.subheader("Kelompok untuk evaluasi keadilan")
        st.dataframe(pd.DataFrame({
            "Kelompok": ["Perempuan", "Miskin", "Muda", "Desa"],
            "Definisi": ["female = 1", "Kuintil pendapatan 1–2 (40% termiskin di negaranya)", "Usia 15–24", "kota = 0"],
            "Kelompok pembanding": ["Laki-laki", "60% terkaya", "Usia 25+", "Kota"]}),
            hide_index=True, use_container_width=True)
        st.write("Dari empat indikator ini dibentuk 8 kelompok tunggal, 3 irisan dua kelompok "
                 "(perempuan miskin, perempuan muda, miskin muda), 1 irisan tiga kelompok "
                 "(perempuan miskin di desa), dan 11 negara, total 24 kelompok yang diaudit.")
    with t3:
        df = NEGARA_RINGKAS.copy()
        df["Negara"] = [NEGARA_NAMA[i] for i in df.index]
        urut = df.sort_values("tanpa_rekening", ascending=True)
        fig = go.Figure(go.Bar(x=urut["tanpa_rekening"] * 100, y=urut["Negara"], orientation="h",
                               marker_color=[GOLD if i == "IDN" else NAVY for i in urut.index],
                               text=(urut["tanpa_rekening"] * 100).round(1).astype(str) + "%", textposition="outside"))
        fig.update_xaxes(title="Tanpa rekening (% sampel analisis)", range=[0, 80])
        st.plotly_chart(tata_letak(fig, 400, title="Proporsi tanpa rekening per negara (Indonesia disorot)"),
                        use_container_width=True)
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            for k, w in zip(KESENJANGAN.columns, [NAVY, GOLD]):
                fig.add_bar(x=[NEGARA_NAMA[i] for i in KESENJANGAN.index], y=KESENJANGAN[k], name=k, marker_color=w)
            fig.add_hline(y=0, line_color="#333", line_width=1)
            fig.update_layout(barmode="group", yaxis_title="Selisih kepemilikan rekening (poin %)",
                              legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(tata_letak(fig, 400, title="Kesenjangan kepemilikan rekening"), use_container_width=True)
        with b:
            p = PROFIL_IDN.sort_values()
            fig = go.Figure(go.Bar(x=p.values, y=p.index, orientation="h", marker_color=TEAL,
                                   text=p.round(1).astype(str) + "%", textposition="outside"))
            fig.update_xaxes(range=[0, 75], title="Punya rekening (%)")
            st.plotly_chart(tata_letak(fig, 400, title="Indonesia: kepemilikan rekening menurut kelompok"),
                            use_container_width=True)
        st.dataframe(df[["Negara", "n", "tanpa_rekening", "perempuan", "miskin", "muda"]].rename(columns={
            "tanpa_rekening": "Tanpa rekening", "perempuan": "Perempuan", "miskin": "Miskin (40% bawah)", "muda": "Muda 15–24"}
        ).style.format({"Tanpa rekening": "{:.1%}", "Perempuan": "{:.1%}", "Miskin (40% bawah)": "{:.1%}",
                        "Muda 15–24": "{:.1%}", "n": "{:,.0f}"}), hide_index=True, use_container_width=True)
        note("Kelompok yang tertinggal berbeda antar-negara: kesenjangan gender terbesar di Nigeria dan Bangladesh, "
             "tetapi negatif di Filipina dan Indonesia. Karena itu kalibrasi perlu mencakup beberapa kelompok "
             "beririsan dan negara sekaligus.")
    with t4:
        if DF_RESP is None:
            note("Penjelajah interaktif memakai <code>hasil_per_responden.csv</code> (keluaran Tahap 16 notebook). "
                 "Letakkan file di folder <code>dashboard_data</code> atau unggah ZIP lewat sidebar.", "warn")
            return
        u = DF_RESP.drop_duplicates("idx").copy()
        u["Kelas"] = u["y"].map(dict(enumerate(NAMA_KELAS)))
        u["Kelompok usia"] = pd.cut(u["usia"], [14, 24, 34, 44, 54, 64, 120],
                                    labels=["15–24", "25–34", "35–44", "45–54", "55–64", "65+"])
        u["Gender"] = u["female"].map({1: "Perempuan", 0: "Laki-laki"})
        u["Pendidikan"] = u["pendidikan"].map({1: "Dasar", 2: "Menengah", 3: "Tinggi"})
        u["Kuintil pendapatan"] = u["pendapatan"].astype("Int64").astype(str)
        u["Wilayah"] = u["kota"].map({1: "Kota", 0: "Desa"})
        u["Internet"] = u["internet"].map({1: "Pakai internet", 0: "Tidak pakai"})
        a, b = st.columns(2)
        pilih_neg = a.multiselect("Negara", sorted(u["negara"].unique()), default=sorted(u["negara"].unique()))
        dim = b.selectbox("Bandingkan menurut", ["Gender", "Kelompok usia", "Pendidikan", "Kuintil pendapatan", "Wilayah", "Internet"])
        v = u[u["negara"].isin(pilih_neg)]
        if len(v) == 0:
            st.info("Pilih minimal satu negara.")
            return
        tab = (v.groupby([dim, "Kelas"], observed=True)["w"].sum().unstack(fill_value=0))
        tab = tab.div(tab.sum(1), axis=0).reindex(columns=NAMA_KELAS, fill_value=0) * 100
        fig = go.Figure()
        for k in NAMA_KELAS:
            fig.add_bar(y=tab.index.astype(str), x=tab[k], name=k, orientation="h", marker_color=WARNA_KELAS[k],
                        text=tab[k].round(0).astype(int).astype(str) + "%", textposition="inside")
        fig.update_layout(barmode="stack", xaxis_title="% responden (tertimbang)", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(tata_letak(fig, 360, title=f"Komposisi status inklusi menurut {dim.lower()}"), use_container_width=True)
        c = st.columns(2)
        fig = px.histogram(v, x="usia", color="Kelas", nbins=36, barmode="stack", color_discrete_map=WARNA_KELAS)
        c[0].plotly_chart(tata_letak(fig, 330, title="Distribusi usia menurut status", legend=dict(orientation="h", y=-0.3)),
                          use_container_width=True)
        kom = (v.groupby(["negara", "Kelas"])["w"].sum().unstack(fill_value=0))
        kom = kom.div(kom.sum(1), axis=0).reindex(columns=NAMA_KELAS, fill_value=0) * 100
        kom = kom.sort_values("Tanpa rekening")
        fig = go.Figure()
        for k in NAMA_KELAS:
            fig.add_bar(y=kom.index, x=kom[k], name=k, orientation="h", marker_color=WARNA_KELAS[k])
        fig.update_layout(barmode="stack", xaxis_title="% responden (tertimbang)", showlegend=False)
        c[1].plotly_chart(tata_letak(fig, 330, title="Komposisi per negara"), use_container_width=True)
        st.caption(f"Dihitung dari {len(v):,} responden unik pada data uji (duplikasi antar-seed dihapus). "
                   "Bobot survei digunakan pada semua proporsi.")


# ============================================================================
# 3. METODOLOGI
# ============================================================================
def aps_demo():
    st.markdown("Atur probabilitas ensemble untuk satu responden, nilai acak **U**, dan ambang **q̂**. "
                "Himpunan prediksi memuat kelas yang skor APS-nya tidak melebihi q̂; kelas teratas selalu masuk.")
    c = st.columns(4)
    p0 = c[0].slider("P(Tanpa rekening)", 0.0, 1.0, 0.45, 0.01)
    p1 = c[1].slider("P(Rekening pasif)", 0.0, round(1 - p0, 2), min(0.15, round(1 - p0, 2)), 0.01)
    u = c[2].slider("U (randomisasi)", 0.0, 1.0, 0.5, 0.05)
    q = c[3].slider("Ambang q̂", 0.30, 1.00, 0.90, 0.01)
    p = np.array([p0, p1, max(0.0, 1 - p0 - p1)])
    s = np.array([p[p > p[k]].sum() + u * p[k] for k in range(3)])
    himp = s <= q
    himp[p.argmax()] = True
    d = pd.DataFrame({"Kelas": NAMA_KELAS, "Probabilitas": p, "Skor APS S(x,y,U)": s,
                      "Masuk himpunan": np.where(himp, "Ya", "Tidak")})
    a, b = st.columns([3, 2])
    fig = go.Figure(go.Bar(x=NAMA_KELAS, y=s, marker_color=[TEAL if h else "#C7CED6" for h in himp],
                           text=[f"{v:.2f}" for v in s], textposition="outside"))
    fig.add_hline(y=q, line_dash="dash", line_color=RED, annotation_text=f"q̂ = {q:.2f}")
    fig.update_yaxes(range=[0, 1.1], title="Skor APS")
    a.plotly_chart(tata_letak(fig, 340, title="Skor nonkonformitas per kelas"), use_container_width=True)
    b.dataframe(d.style.format({"Probabilitas": "{:.2f}", "Skor APS S(x,y,U)": "{:.2f}"}), hide_index=True, use_container_width=True)
    isi = "{" + ", ".join(n for n, h in zip(NAMA_KELAS, himp) if h) + "}"
    kat = "Verifikasi" if himp.sum() >= 2 else ("Prioritas" if himp[0] else "Terlayani")
    b.markdown(f"**Himpunan prediksi:** {isi}  \n**Kategori triase:** <span class='tag' style='background:{WARNA_KAT[kat]}'>{kat}</span>",
               unsafe_allow_html=True)


def kalibrasi_demo():
    c = st.columns(2)
    with c[0]:
        tau = st.slider("Level kuantil τ", 0.5, 0.99, 0.90, 0.01)
        r = np.linspace(-1, 1, 201)
        loss = r * (tau - (r < 0))
        fig = go.Figure(go.Scatter(x=r, y=loss, mode="lines", line=dict(color=NAVY, width=3)))
        fig.update_layout(xaxis_title="Residual r = S − θᵀΦ(x)", yaxis_title="ρτ(r)")
        st.plotly_chart(tata_letak(fig, 320, title="Pinball (check) loss"), use_container_width=True)
        st.caption("Residual positif (skor di atas ambang) dihukum τ, residual negatif dihukum 1 − τ. "
                   "Dengan τ mendekati 1, ambang bergerak ke kuantil atas skor.")
    with c[1]:
        d = 21
        n = np.arange(500, 10001, 50)
        fig = go.Figure(go.Scatter(x=n, y=np.minimum(1 - ALPHA + d / n, .999), mode="lines", line=dict(color=TEAL, width=3),
                                   name="τ = 1 − α + d/n"))
        for _, r_ in SKEMA_TAB.iterrows():
            nn = r_["n kalibrasi"]
            fig.add_trace(go.Scatter(x=[nn], y=[1 - ALPHA + d / nn], mode="markers+text", text=[r_["Skema"].replace("Split ", "")],
                                     textposition="top right", marker=dict(size=9, color=GOLD), showlegend=False))
        fig.update_layout(xaxis_title="Ukuran data kalibrasi n", yaxis_title="τ", yaxis_tickformat=".3f")
        st.plotly_chart(tata_letak(fig, 320, title="Koreksi sampel hingga (d = 21, α = 0,10)"), use_container_width=True)
        st.caption("Data kalibrasi kecil menaikkan τ dan memperbesar himpunan; skema 60/15/10/15 (n ≈ 1.307) "
                   "menghasilkan set terbesar (1,90).")
    st.markdown("**Matriks fitur Φ(x)** (d = 21): intersep, 4 indikator (perempuan, miskin, muda, desa), "
                "6 perkalian pasangan, dan 10 dummy negara (Indonesia = referensi).")


def skema_demo():
    pilih = st.selectbox("Skema pembagian data", list(SKEMA_TAB["Skema"]))
    bagian = {"Cross-conformal 5-fold": [("Pool 5-fold (latih + kalibrasi out-of-fold)", 70), ("Validasi", 15), ("Uji", 15)],
              "Split 60/15/10/15": [("Latih", 60), ("Validasi", 15), ("Kalibrasi", 10), ("Uji", 15)],
              "Split 55/15/15/15": [("Latih", 55), ("Validasi", 15), ("Kalibrasi", 15), ("Uji", 15)],
              "Split 50/15/20/15": [("Latih", 50), ("Validasi", 15), ("Kalibrasi", 20), ("Uji", 15)],
              "Split 45/15/25/15": [("Latih", 45), ("Validasi", 15), ("Kalibrasi", 25), ("Uji", 15)]}[pilih]
    warna = {"Latih": NAVY, "Validasi": "#6C8EAD", "Kalibrasi": GOLD, "Uji": TEAL}
    fig = go.Figure()
    for nama, v in bagian:
        fig.add_bar(y=[""], x=[v], orientation="h", name=nama, text=f"{nama}<br>{v}%", textposition="inside",
                    marker_color=warna.get(nama.split()[0], "#2F5D8A"))
    fig.update_layout(barmode="stack", showlegend=False, xaxis=dict(range=[0, 100], title="% data per negara"))
    st.plotly_chart(tata_letak(fig, 190), use_container_width=True)
    if pilih.startswith("Cross"):
        st.markdown("Model dilatih 5 kali; skor kalibrasi tiap observasi pool dihitung **out-of-fold**, probabilitas uji dirata-ratakan "
                    "atas 5 model. Kalibrasi memakai sekitar 9.145 observasi per pengulangan, dengan jaminan teoretis yang lebih lemah "
                    "(1 − 2α), tetapi cakupan empirisnya biasanya dekat 1 − α.")
    else:
        st.markdown("Skema split-conformal: ukuran data kalibrasi menentukan stabilitas cakupan. Data kalibrasi yang kecil "
                    "membuat cakupan kelompok kecil tidak stabil.")


def hal_metodologi():
    judul("Metodologi EquiSet-TFM", "Delapan tahap dari data mentah sampai penjelasan model. Pilih tahap pada tab di bawah.")
    tab = st.tabs(["1 Data", "2 Model dasar", "3 Ensemble", "4 Skor APS", "5 Kalibrasi kondisional",
                   "6 Skema & seleksi", "7 Evaluasi", "8 Triase & Shapley"])
    with tab[0]:
        st.markdown("**Apa:** Findex 2025 untuk 11 negara berkembang, target tiga kelas, tujuh prediktor, dan bobot survei.  \n"
                    "**Mengapa:** target tiga kelas membedakan rekening dorman dari penggunaan digital aktif, dua kondisi yang menuntut "
                    "kebijakan berbeda.")
        st.latex(r"\mathcal{D}_c=\{(X_i,Y_i,w_i)\}_{i=1}^{n_c},\quad X_i\in\mathbb{R}^7,\ Y_i\in\{0,1,2\},\ w_i>0")
        st.caption("Konteks dibentuk per negara c. Bobot dinormalisasi di dalam negara sehingga negara besar tidak mendominasi.")
    with tab[1]:
        st.markdown("Enam klasifier dilatih terpisah untuk tiap negara dan tiap seed.")
        st.dataframe(pd.DataFrame({
            "Model": ["LogReg", "HistGB", "XGBoost", "CatBoost", "TabPFNv2", "TabICLv2"],
            "Jenis": ["Linear multinomial", "Gradient boosting", "Gradient boosting", "Gradient boosting",
                      "Tabular foundation model", "Tabular foundation model"],
            "Pelatihan": ["Standar", "Standar", "Standar", "Standar", "In-context, tanpa update bobot", "In-context, tanpa update bobot"],
            "Catatan": ["Baseline aditif", "Baseline pohon", "Baseline pohon", "Baseline pohon",
                        "Hollmann dkk., Nature 2025", "Qu dkk., ICML 2026 (checkpoint tabicl-classifier-v2-20260212)"]}),
            hide_index=True, use_container_width=True)
        note("Foundation model dipakai tanpa tuning hyperparameter. Data latih negara menjadi konteks (prompt); "
             "prediksi dihasilkan dalam satu forward pass.")
    with tab[2]:
        st.latex(r"\hat p^{\mathrm{ENS}}(x)=\lambda\,\hat p^{\mathrm{PFN}}(x)+(1-\lambda)\,\hat p^{\mathrm{ICL}}(x),\qquad "
                 r"\hat\lambda=\arg\min_{\lambda\in\Lambda}\mathrm{LL}_{\mathcal V}(\hat p^{\mathrm{ENS}})")
        st.caption("Λ = {0; 0,05; …; 1}. Bobot dipilih pada data validasi gabungan, dengan log-loss sebagai strictly proper scoring rule.")
        fig = go.Figure()
        fig.add_bar(x=BOBOT_PFN["seed"].astype(str), y=BOBOT_PFN["TabPFNv2"], name="TabPFNv2", marker_color=NAVY)
        fig.add_bar(x=BOBOT_PFN["seed"].astype(str), y=BOBOT_PFN["TabICLv2"], name="TabICLv2", marker_color=TEAL)
        fig.update_layout(barmode="stack", yaxis_title="Bobot ensemble", xaxis_title="Seed",
                          legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(tata_letak(fig, 300, title="Bobot ensemble per seed (rata-rata TabPFNv2 = 0,38)"), use_container_width=True)
    with tab[3]:
        st.latex(r"S(x,y,u)=\sum_{k:\,\hat p_k(x)>\hat p_y(x)}\hat p_k(x)+u\,\hat p_y(x),\quad u\sim\mathcal U(0,1)")
        st.latex(r"\hat C(x)=\{y:\ S(x,y,u)\le \hat q(x)\}\ \cup\ \{\arg\max_k \hat p_k(x)\}")
        aps_demo()
    with tab[4]:
        st.latex(r"\hat q(x)=\hat\theta^{\top}\Phi(x),\qquad \hat\theta=\arg\min_{\theta}\sum_i \tilde w_i\,\rho_\tau\!\big(S_i-\theta^{\top}\Phi(X_i)\big),"
                 r"\qquad \tau=\min\!\big(1-\alpha+\tfrac{d}{n},\,0{,}999\big)")
        st.latex(r"\Pr\{Y\in\hat C(X)\mid X\in G\}\ \gtrsim\ 1-\alpha\quad\forall\,G\in\mathrm{span}(\Phi)")
        st.markdown("Berbeda dengan Mondrian yang memerlukan kelompok terpisah, regresi kuantil atas Φ(x) menjaga cakupan untuk kelompok yang "
                    "beririsan. Bobot survei di dalam pinball loss membuat cakupan merujuk ke populasi survei, bukan ke sampel.")
        kalibrasi_demo()
    with tab[5]:
        st.markdown("Lima skema dibandingkan pada 10 pengulangan (seed 0–9) dengan **aturan peringkat yang ditetapkan sebelumnya**; "
                    "hasil final dihitung ulang pada seed baru 10–14.")
        st.latex(r"\bar R(s)=\tfrac14\sum_{j=1}^{4} r_j(s),\qquad s^*=\arg\min_s \bar R(s)")
        st.markdown("""
| Kriteria | Ukuran | Makna |
|---|---|---|
| D1 | \\|Cov − (1 − α)\\| | validitas |
| D2 | max{0, (1 − α) − min_G Cov_G} | kekurangan kelompok terburuk |
| D3 | SD cakupan kelompok terburuk antar-pengulangan | stabilitas |
| D4 | rata-rata ukuran set | efisiensi |
""")
        skema_demo()
    with tab[6]:
        st.markdown("Model dibandingkan pada 55 blok (11 negara × 5 seed) dengan uji non-parametrik.")
        st.latex(r"\chi^2_F=\frac{12N}{k(k+1)}\Big[\sum_{j=1}^{k}\bar R_j^{2}-\frac{k(k+1)^2}{4}\Big]")
        st.latex(r"\widehat{\mathrm{Cov}}_G=\frac{\sum_{i\in\mathcal T\cap G} w_i\,\mathbf 1[Y_i\in\hat C(X_i)]}{\sum_{i\in\mathcal T\cap G} w_i}")
        st.markdown("Friedman + Nemenyi menguji perbedaan antar-model, Wilcoxon satu sisi menguji ensemble terhadap tiap pembanding, "
                    "dan binomial eksak satu sisi (H₀: π ≥ 0,90) menguji kekurangan cakupan.")
    with tab[7]:
        st.latex(r"\mathrm{Triase}(x)=\begin{cases}\text{Prioritas}&\hat C(x)=\{0\}\\ \text{Terlayani}&\hat C(x)=\{1\}\text{ atau }\{2\}\\ \text{Verifikasi}&|\hat C(x)|\ge 2\end{cases}")
        st.latex(r"\phi_j=\sum_{S\subseteq F\setminus\{j\}}\frac{|S|!(6-|S|)!}{7!}[v(S\cup\{j\})-v(S)],\qquad "
                 r"\phi_{ij}=\sum_{S\subseteq F\setminus\{i,j\}}\frac{|S|!(5-|S|)!}{6!}\Delta_{ij}(S)")
        st.markdown("Dengan hanya tujuh fitur, seluruh 2⁷ = 128 koalisi dapat dienumerasi sehingga nilai Shapley dan indeks interaksi dihitung "
                    "**eksak** (30 responden latar belakang, 40 responden Indonesia). Properti efisiensi terpenuhi (selisih maksimum 0).")


# ============================================================================
# 4. PEMILIHAN SKEMA
# ============================================================================
def hal_skema():
    judul("Pemilihan Skema Kalibrasi", "Lima skema × 10 pengulangan (seed 0–9), dipilih dengan aturan peringkat rata-rata empat kriteria.")
    dasar = SKEMA_TAB.set_index("Skema")
    c = st.columns(4)
    kpi(c[0], "Skema terpilih", "Cross-conformal", "5-fold, peringkat rata-rata 1,625")
    kpi(c[1], "Cakupan rata-rata", "91,2%", "SD 0,0077 vs teoretis 0,0075")
    kpi(c[2], "Kelompok terburuk", "90,4%", "perempuan miskin di desa")
    kpi(c[3], "Data kalibrasi", "≈ 9.145", "vs 1.307–3.267 pada skema split")
    st.write("")
    metrik = st.selectbox("Metrik", ["Cakupan rata-rata", "Kelompok terburuk (cakupan)", "SD kelompok terburuk", "Ukuran set",
                                     "Negara terburuk", "Peringkat rata-rata"])
    x = list(dasar.index)
    y = dasar[metrik]
    warna = [GOLD if s == "Cross-conformal 5-fold" else NAVY for s in x]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=warna, text=[f"{v:.4f}" if v < 10 else f"{v}" for v in y], textposition="outside"))
    if "Cakupan" in metrik or "Negara" in metrik:
        fig.add_hline(y=0.90, line_dash="dash", line_color=RED, annotation_text="target 90%")
        fig.update_yaxes(range=[min(y.min(), 0.88) - 0.01, max(y.max(), .92) + 0.01])
    st.plotly_chart(tata_letak(fig, 380, title=f"{metrik} menurut skema (skema terpilih berwarna emas)"), use_container_width=True)
    a, b = st.columns([3, 2])
    with a:
        st.subheader("Tabel ringkasan")
        st.dataframe(SKEMA_TAB.style.format({"Cakupan rata-rata": "{:.3f}", "SD cakupan": "{:.4f}", "SD teoretis": "{:.4f}",
                                             "Kelompok terburuk (cakupan)": "{:.3f}", "SD kelompok terburuk": "{:.4f}",
                                             "Negara terburuk": "{:.3f}", "Ukuran set": "{:.3f}", "n kalibrasi": "{:,.0f}",
                                             "Peringkat rata-rata": "{:.3f}"}), hide_index=True, use_container_width=True)
    with b:
        st.subheader("Uji Friedman antar-skema")
        st.dataframe(FRIEDMAN_SKEMA.style.format({"χ²": "{:.2f}", "p-value": "{:.4f}"}), hide_index=True, use_container_width=True)
        note("Ketiga uji signifikan: hasil empiris bergantung pada cara pembagian data. Karena itu aturan pemilihan ditetapkan lebih dulu "
             "dan skema terpilih dievaluasi ulang pada seed independen 10–14.")
    note("Skema 60/15/10/15 memiliki data kalibrasi paling sedikit: set terbesar (1,90) dan cakupan kelompok terburuk paling tidak stabil "
         "(SD 0,039). Skema 55/15/15/15 meninggalkan kelompok miskin muda pada 88,2%.")


# ============================================================================
# 5. KINERJA PREDIKSI
# ============================================================================
def hal_kinerja():
    judul("Kinerja Prediksi (RQ1)", "55 blok negara–seed, skema cross-conformal, seed 10–14.")
    c = st.columns(4)
    kpi(c[0], "Friedman χ²", "300,13", "p = 5,7 × 10⁻⁶¹")
    kpi(c[1], "Log-loss terbaik", "0,6686", "Ensemble PFNv2–ICLv2")
    kpi(c[2], "vs TabICLv2", "p = 0,276", "setara secara statistik")
    kpi(c[3], "vs LogReg", "−0,0089", "median selisih log-loss, p < 0,001")
    st.write("")
    a, b = st.columns(2)
    with a:
        d = MODEL_TAB.sort_values("Log-loss")
        fig = go.Figure(go.Bar(y=d["Model"], x=d["Log-loss"], orientation="h",
                               marker_color=[GOLD if m.startswith("Ensemble TabPFN") else NAVY for m in d["Model"]],
                               error_x=dict(type="data", array=d["SD log-loss"] / np.sqrt(55), color="#555"),
                               text=d["Log-loss"].round(4), textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0.6, 0.9], title="Log-loss (lebih kecil lebih baik; galat = SE atas 55 blok)")
        st.plotly_chart(tata_letak(fig, 400, title="Log-loss rata-rata"), use_container_width=True)
    with b:
        fig = go.Figure(go.Scatter(x=MODEL_TAB["Log-loss"], y=MODEL_TAB["Macro-F1"], mode="markers+text",
                                   text=MODEL_TAB["Model"].str.replace("Ensemble TabPFNv2–TabICLv2", "Ensemble"),
                                   textposition="top center", marker=dict(size=13, color=[GOLD if m.startswith("Ensemble TabPFN") else NAVY for m in MODEL_TAB["Model"]])))
        fig.update_layout(xaxis_title="Log-loss", yaxis_title="Macro-F1")
        st.plotly_chart(tata_letak(fig, 400, title="Log-loss vs Macro-F1"), use_container_width=True)
    note("Model pohon unggul pada macro-F1 (hingga 0,451) tetapi jauh lebih buruk pada log-loss: probabilitas mereka lebih tegas dan menghasilkan "
         "kesalahan yang terlalu percaya diri. Untuk conformal, kualitas seluruh vektor probabilitas lebih penting daripada label arg-max "
         "karena skor APS dibangun dari vektor tersebut.")
    t1, t2, t3 = st.tabs(["Tabel lengkap", "Nemenyi post-hoc", "Peringkat Friedman"])
    with t1:
        st.dataframe(MODEL_TAB.style.format({"Log-loss": "{:.4f}", "SD log-loss": "{:.4f}", "Peringkat Friedman": "{:.2f}",
                                             "Macro-F1": "{:.3f}", "Balanced acc.": "{:.3f}", "Akurasi": "{:.3f}",
                                             "Median selisih vs ensemble": "{:.5f}", "p Wilcoxon (satu sisi)": "{:.4f}"}, na_rep="–"),
                     hide_index=True, use_container_width=True)
        st.caption("Wilcoxon: uji satu sisi bahwa ensemble memiliki log-loss lebih rendah. Nilai < 0,001 ditampilkan sebagai 0,0005. "
                   "Median selisih XGBoost tidak tercatat pada keluaran notebook.")
    with t2:
        fig = go.Figure(go.Heatmap(z=NEMENYI, x=NEMENYI_URUT, y=NEMENYI_URUT, colorscale=[[0, NAVY], [.05, "#6C8EAD"], [1, "#F4F6F8"]],
                                   zmin=0, zmax=1, text=np.round(NEMENYI, 3), texttemplate="%{text}", colorbar=dict(title="p")))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(tata_letak(fig, 520, title="p-value Nemenyi (gelap = berbeda signifikan)"), use_container_width=True)
        st.caption("Ensemble tidak berbeda dari TabICLv2 (p = 0,998) dan TabPFNv2 (p = 0,741), tetapi berbeda dari LogReg (p = 0,003) dan tiga model pohon.")
    with t3:
        d = MODEL_TAB.sort_values("Peringkat Friedman")
        fig = go.Figure(go.Bar(x=d["Model"], y=d["Peringkat Friedman"], marker_color=NAVY, text=d["Peringkat Friedman"], textposition="outside"))
        fig.update_yaxes(title="Peringkat rata-rata (1 = terbaik)")
        st.plotly_chart(tata_letak(fig, 380), use_container_width=True)
    st.subheader("Pembacaan RQ1")
    st.write("Ensemble memberi probabilitas terbaik dan signifikan lebih baik daripada logistic regression dan pohon. Jawabannya bersyarat: "
             "ensemble setara dengan TabICLv2 tunggal, dan bobot menunjukkan TabICLv2 membawa sebagian besar informasi. Ensemble dipertahankan "
             "karena peringkatnya terbaik, tidak pernah lebih buruk dari komponennya, dan mengurangi ketergantungan pada satu model pra-latih. "
             "Selisih tipis TFM terhadap LogReg (± 0,014) konsisten dengan hubungan yang hampir aditif pada tujuh prediktor kategorikal.")


# ============================================================================
# 6. CAKUPAN & KEADILAN
# ============================================================================
def cp_ci(n, p, lvl=0.95):
    x = int(round(p * n))
    lo = stats.beta.ppf((1 - lvl) / 2, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(1 - (1 - lvl) / 2, x + 1, n - x) if x < n else 1.0
    return lo, hi


def hal_cakupan():
    judul("Cakupan & Keadilan (RQ2 dan RQ3)", "Cakupan tertimbang survei, ensemble + kalibrasi kondisional, target nominal 90%.")
    c = st.columns(4)
    kpi(c[0], "Cakupan keseluruhan", "91,2%", "9.805 prediksi uji")
    kpi(c[1], "Kelompok terendah", "90,3%", "perempuan miskin di desa")
    kpi(c[2], "Selisih maksimum", "2,6 poin", "antar-kelompok demografis")
    kpi(c[3], "Negara di bawah target", "Indonesia", "87,3%, p = 0,008")
    st.write("")
    a, b = st.columns([2, 1])
    jenis = a.multiselect("Jenis kelompok", ["Total", "Kelompok tunggal", "Irisan", "Negara"], default=["Total", "Kelompok tunggal", "Irisan", "Negara"])
    mode = b.radio("Tampilan", ["Tertimbang", "Tak-tertimbang + CI 95%"], horizontal=True)
    d = COV[COV["Jenis"].isin(jenis)].copy()
    if d.empty:
        st.info("Pilih minimal satu jenis kelompok.")
        return
    d = d.sort_values("Cakupan tertimbang" if mode == "Tertimbang" else "Cakupan tak-tertimbang")
    sig = d["p-value"] < 0.05
    fig = go.Figure()
    if mode == "Tertimbang":
        xv = d["Cakupan tertimbang"] * 100
        fig.add_trace(go.Scatter(x=xv, y=d["Kelompok"], mode="markers", marker=dict(size=11, color=np.where(d["Cakupan tertimbang"] < .9, AMBER, TEAL)),
                                 customdata=np.c_[d["n"], d["Cakupan tak-tertimbang"] * 100, d["p-value"]],
                                 hovertemplate="%{y}<br>Tertimbang: %{x:.1f}%<br>n=%{customdata[0]}<br>Tak-tertimbang: %{customdata[1]:.1f}%<br>p=%{customdata[2]:.4f}<extra></extra>"))
    else:
        ci = [cp_ci(n, p) for n, p in zip(d["n"], d["Cakupan tak-tertimbang"])]
        xv = d["Cakupan tak-tertimbang"] * 100
        fig.add_trace(go.Scatter(x=xv, y=d["Kelompok"], mode="markers",
                                 marker=dict(size=11, color=np.where(sig, RED, TEAL)),
                                 error_x=dict(type="data", symmetric=False, array=[(h - p) * 100 for (l, h), p in zip(ci, d["Cakupan tak-tertimbang"])],
                                              arrayminus=[(p - l) * 100 for (l, h), p in zip(ci, d["Cakupan tak-tertimbang"])], color="#8895A3"),
                                 customdata=np.c_[d["n"], d["p-value"]],
                                 hovertemplate="%{y}<br>%{x:.1f}% (n=%{customdata[0]})<br>p=%{customdata[1]:.4f}<extra></extra>"))
    fig.add_vline(x=90, line_dash="dash", line_color=NAVY, annotation_text="target 90%")
    fig.update_xaxes(title="Cakupan (%)", range=[84, 98])
    st.plotly_chart(tata_letak(fig, max(380, 22 * len(d) + 120), title="Cakupan per kelompok (merah/oranye = di bawah target)"), use_container_width=True)
    st.dataframe(d[["Kelompok", "Jenis", "n", "Cakupan tertimbang", "Cakupan tak-tertimbang", "p-value"]].style.format(
        {"n": "{:,.0f}", "Cakupan tertimbang": "{:.3f}", "Cakupan tak-tertimbang": "{:.4f}", "p-value": "{:.4f}"}),
        hide_index=True, use_container_width=True)
    st.caption("Uji binomial eksak satu sisi H₀: π ≥ 0,90 memakai hitungan tak-tertimbang; cakupan yang dilaporkan di atas berbobot "
               "survei. Uji berbasis desain (klaster dan stratifikasi) lebih tepat dan tercatat sebagai keterbatasan.")

    t1, t2, t3 = st.tabs(["Sumber probabilitas", "Mengapa Indonesia di bawah target", "Uji kekuatan binomial"])
    with t1:
        d2 = pd.DataFrame({"Ukuran": ["Cakupan keseluruhan", "Kelompok terburuk (perempuan miskin di desa)", "Negara terburuk", "Ukuran set rata-rata"],
                           "Ensemble TabPFNv2–TabICLv2": [.912, .903, "KHM 0,884 (IDN 0,886)", 1.82],
                           "LogReg": [.909, .894, "IDN 0,861", 1.86]})
        st.dataframe(d2, hide_index=True, use_container_width=True)
        note("Dengan kalibrasi yang sama, probabilitas yang lebih baik menghasilkan cakupan yang lebih seragam dan set yang lebih kecil.")
    with t2:
        st.markdown("""
- **Jaminan cross-conformal** secara teoretis hanya 1 − 2α pada kasus terburuk.
- **Jaminan kondisional** berlaku untuk kelompok yang linear dalam Φ. Dummy negara menggeser ambang per negara, tetapi interaksi kelompok
  dibagi bersama oleh semua negara, sehingga negara dengan distribusi gabungan yang khas masih bisa kurang tercakup.
- **Indonesia** hampir seluruhnya jatuh ke kategori Verifikasi (99,1%), artinya skornya menumpuk di dekat ambang, tempat galat kalibrasi kecil berdampak besar.
- Interaksi kelompok khusus per negara akan melipattigakan dimensi Φ dan, lewat τ = 1 − α + d/n, memperbesar set.
""")
    with t3:
        n = st.slider("Ukuran uji n", 100, 3000, 805, 25)
        cov_nyata = st.slider("Cakupan sebenarnya (%)", 84.0, 92.0, 87.3, 0.1) / 100
        x = int(round(cov_nyata * n))
        pval = stats.binom.cdf(x, n, 0.90)
        lo, hi = cp_ci(n, cov_nyata)
        m = st.columns(3)
        kpi(m[0], "p-value (H₀: π ≥ 0,90)", f"{pval:.4f}", "binomial eksak satu sisi")
        kpi(m[1], "CI 95% Clopper–Pearson", f"{lo*100:.1f}–{hi*100:.1f}%", f"x = {x} dari {n}")
        kpi(m[2], "Keputusan (α = 0,05)", "Undercoverage" if pval < .05 else "Tidak signifikan", "")
        st.caption("Nilai awal (n = 805, 87,3%) mereproduksi uji Indonesia pada paper.")


# ============================================================================
# 7. TRIASE
# ============================================================================
def hal_triase():
    judul("Triase Kebijakan", "Himpunan prediksi diterjemahkan menjadi tindakan operasional.")
    st.dataframe(pd.DataFrame({
        "Himpunan prediksi": ["{Tanpa rekening}", "{Rekening pasif} atau {Digital aktif}", "Berisi ≥ 2 kelas"],
        "Kategori": ["Prioritas", "Terlayani", "Verifikasi"],
        "Tindakan": ["Sasaran utama program pembukaan rekening", "Bukan prioritas program", "Verifikasi lapangan atau data tambahan sebelum keputusan"]}),
        hide_index=True, use_container_width=True)
    c = st.columns(3)
    for col, k in zip(c, ["Prioritas", "Verifikasi", "Terlayani"]):
        kpi(col, f"Benar-benar tanpa rekening di kategori {k}", f"{TRIASE_VALID[k]:.1f}%", "validasi aturan triase")
    st.write("")
    pilih = st.multiselect("Negara", list(TRIASE.index), default=list(TRIASE.index), format_func=lambda c: NEGARA_NAMA[c])
    if not pilih:
        st.info("Pilih minimal satu negara.")
        return
    urut = st.radio("Urutkan menurut", ["Prioritas", "Verifikasi", "Terlayani"], horizontal=True, index=1)
    d = TRIASE.loc[pilih].sort_values(urut)
    fig = go.Figure()
    for k in ["Prioritas", "Verifikasi", "Terlayani"]:
        fig.add_bar(y=[NEGARA_NAMA[i] for i in d.index], x=d[k], name=k, orientation="h", marker_color=WARNA_KAT[k],
                    text=d[k].round(1).astype(str) + "%", textposition="inside")
    fig.update_layout(barmode="stack", xaxis_title="% responden (tertimbang)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(tata_letak(fig, max(360, 38 * len(d) + 120), title="Distribusi kategori triase per negara"), use_container_width=True)
    a, b = st.columns(2)
    a.markdown("**Pola.** Verifikasi dominan di sebagian besar negara (Indonesia 99,1%, Bangladesh 90,9%, India 89,7%). Prioritas terbanyak di "
               "Kamboja (20,0%), Nigeria (9,9%), dan Bangladesh (7,9%). Terlayani dominan di Kenya (82,7%), Brasil (52,7%), dan Thailand (48,3%).")
    b.markdown("**Cara membaca Verifikasi.** Dengan tujuh variabel demografi dan konektivitas, banyak orang berstatus berbeda memiliki profil hampir "
               "identik, sehingga model tidak dapat memisahkannya pada tingkat 90%. Untuk Indonesia, profil berbasis survei perlu digabung dengan "
               "data administratif atau transaksi sebelum penargetan individual.")


# ============================================================================
# 8. KALKULATOR
# ============================================================================
def hal_kalkulator():
    judul("Kalkulator Profil Responden", "Masukkan karakteristik, lihat probabilitas, himpunan prediksi, dan kategori triase.")
    if DF_KALK is None:
        note("Kalkulator membaca <code>kalkulator_prediksi.csv</code> (18.480 baris, keluaran Tahap 16). "
             "Letakkan file di folder <code>dashboard_data</code> atau unggah ZIP keluaran notebook lewat sidebar.", "warn")
        return
    k = DF_KALK
    c = st.columns(4)
    negara = c[0].selectbox("Negara", sorted(k["negara"].unique()), index=sorted(k["negara"].unique()).index("IDN") if "IDN" in set(k["negara"]) else 0,
                            format_func=lambda x: NEGARA_NAMA.get(x, x))
    gender = c[1].selectbox("Gender", [1, 0], format_func=lambda v: "Perempuan" if v == 1 else "Laki-laki")
    usia_in = c[2].slider("Usia", 15, 80, 30)
    pend = c[3].selectbox("Pendidikan", [1, 2, 3], index=1, format_func=lambda v: {1: "Dasar", 2: "Menengah", 3: "Tinggi"}[v])
    c = st.columns(4)
    inc = c[0].selectbox("Kuintil pendapatan", [1, 2, 3, 4, 5], index=1, format_func=lambda v: f"{v}" + (" (termiskin)" if v == 1 else " (terkaya)" if v == 5 else ""))
    kerja = c[1].selectbox("Status kerja", [1, 0], format_func=lambda v: "Bekerja" if v == 1 else "Tidak bekerja")
    kota = c[2].selectbox("Tempat tinggal", [1, 0], format_func=lambda v: "Kota" if v == 1 else "Desa")
    inet = c[3].selectbox("Penggunaan internet", [1, 0], format_func=lambda v: "Memakai internet" if v == 1 else "Tidak memakai")
    grid_usia = np.sort(k["usia"].unique())
    usia_g = grid_usia[np.abs(grid_usia - usia_in).argmin()]
    q = k[(k["negara"] == negara) & (k["female"] == gender) & (k["usia"] == usia_g) & (k["pendidikan"] == pend) &
          (k["pendapatan"] == inc) & (k["kerja"] == kerja) & (k["kota"] == kota) & (k["internet"] == inet)]
    if q.empty:
        st.warning("Kombinasi tidak ditemukan pada tabel kalkulator.")
        return
    r = q.iloc[0]
    pcols = [c_ for c_ in k.columns if c_.startswith("p_")][:3]
    p = np.array([r[c_] for c_ in pcols])
    st.caption(f"Usia dipetakan ke titik grid terdekat: {int(usia_g)} tahun. Skor APS pada kalkulator deterministik (U = 0,5); "
               "ambang dari data kalibrasi seed pertama.")
    a, b = st.columns([3, 2])
    fig = go.Figure(go.Bar(x=p * 100, y=NAMA_KELAS, orientation="h", marker_color=[WARNA_KELAS[n] for n in NAMA_KELAS],
                           text=[f"{v*100:.1f}%" for v in p], textposition="outside"))
    fig.update_xaxes(range=[0, 105], title="Probabilitas ensemble (%)")
    fig.update_yaxes(autorange="reversed")
    a.plotly_chart(tata_letak(fig, 300, title="Probabilitas tiap status"), use_container_width=True)
    kat = r["kategori"]
    b.markdown(f"**Himpunan prediksi:** {r['himpunan']}  \n**Ukuran set:** {int(r['ukuran'])}  \n**Ambang q̂:** {r['ambang_q']:.3f}  \n"
               f"**Kategori:** <span class='tag' style='background:{WARNA_KAT.get(kat, NAVY)}'>{kat}</span>", unsafe_allow_html=True)
    tindakan = {"Prioritas": "Model yakin responden belum punya rekening: sasaran program pembukaan rekening.",
                "Verifikasi": "Informasi tidak cukup untuk memisahkan status pada tingkat 90%: lakukan verifikasi atau tambahkan data.",
                "Terlayani": "Model yakin responden sudah punya rekening: bukan prioritas program."}
    b.info(tindakan.get(kat, ""))
    # Simulasi cepat: bagaimana kategori berubah bila fitur diubah
    st.subheader("Sensitivitas: ubah satu karakteristik")
    fitur = st.selectbox("Fitur yang dibandingkan", ["internet", "pendidikan", "pendapatan", "kota", "kerja", "female"],
                         format_func=lambda f: FITUR_LABEL.get(f, f))
    base = dict(negara=negara, female=gender, usia=usia_g, pendidikan=pend, pendapatan=inc, kerja=kerja, kota=kota, internet=inet)
    base.pop(fitur if fitur != "female" else "female", None)
    mask = np.ones(len(k), bool)
    for kk, vv in base.items():
        mask &= (k[kk] == vv).values
    s = k[mask].sort_values(fitur)
    s = s.assign(P_tanpa=s[pcols[0]] * 100)
    fig = go.Figure(go.Bar(x=s[fitur].astype(str), y=s["P_tanpa"], marker_color=[WARNA_KAT.get(c_, NAVY) for c_ in s["kategori"]],
                           text=s["kategori"], textposition="outside"))
    fig.update_layout(xaxis_title=FITUR_LABEL.get(fitur, fitur), yaxis_title="P(Tanpa rekening) %")
    st.plotly_chart(tata_letak(fig, 320, title="P(Tanpa rekening) dan kategori, fitur lain tetap"), use_container_width=True)


# ============================================================================
# 9. SHAPLEY
# ============================================================================
def hal_shapley():
    judul("Penjelasan Shapley: Indonesia (RQ4)", "Nilai Shapley dan interaksi Shapley eksak untuk P(Tanpa rekening), 40 responden uji Indonesia.")
    c = st.columns(3)
    kpi(c[0], "Fitur dominan", "Internet", "rata-rata |φ| ≈ 0,100")
    kpi(c[1], "Interaksi terkuat", "Pendidikan × Internet", "SII rata-rata −0,0119 (substitutif)")
    kpi(c[2], "Efisiensi", "Residual 0", "Σφ = f(x) − v(∅)")
    st.write("")
    a, b = st.columns(2)
    with a:
        if DF_SHAP is not None:
            sc = [c_ for c_ in DF_SHAP.columns if c_.startswith("shap_")]
            imp = DF_SHAP[sc].abs().mean()
            imp.index = [FITUR_LABEL.get(i.replace("shap_", ""), i) for i in imp.index]
            imp = imp.sort_values()
            sumber = "dari shapley_per_responden.csv"
        else:
            imp, sumber = SHAP_IMP.sort_values(), "tertanam dari hasil running"
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=NAVY, text=imp.round(3), textposition="outside"))
        fig.update_xaxes(title="Rata-rata |Shapley| pada P(Tanpa rekening)", range=[0, imp.max() * 1.25])
        st.plotly_chart(tata_letak(fig, 380, title="Pentingnya fitur global"), use_container_width=True)
        st.caption(f"Sumber: {sumber}.")
    with b:
        fig = go.Figure()
        d = SHAP_INT.sort_values("Rata-rata SII")
        fig.add_bar(y=d["Pasangan fitur"], x=d["Rata-rata SII"], orientation="h", name="Rata-rata SII",
                    marker_color=[RED if v < 0 else TEAL for v in d["Rata-rata SII"]])
        fig.add_vline(x=0, line_color="#333")
        fig.update_xaxes(title="Rata-rata Shapley interaction index (negatif = substitutif)")
        st.plotly_chart(tata_letak(fig, 380, title="Interaksi pasangan fitur terkuat"), use_container_width=True)
    if DF_SII is not None and {"fitur_1", "fitur_2", "rata2_SII"}.issubset(DF_SII.columns):
        st.subheader("Peta panas seluruh pasangan fitur")
        fs = sorted(set(DF_SII["fitur_1"]) | set(DF_SII["fitur_2"]))
        m = pd.DataFrame(0.0, index=fs, columns=fs)
        for _, r in DF_SII.iterrows():
            m.loc[r["fitur_1"], r["fitur_2"]] = m.loc[r["fitur_2"], r["fitur_1"]] = r["rata2_SII"]
        lab = [FITUR_LABEL.get(f, f) for f in fs]
        fig = go.Figure(go.Heatmap(z=m.values, x=lab, y=lab, colorscale="RdBu", zmid=0, text=np.round(m.values, 4), texttemplate="%{text}"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(tata_letak(fig, 460, title="Rata-rata SII antar fitur"), use_container_width=True)
    st.dataframe(SHAP_INT.style.format({"Rata-rata |SII|": "{:.4f}", "Rata-rata SII": "{:+.4f}"}), hide_index=True, use_container_width=True)
    note("Interaksi pendidikan × internet bernilai negatif: keduanya sebagian membawa informasi yang sama (orang berpendidikan tinggi umumnya "
         "memakai internet), sehingga mengetahui salah satunya mengurangi kontribusi tambahan yang lain. Semua interaksi kecil dibanding efek utama, "
         "yang menjelaskan mengapa LogReg yang aditif hanya sedikit di bawah TFM.")

    st.subheader("Penjelasan individual (grafik air terjun)")
    if DF_SHAP is not None:
        sc = [c_ for c_ in DF_SHAP.columns if c_.startswith("shap_")]
        urut = DF_SHAP["p_tanpa_rekening"].sort_values(ascending=False).index
        idx = st.selectbox("Responden (diurutkan dari P(Tanpa rekening) tertinggi)", list(urut),
                           format_func=lambda i: f"Responden {i}: P = {DF_SHAP.loc[i, 'p_tanpa_rekening']:.2f}")
        r = DF_SHAP.loc[idx]
        kontrib = {f"{FITUR_LABEL.get(c_.replace('shap_', ''), c_)} = {r['nilai_' + c_.replace('shap_', '')]:g}": r[c_] for c_ in sc}
        basis, pred = float(r["basis"]), float(r["p_tanpa_rekening"])
    else:
        kontrib, basis, pred = SHAP_CONTOH["kontribusi"], SHAP_CONTOH["basis"], SHAP_CONTOH["pred"]
        st.caption("Contoh dari hasil running (responden dengan P tertinggi). Unggah shapley_per_responden.csv untuk menelusuri responden lain.")
    ks = dict(sorted(kontrib.items(), key=lambda kv: -abs(kv[1])))
    fig = go.Figure(go.Waterfall(orientation="v", measure=["absolute"] + ["relative"] * len(ks) + ["total"],
                                 x=["Nilai dasar"] + list(ks.keys()) + ["Prediksi"], y=[basis] + list(ks.values()) + [pred],
                                 increasing=dict(marker_color=RED), decreasing=dict(marker_color=TEAL), totals=dict(marker_color=NAVY),
                                 connector=dict(line=dict(color="#999"))))
    fig.update_yaxes(title="P(Tanpa rekening)", range=[0, 1])
    st.plotly_chart(tata_letak(fig, 400, title=f"Dari nilai dasar {basis:.2f} ke prediksi {pred:.2f}"), use_container_width=True)
    st.caption("Merah menaikkan probabilitas tanpa rekening, hijau menurunkannya.")


# ============================================================================
# 10. KESIMPULAN
# ============================================================================
def hal_kesimpulan():
    judul("Kesimpulan, Implikasi, dan Keterbatasan")
    st.subheader("Jawaban pertanyaan penelitian")
    st.dataframe(pd.DataFrame({
        "RQ": ["RQ1", "RQ2", "RQ3", "RQ4"],
        "Temuan": [
            "Ensemble terbaik pada log-loss (0,6686) dan signifikan lebih baik dari TabPFNv2, LogReg, dan model pohon; setara dengan TabICLv2 tunggal (p = 0,276).",
            "Seluruh 12 kelompok demografis ≥ 90% (terendah 90,3%, perempuan miskin di desa); tidak ada undercoverage signifikan; selisih maksimum 2,6 poin.",
            "Hasil bergantung pada skema pembagian data (Friedman signifikan); cross-conformal dipilih. Cakupan terjaga di 10 dari 11 negara; Indonesia 87,3% (p = 0,008).",
            "Internet dan pendidikan adalah penentu utama P(Tanpa rekening) di Indonesia, dengan interaksi negatif (efek tumpang tindih)."]}),
        hide_index=True, use_container_width=True)
    st.subheader("Implikasi kebijakan")
    st.markdown("""
- Prediksi **Prioritas** dapat dipakai langsung untuk penargetan (84,8% benar-benar tanpa rekening).
- Besarnya porsi **Verifikasi** di Indonesia menunjukkan keterbatasan informasi demografi; gabungkan dengan data administratif atau transaksional.
- Program perluasan akses internet dan program berbasis pendidikan cenderung menjangkau orang yang sama.
""")
    st.subheader("Keterbatasan dan arah lanjutan")
    st.markdown("""
1. Cakupan Indonesia signifikan di bawah target; kalibrasi khusus negara atau interaksi kelompok per negara dapat dicoba dengan memperhatikan kenaikan ukuran set.
2. Cross-conformal memiliki batas bawah teoretis 1 − 2α; kesimpulan bertumpu pada cakupan empiris.
3. Uji binomial memakai hitungan tak-tertimbang, sedangkan cakupan dilaporkan tertimbang; uji berbasis desain (klaster, stratifikasi) lebih ketat.
4. Metrik akurasi dan pemilihan bobot ensemble tak-tertimbang.
5. Hanya tujuh prediktor; kepemilikan ponsel, jarak ke akses keuangan, dan literasi keuangan kemungkinan mengurangi porsi Verifikasi.
6. Shapley dihitung untuk 40 responden dan satu negara; perlu diperluas ke seluruh negara.
""")
    st.subheader("Rujukan data")
    st.caption("Klapper, L., Singer, D., Starita, L., & Norris, A. (2025). The Global Findex Database 2025: Connectivity and Financial Inclusion in the "
               "Digital Economy. World Bank. Microdata Library, katalog 7860.")


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
{"1. Ringkasan": hal_ringkasan, "2. Eksplorasi Data": hal_eksplorasi, "3. Metodologi": hal_metodologi,
 "4. Pemilihan Skema Kalibrasi": hal_skema, "5. Kinerja Prediksi": hal_kinerja, "6. Cakupan & Keadilan": hal_cakupan,
 "7. Triase Kebijakan": hal_triase, "8. Kalkulator Profil": hal_kalkulator,
 "9. Penjelasan Shapley (Indonesia)": hal_shapley, "10. Kesimpulan": hal_kesimpulan}[halaman]()
