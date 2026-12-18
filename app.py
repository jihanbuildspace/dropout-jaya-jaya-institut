from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
NAVY, RED, AMBER, GREEN = "#1a3a5c", "#c0392b", "#d68910", "#1e8449"

st.set_page_config(page_title="Deteksi Dini Dropout - Jaya Jaya Institut", page_icon="🎓", layout="wide")

st.markdown(
    f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1150px;}}
h1, h2, h3 {{color: {NAVY};}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, #2f5f8f 100%); color: white; padding: 1.4rem 1.8rem;
        border-radius: 14px; margin-bottom: 1.2rem;}}
.hero h1 {{color: white; margin: 0; font-size: 1.7rem;}}
.hero p {{margin: .3rem 0 0 0; opacity: .9;}}
.result {{border-radius: 14px; padding: 1.2rem 1.6rem; color: white; text-align: center;}}
.result .score {{font-size: 3rem; font-weight: 800; line-height: 1.1;}}
.result .level {{font-size: 1.15rem; font-weight: 600; letter-spacing: .5px;}}
.bar-row {{display: flex; align-items: center; margin: .28rem 0; font-size: .92rem;}}
.bar-label {{width: 54%; padding-right: .6rem;}}
.bar-track {{flex: 1; background: #eef2f6; border-radius: 6px; height: 14px; position: relative;}}
.bar-fill {{height: 14px; border-radius: 6px;}}
.chip {{display:inline-block; padding: .15rem .6rem; border-radius: 999px; background:#eef2f6; color:{NAVY}; font-size:.8rem; margin-right:.3rem;}}
div[data-testid="stMetricValue"] {{color: {NAVY};}}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    # mendukung struktur folder (model/...) maupun berkas diletakkan langsung di root repo
    path = next(p for p in (BASE / "model" / "dropout_model.joblib", BASE / "dropout_model.joblib") if p.exists())
    return joblib.load(path)


art = load_model()
pipe, FEATURES, CAT, NUM = art["pipeline"], art["features"], art["cat"], art["num"]
THR, LOW = art["threshold"], art["low_cut"]
RANGES = art["ranges"]

LABEL = {
    "Course": "Program studi", "Application_mode": "Jalur masuk", "Marital_status": "Status pernikahan",
    "Age_at_enrollment": "Usia saat mendaftar", "Gender": "Jenis kelamin", "Scholarship_holder": "Beasiswa",
    "Debtor": "Memiliki utang", "Tuition_fees_up_to_date": "Biaya kuliah", "Admission_grade": "Nilai masuk",
    "Previous_qualification_grade": "Nilai kualifikasi sebelumnya", "Daytime_evening_attendance": "Waktu kuliah",
    "Displaced": "Mahasiswa pindahan/terlantar", "Application_order": "Urutan pilihan program",
    "Curricular_units_1st_sem_enrolled": "MK diambil semester 1", "Curricular_units_1st_sem_approved": "MK lulus semester 1",
    "Curricular_units_1st_sem_grade": "Nilai rata-rata semester 1", "Curricular_units_2nd_sem_enrolled": "MK diambil semester 2",
    "Curricular_units_2nd_sem_approved": "MK lulus semester 2", "Curricular_units_2nd_sem_grade": "Nilai rata-rata semester 2",
}


def level_of(s):
    return "Tinggi" if s >= THR else ("Sedang" if s >= LOW else "Rendah")


COLOR = {"Tinggi": RED, "Sedang": AMBER, "Rendah": GREEN}
ADVICE = {
    "Tinggi": "Prioritaskan bimbingan: jadwalkan pertemuan dengan dosen wali, cek tunggakan biaya, dan tawarkan program remedial atau beasiswa.",
    "Sedang": "Pantau secara berkala: ajak konsultasi akademik dan cek perkembangan hasil ujian berikutnya.",
    "Rendah": "Risiko rendah: tidak perlu intervensi khusus, lanjutkan pemantauan rutin.",
}


def contributions(row: pd.DataFrame) -> pd.Series:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    xt = prep.transform(row[FEATURES])[0]
    names = prep.get_feature_names_out()
    contrib = xt * model.coef_[0]
    out = {}
    for n, v in zip(names, contrib):
        name = n.split("__", 1)[1]
        for c in CAT:
            if name.startswith(c + "_"):
                name = c
        out[name] = out.get(name, 0.0) + v
    return pd.Series(out).sort_values()


def bars(series: pd.Series, positive: bool):
    top = series[series > 0].sort_values(ascending=False).head(5) if positive else series[series < 0].sort_values().head(4)
    if top.empty:
        st.caption("Tidak ada.")
        return
    mx = top.abs().max()
    color = RED if positive else GREEN
    html = ""
    for k, v in top.items():
        html += (f'<div class="bar-row"><div class="bar-label">{LABEL.get(k, k)}</div><div class="bar-track">'
                 f'<div class="bar-fill" style="width:{abs(v) / mx * 100:.0f}%;background:{color}"></div></div></div>')
    st.markdown(html, unsafe_allow_html=True)


st.markdown(
    '<div class="hero"><h1>🎓 Deteksi Dini Dropout Mahasiswa</h1>'
    "<p>Prototype sistem machine learning untuk Jaya Jaya Institut. Masukkan data mahasiswa, sistem menghitung skor risiko dropout "
    "dan menunjukkan faktor yang paling berpengaruh.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Tentang model")
    st.write("Logistic Regression, dilatih pada mahasiswa yang sudah lulus atau dropout (3.630 data).")
    m = art["metrics"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    c2.metric("Recall dropout", f"{m['Recall dropout']:.2f}")
    c1.metric("Precision", f"{m['Precision dropout']:.2f}")
    c2.metric("F1 dropout", f"{m['F1 dropout']:.2f}")
    st.caption(f"Tingkat risiko: Rendah di bawah {LOW:.2f}, Sedang {LOW:.2f} sampai di bawah {THR:.2f}, Tinggi {THR:.2f} atau lebih.")
    st.info("Skor adalah alat bantu prioritas bimbingan, bukan penentu keputusan. Hasil adalah asosiasi dari data historis.")

tab1, tab2 = st.tabs(["Prediksi satu mahasiswa", "Prediksi banyak mahasiswa (CSV)"])

# ------------------------------------------------------------------ tab 1
PRESETS = {
    "Contoh risiko tinggi": dict(Gender="Laki-laki", Age_at_enrollment=23, Marital_status=1, Displaced=0, Course=9147, Application_mode=17,
                                 Application_order=2, Daytime_evening_attendance="Pagi", Admission_grade=112.0, Previous_qualification_grade=120.0,
                                 Tuition_fees_up_to_date="Lunas", Debtor="Tidak", Scholarship_holder="Bukan penerima",
                                 s1e=6, s1a=4, s1g=11.0, s2e=6, s2a=4, s2g=10.5),
    "Contoh risiko rendah": dict(Gender="Perempuan", Age_at_enrollment=19, Marital_status=1, Displaced=1, Course=9500, Application_mode=1,
                                 Application_order=1, Daytime_evening_attendance="Pagi", Admission_grade=140.0, Previous_qualification_grade=140.0,
                                 Tuition_fees_up_to_date="Lunas", Debtor="Tidak", Scholarship_holder="Penerima",
                                 s1e=6, s1a=6, s1g=14.0, s2e=6, s2a=6, s2g=14.0),
}


def default_state():
    r = RANGES
    return dict(Gender="Perempuan", Age_at_enrollment=int(r["Age_at_enrollment"][2]), Marital_status=1, Displaced=1, Course=9500,
                Application_mode=1, Application_order=int(r["Application_order"][2]), Daytime_evening_attendance="Pagi",
                Admission_grade=round(r["Admission_grade"][2], 1), Previous_qualification_grade=round(r["Previous_qualification_grade"][2], 1),
                Tuition_fees_up_to_date="Lunas", Debtor="Tidak", Scholarship_holder="Bukan penerima",
                s1e=6, s1a=5, s1g=12.0, s2e=6, s2a=5, s2g=12.0)


if "form" not in st.session_state:
    st.session_state.form = default_state()


def load_preset(name):
    st.session_state.form = dict(PRESETS[name])


with tab1:
    pc1, pc2, pc3 = st.columns([1, 1, 2])
    pc1.button("Muat contoh risiko tinggi", on_click=load_preset, args=("Contoh risiko tinggi",), width="stretch")
    pc2.button("Muat contoh risiko rendah", on_click=load_preset, args=("Contoh risiko rendah",), width="stretch")
    f = st.session_state.form
    ver = hash(tuple(sorted((k, str(v)) for k, v in f.items())))

    with st.form("form_mhs"):
        a, b, c = st.columns(3)
        with a:
            st.subheader("Profil")
            gender = st.selectbox("Jenis kelamin", ["Perempuan", "Laki-laki"], index=["Perempuan", "Laki-laki"].index(f["Gender"]), key=f"g{ver}")
            age = st.number_input("Usia saat mendaftar", 16, 80, int(f["Age_at_enrollment"]), key=f"a{ver}")
            mar_ids = list(art["marital_names"].keys())
            marital = st.selectbox("Status pernikahan", mar_ids, index=mar_ids.index(f["Marital_status"]),
                                   format_func=lambda k: art["marital_names"][k], key=f"m{ver}")
            displaced = st.selectbox("Mahasiswa pindahan/terlantar", ["Ya", "Tidak"], index=0 if f["Displaced"] == 1 else 1, key=f"d{ver}")
        with b:
            st.subheader("Pendaftaran")
            cids = sorted(art["course_names"].keys(), key=lambda k: art["course_names"][k])
            course = st.selectbox("Program studi", cids, index=cids.index(f["Course"]),
                                  format_func=lambda k: art["course_names"][k], key=f"c{ver}")
            aids = list(art["appmode_names"].keys())
            appmode = st.selectbox("Jalur masuk", aids, index=aids.index(f["Application_mode"]),
                                   format_func=lambda k: art["appmode_names"][k], key=f"am{ver}")
            order = st.number_input("Urutan pilihan program (0 = pilihan pertama)", 0, 9, int(f["Application_order"]), key=f"o{ver}")
            attend = st.selectbox("Waktu kuliah", ["Pagi", "Malam"], index=["Pagi", "Malam"].index(f["Daytime_evening_attendance"]), key=f"at{ver}")
            adm = st.number_input("Nilai masuk (0-200)", 0.0, 200.0, float(f["Admission_grade"]), step=0.5, key=f"ad{ver}")
            prev = st.number_input("Nilai kualifikasi sebelumnya (0-200)", 0.0, 200.0, float(f["Previous_qualification_grade"]), step=0.5, key=f"p{ver}")
        with c:
            st.subheader("Keuangan")
            fee = st.selectbox("Biaya kuliah", ["Lunas", "Menunggak"], index=["Lunas", "Menunggak"].index(f["Tuition_fees_up_to_date"]), key=f"f{ver}")
            debt = st.selectbox("Memiliki utang", ["Tidak", "Ya"], index=["Tidak", "Ya"].index(f["Debtor"]), key=f"de{ver}")
            sch = st.selectbox("Beasiswa", ["Bukan penerima", "Penerima"], index=["Bukan penerima", "Penerima"].index(f["Scholarship_holder"]), key=f"s{ver}")

        st.subheader("Performa akademik")
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**Semester 1**")
            s1e = st.number_input("Mata kuliah diambil", 0, 40, int(f["s1e"]), key=f"s1e{ver}")
            s1a = st.number_input("Mata kuliah lulus", 0, 40, int(f["s1a"]), key=f"s1a{ver}")
            s1g = st.number_input("Nilai rata-rata (0-20)", 0.0, 20.0, float(f["s1g"]), step=0.1, key=f"s1g{ver}")
        with s2:
            st.markdown("**Semester 2**")
            s2e = st.number_input("Mata kuliah diambil ", 0, 40, int(f["s2e"]), key=f"s2e{ver}")
            s2a = st.number_input("Mata kuliah lulus ", 0, 40, int(f["s2a"]), key=f"s2a{ver}")
            s2g = st.number_input("Nilai rata-rata (0-20) ", 0.0, 20.0, float(f["s2g"]), step=0.1, key=f"s2g{ver}")
        go = st.form_submit_button("Hitung risiko dropout", type="primary", width="stretch")

    if go:
        if s1a > s1e or s2a > s2e:
            st.warning("Jumlah mata kuliah lulus lebih besar dari yang diambil. Periksa kembali isian Anda.")
        row = pd.DataFrame([{
            "Course": course, "Application_mode": appmode, "Marital_status": marital, "Age_at_enrollment": age,
            "Gender": 1 if gender == "Laki-laki" else 0, "Scholarship_holder": 1 if sch == "Penerima" else 0,
            "Debtor": 1 if debt == "Ya" else 0, "Tuition_fees_up_to_date": 1 if fee == "Lunas" else 0,
            "Admission_grade": adm, "Previous_qualification_grade": prev,
            "Daytime_evening_attendance": 1 if attend == "Pagi" else 0, "Displaced": 1 if displaced == "Ya" else 0,
            "Application_order": order, "Curricular_units_1st_sem_enrolled": s1e, "Curricular_units_1st_sem_approved": s1a,
            "Curricular_units_1st_sem_grade": s1g, "Curricular_units_2nd_sem_enrolled": s2e,
            "Curricular_units_2nd_sem_approved": s2a, "Curricular_units_2nd_sem_grade": s2g,
        }])
        score = float(pipe.predict_proba(row[FEATURES])[0, 1])
        lvl = level_of(score)
        left, right = st.columns([1, 2])
        with left:
            st.markdown(
                f'<div class="result" style="background:{COLOR[lvl]}"><div class="level">RISIKO {lvl.upper()}</div>'
                f'<div class="score">{score:.0%}</div><div>skor risiko dropout</div></div>',
                unsafe_allow_html=True,
            )
            st.progress(min(score, 1.0))
            st.write(ADVICE[lvl])
        with right:
            contrib = contributions(row)
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Faktor yang menaikkan risiko**")
                bars(contrib, True)
            with g2:
                st.markdown("**Faktor yang menurunkan risiko**")
                bars(contrib, False)
            st.caption("Panjang batang menunjukkan besar pengaruh relatif faktor tersebut terhadap skor mahasiswa ini.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write("Unggah berkas CSV dengan kolom fitur yang sama seperti berkas contoh. Sistem menghitung skor dan tingkat risiko setiap mahasiswa.")
    sample_path = next((p for p in (BASE / "data" / "contoh_input_batch.csv", BASE / "contoh_input_batch.csv") if p.exists()),
                       BASE / "data" / "contoh_input_batch.csv")
    cA, cB = st.columns([1, 3])
    if sample_path.exists():
        cA.download_button("Unduh contoh CSV", sample_path.read_bytes(), "contoh_input_batch.csv", "text/csv")
    up = st.file_uploader("Berkas CSV (pemisah koma atau titik koma)", type="csv")
    use_sample = sample_path.exists() and st.checkbox("Pakai berkas contoh (30 mahasiswa)")
    data = None
    if up is not None:
        data = pd.read_csv(up, sep=None, engine="python")
    elif use_sample:
        data = pd.read_csv(sample_path)
    if data is not None:
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Kolom berikut belum ada di berkas: " + ", ".join(missing))
        else:
            res = data.copy()
            res["RiskScore"] = pipe.predict_proba(res[FEATURES])[:, 1].round(4)
            res["RiskLevel"] = [level_of(s) for s in res["RiskScore"]]
            res = res.sort_values("RiskScore", ascending=False)
            counts = res["RiskLevel"].value_counts()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total mahasiswa", len(res))
            k2.metric("Risiko tinggi", int(counts.get("Tinggi", 0)))
            k3.metric("Risiko sedang", int(counts.get("Sedang", 0)))
            k4.metric("Risiko rendah", int(counts.get("Rendah", 0)))
            show = res.copy()
            show.insert(0, "Program", show["Course"].map(art["course_names"]))
            st.dataframe(show[["Program", "Age_at_enrollment", "Debtor", "Tuition_fees_up_to_date",
                               "Curricular_units_1st_sem_approved", "Curricular_units_2nd_sem_approved", "RiskScore", "RiskLevel"]],
                         width="stretch", hide_index=True)
            st.download_button("Unduh hasil (CSV)", res.to_csv(index=False).encode("utf-8"), "hasil_prediksi_dropout.csv", "text/csv")
