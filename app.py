from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
NAVY, RED, AMBER, GREEN = "#1a3a5c", "#d64545", "#e09f2d", "#2e9e6b"

st.set_page_config(page_title="Deteksi Dini Dropout | Jaya Jaya Institut", page_icon=":material/school:", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, label, input, button {font-family: 'Plus Jakarta Sans', sans-serif;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
h1, h2, h3, h4, h5 {color: #1a3a5c; letter-spacing: -.01em;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {border-right: 1px solid #e3e9f1;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;
    box-shadow: 0 1px 2px rgba(26,58,92,.04), 0 6px 18px rgba(26,58,92,.05);}
button[kind="primary"], [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {background: #1a3a5c !important; border-color: #1a3a5c !important;}
.eyebrow {font-size: .74rem; font-weight: 700; letter-spacing: .14em; color: #6b7f95; text-transform: uppercase; margin-bottom: .2rem;}
.headline {font-size: 2.15rem; font-weight: 800; line-height: 1.18; color: #1a3a5c; margin: 0 0 .6rem 0; letter-spacing: -.02em;}
.headline.sm {font-size: 1.7rem; margin-bottom: 1rem;}
.lead {font-size: 1.02rem; color: #4a5d73; max-width: 660px; line-height: 1.6; margin-bottom: 1.4rem;}
.stat .v {font-size: 1.9rem; font-weight: 800; color: #1a3a5c; line-height: 1.1;}
.stat .l {font-size: .82rem; color: #6b7f95; margin-top: .15rem;}
.step-n {display:inline-flex; width: 30px; height: 30px; border-radius: 50%; background: #1a3a5c; color: #fff;
    align-items:center; justify-content:center; font-weight: 700; font-size: .9rem; margin-bottom: .5rem;}
.step-t {font-weight: 700; color: #1a3a5c; margin-bottom: .2rem;}
.step-d {font-size: .9rem; color: #4a5d73; line-height: 1.5;}
.pill {display:inline-block; padding: .2rem .75rem; border-radius: 999px; font-size: .78rem; font-weight: 700; color: #fff; margin-right: .5rem;}
.legend {color: #4a5d73; font-size: .93rem; margin: .55rem 0;}
.ring {width: 170px; height: 170px; border-radius: 50%; margin: .2rem auto .8rem auto; display:flex; align-items:center; justify-content:center;
    background: radial-gradient(closest-side, #fff 76%, transparent 78% 100%), conic-gradient(var(--c) calc(var(--p) * 1%), #e8edf4 0);}
.ring span {font-size: 2.3rem; font-weight: 800; color: var(--c);}
.lvl {text-align:center; font-weight: 800; letter-spacing: .08em; font-size: .95rem;}
.lvl-sub {text-align:center; font-size: .8rem; color: #6b7f95; margin-bottom: .7rem;}
.bar-row {display: flex; align-items: center; margin: .42rem 0; font-size: .88rem; color: #1b2a3b;}
.bar-label {width: 52%; padding-right: .6rem;}
.bar-track {flex: 1; background: #edf1f6; border-radius: 99px; height: 10px;}
.bar-fill {height: 10px; border-radius: 99px;}
.note {margin-bottom: .2rem; background: #f1f5fa; border-radius: 12px; padding: .8rem 1rem; font-size: .86rem; color: #4a5d73; line-height: 1.55;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
_logo = BASE / "logo.svg"
if _logo.exists():
    st.logo(str(_logo), size="large")


@st.cache_resource
def load_model():
    # mendukung struktur folder (model/...) maupun berkas diletakkan langsung di root repo
    path = next(p for p in (BASE / "model" / "dropout_model.joblib", BASE / "dropout_model.joblib") if p.exists())
    return joblib.load(path)


art = load_model()
pipe, FEATURES, CAT, NUM = art["pipeline"], art["features"], art["cat"], art["num"]
THR, LOW = art["threshold"], art["low_cut"]
RANGES = art["ranges"]
M = art["metrics"]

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


def heading(eyebrow: str, title: str, small: bool = True):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="headline{" sm" if small else ""}">{title}</div>', unsafe_allow_html=True)


# ================================================================== beranda
def page_home():
    st.markdown('<div class="eyebrow">Jaya Jaya Institut</div>'
                '<div class="headline">Kenali mahasiswa yang butuh dampingan<br>sebelum mereka berhenti kuliah.</div>'
                '<div class="lead">Masukkan data seorang mahasiswa atau unggah daftar mahasiswa, lalu lihat skor risiko dropout '
                'dan faktor yang paling memengaruhinya. Berguna untuk menentukan siapa yang perlu didampingi lebih dulu.</div>',
                unsafe_allow_html=True)

    stats = [("3.630", "mahasiswa dipakai untuk melatih model", ":material/groups:"),
             (f"{M['ROC-AUC']:.3f}", "ROC-AUC pada data uji", ":material/query_stats:"),
             (f"{M['Recall dropout']:.0%}", "dropout yang berhasil terdeteksi", ":material/radar:"),
             (f"{M['Precision dropout']:.0%}", "tebakan dropout yang tepat", ":material/target:")]
    for col, (v, lab, ic) in zip(st.columns(4), stats):
        with col.container(border=True, height=150):
            st.markdown(ic)
            st.markdown(f'<div class="stat"><div class="v">{v}</div><div class="l">{lab}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Cara memakainya")
    steps = [("1", "Isi data mahasiswa", "Profil, pendaftaran, keuangan, dan hasil dua semester pertama. Untuk banyak mahasiswa, unggah CSV."),
             ("2", "Lihat skor risiko", "Skor 0 sampai 100 persen, dikelompokkan menjadi rendah, sedang, atau tinggi."),
             ("3", "Tentukan tindak lanjut", "Faktor penyebab ditampilkan per mahasiswa, jadi pendampingan bisa langsung diarahkan.")]
    for col, (n, t, d) in zip(st.columns(3), steps):
        with col.container(border=True, height=185):
            st.markdown(f'<div class="step-n">{n}</div><div class="step-t">{t}</div><div class="step-d">{d}</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Arti tingkat risiko")
    st.markdown(
        f'<div class="legend"><span class="pill" style="background:{GREEN}">Rendah</span>skor di bawah {LOW:.0%}, cukup dipantau rutin.</div>'
        f'<div class="legend"><span class="pill" style="background:{AMBER}">Sedang</span>skor {LOW:.0%} sampai di bawah {THR:.0%}, ajak konsultasi akademik.</div>'
        f'<div class="legend"><span class="pill" style="background:{RED}">Tinggi</span>skor {THR:.0%} atau lebih, jadikan prioritas bimbingan.</div>',
        unsafe_allow_html=True)
    st.write("")
    b1, b2, _ = st.columns([1, 1, 1.4])
    b1.page_link(P_SINGLE, label="Coba satu mahasiswa", icon=":material/person_search:")
    b2.page_link(P_BATCH, label="Unggah banyak mahasiswa", icon=":material/upload_file:")


# ================================================================== prediksi individu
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


def page_single():
    heading("Prediksi individu", "Hitung risiko dropout satu mahasiswa")
    pc1, pc2, _ = st.columns([1.1, 1.1, 2])
    pc1.button("Isi contoh risiko tinggi", on_click=load_preset, args=("Contoh risiko tinggi",), icon=":material/trending_up:", width="stretch")
    pc2.button("Isi contoh risiko rendah", on_click=load_preset, args=("Contoh risiko rendah",), icon=":material/trending_down:", width="stretch")
    f = st.session_state.form
    ver = hash(tuple(sorted((k, str(v)) for k, v in f.items())))

    with st.form("form_mhs", border=False):
        a, b, c = st.columns(3)
        with a, st.container(border=True, height=600):
            st.markdown("##### :material/person: Profil")
            gender = st.selectbox("Jenis kelamin", ["Perempuan", "Laki-laki"], index=["Perempuan", "Laki-laki"].index(f["Gender"]), key=f"g{ver}")
            age = st.number_input("Usia saat mendaftar", 16, 80, int(f["Age_at_enrollment"]), key=f"a{ver}")
            mar_ids = list(art["marital_names"].keys())
            marital = st.selectbox("Status pernikahan", mar_ids, index=mar_ids.index(f["Marital_status"]),
                                   format_func=lambda k: art["marital_names"][k], key=f"m{ver}")
            displaced = st.selectbox("Mahasiswa pindahan/terlantar", ["Ya", "Tidak"], index=0 if f["Displaced"] == 1 else 1, key=f"d{ver}")
        with b, st.container(border=True, height=600):
            st.markdown("##### :material/edit_document: Pendaftaran")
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
        with c, st.container(border=True, height=600):
            st.markdown("##### :material/payments: Keuangan")
            fee = st.selectbox("Biaya kuliah", ["Lunas", "Menunggak"], index=["Lunas", "Menunggak"].index(f["Tuition_fees_up_to_date"]), key=f"f{ver}")
            debt = st.selectbox("Memiliki utang", ["Tidak", "Ya"], index=["Tidak", "Ya"].index(f["Debtor"]), key=f"de{ver}")
            sch = st.selectbox("Beasiswa", ["Bukan penerima", "Penerima"], index=["Bukan penerima", "Penerima"].index(f["Scholarship_holder"]), key=f"s{ver}")

        with st.container(border=True):
            st.markdown("##### :material/menu_book: Performa akademik")
            s1, s2 = st.columns(2)
            with s1:
                st.markdown("**Semester 1**")
                x1, x2, x3 = st.columns(3)
                s1e = x1.number_input("Diambil", 0, 40, int(f["s1e"]), key=f"s1e{ver}")
                s1a = x2.number_input("Lulus", 0, 40, int(f["s1a"]), key=f"s1a{ver}")
                s1g = x3.number_input("Rata-rata (0-20)", 0.0, 20.0, float(f["s1g"]), step=0.1, key=f"s1g{ver}")
            with s2:
                st.markdown("**Semester 2**")
                y1, y2, y3 = st.columns(3)
                s2e = y1.number_input("Diambil ", 0, 40, int(f["s2e"]), key=f"s2e{ver}")
                s2a = y2.number_input("Lulus ", 0, 40, int(f["s2a"]), key=f"s2a{ver}")
                s2g = y3.number_input("Rata-rata (0-20) ", 0.0, 20.0, float(f["s2g"]), step=0.1, key=f"s2g{ver}")
        go = st.form_submit_button("Hitung risiko dropout", type="primary", icon=":material/calculate:", width="stretch")

    if go:
        if s1a > s1e or s2a > s2e:
            st.warning("Jumlah mata kuliah lulus lebih besar dari yang diambil. Periksa kembali isiannya.")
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
        st.markdown("#### Hasil")
        left, right = st.columns([1, 2])
        with left, st.container(border=True):
            st.markdown(f'<div class="ring" style="--p:{score * 100:.0f};--c:{COLOR[lvl]}"><span>{score:.0%}</span></div>'
                        f'<div class="lvl" style="color:{COLOR[lvl]}">RISIKO {lvl.upper()}</div>'
                        f'<div class="lvl-sub">skor risiko dropout</div>'
                        f'<div class="note">{ADVICE[lvl]}</div>', unsafe_allow_html=True)
        with right, st.container(border=True):
            contrib = contributions(row)
            g1, g2 = st.columns(2)
            with g1:
                st.markdown(":material/arrow_upward: **Menaikkan risiko**")
                bars(contrib, True)
            with g2:
                st.markdown(":material/arrow_downward: **Menurunkan risiko**")
                bars(contrib, False)
            st.caption("Panjang batang menunjukkan besar pengaruh relatif tiap faktor terhadap skor mahasiswa ini.")


# ================================================================== prediksi massal
def page_batch():
    heading("Prediksi massal", "Skor risiko untuk banyak mahasiswa sekaligus")
    st.write("Unggah berkas CSV dengan kolom fitur yang sama seperti berkas contoh. Hasilnya diurutkan dari risiko tertinggi.")
    sample_path = next((p for p in (BASE / "data" / "contoh_input_batch.csv", BASE / "contoh_input_batch.csv") if p.exists()),
                       BASE / "data" / "contoh_input_batch.csv")
    with st.container(border=True):
        u1, u2 = st.columns([3, 1])
        up = u1.file_uploader("Berkas CSV (pemisah koma atau titik koma)", type="csv")
        with u2:
            st.write("")
            st.write("")
            if sample_path.exists():
                st.download_button("Unduh contoh CSV", sample_path.read_bytes(), "contoh_input_batch.csv", "text/csv",
                                   icon=":material/download:", width="stretch")
        use_sample = sample_path.exists() and st.toggle("Pakai berkas contoh (30 mahasiswa)")
    data = None
    if up is not None:
        data = pd.read_csv(up, sep=None, engine="python")
    elif use_sample:
        data = pd.read_csv(sample_path)
    if data is None:
        st.info("Unggah berkas atau nyalakan berkas contoh untuk melihat hasilnya.", icon=":material/info:")
        return
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        st.error("Kolom berikut belum ada di berkas: " + ", ".join(missing))
        return
    res = data.copy()
    res["RiskScore"] = pipe.predict_proba(res[FEATURES])[:, 1].round(4)
    res["RiskLevel"] = [level_of(s) for s in res["RiskScore"]]
    res = res.sort_values("RiskScore", ascending=False)
    counts = res["RiskLevel"].value_counts()
    cards = [("Total mahasiswa", len(res), ":material/groups:"),
             ("Risiko tinggi", int(counts.get("Tinggi", 0)), ":material/priority_high:"),
             ("Risiko sedang", int(counts.get("Sedang", 0)), ":material/remove:"),
             ("Risiko rendah", int(counts.get("Rendah", 0)), ":material/check:")]
    for col, (label, val, ic) in zip(st.columns(4), cards):
        with col.container(border=True, height=110):
            st.markdown(f"{ic} {label}")
            st.markdown(f'<div class="stat"><div class="v">{val}</div></div>', unsafe_allow_html=True)
    show = res.copy()
    show.insert(0, "Program", show["Course"].map(art["course_names"]))
    show["Skor risiko"] = show["RiskScore"] * 100
    show = show.rename(columns={"Age_at_enrollment": "Usia", "Debtor": "Utang", "Tuition_fees_up_to_date": "Biaya lunas",
                                "Curricular_units_1st_sem_approved": "MK lulus sem 1",
                                "Curricular_units_2nd_sem_approved": "MK lulus sem 2", "RiskLevel": "Tingkat"})
    st.dataframe(show[["Program", "Usia", "Utang", "Biaya lunas", "MK lulus sem 1", "MK lulus sem 2", "Skor risiko", "Tingkat"]],
                 width="stretch", hide_index=True,
                 column_config={"Skor risiko": st.column_config.ProgressColumn("Skor risiko", min_value=0, max_value=100, format="%.0f%%")})
    st.download_button("Unduh hasil (CSV)", res.to_csv(index=False).encode("utf-8"), "hasil_prediksi_dropout.csv", "text/csv",
                       icon=":material/download:", type="primary")


# ================================================================== tentang model
def page_about():
    heading("Tentang model", "Bagaimana skor ini dihitung")
    c1, c2 = st.columns([1.2, 1])
    with c1, st.container(border=True):
        st.markdown("##### :material/psychology: Model")
        st.write("Logistic Regression dengan class weight seimbang, dilatih pada 3.630 mahasiswa yang statusnya sudah jelas (lulus atau dropout). "
                 "Mahasiswa berstatus Enrolled tidak ikut dilatih karena hasil akhirnya belum diketahui.")
        st.write(f"Ambang risiko tinggi {THR:.2f}, dipilih dari F1 terbaik pada validasi silang.")
        st.markdown("##### :material/list: Fitur yang dipakai")
        st.write(", ".join(LABEL[x] for x in FEATURES) + ".")
    with c2, st.container(border=True):
        st.markdown("##### :material/speed: Performa pada data uji")
        m1, m2 = st.columns(2)
        m1.metric("ROC-AUC", f"{M['ROC-AUC']:.3f}")
        m2.metric("Recall dropout", f"{M['Recall dropout']:.2f}")
        m1.metric("Precision dropout", f"{M['Precision dropout']:.2f}")
        m2.metric("F1 dropout", f"{M['F1 dropout']:.2f}")
    st.write("")
    st.markdown('<div class="note"><b>Catatan penggunaan.</b> Skor adalah alat bantu menentukan prioritas bimbingan, bukan penentu keputusan. '
                'Faktor yang ditampilkan adalah asosiasi dari data historis, bukan bukti sebab akibat. '
                'Untuk mahasiswa yang masih berjalan, skor tinggi berarti perlu dipantau lebih dekat, bukan pasti akan berhenti.</div>',
                unsafe_allow_html=True)


P_HOME = st.Page(page_home, title="Beranda", icon=":material/home:", default=True)
P_SINGLE = st.Page(page_single, title="Prediksi individu", icon=":material/person_search:", url_path="individu")
P_BATCH = st.Page(page_batch, title="Prediksi massal", icon=":material/upload_file:", url_path="massal")
P_ABOUT = st.Page(page_about, title="Tentang model", icon=":material/info:", url_path="tentang")

with st.sidebar:
    st.caption("Skor membantu menentukan prioritas bimbingan, bukan menentukan nasib mahasiswa.")

st.navigation([P_HOME, P_SINGLE, P_BATCH, P_ABOUT]).run()
