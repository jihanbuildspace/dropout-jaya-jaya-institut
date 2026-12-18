from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
NAVY, RED, AMBER, GREEN = "#1a3a5c", "#b8472a", "#d1a24a", "#5f8f78"

st.set_page_config(page_title="Deteksi Dini Dropout | Jaya Jaya Institut", page_icon=":material/school:", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=DM+Sans:wght@400;500;700&display=swap');
:root {--ink:#25221d; --muted:#7a7366; --rule:#d8cfba; --green:#2f5d50; --low:#5f8f78; --mid:#d1a24a; --high:#b8472a;}
html, body, .stApp, .stMarkdown, label, input, button, textarea {font-family: 'DM Sans', system-ui, sans-serif;}
h1, h2, h3, h4, h5, .serif {font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important; color: var(--ink); letter-spacing: -.01em; font-weight: 600;}
[data-testid="stForm"] h5 {border-top: 2px solid #25221d; padding-top: .6rem; margin-bottom: .6rem;}
.block-container {padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1080px;}
header[data-testid="stHeader"] {background: transparent;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 6px; box-shadow: none; background: rgba(255,255,255,.35);}
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {color: #a9b8ae;}
.kicker {font-size: .85rem; color: var(--muted); margin-bottom: .5rem;}
.title {font-family: 'Fraunces', Georgia, serif; font-size: 2.7rem; line-height: 1.1; font-weight: 600; color: var(--ink); margin: 0 0 1rem 0; max-width: 720px; letter-spacing: -.02em;}
.title.sm {font-size: 2rem; margin-bottom: .8rem;}
.lead {font-size: 1.05rem; line-height: 1.65; color: #4a453b; max-width: 640px;}
.rule {border: 0; border-top: 1px solid var(--rule); margin: 1.8rem 0;}
.h {font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; font-weight: 600; color: var(--ink); margin: 0 0 .7rem 0;}
.prose {color: #4a453b; line-height: 1.7; font-size: .97rem;}
ol.steps {margin: 0; padding-left: 1.3rem; color: #4a453b; line-height: 1.7; font-size: .97rem;}
ol.steps li {margin-bottom: .6rem; padding-left: .3rem;}
ol.steps li::marker {font-family: 'Fraunces', Georgia, serif; font-weight: 600; color: var(--green);}
.dl {display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--rule); padding: .55rem 0; font-size: .93rem; color: #4a453b;}
.dl b {font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; color: var(--ink); font-weight: 600;}
.scale {position: relative; display: flex; height: 14px; border-radius: 2px; overflow: visible; margin: 2.1rem 0 .3rem 0;}
.scale .z {height: 14px;}
.scale .mk {position: absolute; top: -9px; width: 3px; height: 32px; background: var(--ink); border-radius: 2px;}
.scale .mk::after {content: attr(data-v); position: absolute; top: -22px; left: 50%; transform: translateX(-50%); font-size: .78rem; font-weight: 700; color: var(--ink); white-space: nowrap;}
.zl {display: flex; font-size: .78rem; color: var(--muted);}
.zl span {display: block;}
.big {font-family: 'Fraunces', Georgia, serif; font-size: 4.2rem; line-height: 1; font-weight: 600;}
.level {font-family: 'Fraunces', Georgia, serif; font-size: 1.15rem; font-style: italic; margin: .2rem 0 1rem 0;}
.advice {border-left: 3px solid var(--green); padding: .1rem 0 .1rem .9rem; color: #4a453b; line-height: 1.6; font-size: .95rem; margin-top: 1.1rem;}
.fac {display: flex; align-items: center; padding: .38rem 0; border-bottom: 1px solid var(--rule); font-size: .9rem; color: var(--ink);}
.fac .n {width: 55%; padding-right: .6rem;}
.fac .t {flex: 1; height: 6px; background: #e3dbc8; border-radius: 3px;}
.fac .t i {display: block; height: 6px; border-radius: 3px;}
.sub {font-size: .78rem; color: var(--muted); margin: .9rem 0 .2rem 0; font-weight: 700; text-transform: uppercase; letter-spacing: .08em;}
.num {font-family: 'Fraunces', Georgia, serif; font-size: 2.2rem; font-weight: 600; color: var(--ink); line-height: 1.1;}
.numl {font-size: .85rem; color: var(--muted);}
.note {border-top: 1px solid var(--rule); padding-top: 1rem; font-size: .88rem; color: var(--muted); line-height: 1.6; margin-top: 1.5rem;}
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
    color = "var(--high)" if positive else "var(--low)"
    html = ""
    for k, v in top.items():
        html += (f'<div class="fac"><div class="n">{LABEL.get(k, k)}</div><div class="t">'
                 f'<i style="width:{abs(v) / mx * 100:.0f}%;background:{color}"></i></div></div>')
    st.markdown(html, unsafe_allow_html=True)


def heading(kicker: str, title: str):
    st.markdown(f'<div class="kicker">{kicker}</div><div class="title sm">{title}</div>', unsafe_allow_html=True)


def scale_html(score=None):
    lo, th = LOW * 100, THR * 100
    mk = f'<div class="mk" style="left:{min(max(score, 0), 1) * 100:.1f}%" data-v="{score:.0%}"></div>' if score is not None else ""
    return (f'<div class="scale"><div class="z" style="width:{lo:.0f}%;background:var(--low)"></div>'
            f'<div class="z" style="width:{th - lo:.0f}%;background:var(--mid)"></div>'
            f'<div class="z" style="width:{100 - th:.0f}%;background:var(--high)"></div>{mk}</div>'
            f'<div class="zl"><span style="width:{lo:.0f}%">Rendah, di bawah {LOW:.0%}</span>'
            f'<span style="width:{th - lo:.0f}%"></span><span style="margin-left:auto">Tinggi, {THR:.0%} ke atas</span></div>')


# ================================================================== beranda
def page_home():
    st.markdown('<div class="kicker">Jaya Jaya Institut &nbsp;/&nbsp; deteksi dini dropout</div>'
                '<div class="title">Siapa yang perlu ditemui dosen wali minggu ini?</div>'
                '<div class="lead">Alat bantu untuk menyaring mahasiswa yang berisiko berhenti kuliah. Isi data satu mahasiswa, '
                'atau unggah daftar lengkap, lalu lihat skornya beserta faktor yang paling berpengaruh.</div>'
                '<hr class="rule">', unsafe_allow_html=True)
    left, gap, right = st.columns([1.1, 0.12, 1])
    with left:
        st.markdown('<div class="h">Cara kerjanya</div>'
                    '<ol class="steps">'
                    '<li>Masukkan profil, data pendaftaran, kondisi biaya, dan hasil dua semester pertama.</li>'
                    '<li>Model menghitung skor 0 sampai 100 persen, yaitu peluang mahasiswa itu berakhir dropout menurut pola data historis.</li>'
                    '<li>Faktor yang menaikkan dan menurunkan skor ditampilkan, sehingga bimbingan bisa langsung diarahkan ke masalahnya.</li>'
                    '</ol>', unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.page_link(P_SINGLE, label="Hitung satu mahasiswa", icon=":material/arrow_forward:")
        c2.page_link(P_BATCH, label="Unggah daftar", icon=":material/arrow_forward:")
    with right:
        st.markdown('<div class="h">Skala risiko</div>' + scale_html() +
                    '<div style="height:.9rem"></div>'
                    '<div class="h" style="margin-top:1.4rem">Seberapa bisa dipercaya</div>'
                    f'<div class="dl"><span>Dilatih pada</span><b>3.630 mahasiswa</b></div>'
                    f'<div class="dl"><span>ROC-AUC (data uji)</span><b>{M["ROC-AUC"]:.3f}</b></div>'
                    f'<div class="dl"><span>Dropout yang terdeteksi</span><b>{M["Recall dropout"]:.0%}</b></div>'
                    f'<div class="dl"><span>Tebakan dropout yang tepat</span><b>{M["Precision dropout"]:.0%}</b></div>',
                    unsafe_allow_html=True)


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
    heading("Prediksi individu", "Satu mahasiswa")
    pc1, pc2, _ = st.columns([1.1, 1.1, 2])
    pc1.button("Isi contoh risiko tinggi", on_click=load_preset, args=("Contoh risiko tinggi",), width="stretch")
    pc2.button("Isi contoh risiko rendah", on_click=load_preset, args=("Contoh risiko rendah",), width="stretch")
    f = st.session_state.form
    ver = hash(tuple(sorted((k, str(v)) for k, v in f.items())))

    with st.form("form_mhs", border=False):
        a, b, c = st.columns(3)
        with a, st.container(border=False):
            st.markdown("##### Profil")
            gender = st.selectbox("Jenis kelamin", ["Perempuan", "Laki-laki"], index=["Perempuan", "Laki-laki"].index(f["Gender"]), key=f"g{ver}")
            age = st.number_input("Usia saat mendaftar", 16, 80, int(f["Age_at_enrollment"]), key=f"a{ver}")
            mar_ids = list(art["marital_names"].keys())
            marital = st.selectbox("Status pernikahan", mar_ids, index=mar_ids.index(f["Marital_status"]),
                                   format_func=lambda k: art["marital_names"][k], key=f"m{ver}")
            displaced = st.selectbox("Mahasiswa pindahan/terlantar", ["Ya", "Tidak"], index=0 if f["Displaced"] == 1 else 1, key=f"d{ver}")
        with b, st.container(border=False):
            st.markdown("##### Pendaftaran")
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
        with c, st.container(border=False):
            st.markdown("##### Keuangan")
            fee = st.selectbox("Biaya kuliah", ["Lunas", "Menunggak"], index=["Lunas", "Menunggak"].index(f["Tuition_fees_up_to_date"]), key=f"f{ver}")
            debt = st.selectbox("Memiliki utang", ["Tidak", "Ya"], index=["Tidak", "Ya"].index(f["Debtor"]), key=f"de{ver}")
            sch = st.selectbox("Beasiswa", ["Bukan penerima", "Penerima"], index=["Bukan penerima", "Penerima"].index(f["Scholarship_holder"]), key=f"s{ver}")

        with st.container(border=False):
            st.markdown('<hr class="rule" style="margin:1rem 0 .6rem 0">', unsafe_allow_html=True)
            st.markdown("##### Performa akademik")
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
        go = st.form_submit_button("Hitung risiko dropout", type="primary", width="stretch")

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
        st.markdown('<hr class="rule"><div class="h">Hasil</div>', unsafe_allow_html=True)
        left, gap, right = st.columns([1, 0.1, 1.1])
        with left:
            st.markdown(f'<div class="big" style="color:{COLOR[lvl]}">{score:.0%}</div>'
                        f'<div class="level" style="color:{COLOR[lvl]}">Risiko {lvl.lower()}</div>'
                        + scale_html(score) +
                        f'<div class="advice">{ADVICE[lvl]}</div>', unsafe_allow_html=True)
        with right:
            contrib = contributions(row)
            st.markdown('<div class="sub" style="margin-top:0">Menaikkan risiko</div>', unsafe_allow_html=True)
            bars(contrib, True)
            st.markdown('<div class="sub">Menurunkan risiko</div>', unsafe_allow_html=True)
            bars(contrib, False)
            st.caption("Panjang garis menunjukkan besar pengaruh relatif tiap faktor pada skor mahasiswa ini.")


# ================================================================== prediksi massal
def page_batch():
    heading("Prediksi massal", "Skor untuk satu angkatan sekaligus")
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
        st.caption("Unggah berkas atau nyalakan berkas contoh untuk melihat hasilnya.")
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
    cards = [("mahasiswa", len(res), "var(--ink)"), ("risiko tinggi", int(counts.get("Tinggi", 0)), "var(--high)"),
             ("risiko sedang", int(counts.get("Sedang", 0)), "var(--mid)"), ("risiko rendah", int(counts.get("Rendah", 0)), "var(--low)")]
    st.markdown('<hr class="rule" style="margin:1.4rem 0 1rem 0">', unsafe_allow_html=True)
    for col, (label, val, colr) in zip(st.columns(4), cards):
        col.markdown(f'<div class="num" style="color:{colr}">{val}</div><div class="numl">{label}</div>', unsafe_allow_html=True)
    st.write("")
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
    left, gap, right = st.columns([1.2, 0.1, 1])
    with left:
        st.markdown('<div class="prose">Model yang dipakai adalah Logistic Regression dengan bobot kelas seimbang, dilatih pada 3.630 mahasiswa '
                    'yang statusnya sudah jelas, yaitu lulus atau dropout. Mahasiswa berstatus Enrolled tidak ikut dilatih karena hasil akhirnya belum diketahui.'
                    f'<br><br>Ambang risiko tinggi {THR:.2f}, dipilih dari F1 terbaik pada validasi silang.</div>'
                    '<div class="sub">Fitur yang dipakai</div>'
                    f'<div class="prose">{", ".join(LABEL[x] for x in FEATURES)}.</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="h">Performa pada data uji</div>'
                    f'<div class="dl"><span>ROC-AUC</span><b>{M["ROC-AUC"]:.3f}</b></div>'
                    f'<div class="dl"><span>Recall dropout</span><b>{M["Recall dropout"]:.2f}</b></div>'
                    f'<div class="dl"><span>Precision dropout</span><b>{M["Precision dropout"]:.2f}</b></div>'
                    f'<div class="dl"><span>F1 dropout</span><b>{M["F1 dropout"]:.2f}</b></div>', unsafe_allow_html=True)
    st.markdown('<div class="note"><b>Catatan.</b> Skor membantu menentukan prioritas bimbingan, bukan menentukan keputusan. '
                'Faktor yang ditampilkan adalah asosiasi dari data historis, bukan bukti sebab akibat. '
                'Untuk mahasiswa yang masih berjalan, skor tinggi berarti perlu dipantau lebih dekat, bukan pasti akan berhenti.</div>',
                unsafe_allow_html=True)


P_HOME = st.Page(page_home, title="Beranda", icon=":material/home:", default=True)
P_SINGLE = st.Page(page_single, title="Prediksi individu", icon=":material/person_search:", url_path="individu")
P_BATCH = st.Page(page_batch, title="Prediksi massal", icon=":material/upload_file:", url_path="massal")
P_ABOUT = st.Page(page_about, title="Tentang model", icon=":material/info:", url_path="tentang")

with st.sidebar:
    st.caption("Skor adalah alat bantu menentukan prioritas bimbingan, bukan penentu nasib mahasiswa.")

st.navigation([P_HOME, P_SINGLE, P_BATCH, P_ABOUT]).run()
