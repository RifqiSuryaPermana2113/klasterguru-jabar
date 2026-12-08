from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import MinMaxScaler

# =====================================================================
# KONFIGURASI
# =====================================================================
st.set_page_config(
    page_title="KlasterGuru Jabar",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA = Path(__file__).parent / "data"
BERKAS = {
    "long": "data_gabungan_81baris.csv",
    "rata": "data_rata_rata_27wilayah.csv",
    "utama": "hasil_klaster_utama.csv",
    "pembanding": "hasil_klaster_pembanding.csv",
    "k_utama": "hasil_k_matriks_utama.csv",
    "k_pembanding": "hasil_k_matriks_pembanding.csv",
    "stabil": "hasil_uji_kestabilan.csv",
    "tanpa_outlier": "hasil_klaster_tanpa_outlier.csv",
    "skala": "info_skala_minmax.csv",
}

LABEL = {
    "Rendah (Kekurangan)": "Kekurangan",
    "Sedang (Cukup)": "Cukup",
    "Tinggi (Surplus)": "Surplus",
}
URUT = ["Kekurangan", "Cukup", "Surplus"]
WARNA = {"Kekurangan": "#cb181d", "Cukup": "#fd8d3c", "Surplus": "#2171b5"}
WARNA_TEKS = {"Kekurangan": "#ffffff", "Cukup": "#1b2733", "Surplus": "#ffffff"}
PENJELASAN = {
    "Kekurangan": "Beban tiap guru paling berat: rasio murid per guru relatif tertinggi.",
    "Cukup": "Kelompok di tengah: rasio murid per guru berada di antara dua kelompok lain.",
    "Surplus": "Beban tiap guru paling ringan: rasio murid per guru relatif terendah.",
}
HALAMAN = [
    "Beranda",
    "Hasil Pengelompokan",
    "Detail Wilayah",
    "Metode dan Evaluasi",
    "Unduh",
]
FITUR = ["Rata-rata Sekolah", "Rata-rata Guru", "Rata-rata Murid", "Rasio Guru-Murid"]
FITUR_PEMBANDING = ["Rata-rata Murid", "Rasio Guru-Murid"]
MODE_UTAMA = "Model utama (4 variabel)"
MODE_PEMBANDING = "Model pembanding (2 variabel)"
MODE_SENDIRI = "Pilih variabel sendiri"
DAFTAR_MODE = [MODE_UTAMA, MODE_PEMBANDING, MODE_SENDIRI]

# =====================================================================
# GAYA TAMPILAN
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1200px; }
.hero { background: linear-gradient(135deg, #0b3c6f 0%, #1f6fb2 55%, #27a3a3 100%);
        border-radius: 22px; padding: 2.8rem 2.6rem 2.4rem 2.6rem; margin-bottom: 1.2rem; }
.hero-label { color: #bfe3ff; font-weight: 600; letter-spacing: .12em; font-size: .85rem; }
.hero-judul { color: #ffffff; font-weight: 800; font-size: 3.1rem; line-height: 1.1; margin: .4rem 0 .6rem 0; }
.hero-tagline { color: #e6f3ff; font-size: 1.2rem; max-width: 760px; margin-bottom: 1.6rem; }
.angka-baris { display: flex; gap: 1rem; flex-wrap: wrap; }
.angka-kotak { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
               border-radius: 16px; padding: .9rem 1.4rem; min-width: 170px; }
.angka-besar { color: #ffffff; font-weight: 800; font-size: 2.4rem; line-height: 1.1; }
.angka-ket { color: #d5ebff; font-size: .95rem; }
.kicker { color: #1f6fb2; font-weight: 800; letter-spacing: .14em; font-size: .8rem; margin-top: 2.6rem; }
.judul { color: #12253a; font-weight: 800; font-size: 1.9rem; line-height: 1.2; margin: .2rem 0 .4rem 0; }
.sub { color: #4a5b6e; font-size: 1.05rem; margin-bottom: 1rem; max-width: 900px; }
.kartu { background: #ffffff; border: 1px solid #e0e8f3; border-radius: 16px;
         padding: 1.2rem 1.3rem; min-height: 190px; box-shadow: 0 2px 8px rgba(18,37,58,.05); }
.kartu-judul { font-weight: 800; color: #12253a; font-size: 1.1rem; margin: .5rem 0 .3rem 0; }
.kartu-isi { color: #4a5b6e; font-size: .97rem; }
.nomor { display: inline-block; background: #1f6fb2; color: #ffffff; font-weight: 800;
         border-radius: 999px; width: 2rem; height: 2rem; line-height: 2rem; text-align: center; }
.chip { display: inline-block; font-weight: 800; border-radius: 999px; padding: .25rem .9rem; font-size: .95rem; }
.kat-angka { font-weight: 800; font-size: 2.2rem; color: #12253a; line-height: 1.1; }
.catatan { background: #fff8e6; border: 1px solid #f3d98b; border-left: 6px solid #f0b429;
           border-radius: 14px; padding: 1.2rem 1.5rem; color: #3b3320; }
.catatan li { margin-bottom: .45rem; }
.hasil-kotak { background: #f3f6fb; border: 1px solid #dbe5f3; border-radius: 16px; padding: 1.3rem 1.5rem; }
.footer { color: #6b7a8c; font-size: .85rem; border-top: 1px solid #e0e8f3; margin-top: 3rem; padding-top: 1rem; }
div[data-testid="stRadio"] div[role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
</style>
"""

CSS_PRESENTASI = """
<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { max-width: 1500px; padding-left: 3rem; padding-right: 3rem; }
.stApp p, .stApp li, .stApp label, .stApp span { font-size: 1.2rem; }
.hero-judul { font-size: 4rem; }
.hero-tagline { font-size: 1.5rem; max-width: 1000px; }
.angka-besar { font-size: 3.2rem; }
.angka-ket { font-size: 1.15rem; }
.judul { font-size: 2.5rem; }
.sub { font-size: 1.3rem; }
.kartu { min-height: 230px; }
.kartu-judul { font-size: 1.4rem; }
.kartu-isi { font-size: 1.15rem; }
.kat-angka { font-size: 3rem; }
</style>
"""


def html(teks: str) -> None:
    """Menampilkan blok HTML. Spasi di awal baris dibuang agar tidak dibaca sebagai blok kode Markdown."""
    baris = [b.strip() for b in teks.strip().splitlines() if b.strip()]
    st.markdown("\n".join(baris), unsafe_allow_html=True)


def bagian(kicker: str, judul: str, sub: str = "") -> None:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    html(f'<div class="kicker">{kicker}</div><div class="judul">{judul}</div>{sub_html}')


def angka_id(x: float, desimal: int = 2) -> str:
    """Format angka gaya Indonesia (koma sebagai desimal)."""
    return f"{x:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tafsir_silhouette(s: float) -> str:
    if s >= 0.71:
        return "struktur klaster sangat kuat"
    if s >= 0.51:
        return "struktur klaster baik"
    if s > 0.25:
        return "struktur klaster lemah"
    return "tidak ada struktur klaster yang bermakna"


# =====================================================================
# DATA
# =====================================================================
def cari_berkas(nama: str):
    """Mencari berkas data: di folder data/, lalu di folder app, lalu di folder induknya.
    Nama seperti 'hasil_klaster_utama (1).csv' juga dikenali."""
    akar = Path(__file__).parent
    for lokasi in (DATA, akar, akar.parent):
        if (lokasi / nama).exists():
            return lokasi / nama
    stem = Path(nama).stem
    for lokasi in (akar, akar.parent):
        if lokasi.exists():
            for p in sorted(lokasi.rglob(f"{stem}*.csv")):
                return p
    return None


@st.cache_data(show_spinner=False)
def muat_semua():
    lokasi = {kunci: cari_berkas(nama) for kunci, nama in BERKAS.items()}
    hilang = [BERKAS[k] for k, p in lokasi.items() if p is None]
    if hilang:
        return None, hilang

    d = {}
    for kunci, path in lokasi.items():
        d[kunci] = pd.read_csv(path, index_col=0) if kunci == "skala" else pd.read_csv(path)

    for kunci in ("utama", "pembanding"):
        d[kunci]["Kategori"] = d[kunci]["Kategori"].astype(str).str.strip()
        d[kunci]["Label"] = d[kunci]["Kategori"].map(LABEL)

    # rasio provinsi per tahun ajaran dan gabungan tiga tahun
    per_tahun = d["long"].groupby("Tahun Ajaran")[["Jumlah Guru", "Jumlah Murid"]].sum()
    per_tahun["Rasio"] = per_tahun["Jumlah Murid"] / per_tahun["Jumlah Guru"]
    d["rasio_tahun"] = per_tahun
    d["rasio_prov"] = per_tahun["Jumlah Murid"].sum() / per_tahun["Jumlah Guru"].sum()

    # wilayah perbatasan: kategori berbeda antarmodel, atau Silhouette negatif pada salah satu model
    gabung = d["utama"][["Kabupaten/Kota", "Label", "Silhouette"]].merge(
        d["pembanding"][["Kabupaten/Kota", "Label", "Silhouette"]],
        on="Kabupaten/Kota",
        suffixes=("_u", "_p"),
    )
    alasan = {}
    for _, r in gabung.iterrows():
        s = []
        if r["Label_u"] != r["Label_p"]:
            s.append("kategori berbeda antarmodel")
        if r["Silhouette_u"] < 0 or r["Silhouette_p"] < 0:
            s.append("nilai Silhouette negatif")
        if s:
            alasan[r["Kabupaten/Kota"]] = s
    d["perbatasan"] = alasan
    return d, []


@st.cache_data(show_spinner=False)
def kelompokkan(rata: pd.DataFrame, fitur: tuple, k: int = 3):
    """K-Means dengan pengaturan yang sama seperti notebook (Tabel 3.4): Min-Max, init acak,
    n_init = 10, max_iter = 300, random_state = 42. Kategori diturunkan dari rata-rata rasio tiap klaster."""
    X = MinMaxScaler().fit_transform(rata[list(fitur)])
    km = KMeans(n_clusters=k, init="random", n_init=10, max_iter=300, random_state=42).fit(X)
    df = rata.copy()
    df["Klaster"] = km.labels_
    df["Silhouette"] = silhouette_samples(X, km.labels_)
    urut = df.groupby("Klaster")["Rasio Guru-Murid"].mean().sort_values()
    peta = {urut.index[0]: "Tinggi (Surplus)", urut.index[1]: "Sedang (Cukup)", urut.index[2]: "Rendah (Kekurangan)"}
    df["Kategori"] = df["Klaster"].map(peta)
    df["Label"] = df["Kategori"].map(LABEL)
    return df, float(km.inertia_)


def hitung_perbatasan(d: dict, df: pd.DataFrame, langsung: bool) -> dict:
    """Wilayah perbatasan untuk tampilan aktif."""
    if not langsung:
        return d["perbatasan"]
    hasil = {}
    ref = d["utama"].set_index("Kabupaten/Kota")["Label"]
    for _, r in df.iterrows():
        alasan = []
        if r["Label"] != ref.get(r["Kabupaten/Kota"]):
            alasan.append("kategori berbeda dari model utama")
        if r["Silhouette"] < 0:
            alasan.append("nilai Silhouette negatif")
        if alasan:
            hasil[r["Kabupaten/Kota"]] = alasan
    return hasil


# =====================================================================
# HALAMAN
# =====================================================================
def grafik_rasio(df: pd.DataFrame, rasio_prov: float) -> go.Figure:
    d = df.sort_values("Rasio Guru-Murid")
    fig = px.scatter(
        d,
        x="Rasio Guru-Murid",
        y="Kabupaten/Kota",
        template="plotly_white",
        color_discrete_sequence=["#1f6fb2"],
    )
    fig.update_traces(marker=dict(size=11), hovertemplate="%{y}: %{x:.2f} murid per guru<extra></extra>")
    fig.add_vline(
        x=rasio_prov,
        line_dash="dash",
        line_color="#cb181d",
        annotation_text=f"Rata-rata provinsi {angka_id(rasio_prov)}",
        annotation_position="top",
    )
    fig.update_yaxes(categoryorder="array", categoryarray=d["Kabupaten/Kota"].tolist(), title="")
    fig.update_xaxes(title="Rasio murid per guru (rata-rata tiga tahun ajaran)", range=[15.5, 23.5])
    fig.update_layout(height=680, margin=dict(l=0, r=10, t=40, b=0), font=dict(family="Inter, sans-serif"))
    return fig


def halaman_beranda(d: dict, df: pd.DataFrame, nama_model: str, perbatasan: dict) -> None:
    rasio_prov = d["rasio_prov"]
    rt = d["rasio_tahun"]["Rasio"]
    rata = d["rata"]
    n_wilayah = len(df)
    n_tahun = d["long"]["Tahun Ajaran"].nunique()
    sil = df["Silhouette"].mean()
    r_min = rata.loc[rata["Rasio Guru-Murid"].idxmin()]
    r_max = rata.loc[rata["Rasio Guru-Murid"].idxmax()]

    # 1. HERO
    html(f"""
    <div class="hero">
    <div class="hero-label">PEMETAAN KECUKUPAN TENAGA PENDIDIK SMA</div>
    <div class="hero-judul">KlasterGuru Jabar</div>
    <div class="hero-tagline">Dari data BPS ke gambaran kecukupan guru SMA di {n_wilayah} kabupaten/kota Jawa Barat.</div>
    <div class="angka-baris">
    <div class="angka-kotak"><div class="angka-besar">{n_wilayah}</div><div class="angka-ket">kabupaten/kota dipetakan</div></div>
    <div class="angka-kotak"><div class="angka-besar">3</div><div class="angka-ket">kategori kecukupan guru</div></div>
    <div class="angka-kotak"><div class="angka-besar">{n_tahun}</div><div class="angka-ket">tahun ajaran data BPS</div></div>
    </div>
    </div>
    """)

    # 2. MASALAH
    bagian(
        "MASALAH",
        "Angka provinsi menyembunyikan perbedaan antarwilayah",
        f"Rasio murid per guru tingkat provinsi relatif tetap, yaitu {angka_id(rt.min(), 1)} sampai {angka_id(rt.max(), 1)} "
        f"pada tiga tahun ajaran. Namun rata-rata per kabupaten/kota berkisar dari {angka_id(r_min['Rasio Guru-Murid'])} "
        f"({r_min['Kabupaten/Kota']}) sampai {angka_id(r_max['Rasio Guru-Murid'])} ({r_max['Kabupaten/Kota']}).",
    )
    st.plotly_chart(grafik_rasio(rata, rasio_prov), width="stretch")
    st.caption(
        "Setiap titik adalah satu kabupaten/kota. Garis putus-putus menunjukkan rata-rata provinsi. "
        "Sumbu dipotong pada kisaran 15,5 sampai 23,5 agar perbedaan antarwilayah terlihat."
    )

    # 3. SOLUSI
    bagian(
        "SOLUSI",
        "Tiga kategori kecukupan yang mudah dibaca",
        f"Kabupaten/kota dengan karakteristik serupa dikelompokkan oleh algoritma K-Means, lalu setiap kelompok diberi kategori "
        f"berdasarkan rata-rata rasio murid per guru. Tampilan saat ini: <b>{nama_model}</b>.",
    )
    kolom = st.columns(3)
    for kol, kat in zip(kolom, URUT):
        sub = df[df["Label"] == kat]
        asc = kat == "Surplus"
        contoh = ", ".join(sub.sort_values("Rasio Guru-Murid", ascending=asc)["Kabupaten/Kota"].head(3))
        with kol:
            html(f"""
            <div class="kartu">
            <span class="chip" style="background:{WARNA[kat]};color:{WARNA_TEKS[kat]};">{kat}</span>
            <div style="margin-top:.7rem"><span class="kat-angka">{len(sub)}</span> <span class="kartu-isi">wilayah</span></div>
            <div class="kartu-isi">Rata-rata rasio <b>{angka_id(sub['Rasio Guru-Murid'].mean())}</b> murid per guru</div>
            <div class="kartu-isi" style="margin-top:.5rem">{PENJELASAN[kat]}</div>
            <div class="kartu-isi" style="margin-top:.5rem"><i>Contoh: {contoh}</i></div>
            </div>
            """)

    # 4. CARA KERJA
    bagian("CARA KERJA", "Empat langkah dari data mentah ke kategori")
    langkah = [
        ("Data BPS", "Jumlah sekolah, guru, dan murid SMA dari BPS Provinsi Jawa Barat, tiga tahun ajaran, dirata-ratakan per kabupaten/kota."),
        ("Normalisasi", "Seluruh variabel diubah ke skala 0 sampai 1 agar variabel berangka besar tidak mendominasi."),
        ("K-Means", "Algoritma mengelompokkan wilayah yang mirip menjadi tiga kelompok, lalu kelompok diberi kategori dari rasio murid per guru."),
        ("Evaluasi", "Kualitas kelompok dinilai dengan Silhouette Coefficient, dan kestabilan diuji dengan pengacakan ulang serta pengeluaran wilayah ekstrem."),
    ]
    for kol, (judul, isi), no in zip(st.columns(4), langkah, range(1, 5)):
        with kol:
            html(f'<div class="kartu"><span class="nomor">{no}</span><div class="kartu-judul">{judul}</div><div class="kartu-isi">{isi}</div></div>')

    # 5. COBA SENDIRI
    bagian("COBA SENDIRI", "Di kategori mana wilayah Anda?", "Pilih kabupaten/kota untuk melihat kategori dan rasionya.")
    wilayah = sorted(df["Kabupaten/Kota"].tolist())
    pilih = st.selectbox("Kabupaten/kota", wilayah, index=0)
    r = df[df["Kabupaten/Kota"] == pilih].iloc[0]
    kat = r["Label"]
    rata_kat = df[df["Label"] == kat]["Rasio Guru-Murid"].mean()
    selisih = r["Rasio Guru-Murid"] - rasio_prov
    arah = "lebih tinggi" if selisih > 0 else "lebih rendah"

    kiri, kanan = st.columns([1, 2])
    with kiri:
        html(f"""
        <div class="hasil-kotak">
        <div class="kartu-isi">Kategori {pilih}</div>
        <div style="margin:.6rem 0 .3rem 0"><span class="chip" style="background:{WARNA[kat]};color:{WARNA_TEKS[kat]};font-size:1.3rem;">{kat}</span></div>
        <div class="kartu-isi">{PENJELASAN[kat]}</div>
        </div>
        """)
    with kanan:
        m1, m2, m3 = st.columns(3)
        m1.metric("Rasio wilayah ini", f"{angka_id(r['Rasio Guru-Murid'])}")
        m2.metric(f"Rata-rata kategori {kat}", f"{angka_id(rata_kat)}")
        m3.metric("Rata-rata provinsi", f"{angka_id(rasio_prov)}")
        st.write(
            f"Rata-rata setiap guru di {pilih} melayani {angka_id(r['Rasio Guru-Murid'], 1)} murid, "
            f"yaitu {angka_id(abs(selisih), 1)} {arah} daripada rata-rata provinsi."
        )
    if pilih in perbatasan:
        alasan = " dan ".join(perbatasan[pilih])
        st.warning(
            f"{pilih} berada di perbatasan antarkelompok ({alasan}). "
            "Kategorinya sebaiknya dibaca sebagai perkiraan, bukan kepastian."
        )

    # 6. UNTUK SIAPA
    bagian("UNTUK SIAPA", "Bahan pertimbangan, bukan keputusan otomatis")
    pengguna = [
        ("Dinas Pendidikan Provinsi", "Gambaran awal wilayah yang perlu dilihat lebih dulu dalam perencanaan pemerataan guru SMA."),
        ("Pemerintah kabupaten/kota", "Posisi wilayah sendiri dibandingkan wilayah lain dengan karakteristik serupa."),
        ("Peneliti dan mahasiswa", "Contoh penerapan K-Means dan CRISP-DM pada data pendidikan yang dapat direproduksi."),
    ]
    for kol, (judul, isi) in zip(st.columns(3), pengguna):
        with kol:
            html(f'<div class="kartu" style="min-height:150px"><div class="kartu-judul">{judul}</div><div class="kartu-isi">{isi}</div></div>')

    # 7. CARA MEMAKAI HASIL DENGAN BENAR
    bagian("CATATAN PENTING", "Cara memakai hasil ini dengan benar")
    kor = rata[["Rata-rata Sekolah", "Rata-rata Guru", "Rata-rata Murid"]].corr()
    pasangan = [kor.iloc[0, 1], kor.iloc[0, 2], kor.iloc[1, 2]]
    perb = ", ".join(sorted(perbatasan.keys())) or "tidak ada"
    html(f"""
    <div class="catatan">
    <ul>
    <li><b>Kualitas kelompok:</b> Silhouette rata-rata model ini {angka_id(sil, 3)}, termasuk {tafsir_silhouette(sil)}. Kelompok bermakna, tetapi batasnya tidak tegas.</li>
    <li><b>Kategori bersifat relatif:</b> "Kekurangan", "Cukup", dan "Surplus" membandingkan wilayah satu dengan yang lain, bukan terhadap standar rasio tertentu.</li>
    <li><b>Wilayah perbatasan:</b> {perb}. Kategorinya paling mudah berubah.</li>
    <li><b>Ukuran wilayah ikut berpengaruh:</b> jumlah sekolah, guru, dan murid saling berkorelasi sangat tinggi (r = {angka_id(min(pasangan))} sampai {angka_id(max(pasangan))}), sehingga model 4 variabel dipengaruhi ukuran wilayah. Model 2 variabel disediakan sebagai pembanding.</li>
    <li><b>Data kuantitatif:</b> jumlah guru tidak membedakan status kepegawaian, kualifikasi, atau mata pelajaran, dan data dirata-ratakan tiga tahun ajaran.</li>
    </ul>
    </div>
    """)


def halaman_berikutnya(nama: str) -> None:
    bagian("SEGERA HADIR", nama)
    st.info("Halaman ini dibuat pada bagian berikutnya.")


# =====================================================================
# KERANGKA APLIKASI
# =====================================================================
def keluar_presentasi() -> None:
    st.session_state["presentasi"] = False


def main() -> None:
    data, hilang = muat_semua()
    if data is None:
        st.error("Berkas data belum lengkap. Berkas berikut tidak ditemukan:")
        st.code("\n".join(hilang))
        akar = Path(__file__).parent
        ada = sorted(str(p.relative_to(akar)) for p in akar.rglob("*") if p.is_file() and ".git" not in p.parts)
        st.caption(f"Lokasi app.py: {akar}")
        st.caption("Isi folder app.py saat ini:")
        st.code("\n".join(ada) or "(kosong)")
        st.stop()

    with st.sidebar:
        st.markdown("### KlasterGuru Jabar")
        st.caption("Pemetaan kecukupan guru SMA di Jawa Barat")
        mode = st.radio(
            "Variabel yang dipakai",
            DAFTAR_MODE,
            key="model",
            help="Model utama memakai 4 variabel sesuai rancangan penelitian. Model pembanding memakai 2 variabel. "
            "Pilihan ketiga memungkinkan Anda menentukan sendiri variabelnya.",
        )
        terpilih = list(FITUR)
        if mode == MODE_SENDIRI:
            terpilih = st.multiselect(
                "Pilih variabel (minimal 2)",
                FITUR,
                default=FITUR,
                key="fitur_pilih",
            )
        st.toggle("Mode presentasi", key="presentasi", help="Memperbesar huruf dan menyembunyikan panel samping.")
        st.caption("Jumlah kelompok tetap 3 (kekurangan, cukup, surplus). Kategori selalu diberi label dari rata-rata rasio murid per guru tiap kelompok.")
        st.caption("Sumber data: BPS Provinsi Jawa Barat.")

    presentasi = st.session_state.get("presentasi", False)
    html(CSS)
    if presentasi:
        html(CSS_PRESENTASI)

    atas = st.columns([6, 1.4]) if presentasi else [st.container()]
    with atas[0]:
        halaman = st.radio("Halaman", HALAMAN, horizontal=True, key="halaman", label_visibility="collapsed")
    if presentasi:
        with atas[1]:
            st.button("Keluar mode presentasi", on_click=keluar_presentasi)

    # Menentukan hasil yang ditampilkan menurut pilihan di panel samping
    langsung = False
    sse = None
    if mode == MODE_UTAMA:
        df, deskripsi = data["utama"], MODE_UTAMA
    elif mode == MODE_PEMBANDING:
        df, deskripsi = data["pembanding"], MODE_PEMBANDING
    else:
        if len(terpilih) < 2:
            st.warning("Pilih minimal dua variabel di panel kiri untuk menjalankan pengelompokan.")
            st.stop()
        if set(terpilih) == set(FITUR):
            df, deskripsi = data["utama"], MODE_UTAMA + " (sama dengan pilihan Anda)"
        elif set(terpilih) == set(FITUR_PEMBANDING):
            df, deskripsi = data["pembanding"], MODE_PEMBANDING + " (sama dengan pilihan Anda)"
        else:
            urut_fitur = tuple(f for f in FITUR if f in terpilih)
            df, sse = kelompokkan(data["rata"], urut_fitur)
            deskripsi = "variabel pilihan Anda: " + ", ".join(urut_fitur)
            langsung = True

    with st.sidebar:
        st.metric("Silhouette rata-rata", angka_id(df["Silhouette"].mean(), 3))
        if langsung:
            st.caption("Dihitung langsung dengan K-Means (k = 3, random_state = 42).")
            if "Rasio Guru-Murid" not in terpilih:
                st.warning("Rasio guru-murid tidak ikut dipilih. Kelompok hanya mencerminkan ukuran wilayah, sedangkan label tetap dari rasio.")

    perbatasan = hitung_perbatasan(data, df, langsung)

    if halaman == "Beranda":
        halaman_beranda(data, df, deskripsi, perbatasan)
    else:
        halaman_berikutnya(halaman)

    html(
        '<div class="footer">Sumber data: BPS Provinsi Jawa Barat, Jumlah Sekolah, Guru, dan Murid SMA di bawah Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi '
        "menurut Kabupaten/Kota, tahun ajaran 2023/2024 sampai 2025/2026. Metode: K-Means dengan kerangka CRISP-DM. "
        "Rifqi Surya Permana, Universitas Bhayangkara Jakarta Raya.</div>"
    )


main()