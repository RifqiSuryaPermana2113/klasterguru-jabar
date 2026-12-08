from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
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
# HALAMAN 1 - BERANDA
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


# =====================================================================
# HALAMAN 2 - HASIL PENGELOMPOKAN
# =====================================================================
def halaman_hasil(d: dict, df: pd.DataFrame, nama_model: str, perbatasan: dict) -> None:
    bagian(
        "HASIL PENGELOMPOKAN",
        "Daftar kabupaten/kota menurut kategori",
        f"Tampilan saat ini: <b>{nama_model}</b>. Gunakan filter dan pencarian untuk melihat wilayah tertentu.",
    )

    for kol, kat in zip(st.columns(3), URUT):
        sub = df[df["Label"] == kat]
        with kol:
            html(f"""
            <div class="kartu" style="min-height:120px">
            <span class="chip" style="background:{WARNA[kat]};color:{WARNA_TEKS[kat]};">{kat}</span>
            <div style="margin-top:.6rem"><span class="kat-angka">{len(sub)}</span> <span class="kartu-isi">wilayah</span></div>
            <div class="kartu-isi">Rata-rata rasio {angka_id(sub['Rasio Guru-Murid'].mean())} murid per guru</div>
            </div>
            """)

    st.write("")
    f1, f2 = st.columns([2, 1])
    with f1:
        pilih_kat = st.multiselect("Tampilkan kategori", URUT, default=URUT, key="filter_kat")
    with f2:
        cari = st.text_input("Cari kabupaten/kota", key="cari_wilayah")

    tabel = df[df["Label"].isin(pilih_kat)].copy()
    if cari:
        tabel = tabel[tabel["Kabupaten/Kota"].str.contains(cari, case=False, na=False)]
    tabel["Catatan"] = tabel["Kabupaten/Kota"].map(lambda x: "Perbatasan" if x in perbatasan else "")
    tabel["Label"] = pd.Categorical(tabel["Label"], URUT, ordered=True)
    tabel = tabel.sort_values(["Label", "Rasio Guru-Murid"], ascending=[True, False])
    tampil = tabel[
        ["Kabupaten/Kota", "Label", "Rasio Guru-Murid", "Rata-rata Sekolah",
         "Rata-rata Guru", "Rata-rata Murid", "Silhouette", "Catatan"]
    ].rename(columns={"Label": "Kategori"})

    if tampil.empty:
        st.info("Tidak ada wilayah yang cocok dengan filter.")
    else:
        st.dataframe(
            tampil,
            hide_index=True,
            width="stretch",
            column_config={
                "Rasio Guru-Murid": st.column_config.NumberColumn(format="%.2f"),
                "Rata-rata Sekolah": st.column_config.NumberColumn(format="%d"),
                "Rata-rata Guru": st.column_config.NumberColumn(format="%d"),
                "Rata-rata Murid": st.column_config.NumberColumn(format="%d"),
                "Silhouette": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(f"{len(tampil)} wilayah ditampilkan. 'Perbatasan' berarti kategorinya paling mudah berubah (lihat Beranda).")

    bagian("SEBARAN", "Posisi wilayah menurut dua variabel", "Pilih variabel untuk sumbu mendatar dan tegak.")
    s1, s2 = st.columns(2)
    with s1:
        sumbu_x = st.selectbox("Sumbu mendatar", FITUR, index=2, key="sebar_x")
    with s2:
        sumbu_y = st.selectbox("Sumbu tegak", FITUR, index=3, key="sebar_y")

    p = df.copy()
    p["Posisi"] = p["Kabupaten/Kota"].map(lambda x: "Perbatasan" if x in perbatasan else "Bukan perbatasan")
    fig = px.scatter(
        p, x=sumbu_x, y=sumbu_y, color="Label", symbol="Posisi",
        category_orders={"Label": URUT},
        color_discrete_map=WARNA,
        symbol_map={"Perbatasan": "diamond", "Bukan perbatasan": "circle"},
        hover_name="Kabupaten/Kota",
        hover_data={"Silhouette": ":.3f", "Label": False, "Posisi": False},
        template="plotly_white",
    )
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="#ffffff")))
    fig.update_layout(height=560, margin=dict(l=0, r=10, t=20, b=0),
                      legend_title_text="", font=dict(family="Inter, sans-serif"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Bentuk berlian menandai wilayah perbatasan. Arahkan kursor ke titik untuk melihat nama wilayah.")


# =====================================================================
# HALAMAN 3 - DETAIL WILAYAH
# =====================================================================
def halaman_detail(d: dict, df: pd.DataFrame, perbatasan: dict) -> None:
    bagian("DETAIL WILAYAH", "Lihat satu wilayah lebih dekat",
           "Bandingkan rasio wilayah dengan rata-rata kategorinya dan dengan provinsi, serta lihat perkembangannya tiga tahun ajaran.")
    wilayah = sorted(df["Kabupaten/Kota"].tolist())
    pilih = st.selectbox("Kabupaten/kota", wilayah, key="detail_wilayah")
    r = df[df["Kabupaten/Kota"] == pilih].iloc[0]
    kat = r["Label"]
    rasio_prov = d["rasio_prov"]
    rata_kat = df[df["Label"] == kat]["Rasio Guru-Murid"].mean()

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
        m1.metric("Rasio wilayah ini", angka_id(r["Rasio Guru-Murid"]))
        m2.metric(f"Rata-rata {kat}", angka_id(rata_kat))
        m3.metric("Rata-rata provinsi", angka_id(rasio_prov))
        m4, m5, m6 = st.columns(3)
        m4.metric("Rata-rata sekolah", angka_id(r["Rata-rata Sekolah"], 0))
        m5.metric("Rata-rata guru", angka_id(r["Rata-rata Guru"], 0))
        m6.metric("Rata-rata murid", angka_id(r["Rata-rata Murid"], 0))

    if pilih in perbatasan:
        st.warning(f"{pilih} berada di perbatasan antarkelompok ({' dan '.join(perbatasan[pilih])}). "
                   "Kategorinya sebaiknya dibaca sebagai perkiraan, bukan kepastian.")

    # Perbandingan rasio
    bagian("PERBANDINGAN", "Rasio murid per guru")
    nama = [pilih, f"Rata-rata {kat}", "Rata-rata provinsi"]
    nilai = [r["Rasio Guru-Murid"], rata_kat, rasio_prov]
    fig = go.Figure(go.Bar(
        x=nilai, y=nama, orientation="h",
        marker_color=[WARNA[kat], "#9ecae1", "#bdbdbd"],
        text=[angka_id(v) for v in nilai], textposition="outside",
        hovertemplate="%{y}: %{x:.2f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(nilai) * 1.15], title="Murid per guru")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="plotly_white", height=300, margin=dict(l=0, r=10, t=10, b=0),
                      font=dict(family="Inter, sans-serif"))
    st.plotly_chart(fig, width="stretch")

    # Tren tiga tahun ajaran
    bagian("TREN", "Rasio tiga tahun ajaran")
    w = d["long"][d["long"]["Kabupaten/Kota"] == pilih].sort_values("Tahun Ajaran").copy()
    w["Rasio"] = w["Jumlah Murid"] / w["Jumlah Guru"]
    tren = pd.DataFrame({
        "Tahun Ajaran": list(w["Tahun Ajaran"]) + list(d["rasio_tahun"].index),
        "Rasio": list(w["Rasio"]) + list(d["rasio_tahun"]["Rasio"]),
        "Seri": [pilih] * len(w) + ["Provinsi"] * len(d["rasio_tahun"]),
    })
    fig2 = px.line(tren, x="Tahun Ajaran", y="Rasio", color="Seri", markers=True, template="plotly_white",
                   color_discrete_map={pilih: WARNA[kat], "Provinsi": "#7f7f7f"})
    fig2.update_traces(line=dict(width=3), marker=dict(size=10))
    fig2.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), legend_title_text="",
                       font=dict(family="Inter, sans-serif"))
    fig2.update_yaxes(title="Murid per guru")
    st.plotly_chart(fig2, width="stretch")

    tabel = w[["Tahun Ajaran", "Jumlah Sekolah", "Jumlah Guru", "Jumlah Murid", "Rasio"]]
    st.dataframe(tabel, hide_index=True, width="stretch",
                 column_config={"Rasio": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Rasio per tahun ajaran = jumlah murid dibagi jumlah guru pada tahun tersebut. Kategori sendiri memakai rata-rata tiga tahun ajaran.")


# =====================================================================
# HALAMAN 4 - METODE DAN EVALUASI
# =====================================================================
@st.cache_data(show_spinner=False)
def evaluasi_k(rata: pd.DataFrame, fitur: tuple, k_maks: int = 10) -> pd.DataFrame:
    """SSE (Elbow) dan Silhouette untuk k = 2 sampai k_maks, dengan pengaturan yang sama seperti notebook."""
    X = MinMaxScaler().fit_transform(rata[list(fitur)])
    baris = []
    for k in range(2, k_maks + 1):
        km = KMeans(n_clusters=k, init="random", n_init=10, max_iter=300, random_state=42).fit(X)
        ukuran = sorted(np.bincount(km.labels_), reverse=True)
        baris.append({
            "k": k,
            "SSE": km.inertia_,
            "Silhouette": silhouette_score(X, km.labels_),
            "Ukuran klaster": ", ".join(str(int(u)) for u in ukuran),
            "Ada klaster 1 anggota": "Ya" if min(ukuran) == 1 else "Tidak",
        })
    return pd.DataFrame(baris)


def halaman_metode(d: dict, df: pd.DataFrame, nama_model: str, fitur: tuple) -> None:
    bagian("METODE DAN EVALUASI", "Seberapa dapat dipercaya hasil ini?",
           "Halaman ini terbuka tentang kekuatan dan keterbatasan model, bukan hanya angka terbaiknya.")

    t1, t2, t3, t4 = st.tabs(["Penentuan jumlah kelompok", "Kestabilan", "Uji tanpa outlier", "Keterbatasan"])

    with t1:
        st.write(f"Tampilan: **{nama_model}**. Variabel: {', '.join(fitur)}.")
        ev = evaluasi_k(d["rata"], tuple(fitur))
        c1, c2 = st.columns(2)
        with c1:
            fe = px.line(ev, x="k", y="SSE", markers=True, template="plotly_white", title="Metode Elbow (SSE)")
            fe.add_vline(x=3, line_dash="dash", line_color="#cb181d", annotation_text="k = 3")
            fe.update_traces(line=dict(color="#1f6fb2", width=3), marker=dict(size=9))
            fe.update_layout(height=380, margin=dict(l=0, r=10, t=50, b=0), font=dict(family="Inter, sans-serif"))
            st.plotly_chart(fe, width="stretch")
        with c2:
            fs = px.line(ev, x="k", y="Silhouette", markers=True, template="plotly_white", title="Silhouette Coefficient")
            fs.add_vline(x=3, line_dash="dash", line_color="#cb181d", annotation_text="k = 3")
            fs.add_hline(y=0.25, line_dash="dot", line_color="#7f7f7f", annotation_text="batas 0,25")
            fs.update_traces(line=dict(color="#27a3a3", width=3), marker=dict(size=9))
            fs.update_layout(height=380, margin=dict(l=0, r=10, t=50, b=0), font=dict(family="Inter, sans-serif"))
            st.plotly_chart(fs, width="stretch")
        st.dataframe(ev, hide_index=True, width="stretch",
                     column_config={"SSE": st.column_config.NumberColumn(format="%.4f"),
                                    "Silhouette": st.column_config.NumberColumn(format="%.4f")})
        st.markdown(
            "**Cara membaca:** k = 3 dipilih karena tekukan Elbow berada di sana, belum ada klaster beranggota satu wilayah, "
            "dan sesuai dengan tiga kategori (kekurangan, cukup, surplus). Pada k = 2 nilai Silhouette lebih tinggi, "
            "tetapi hanya menghasilkan dua kelompok. Tidak ada nilai Silhouette yang mencapai 0,51, sehingga struktur klaster "
            "dilaporkan sebagai lemah (di atas 0,25), bukan kuat."
        )
        st.caption("Tabel dihitung langsung dengan pengaturan notebook (Min-Max, init random, n_init = 10, random_state = 42).")

    with t2:
        s = d["stabil"]
        a = s[s["n_init"] == 10].iloc[0]
        b = s[s["n_init"] == 1].iloc[0]
        st.write("Uji dilakukan pada **model utama (4 variabel)** dengan 100 nilai random_state berbeda. "
                 "Hasil acuan dibandingkan dengan hasil tiap percobaan.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Wilayah sekategori (n_init = 10)", f"{angka_id(a['Wilayah satu kategori rata-rata (%)'], 1)}%")
        m2.metric("ARI rata-rata (n_init = 10)", angka_id(a["ARI rata-rata"], 3))
        m3.metric("Percobaan identik (n_init = 10)", f"{int(a['Percobaan identik dengan acuan (%)'])} dari 100")
        n1, n2, n3 = st.columns(3)
        n1.metric("Wilayah sekategori (n_init = 1)", f"{angka_id(b['Wilayah satu kategori rata-rata (%)'], 1)}%")
        n2.metric("ARI rata-rata (n_init = 1)", angka_id(b["ARI rata-rata"], 3))
        n3.metric("Nilai SSE berbeda (n_init = 1)", int(b["Jumlah nilai SSE berbeda"]))
        st.dataframe(s, hide_index=True, width="stretch")
        st.markdown(
            "**Cara membaca:** dengan n_init = 10, hasil hampir selalu sama. Hanya ada dua solusi, dan perbedaannya terletak pada "
            "satu wilayah (Bandung Barat) yang berada di perbatasan antara Kekurangan dan Surplus. "
            "Dengan n_init = 1 hasil jauh kurang stabil. Karena itu pengaturan n_init = 10 dipakai."
        )

    with t3:
        st.write("Tiga wilayah outlier (Bogor, Bekasi, Kota Bandung) dikeluarkan, lalu K-Means dijalankan ulang pada 24 wilayah sisanya.")
        uji = pd.DataFrame({
            "Model": ["Model utama (4 variabel)", "Model pembanding (2 variabel)"],
            "Silhouette": [0.3478, 0.4177],
            "ARI terhadap hasil awal": [0.528, 1.000],
            "Wilayah sekategori": ["11 dari 24 (45,8%)", "24 dari 24 (100%)"],
        })
        st.dataframe(uji, hide_index=True, width="stretch",
                     column_config={"Silhouette": st.column_config.NumberColumn(format="%.4f"),
                                    "ARI terhadap hasil awal": st.column_config.NumberColumn(format="%.3f")})
        st.markdown(
            "**Cara membaca:** model 4 variabel **tidak stabil** terhadap pengeluaran outlier (kurang dari separuh wilayah tetap sekategori, "
            "ukuran klaster berubah menjadi 4, 10, 10). Model 2 variabel **stabil** (seluruh wilayah tetap sekategori). "
            "Ini mendukung penyediaan model 2 variabel sebagai pembanding."
        )

    with t4:
        kor = d["rata"][["Rata-rata Sekolah", "Rata-rata Guru", "Rata-rata Murid"]].corr()
        pas = [kor.iloc[0, 1], kor.iloc[0, 2], kor.iloc[1, 2]]
        html(f"""
        <div class="catatan">
        <ul>
        <li><b>Struktur klaster lemah:</b> Silhouette rata-rata model utama 0,375, di atas 0,25 tetapi di bawah 0,51. Batas antarkelompok tidak tegas.</li>
        <li><b>Label berasal dari rata-rata rasio:</b> kategori Kekurangan, Cukup, dan Surplus ditentukan dari urutan rata-rata rasio tiap klaster, sehingga urutannya otomatis benar. Itu bukan bukti bahwa kelompok terpisah dengan jelas.</li>
        <li><b>Kelompok Cukup beragam:</b> berisi wilayah besar dengan rasio 16,70 sampai 21,25, sehingga sebagian anggotanya rasionya lebih tinggi atau lebih rendah daripada anggota kelompok lain.</li>
        <li><b>Dipengaruhi ukuran wilayah:</b> jumlah sekolah, guru, dan murid berkorelasi sangat tinggi (r = {angka_id(min(pas), 3)} sampai {angka_id(max(pas), 3)}), sedangkan rasio hanya berkorelasi 0,19 sampai 0,30 dengan ketiganya.</li>
        <li><b>Sensitif terhadap outlier:</b> model 4 variabel berubah banyak saat Bogor, Bekasi, dan Kota Bandung dikeluarkan.</li>
        <li><b>Data kuantitatif:</b> tidak membedakan status kepegawaian, kualifikasi, atau mata pelajaran guru, dan dirata-ratakan tiga tahun ajaran.</li>
        <li><b>Bahan pertimbangan:</b> hasil ini bukan standar resmi kebutuhan guru dan bukan keputusan otomatis.</li>
        </ul>
        </div>
        """)


# =====================================================================
# HALAMAN 5 - UNDUH
# =====================================================================
def halaman_unduh(d: dict, df: pd.DataFrame, nama_model: str, perbatasan: dict) -> None:
    bagian("UNDUH", "Unduh data dan hasil", f"Hasil pengelompokan mengikuti tampilan saat ini: <b>{nama_model}</b>.")

    def csv(x: pd.DataFrame) -> bytes:
        return x.to_csv(index=False).encode("utf-8-sig")

    hasil = df[["Kabupaten/Kota", "Rata-rata Sekolah", "Rata-rata Guru", "Rata-rata Murid",
                "Rasio Guru-Murid", "Label", "Silhouette"]].rename(columns={"Label": "Kategori"}).copy()
    hasil["Wilayah perbatasan"] = hasil["Kabupaten/Kota"].map(lambda x: "Ya" if x in perbatasan else "Tidak")
    hasil = hasil.sort_values(["Kategori", "Rasio Guru-Murid"], ascending=[True, False])

    item = [
        ("Hasil pengelompokan (tampilan saat ini)", "Kategori, rasio, Silhouette, dan penanda wilayah perbatasan.",
         hasil, "hasil_pengelompokan.csv"),
        ("Data rata-rata 27 wilayah", "Rata-rata sekolah, guru, murid, dan rasio tiga tahun ajaran.",
         d["rata"], "data_rata_rata_27wilayah.csv"),
        ("Data gabungan 81 baris", "Data per kabupaten/kota per tahun ajaran dari BPS.",
         d["long"], "data_gabungan_81baris.csv"),
        ("Hasil uji kestabilan", "Perbandingan n_init = 10 dan n_init = 1 (100 percobaan).",
         d["stabil"], "hasil_uji_kestabilan.csv"),
    ]
    for kol, (judul, isi, data_x, nama_file) in zip(st.columns(2), item[:2]):
        with kol:
            html(f'<div class="kartu" style="min-height:120px"><div class="kartu-judul">{judul}</div><div class="kartu-isi">{isi}</div></div>')
            st.download_button("Unduh CSV", csv(data_x), file_name=nama_file, mime="text/csv", key=f"unduh_{nama_file}")
    st.write("")
    for kol, (judul, isi, data_x, nama_file) in zip(st.columns(2), item[2:]):
        with kol:
            html(f'<div class="kartu" style="min-height:120px"><div class="kartu-judul">{judul}</div><div class="kartu-isi">{isi}</div></div>')
            st.download_button("Unduh CSV", csv(data_x), file_name=nama_file, mime="text/csv", key=f"unduh_{nama_file}")

    st.caption("Sumber data: BPS Provinsi Jawa Barat. Mohon sebutkan sumber bila data atau hasil ini dipakai kembali.")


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

    if mode == MODE_UTAMA:
        fitur_aktif = tuple(FITUR)
    elif mode == MODE_PEMBANDING:
        fitur_aktif = tuple(FITUR_PEMBANDING)
    else:
        fitur_aktif = tuple(f for f in FITUR if f in terpilih)

    if halaman == "Beranda":
        halaman_beranda(data, df, deskripsi, perbatasan)
    elif halaman == "Hasil Pengelompokan":
        halaman_hasil(data, df, deskripsi, perbatasan)
    elif halaman == "Detail Wilayah":
        halaman_detail(data, df, perbatasan)
    elif halaman == "Metode dan Evaluasi":
        halaman_metode(data, df, deskripsi, fitur_aktif)
    else:
        halaman_unduh(data, df, deskripsi, perbatasan)

    html(
        '<div class="footer">Sumber data: BPS Provinsi Jawa Barat, Jumlah Sekolah, Guru, dan Murid SMA di bawah Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi '
        "menurut Kabupaten/Kota, tahun ajaran 2023/2024 sampai 2025/2026. Metode: K-Means dengan kerangka CRISP-DM. "
        "Rifqi Surya Permana, Universitas Bhayangkara Jakarta Raya.</div>"
    )


main()