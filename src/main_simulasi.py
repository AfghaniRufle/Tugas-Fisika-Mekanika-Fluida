# -*- coding: utf-8 -*-
"""
main_simulasi.py  --  SATU-SATUNYA FILE APLIKASI
=================================================================
Validasi Hukum Stokes dan Koreksi Oseen-Dinding pada Kecepatan
Terminal Bola Jatuh dalam Gliserin  (Tugas Mekanika Fluida)

Dashboard Streamlit; tiga model keadaan tunak (aljabar, TANPA ODE):
  Model 1 : Stokes murni
  Model 2 : Stokes + koreksi Oseen
  Model 3 : Stokes + koreksi Oseen + koreksi dinding (deret Faxen)

STRUKTUR FILE INI
  Bagian 1  Fungsi model murni (tanpa Streamlit; type hints + docstring)
  Bagian 2  Fungsi bantu data/validasi (CSV pembanding, metrik RMSE dst.)
  Bagian 3  Antarmuka Streamlit (dashboard)
  Bagian 4  Tes pytest (fungsi test_*)  -- dijalankan lewat: pytest main_simulasi.py

-----------------------------------------------------------------
REQUIREMENTS  (salin ke requirements.txt bila perlu)
-----------------------------------------------------------------
    streamlit>=1.30
    numpy>=1.24
    pandas>=2.0
    plotly>=5.18
    matplotlib>=3.7
    pytest>=7.4

CARA PAKAI
    1) (opsional) python -m venv .venv  lalu aktifkan
    2) pip install streamlit numpy pandas plotly matplotlib pytest
    3) streamlit run main_simulasi.py          # menjalankan dashboard
    4) pytest main_simulasi.py -v              # menjalankan tes
-----------------------------------------------------------------
"""
from __future__ import annotations

import inspect
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # backend tanpa layar, aman untuk server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

ArrayLike = Union[float, Sequence[float], np.ndarray]

G_STANDAR: float = 9.81  # m/s^2

NAMA_MODEL: Dict[int, str] = {
    1: "Model 1 - Stokes",
    2: "Model 2 - Stokes + Oseen",
    3: "Model 3 - Stokes + Oseen + Dinding",
}
KUNCI_V: Dict[int, str] = {1: "v_S", 2: "v_O", 3: "v_OW"}
KUNCI_RE: Dict[int, str] = {1: "Re_S", 2: "Re_O", 3: "Re_OW"}
WARNA: Dict[int, str] = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}


# =====================================================================
# BAGIAN 1 - FUNGSI MODEL MURNI (tanpa Streamlit)
# =====================================================================
def _arr(x: ArrayLike) -> np.ndarray:
    """Ubah masukan menjadi array float NumPy."""
    return np.asarray(x, dtype=float)


def kecepatan_stokes(d: ArrayLike, rho_s: ArrayLike, rho_f: ArrayLike,
                     mu: ArrayLike, g: ArrayLike = G_STANDAR) -> np.ndarray:
    """Model 1: kecepatan terminal Stokes  v_S = g d^2 (rho_s - rho_f) / (18 mu).

    Args:
        d: diameter bola [m].
        rho_s: rapat massa bola [kg/m3].
        rho_f: rapat massa fluida [kg/m3].
        mu: viskositas dinamis [Pa.s].
        g: percepatan gravitasi [m/s2].

    Returns:
        Kecepatan terminal v_S [m/s].
    """
    d, rho_s, rho_f, mu, g = map(_arr, (d, rho_s, rho_f, mu, g))
    return g * d ** 2 * (rho_s - rho_f) / (18.0 * mu)


def bilangan_reynolds(v: ArrayLike, d: ArrayLike, rho_f: ArrayLike,
                      mu: ArrayLike) -> np.ndarray:
    """Bilangan Reynolds berbasis diameter  Re = rho_f v d / mu  (tanpa dimensi)."""
    v, d, rho_f, mu = map(_arr, (v, d, rho_f, mu))
    return rho_f * v * d / mu


def cd_teoretis(Re: ArrayLike) -> np.ndarray:
    """Koefisien hambat teoretis rezim Stokes  C_D = 24 / Re  (hanya referensi).

    Re = 0 menghasilkan inf (tanpa galat pembagian nol).
    """
    Re = _arr(Re)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 24.0 / Re


def faktor_dinding_K(lam: ArrayLike) -> np.ndarray:
    """Faktor koreksi dinding (deret Faxen, 3 suku):

        K = 1 / (1 - 2.104 lam + 2.089 lam^3 - 0.948 lam^5),   lam = d / D

    K >= 1 adalah pengali gaya hambat akibat dinding tabung; K -> 1 saat lam -> 0.
    """
    lam = _arr(lam)
    penyebut = 1.0 - 2.104 * lam + 2.089 * lam ** 3 - 0.948 * lam ** 5
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / penyebut


def kecepatan_oseen(d: ArrayLike, rho_s: ArrayLike, rho_f: ArrayLike,
                    mu: ArrayLike, g: ArrayLike = G_STANDAR) -> np.ndarray:
    """Model 2: Stokes + Oseen.

        v_tO = (8 mu / (3 rho_f d)) * (sqrt(1 + 0.75 Re_S) - 1)

    Diimplementasikan dalam bentuk ekuivalen yang stabil secara numerik untuk
    Re kecil:  v_tO = 2 v_S / (1 + sqrt(1 + 0.75 Re_S)).
    """
    d, rho_f, mu = _arr(d), _arr(rho_f), _arr(mu)
    v_s = kecepatan_stokes(d, rho_s, rho_f, mu, g)
    re_s = bilangan_reynolds(v_s, d, rho_f, mu)
    with np.errstate(invalid="ignore"):
        return 2.0 * v_s / (1.0 + np.sqrt(1.0 + 0.75 * re_s))


def kecepatan_oseen_dinding(d: ArrayLike, rho_s: ArrayLike, rho_f: ArrayLike,
                            mu: ArrayLike, D: ArrayLike,
                            g: ArrayLike = G_STANDAR) -> np.ndarray:
    """Model 3: Stokes + Oseen + koreksi dinding.

        lam = d / D
        v_tOW = (8 mu / (3 rho_f d)) * (sqrt(1 + 0.75 Re_S / K) - 1)

    Bentuk ekuivalen stabil:  v_tOW = 2 v_S / (K (1 + sqrt(1 + 0.75 Re_S / K))).
    Hasil NaN bila lam <= 0 atau lam >= 1 (bola tidak muat dalam tabung).
    """
    d, rho_f, mu, D = map(_arr, (d, rho_f, mu, D))
    v_s = kecepatan_stokes(d, rho_s, rho_f, mu, g)
    re_s = bilangan_reynolds(v_s, d, rho_f, mu)
    lam = d / D
    K = faktor_dinding_K(lam)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = 2.0 * v_s / (K * (1.0 + np.sqrt(1.0 + 0.75 * re_s / K)))
    return np.where((lam > 0) & (lam < 1), v, np.nan)


def hitung_model(d: ArrayLike, rho_s: ArrayLike, rho_f: ArrayLike, mu: ArrayLike,
                 D: Optional[ArrayLike] = None,
                 g: ArrayLike = G_STANDAR) -> Dict[str, np.ndarray]:
    """Hitung ketiga model sekaligus (semua dalam satuan SI, boleh vektor).

    Args:
        d, rho_s, rho_f, mu, g: lihat kecepatan_stokes (boleh array; di-broadcast).
        D: diameter dalam tabung [m]; None -> Model 3 tidak dihitung (NaN).

    Returns:
        Kamus array: v_S, Re_S, v_O, Re_O, lam, K, v_OW, Re_OW (semua SI).
    """
    d, rho_s, rho_f, mu, g = np.broadcast_arrays(*[np.atleast_1d(_arr(x)) for x in (d, rho_s, rho_f, mu, g)])
    v_s = kecepatan_stokes(d, rho_s, rho_f, mu, g)
    re_s = bilangan_reynolds(v_s, d, rho_f, mu)
    v_o = kecepatan_oseen(d, rho_s, rho_f, mu, g)
    re_o = bilangan_reynolds(v_o, d, rho_f, mu)
    nan = np.full_like(v_s, np.nan, dtype=float)
    if D is None:
        lam, K, v_ow, re_ow = nan, nan.copy(), nan.copy(), nan.copy()
    else:
        D_b = np.broadcast_to(_arr(D), v_s.shape)
        lam = d / D_b
        ok = (lam > 0) & (lam < 1)
        K = np.where(ok, faktor_dinding_K(lam), np.nan)
        v_ow = kecepatan_oseen_dinding(d, rho_s, rho_f, mu, D_b, g)
        re_ow = bilangan_reynolds(v_ow, d, rho_f, mu)
    return {"v_S": v_s, "Re_S": re_s, "v_O": v_o, "Re_O": re_o,
            "lam": lam, "K": K, "v_OW": v_ow, "Re_OW": re_ow}


def validasi_parameter(d_mm: float, rho_s: float, rho_f: float, mu: float,
                       g: float, D_mm: Optional[float] = None) -> List[str]:
    """Periksa masukan; kembalikan daftar pesan galat (kosong = valid).

    D_mm hanya diperiksa bila diberikan (yaitu bila Model 3 dipakai).
    """
    pesan: List[str] = []
    nama = {"diameter bola d": d_mm, "rapat massa bola rho_s": rho_s,
            "rapat massa fluida rho_f": rho_f, "viskositas mu": mu,
            "percepatan gravitasi g": g}
    if D_mm is not None:
        nama["diameter tabung D"] = D_mm
    for label, nilai in nama.items():
        if not np.isfinite(nilai):
            pesan.append(f"Nilai {label} harus berupa angka yang valid.")
        elif nilai <= 0:
            pesan.append(f"Nilai {label} harus lebih besar dari nol (tidak boleh nol atau negatif).")
    if not pesan and D_mm is not None and d_mm >= D_mm:
        pesan.append(f"Diameter bola (d = {d_mm:g} mm) harus lebih kecil dari diameter tabung (D = {D_mm:g} mm).")
    return pesan


def bola_tenggelam(rho_s: float, rho_f: float) -> bool:
    """True bila bola lebih rapat daripada fluida (bola tenggelam)."""
    return rho_s > rho_f


def peringatan_validitas(Re: Dict[int, float], lam: Optional[float],
                         model_dipilih: Sequence[int], singkat: bool = False) -> List[Tuple[str, str]]:
    """Daftar peringatan otomatis (tingkat, pesan).

    Aturan: Re > 1 -> Stokes tidak valid; Re > 0,1 (Model 2/3) -> Oseen mulai
    tidak akurat; lam > 0,1 (Model 3) -> koreksi dinding Faxen kurang akurat.
    Tingkat: "error" atau "warning". singkat=True -> kode pendek untuk tabel.
    """
    out: List[Tuple[str, str]] = []
    for m in model_dipilih:
        r = Re.get(m, np.nan)
        if not np.isfinite(r):
            continue
        if r > 1:
            out.append(("error", "Re>1" if singkat else
                        f"{NAMA_MODEL[m]}: Re = {r:.3g} > 1 -> Hukum Stokes tidak valid."))
        if r > 0.1 and m in (2, 3):
            out.append(("warning", "Re>0,1" if singkat else
                        f"{NAMA_MODEL[m]}: Re = {r:.3g} > 0,1 -> Koreksi Oseen mulai tidak akurat."))
        if r > 0.1 and m == 1 and not singkat:
            out.append(("warning", f"{NAMA_MODEL[m]}: Re = {r:.3g} > 0,1 -> koreksi inersia (Oseen) mulai berpengaruh; "
                                   "Stokes murni cenderung melebih-lebihkan v_t."))
    if 3 in model_dipilih and lam is not None and np.isfinite(lam) and lam > 0.1:
        out.append(("warning", "lam>0,1" if singkat else
                    f"lambda = {lam:.3g} > 0,1 -> Koreksi dinding Faxen kurang akurat."))
    return out


# ---------------------------------------------------------------------
# Metrik galat
# ---------------------------------------------------------------------
def error_relatif_persen(v_model: ArrayLike, v_ref: ArrayLike) -> np.ndarray:
    """Galat relatif per titik (%) = (v_model - v_ref) / v_ref * 100."""
    v_model, v_ref = _arr(v_model), _arr(v_ref)
    if np.any(v_ref <= 0):
        raise ValueError("Semua nilai v_ref harus > 0 untuk menghitung galat relatif.")
    return (v_model - v_ref) / v_ref * 100.0


def rmse(v_model: ArrayLike, v_ref: ArrayLike) -> float:
    """RMSE = sqrt(mean((v_model - v_ref)^2)), satuan sama dengan masukan."""
    v_model, v_ref = _arr(v_model), _arr(v_ref)
    return float(np.sqrt(np.mean((v_model - v_ref) ** 2)))


def rrmse_persen(v_model: ArrayLike, v_ref: ArrayLike) -> float:
    """RRMSE (%) = sqrt(mean(((v_model - v_ref)/v_ref)^2)) * 100."""
    v_model, v_ref = _arr(v_model), _arr(v_ref)
    if np.any(v_ref <= 0):
        raise ValueError("Semua nilai v_ref harus > 0 untuk menghitung RRMSE.")
    return float(np.sqrt(np.mean(((v_model - v_ref) / v_ref) ** 2)) * 100.0)


def mape_persen(v_model: ArrayLike, v_ref: ArrayLike) -> float:
    """MAPE (%) = mean(|v_model - v_ref| / v_ref) * 100."""
    return float(np.mean(np.abs(error_relatif_persen(v_model, v_ref))))


# =====================================================================
# BAGIAN 2 - FUNGSI BANTU DATA (CSV pembanding, tabel)
# =====================================================================
KOLOM_WAJIB = ["d_mm", "v_ref_mm_per_s"]
KOLOM_OPSIONAL = ["D_mm", "mu", "rho_f", "rho_s"]


def buat_csv_dummy() -> str:
    """CSV contoh berisi data DUMMY (bukan data penelitian).

    Nilai dibangkitkan dari Model 3 lalu dikalikan faktor tetap (pseudo-derau)
    agar contoh bersifat deterministik.
    """
    d = np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    faktor = np.array([1.012, 0.985, 1.021, 0.978, 1.008, 0.992, 1.015, 0.970])
    h = hitung_model(d / 1000, 2500.0, 1260.0, 1.0, 0.05, G_STANDAR)
    v_ref = np.round(h["v_OW"] * 1000 * faktor, 3)
    df = pd.DataFrame({
        "d_mm": d, "v_ref_mm_per_s": v_ref,
        "D_mm": 50.0, "mu": 1.0, "rho_f": 1260.0, "rho_s": 2500.0,
        "keterangan": "DUMMY - bukan data penelitian",
    })
    return df.to_csv(index=False)


def baca_csv_pembanding(sumber: Union[str, bytes, io.IOBase],
                        default: Dict[str, float]) -> Tuple[pd.DataFrame, List[str]]:
    """Baca CSV pembanding dan lengkapi kolom opsional dengan nilai default.

    Args:
        sumber: teks CSV, bytes, atau objek berkas.
        default: nilai pengganti untuk kolom opsional {D_mm, mu, rho_f, rho_s}.

    Returns:
        (DataFrame bersih berkolom d_mm, v_ref_mm_per_s, D_mm, mu, rho_f, rho_s;
         daftar catatan/peringatan).

    Raises:
        ValueError: bila kolom wajib tidak ada atau tidak ada baris valid.
    """
    if isinstance(sumber, bytes):
        sumber = sumber.decode("utf-8-sig")
    if isinstance(sumber, str):
        sumber = io.StringIO(sumber)
    try:
        mentah = pd.read_csv(sumber, sep=None, engine="python", dtype=str)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Berkas CSV tidak dapat dibaca: {exc}") from exc

    # d_mm (diameter bola) dan D_mm (diameter tabung) hanya beda huruf besar/kecil,
    # maka keduanya dicocokkan PERSIS (peka huruf); kolom lain tidak peka huruf.
    persis = {c.strip(): c for c in mentah.columns}
    longgar = {c.strip().lower(): c for c in mentah.columns}
    PERSIS_SAJA = {"d_mm", "D_mm"}

    def cari(nama: str) -> Optional[str]:
        if nama in persis:
            return persis[nama]
        return None if nama in PERSIS_SAJA else longgar.get(nama.lower())

    catatan: List[str] = []
    hilang = [k for k in KOLOM_WAJIB if cari(k) is None]
    if hilang:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(hilang) +
                         ". Kolom wajib: d_mm (huruf kecil), v_ref_mm_per_s.")

    def angka(nama: str) -> pd.Series:
        s = mentah[cari(nama)].astype(str).str.strip().str.replace(",", ".", regex=False)
        return pd.to_numeric(s, errors="coerce")

    df = pd.DataFrame({k: angka(k) for k in KOLOM_WAJIB})
    for k in KOLOM_OPSIONAL:
        if cari(k) is not None:
            df[k] = angka(k)
            n_kosong = int(df[k].isna().sum())
            if n_kosong:
                catatan.append(f"Kolom {k}: {n_kosong} sel kosong/tidak valid diisi nilai default sidebar ({default[k]:g}).")
                df[k] = df[k].fillna(default[k])
        else:
            df[k] = default[k]
            catatan.append(f"Kolom {k} tidak ada; dipakai nilai sidebar ({default[k]:g}) untuk semua baris.")

    n0 = len(df)
    valid = df[["d_mm", "v_ref_mm_per_s"] + KOLOM_OPSIONAL].gt(0).all(axis=1) & df.notna().all(axis=1)
    valid &= df["rho_s"] > df["rho_f"]
    df = df[valid].reset_index(drop=True)
    if len(df) < n0:
        catatan.append(f"{n0 - len(df)} baris dibuang (nilai kosong, nol/negatif, atau rho_s <= rho_f).")
    if df.empty:
        raise ValueError("Tidak ada baris data yang valid pada berkas CSV.")
    return df, catatan


def bandingkan_dengan_data(df: pd.DataFrame, g: float,
                           model_dipilih: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Bandingkan model terpilih dengan data pembanding.

    Args:
        df: keluaran baca_csv_pembanding (satuan mm, Pa.s, kg/m3).
        g: gravitasi [m/s2].
        model_dipilih: subset {1, 2, 3}.

    Returns:
        (tabel per titik, tabel ringkasan metrik). Metrik dihitung pada baris
        yang valid untuk SEMUA model terpilih (agar adil).
    """
    pakai3 = 3 in model_dipilih
    h = hitung_model(df["d_mm"].to_numpy() / 1000, df["rho_s"].to_numpy(), df["rho_f"].to_numpy(),
                     df["mu"].to_numpy(), df["D_mm"].to_numpy() / 1000 if pakai3 else None, g)
    v_ref = df["v_ref_mm_per_s"].to_numpy()
    hasil = df.copy()
    mask = np.ones(len(df), dtype=bool)
    for m in model_dipilih:
        v_mm = h[KUNCI_V[m]] * 1000
        hasil[f"v_model{m}_mm_per_s"] = v_mm
        hasil[f"Re_model{m}"] = h[KUNCI_RE[m]]
        hasil[f"galat_rel_model{m}_persen"] = (v_mm - v_ref) / v_ref * 100
        mask &= np.isfinite(v_mm)
    hasil["dipakai_metrik"] = mask
    baris = []
    for m in model_dipilih:
        vm, vr = hasil.loc[mask, f"v_model{m}_mm_per_s"].to_numpy(), v_ref[mask]
        if len(vm) == 0:
            continue
        baris.append({"Model": NAMA_MODEL[m], "N titik": int(mask.sum()),
                      "RMSE (mm/s)": rmse(vm, vr), "RRMSE (%)": rrmse_persen(vm, vr),
                      "MAPE (%)": mape_persen(vm, vr)})
    return hasil, pd.DataFrame(baris)


@dataclass(frozen=True)
class Parameter:
    """Kumpulan parameter masukan dari sidebar (satuan seperti pada UI)."""
    d_mm: float
    rho_s: float
    rho_f: float
    mu: float
    D_mm: float
    g: float
    model_dipilih: Tuple[int, ...]

    @property
    def pakai3(self) -> bool:
        return 3 in self.model_dipilih

    @property
    def D_m(self) -> Optional[float]:
        return self.D_mm / 1000 if self.pakai3 else None


def tabel_ringkas(hasil: Dict[str, np.ndarray], model_dipilih: Sequence[int]) -> pd.DataFrame:
    """Tabel hasil satu set parameter (indeks 0 dari tiap array)."""
    v_s = float(hasil["v_S"][0])
    baris = []
    for m in model_dipilih:
        v, re_ = float(hasil[KUNCI_V[m]][0]), float(hasil[KUNCI_RE[m]][0])
        baris.append({"Model": NAMA_MODEL[m], "v_t (m/s)": v, "v_t (mm/s)": v * 1000, "Re": re_,
                      "C_D = 24/Re (referensi)": float(cd_teoretis(re_)),
                      "Penyimpangan vs Model 1 (%)": (v - v_s) / v_s * 100})
    return pd.DataFrame(baris)


def hitung_rentang(d_mm: np.ndarray, p: Parameter) -> pd.DataFrame:
    """Tabel numerik untuk rentang diameter (kolom bernama baku, satuan mm, mm/s)."""
    h = hitung_model(d_mm / 1000, p.rho_s, p.rho_f, p.mu, p.D_m, p.g)
    df = pd.DataFrame({
        "d_mm": d_mm, "d2_mm2": d_mm ** 2, "lam": h["lam"], "K": h["K"],
        "v1": h["v_S"] * 1000, "v2": h["v_O"] * 1000, "v3": h["v_OW"] * 1000,
        "Re1": h["Re_S"], "Re2": h["Re_O"], "Re3": h["Re_OW"],
    })
    df["dev2_vs1"] = (df["v2"] - df["v1"]) / df["v1"] * 100
    df["dev3_vs1"] = (df["v3"] - df["v1"]) / df["v1"] * 100
    df["err1_vs3"] = (df["v1"] - df["v3"]) / df["v3"] * 100
    df["err2_vs3"] = (df["v2"] - df["v3"]) / df["v3"] * 100
    flags = []
    for _, r in df.iterrows():
        w = peringatan_validitas({1: r.Re1, 2: r.Re2, 3: r.Re3}, r.lam, p.model_dipilih, singkat=True)
        flags.append("; ".join(sorted({t for _, t in w})))
    df["peringatan"] = flags
    return df


# =====================================================================
# BAGIAN 3 - ANTARMUKA STREAMLIT
# =====================================================================
PRESET_BOLA: Dict[str, Optional[float]] = {"Kaca": 2500.0, "Baja": 7800.0, "Marmer": 2700.0, "Kustom": None}
# Nilai gliserol ~100 % (perkiraan pustaka; SANGAT peka kadar air -> ganti dengan hasil ukurmu)
PRESET_FLUIDA: Dict[str, Optional[Tuple[float, float]]] = {
    "Default tugas (1260 kg/m3; 1,0 Pa.s)": (1260.0, 1.0),
    "Gliserin 10 C (perkiraan)": (1267.0, 3.9),
    "Gliserin 15 C (perkiraan)": (1264.0, 2.33),
    "Gliserin 20 C (perkiraan)": (1261.0, 1.41),
    "Gliserin 25 C (perkiraan)": (1258.0, 0.95),
    "Gliserin 30 C (perkiraan)": (1255.0, 0.612),
    "Gliserin 40 C (perkiraan)": (1249.0, 0.284),
    "Kustom": None,
}
DEFAULTS: Dict[str, float] = {"d_mm": 4.0, "rho_s": 2500.0, "rho_f": 1260.0, "mu": 1.0,
                              "D_mm": 50.0, "g": 9.81, "d_min": 1.0, "d_max": 10.0, "d_step": 0.5}


def _lebar(func) -> dict:
    """Argumen lebar penuh yang kompatibel lintas versi Streamlit."""
    try:
        p = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    if "width" in p and p["width"].default == "stretch":
        return {"width": "stretch"}
    if "use_container_width" in p:
        return {"use_container_width": True}
    return {}


def tampil_plotly(fig: go.Figure) -> None:
    st.plotly_chart(fig, **_lebar(st.plotly_chart))


def tampil_tabel(df: pd.DataFrame, kolom_angka: Optional[Sequence[str]] = None) -> None:
    cfg = {c: st.column_config.NumberColumn(format="%.5g") for c in (kolom_angka or [])}
    st.dataframe(df, hide_index=True, column_config=cfg, **_lebar(st.dataframe))


def input_parameter(label: str, key: str, vmin: float, vmax: float, step: float,
                    fmt: str, satuan: str, disabled: bool = False, bantuan: Optional[str] = None) -> float:
    """Kotak angka (bisa diketik) + slider yang saling sinkron. Mengembalikan nilai."""
    nilai = float(st.session_state[key])
    st.session_state[key + "_n"] = nilai
    st.session_state[key + "_s"] = float(min(max(nilai, vmin), vmax))

    def dari_angka() -> None:
        st.session_state[key] = float(st.session_state[key + "_n"])

    def dari_slider() -> None:
        st.session_state[key] = float(st.session_state[key + "_s"])

    st.number_input(f"{label} [{satuan}]", min_value=1e-9, step=float(step), format=fmt,
                    key=key + "_n", on_change=dari_angka, disabled=disabled, help=bantuan)
    st.slider(label, min_value=float(vmin), max_value=float(vmax), step=float(step), key=key + "_s",
              on_change=dari_slider, disabled=disabled, label_visibility="collapsed")
    return float(st.session_state[key])


def _init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, float(v))
    st.session_state.setdefault("preset_bola", "Kaca")
    st.session_state.setdefault("preset_fluida", list(PRESET_FLUIDA)[0])


def _pilih_bola() -> None:
    nilai = PRESET_BOLA[st.session_state["preset_bola"]]
    if nilai is not None:
        st.session_state["rho_s"] = float(nilai)


def _pilih_fluida() -> None:
    nilai = PRESET_FLUIDA[st.session_state["preset_fluida"]]
    if nilai is not None:
        st.session_state["rho_f"], st.session_state["mu"] = float(nilai[0]), float(nilai[1])


def sidebar_parameter() -> Parameter:
    """Bangun sidebar dan kembalikan Parameter (menghentikan aplikasi bila tidak valid)."""
    with st.sidebar:
        st.header("Pengaturan")
        model_dipilih = st.multiselect(
            "Model yang dipakai", options=[1, 2, 3], default=[1, 2, 3], format_func=lambda m: NAMA_MODEL[m],
            help="Input yang tidak dipakai model terpilih (mis. D pada Model 1 dan 2) otomatis dinonaktifkan.")
        if not model_dipilih:
            st.error("Pilih minimal satu model.")
            st.stop()
        model_dipilih = sorted(model_dipilih)

        st.subheader("Bola")
        st.selectbox("Preset bola", list(PRESET_BOLA), key="preset_bola", on_change=_pilih_bola)
        rho_s = input_parameter("Rapat massa bola rho_s", "rho_s", 500.0, 9000.0, 10.0, "%.1f", "kg/m3")
        d_mm = input_parameter("Diameter bola d", "d_mm", 0.1, 30.0, 0.1, "%.3f", "mm")

        st.subheader("Fluida")
        st.selectbox("Preset fluida (gliserin)", list(PRESET_FLUIDA), key="preset_fluida", on_change=_pilih_fluida,
                     help="Nilai pustaka perkiraan untuk gliserol ~100 %. Viskositas sangat peka terhadap suhu dan "
                          "kadar air; ganti dengan nilai terukur bila ada.")
        rho_f = input_parameter("Rapat massa fluida rho_f", "rho_f", 800.0, 1500.0, 1.0, "%.1f", "kg/m3")
        mu = input_parameter("Viskositas dinamis mu", "mu", 0.01, 15.0, 0.01, "%.4f", "Pa.s")

        st.subheader("Tabung & gravitasi")
        pakai3 = 3 in model_dipilih
        D_mm = input_parameter("Diameter dalam tabung D", "D_mm", 1.0, 200.0, 0.5, "%.2f", "mm", disabled=not pakai3,
                               bantuan="Hanya dipakai Model 3 (koreksi dinding).")
        if not pakai3:
            st.caption("D dinonaktifkan: Model 3 tidak dipilih.")
        g = input_parameter("Percepatan gravitasi g", "g", 9.70, 9.90, 0.01, "%.3f", "m/s2")

        with st.expander("Rentang diameter (untuk tabel & grafik)", expanded=True):
            st.number_input("d minimum [mm]", min_value=0.001, step=0.5, format="%.3f", key="d_min")
            st.number_input("d maksimum [mm]", min_value=0.001, step=0.5, format="%.3f", key="d_max")
            st.number_input("Langkah [mm]", min_value=0.001, step=0.1, format="%.3f", key="d_step")

    return Parameter(d_mm, rho_s, rho_f, mu, D_mm, g, tuple(model_dipilih))


def cek_parameter(p: Parameter) -> None:
    """Validasi masukan; tampilkan pesan galat Indonesia dan hentikan bila perlu."""
    galat = validasi_parameter(p.d_mm, p.rho_s, p.rho_f, p.mu, p.g, p.D_mm if p.pakai3 else None)
    if galat:
        for g_ in galat:
            st.error(g_)
        st.stop()
    if not bola_tenggelam(p.rho_s, p.rho_f):
        st.error("Bola tidak tenggelam (rho_s <= rho_f): kecepatan terminal jatuh tidak dapat dihitung. "
                 "Naikkan rho_s atau turunkan rho_f.")
        st.stop()


def buat_rentang(p: Parameter) -> Optional[pd.DataFrame]:
    """Bangun tabel rentang diameter dari state sidebar; None bila masukan tidak valid."""
    d0, d1, ds = st.session_state["d_min"], st.session_state["d_max"], st.session_state["d_step"]
    if not (d0 > 0 and d1 > d0 and ds > 0):
        st.sidebar.error("Rentang tidak valid: syarat 0 < d minimum < d maksimum dan langkah > 0.")
        return None
    n = int(np.floor((d1 - d0) / ds + 1e-9)) + 1
    if n > 2000:
        st.sidebar.error(f"Terlalu banyak titik ({n}); perbesar langkah (maks. 2000 titik).")
        return None
    d_arr = d0 + ds * np.arange(n)
    return hitung_rentang(d_arr, p)


# ------------------------------ grafik ------------------------------
def _fig_dasar(judul: str, xl: str, yl: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(title=judul, xaxis_title=xl, yaxis_title=yl, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_v_vs_d(df: pd.DataFrame, mdl: Sequence[int]) -> go.Figure:
    fig = _fig_dasar("Kecepatan terminal terhadap diameter", "d (mm)", "v_t (mm/s)")
    for m in mdl:
        fig.add_trace(go.Scatter(x=df["d_mm"], y=df[f"v{m}"], mode="lines+markers", name=NAMA_MODEL[m],
                                 line=dict(color=WARNA[m])))
    return fig


def fig_v_vs_d2(df: pd.DataFrame, mdl: Sequence[int]) -> go.Figure:
    fig = _fig_dasar("Uji linearitas Stokes: v_t terhadap d²", "d² (mm²)", "v_t (mm/s)")
    for m in mdl:
        fig.add_trace(go.Scatter(x=df["d2_mm2"], y=df[f"v{m}"], mode="lines+markers", name=NAMA_MODEL[m],
                                 line=dict(color=WARNA[m])))
    return fig


def fig_re_vs_d(df: pd.DataFrame, mdl: Sequence[int]) -> go.Figure:
    fig = _fig_dasar("Bilangan Reynolds terhadap diameter", "d (mm)", "Re")
    for m in mdl:
        fig.add_trace(go.Scatter(x=df["d_mm"], y=df[f"Re{m}"], mode="lines+markers", name=NAMA_MODEL[m],
                                 line=dict(color=WARNA[m])))
    fig.add_hline(y=0.1, line_dash="dash", line_color="#d62728", annotation_text="Re = 0,1")
    fig.add_hline(y=1.0, line_dash="dash", line_color="#7f0000", annotation_text="Re = 1")
    return fig


def fig_galat_vs_3(df: pd.DataFrame, mdl: Sequence[int], sumbu: str) -> go.Figure:
    x = df["d_mm"] if sumbu == "d (mm)" else df["lam"]
    fig = _fig_dasar("Galat Model 1 dan 2 terhadap Model 3", sumbu, "(v_model − v_3) / v_3 × 100 (%)")
    for m in (1, 2):
        if m in mdl:
            fig.add_trace(go.Scatter(x=x, y=df[f"err{m}_vs3"], mode="lines+markers", name=NAMA_MODEL[m],
                                     line=dict(color=WARNA[m])))
    return fig


def fig_K_vs_lam(lam_sekarang: Optional[float]) -> go.Figure:
    lam = np.linspace(0, 0.8, 321)
    fig = _fig_dasar("Faktor koreksi dinding K terhadap λ = d/D", "λ = d/D", "K")
    fig.add_trace(go.Scatter(x=lam, y=faktor_dinding_K(lam), mode="lines", name="K(λ)", line=dict(color=WARNA[3])))
    fig.add_vline(x=0.1, line_dash="dash", line_color="#d62728", annotation_text="λ = 0,1")
    if lam_sekarang is not None and np.isfinite(lam_sekarang) and lam_sekarang < 0.8:
        fig.add_trace(go.Scatter(x=[lam_sekarang], y=[float(faktor_dinding_K(lam_sekarang))], mode="markers",
                                 name="Parameter saat ini", marker=dict(size=11, color="#000")))
    return fig


def fig_validasi(hasil: pd.DataFrame, mdl: Sequence[int]) -> go.Figure:
    fig = _fig_dasar("Model vs data pembanding", "d (mm)", "v_t (mm/s)")
    fig.add_trace(go.Scatter(x=hasil["d_mm"], y=hasil["v_ref_mm_per_s"], mode="markers", name="Data pembanding",
                             marker=dict(color="#000", size=9, symbol="diamond")))
    h = hasil.sort_values("d_mm")
    for m in mdl:
        fig.add_trace(go.Scatter(x=h["d_mm"], y=h[f"v_model{m}_mm_per_s"], mode="lines+markers", name=NAMA_MODEL[m],
                                 line=dict(color=WARNA[m])))
    return fig


def fig_galat_titik(hasil: pd.DataFrame, mdl: Sequence[int]) -> go.Figure:
    fig = _fig_dasar("Galat relatif per titik", "d (mm)", "galat relatif (%)")
    h = hasil.sort_values("d_mm")
    for m in mdl:
        fig.add_trace(go.Bar(x=h["d_mm"], y=h[f"galat_rel_model{m}_persen"], name=NAMA_MODEL[m], marker_color=WARNA[m]))
    fig.update_layout(barmode="group")
    return fig


def png_validasi(hasil: pd.DataFrame, mdl: Sequence[int]) -> bytes:
    """Gambar PNG (Matplotlib) perbandingan model vs data pembanding."""
    h = hasil.sort_values("d_mm")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.scatter(h["d_mm"], h["v_ref_mm_per_s"], c="k", marker="D", label="Data pembanding", zorder=3)
    for m in mdl:
        a1.plot(h["d_mm"], h[f"v_model{m}_mm_per_s"], "-o", ms=4, color=WARNA[m], label=NAMA_MODEL[m])
        a2.plot(h["d_mm"], h[f"galat_rel_model{m}_persen"], "-o", ms=4, color=WARNA[m], label=NAMA_MODEL[m])
    a1.set_xlabel("d (mm)"); a1.set_ylabel("v_t (mm/s)"); a1.set_title("Model vs data pembanding"); a1.grid(alpha=.3)
    a2.axhline(0, color="gray", lw=1)
    a2.set_xlabel("d (mm)"); a2.set_ylabel("galat relatif (%)"); a2.set_title("Galat relatif per titik"); a2.grid(alpha=.3)
    a1.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    return buf.getvalue()


# ------------------------------ tab-tab ------------------------------
def tab_hasil(p: Parameter) -> None:
    hasil = hitung_model(p.d_mm / 1000, p.rho_s, p.rho_f, p.mu, p.D_m, p.g)
    v_s = float(hasil["v_S"][0])
    kolom = st.columns(len(p.model_dipilih))
    for kol, m in zip(kolom, p.model_dipilih):
        v, re_ = float(hasil[KUNCI_V[m]][0]) * 1000, float(hasil[KUNCI_RE[m]][0])
        dev = (v / 1000 - v_s) / v_s * 100
        kol.metric(NAMA_MODEL[m], f"{v:.5g} mm/s", None if m == 1 else f"{dev:+.3g} % vs Model 1", delta_color="off")
        kol.caption(f"Re = {re_:.4g}   |   C_D = 24/Re = {float(cd_teoretis(re_)):.4g}")
    lam = float(hasil["lam"][0]) if p.pakai3 else None
    re_dict = {m: float(hasil[KUNCI_RE[m]][0]) for m in p.model_dipilih}
    for tingkat, pesan in peringatan_validitas(re_dict, lam, p.model_dipilih):
        (st.error if tingkat == "error" else st.warning)(pesan)
    df = tabel_ringkas(hasil, p.model_dipilih)
    tampil_tabel(df, [c for c in df.columns if c != "Model"])
    info = f"Delta rho = {p.rho_s - p.rho_f:.6g} kg/m3 | Re_S = {float(hasil['Re_S'][0]):.4g}"
    if p.pakai3:
        info += f" | lambda = d/D = {lam:.4g} | K = {float(hasil['K'][0]):.5g}"
    st.caption(info)
    st.download_button("Unduh tabel hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "hasil_satu_set.csv", "text/csv")


def tab_rentang(p: Parameter, df: Optional[pd.DataFrame]) -> None:
    if df is None:
        st.info("Atur rentang diameter yang valid pada sidebar.")
        return
    tampil = pd.DataFrame({"d (mm)": df["d_mm"], "d² (mm²)": df["d2_mm2"]})
    if p.pakai3:
        tampil["lambda = d/D"], tampil["K"] = df["lam"], df["K"]
    for m in p.model_dipilih:
        tampil[f"v_t Model {m} (mm/s)"] = df[f"v{m}"]
    for m in p.model_dipilih:
        tampil[f"Re Model {m}"] = df[f"Re{m}"]
    if 2 in p.model_dipilih:
        tampil["Penyimpangan M2 vs M1 (%)"] = df["dev2_vs1"]
    if p.pakai3:
        tampil["Penyimpangan M3 vs M1 (%)"] = df["dev3_vs1"]
    tampil["Peringatan"] = df["peringatan"]
    tampil_tabel(tampil, [c for c in tampil.columns if c != "Peringatan"])
    if p.pakai3 and df["v3"].isna().any():
        st.warning("Baris dengan d >= D tidak dapat dihitung pada Model 3 (ditampilkan kosong).")
    st.download_button("Unduh tabel rentang (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                       "hasil_rentang_diameter.csv", "text/csv")


def tab_grafik(p: Parameter, df: Optional[pd.DataFrame]) -> None:
    if df is None:
        st.info("Atur rentang diameter yang valid pada sidebar.")
        return
    kiri, kanan = st.columns(2)
    with kiri:
        tampil_plotly(fig_v_vs_d(df, p.model_dipilih))
        tampil_plotly(fig_re_vs_d(df, p.model_dipilih))
    with kanan:
        tampil_plotly(fig_v_vs_d2(df, p.model_dipilih))
        if p.pakai3:
            sumbu = st.radio("Sumbu-x grafik galat", ["d (mm)", "lambda = d/D"], horizontal=True)
            if 1 in p.model_dipilih or 2 in p.model_dipilih:
                tampil_plotly(fig_galat_vs_3(df, p.model_dipilih, "d (mm)" if sumbu == "d (mm)" else "λ = d/D"))
            else:
                st.info("Pilih Model 1 dan/atau Model 2 untuk melihat galatnya terhadap Model 3.")
        else:
            st.info("Grafik galat terhadap Model 3 memerlukan Model 3 (aktifkan di sidebar).")
    if p.pakai3:
        tampil_plotly(fig_K_vs_lam(p.d_mm / p.D_mm))
    else:
        st.info("Grafik K terhadap lambda memerlukan Model 3.")


def tab_validasi(p: Parameter) -> None:
    st.subheader("Validasi terhadap data pembanding")
    st.caption("Kolom wajib: d_mm, v_ref_mm_per_s. Kolom opsional (per baris): D_mm, mu, rho_f, rho_s; "
               "bila tidak ada dipakai nilai dari sidebar. Pemisah koma/titik-koma dan desimal koma didukung.")
    st.download_button("Unduh contoh CSV (DUMMY)", buat_csv_dummy().encode("utf-8"), "contoh_data_DUMMY.csv", "text/csv")
    st.warning("Contoh CSV berisi data DUMMY buatan (bukan data penelitian). Jangan dipakai sebagai hasil percobaan.")
    berkas = st.file_uploader("Upload CSV data pembanding", type=["csv"])
    pakai_dummy = st.checkbox("Pakai data DUMMY contoh (untuk mencoba fitur validasi)", value=False)
    if berkas is None and not pakai_dummy:
        st.info("Upload CSV atau centang opsi data DUMMY.")
        return
    sumber = buat_csv_dummy() if berkas is None else berkas.getvalue()
    default = {"D_mm": p.D_mm, "mu": p.mu, "rho_f": p.rho_f, "rho_s": p.rho_s}
    try:
        df, catatan = baca_csv_pembanding(sumber, default)
    except ValueError as exc:
        st.error(str(exc))
        return
    if berkas is None:
        st.error("DATA DUMMY AKTIF - hasil di bawah ini BUKAN hasil penelitian.")
    for c in catatan:
        st.info(c)
    if p.pakai3 and (df["d_mm"] >= df["D_mm"]).any():
        st.warning("Sebagian baris memiliki d >= D; baris itu tidak dipakai dalam metrik (Model 3 tidak terdefinisi).")
    hasil, ringkas = bandingkan_dengan_data(df, p.g, p.model_dipilih)
    if ringkas.empty:
        st.error("Tidak ada baris yang valid untuk semua model terpilih.")
        return
    st.markdown("**Ringkasan metrik** (pada baris yang valid untuk semua model terpilih)")
    tampil_tabel(ringkas, ["RMSE (mm/s)", "RRMSE (%)", "MAPE (%)"])
    terbaik = ringkas.loc[ringkas["RRMSE (%)"].idxmin(), "Model"]
    st.success(f"RRMSE terkecil: {terbaik}")
    tampil_plotly(fig_validasi(hasil, p.model_dipilih))
    tampil_plotly(fig_galat_titik(hasil, p.model_dipilih))
    st.markdown("**Tabel per titik** (termasuk galat relatif per titik)")
    tampil_tabel(hasil, [c for c in hasil.columns if c not in ("dipakai_metrik",)])
    k1, k2, k3 = st.columns(3)
    k1.download_button("Unduh hasil per titik (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "validasi_per_titik.csv", "text/csv")
    k2.download_button("Unduh ringkasan metrik (CSV)", ringkas.to_csv(index=False).encode("utf-8"),
                       "validasi_metrik.csv", "text/csv")
    k3.download_button("Unduh grafik (PNG)", png_validasi(hasil, p.model_dipilih),
                       "validasi_grafik.png", "image/png")


def tab_rumus() -> None:
    st.subheader("Model 1 - Stokes murni")
    st.markdown("Keseimbangan gaya keadaan tunak: berat − gaya apung = gaya hambat Stokes.")
    st.latex(r"\frac{\pi}{6}d^{3}(\rho_s-\rho_f)\,g = 3\pi\mu d\,v")
    st.latex(r"v_S = \frac{g\,d^{2}\,(\rho_s-\rho_f)}{18\,\mu}\qquad Re_S=\frac{\rho_f\,v_S\,d}{\mu}\qquad C_D=\frac{24}{Re}")
    st.subheader("Model 2 - Stokes + Oseen")
    st.markdown("Hambatan Oseen (orde pertama dalam Re) menggantikan hambatan Stokes:")
    st.latex(r"F_D = 3\pi\mu d\,v\left(1+\tfrac{3}{16}Re\right),\qquad Re=\frac{\rho_f v d}{\mu}")
    st.markdown("Penyelesaian persamaan kuadrat dalam v:")
    st.latex(r"v_{tO}=\frac{8\mu}{3\rho_f d}\left(\sqrt{1+0{,}75\,Re_S}-1\right)\qquad Re_O=\frac{\rho_f v_{tO} d}{\mu}")
    st.subheader("Model 3 - Stokes + Oseen + koreksi dinding")
    st.latex(r"\lambda=\frac{d}{D}\qquad K=\frac{1}{1-2{,}104\lambda+2{,}089\lambda^{3}-0{,}948\lambda^{5}}")
    st.markdown("Gaya hambat dikalikan K: F = K · 3πμdv(1 + 3Re/16), sehingga:")
    st.latex(r"v_{tOW}=\frac{8\mu}{3\rho_f d}\left(\sqrt{1+0{,}75\,\frac{Re_S}{K}}-1\right)\qquad Re_{OW}=\frac{\rho_f v_{tOW} d}{\mu}")
    st.subheader("Penyimpangan dan metrik validasi")
    st.latex(r"\text{Penyimpangan}_i(\%)=\frac{v_i-v_S}{v_S}\times100")
    st.latex(r"\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{j}(v_{model,j}-v_{ref,j})^{2}}")
    st.latex(r"\mathrm{RRMSE}(\%)=\sqrt{\frac{1}{N}\sum_{j}\left(\frac{v_{model,j}-v_{ref,j}}{v_{ref,j}}\right)^{2}}\times100")
    st.latex(r"\mathrm{MAPE}(\%)=\frac{100}{N}\sum_{j}\frac{|v_{model,j}-v_{ref,j}|}{v_{ref,j}}")


def tab_catatan() -> None:
    st.subheader("Catatan asumsi")
    st.markdown(
        """
- **Keadaan tunak**: bola sudah mencapai kecepatan terminal; percepatan nol. Tidak ada ODE atau integrasi waktu
  (jarak jatuh harus cukup panjang agar fase transien selesai).
- **Bola rigid dan bulat**, permukaan halus, tidak berotasi.
- **Fluida Newtonian**, isotermal (viskositas konstan), tak termampatkan, diam, dan tak terbatas ke arah atas-bawah.
- **Bola jatuh sepanjang sumbu tabung** (tidak eksentrik); efek ujung (permukaan fluida/dasar tabung) diabaikan.
- **Koreksi inersia (Oseen) dan koreksi dinding dianggap berlaku bersamaan** (Model 3): faktor K dikalikan pada
  seluruh gaya hambat Oseen. Ini pendekatan; faktor dinding sebenarnya bergantung juga pada Re.
- **Batas kevalidan**: Stokes untuk Re kecil (Re < 1 ke bawah, idealnya Re < 0,1); Oseen orde pertama hanya
  memperbaiki sedikit di atas Re ~ 0,1 dan tidak memadai untuk Re > ~0,5-1; koreksi dinding deret Faxen (3 suku)
  cocok untuk lambda kecil (< ~0,1). Untuk lambda lebih besar, pertimbangkan Francis atau Haberman-Sayre.
- **Sifat gliserin** sangat bergantung suhu dan kadar air; nilai preset hanyalah perkiraan pustaka. Gunakan
  viskositas dan rapat massa hasil pengukuran sendiri untuk validasi yang bermakna.
- **Data DUMMY** pada contoh CSV dibuat otomatis dan bukan data penelitian.
"""
    )


def main() -> None:
    """Titik masuk dashboard Streamlit."""
    st.set_page_config(page_title="Validasi Hukum Stokes, Oseen & Dinding", page_icon="🧪", layout="wide")
    _init_state()
    st.title("Validasi Hukum Stokes dan Koreksi Oseen-Dinding")
    st.caption("Kecepatan terminal bola jatuh dalam gliserin | tiga model keadaan tunak (aljabar) | Mekanika Fluida")
    p = sidebar_parameter()
    cek_parameter(p)
    df_rentang = buat_rentang(p)
    t1, t2, t3, t4, t5, t6 = st.tabs(["Hasil (satu set)", "Rentang diameter", "Grafik", "Validasi data",
                                      "Rumus", "Catatan asumsi"])
    with t1:
        tab_hasil(p)
    with t2:
        tab_rentang(p, df_rentang)
    with t3:
        tab_grafik(p, df_rentang)
    with t4:
        tab_validasi(p)
    with t5:
        tab_rumus()
    with t6:
        tab_catatan()


# =====================================================================
# BAGIAN 4 - TES PYTEST  (jalankan: pytest main_simulasi.py -v)
# =====================================================================
def test_model2_dan_model3_mendekati_model1_saat_re_kecil_dan_D_besar():
    d, rho_s, rho_f, mu = 0.0005, 2500.0, 1260.0, 1.0       # Re sangat kecil
    D = 10.0                                                  # tabung sangat besar
    v1 = kecepatan_stokes(d, rho_s, rho_f, mu)
    v2 = kecepatan_oseen(d, rho_s, rho_f, mu)
    v3 = kecepatan_oseen_dinding(d, rho_s, rho_f, mu, D)
    assert bilangan_reynolds(v1, d, rho_f, mu) < 1e-3
    assert abs(v2 / v1 - 1) < 1e-3
    assert abs(v3 / v1 - 1) < 1e-3


def test_K_sama_dengan_satu_saat_lambda_menuju_nol():
    assert float(faktor_dinding_K(0.0)) == 1.0
    assert abs(float(faktor_dinding_K(1e-9)) - 1.0) < 1e-8
    assert float(faktor_dinding_K(0.1)) > 1.0


def test_contoh_manual_model1_kaca_4mm():
    # v_S = 9,81 * (0,004)^2 * (2500-1260) / (18 * 1,0) = 0,0108128 m/s
    v = float(kecepatan_stokes(0.004, 2500.0, 1260.0, 1.0, 9.81))
    assert abs(v - 0.0108128) < 1e-9
    re_s = float(bilangan_reynolds(v, 0.004, 1260.0, 1.0))
    assert abs(re_s - 0.0544965) < 1e-6
    assert abs(float(cd_teoretis(re_s)) - 24 / re_s) < 1e-12


def test_bentuk_stabil_sama_dengan_rumus_literal():
    d, rho_s, rho_f, mu, D = 0.006, 7800.0, 1260.0, 1.0, 0.05
    v_s = kecepatan_stokes(d, rho_s, rho_f, mu)
    re_s = bilangan_reynolds(v_s, d, rho_f, mu)
    lit2 = 8 * mu / (3 * rho_f * d) * (np.sqrt(1 + 0.75 * re_s) - 1)
    K = faktor_dinding_K(d / D)
    lit3 = 8 * mu / (3 * rho_f * d) * (np.sqrt(1 + 0.75 * re_s / K) - 1)
    assert np.isclose(kecepatan_oseen(d, rho_s, rho_f, mu), lit2, rtol=1e-12)
    assert np.isclose(kecepatan_oseen_dinding(d, rho_s, rho_f, mu, D), lit3, rtol=1e-12)


def test_urutan_kecepatan_model():
    h = hitung_model(0.008, 2500.0, 1260.0, 1.0, 0.03, 9.81)
    assert h["v_OW"][0] < h["v_O"][0] < h["v_S"][0]


def test_validasi_parameter_dan_metrik():
    assert validasi_parameter(0, 2500, 1260, 1.0, 9.81)
    assert validasi_parameter(60, 2500, 1260, 1.0, 9.81, D_mm=50)      # d >= D
    assert validasi_parameter(4, 2500, 1260, 1.0, 9.81, D_mm=50) == []
    assert not bola_tenggelam(1000, 1260)
    v_ref = np.array([10.0, 20.0])
    v_mod = np.array([11.0, 18.0])
    assert np.isclose(rmse(v_mod, v_ref), np.sqrt((1 + 4) / 2))
    assert np.isclose(rrmse_persen(v_mod, v_ref), np.sqrt((0.01 + 0.01) / 2) * 100)
    assert np.isclose(mape_persen(v_mod, v_ref), 10.0)


def test_csv_dummy_dapat_dibaca():
    df, _ = baca_csv_pembanding(buat_csv_dummy(), {"D_mm": 50.0, "mu": 1.0, "rho_f": 1260.0, "rho_s": 2500.0})
    assert len(df) == 8 and {"d_mm", "v_ref_mm_per_s"} <= set(df.columns)
    hasil, ringkas = bandingkan_dengan_data(df, 9.81, [1, 2, 3])
    assert len(ringkas) == 3 and (ringkas["RRMSE (%)"] > 0).all()


if __name__ == "__main__":
    # Dijalankan oleh `streamlit run main_simulasi.py` (nama modul = __main__)
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        _ada_ctx = get_script_run_ctx() is not None
    except Exception:  # noqa: BLE001
        _ada_ctx = True
    if _ada_ctx:
        main()
    else:
        print("Jalankan dengan:  streamlit run main_simulasi.py\nTes:              pytest main_simulasi.py -v")
