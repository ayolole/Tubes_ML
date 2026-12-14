from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Prediksi Harga Mobil", page_icon="🚗", layout="wide")
BASE = Path(__file__).parent


@st.cache_resource
def load_artifact():
    return joblib.load(BASE / "car_price_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "CAR_DETAILS_FROM_CAR_DEKHO.csv")


@st.cache_data
def evaluate():
    """Mengulang pembersihan dan split dari notebook untuk grafik evaluasi."""
    data = load_data().drop_duplicates().reset_index(drop=True)
    names = data["name"]
    for lama, baru in {"Land Rover": "Land-Rover", "Wagon R": "WagonR",
                       "Swift Dzire": "Dzire", "Grand i10": "Grand-i10"}.items():
        names = names.str.replace(lama, baru, regex=False)
    parts = names.str.split()
    data["brand"] = parts.str[0]
    data["model"] = parts.str[1].fillna("Lainnya")
    data["car_age"] = art["reference_year"] - data["year"]

    X, y = data[art["features"]], data["selling_price"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    hasil = pd.DataFrame({"Aktual": y_test, "Prediksi": art["model"].predict(X_test)})
    imp = permutation_importance(art["model"], X_test, y_test, n_repeats=5, random_state=42,
                                 scoring="neg_mean_absolute_error")
    penting = pd.DataFrame({"Fitur": art["features"], "Kenaikan MAE": imp.importances_mean})
    return hasil, penting


art = load_artifact()
df = load_data()
opt = art["options"]

st.title("🚗 Prediksi Harga Mobil Bekas")
st.caption("Berdasarkan data CarDekho (India). Harga dalam Rupee (₹).")

tab_pred, tab_data, tab_grafik, tab_model = st.tabs(
    ["Prediksi", "Dataset", "Grafik", "Model & Notebook"])

with tab_pred:
    left, right = st.columns(2)
    with left:
        brand = st.selectbox("Merek", list(art["brand_models"]))
        model_name = st.selectbox("Model", art["brand_models"][brand])
        year = st.number_input("Tahun", *art["year_range"], value=2015)
        km = st.number_input("Jarak tempuh (km)", 0, 1_000_000, 50_000, step=1_000)
    with right:
        fuel = st.selectbox("Bahan bakar", opt["fuel"])
        transmission = st.selectbox("Transmisi", opt["transmission"])
        seller = st.selectbox("Tipe penjual", opt["seller_type"])
        owner = st.selectbox("Kepemilikan", opt["owner"])

    if st.button("Prediksi harga", type="primary"):
        row = pd.DataFrame([{
            "car_age": art["reference_year"] - year, "km_driven": km,
            "brand": brand, "model": model_name, "fuel": fuel,
            "seller_type": seller, "transmission": transmission, "owner": owner,
        }])[art["features"]]
        price = art["model"].predict(row)[0]
        st.metric("Perkiraan harga", f"₹ {price:,.0f}")
        st.caption(f"Median selisih persentase pada data uji: {art['metrics']['MdAPE (%)']:.1f}%")

with tab_data:
    st.subheader("Tentang dataset")
    st.write("Data iklan mobil bekas dari CarDekho. Target yang diprediksi adalah `selling_price`.")
    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(df):,}")
    b.metric("Duplikat (dibuang)", f"{df.duplicated().sum():,}")
    c.metric("Rentang tahun", f"{df.year.min()}–{df.year.max()}")
    st.markdown("""
| Kolom | Arti |
|---|---|
| `name` | nama mobil (dipecah menjadi merek dan model) |
| `year` | tahun mobil (diubah menjadi umur mobil) |
| `selling_price` | harga jual dalam Rupee |
| `km_driven` | jarak tempuh |
| `fuel` | bahan bakar |
| `seller_type` | tipe penjual |
| `transmission` | manual atau otomatis |
| `owner` | riwayat kepemilikan |
""")
    st.subheader("Contoh data")
    st.dataframe(df.head(100), hide_index=True)

with tab_grafik:
    st.caption("Grafik memakai data tanpa duplikat.")
    bersih = df.drop_duplicates()

    st.subheader("Sebaran harga")
    batas = [0, 100_000, 200_000, 300_000, 500_000, 750_000, 1_000_000, 2_000_000, np.inf]
    label = ["<1 lakh", "1–2", "2–3", "3–5", "5–7,5", "7,5–10", "10–20", ">20 lakh"]
    sebaran = pd.cut(bersih.selling_price, batas, labels=label).value_counts(sort=False)
    st.bar_chart(pd.DataFrame({"Rentang harga": label, "Jumlah mobil": sebaran.values}),
                 x="Rentang harga", y="Jumlah mobil", sort=False)
    st.caption("1 lakh = ₹100.000. Sebagian besar mobil ada di harga bawah dan menengah.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Median harga per tahun")
        st.line_chart(bersih.groupby("year").selling_price.median())
        st.subheader("Median harga per bahan bakar")
        st.bar_chart(bersih.groupby("fuel").selling_price.median())
        st.caption("Kategori Electric hanya punya sangat sedikit data.")
    with kanan:
        st.subheader("10 merek terbanyak")
        st.bar_chart(bersih.name.str.split().str[0].value_counts().head(10),
                     horizontal=True, sort="-count")
        st.subheader("Median harga per transmisi")
        st.bar_chart(bersih.groupby("transmission").selling_price.median())

    st.subheader("Jarak tempuh vs harga")
    st.scatter_chart(bersih, x="km_driven", y="selling_price")

with tab_model:
    st.subheader("Alur di notebook")
    st.markdown("""
1. **Pembersihan:** membuang baris duplikat.
2. **Feature engineering:** `name` menjadi merek dan model, `year` menjadi umur mobil.
3. **Split:** 80% train, 20% test.
4. **Preprocessing:** Random Forest memakai scaling angka dan one-hot encoding; CatBoost memakai kolom kategorikal apa adanya (encoding bawaan). Keduanya memakai transformasi log pada harga.
5. **Training:** membandingkan Random Forest dan CatBoost (plus baseline median) dengan 5-fold cross-validation.
6. **Tuning dan evaluasi:** model terbaik diuji pada data test.
""")

    st.subheader("Perbandingan model (cross-validation, sebelum tuning)")
    banding = pd.DataFrame({
        "Model": ["CatBoost", "Random Forest", "Baseline (median)"],
        "MAE": [102042, 116271, 273096],
        "R²": [0.764, 0.704, -0.063],
    })
    st.dataframe(banding, hide_index=True)
    st.bar_chart(banding, x="Model", y="MAE", horizontal=True, sort="MAE")
    st.caption("MAE makin kecil makin baik. Angka ini disalin dari hasil notebook.")

    st.subheader(f"Hasil pada data test: {art['model_name']}")
    m = art["metrics"]
    a, b, c, d = st.columns(4)
    a.metric("R²", f"{m['R2']:.3f}")
    b.metric("MAE", f"₹ {m['MAE']:,.0f}")
    c.metric("RMSE", f"₹ {m['RMSE']:,.0f}")
    d.metric("Median error", f"{m['MdAPE (%)']:.1f}%")

    hasil, penting = evaluate()
    st.subheader("Harga aktual vs prediksi")
    st.scatter_chart(hasil, x="Aktual", y="Prediksi")
    st.caption("Prediksi akurat jika nilai pada kedua sumbu hampir sama.")

    st.subheader("Fitur paling berpengaruh")
    st.bar_chart(penting, x="Fitur", y="Kenaikan MAE", horizontal=True, sort="-Kenaikan MAE")
    st.caption("Makin besar kenaikan error saat fitur diacak, makin penting fiturnya.")