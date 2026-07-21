"""
=============================================================
 ANALISIS CLUSTERING CACAT PRODUK INDUSTRI MANUFAKTUR
 UAS Project Kecerdasan Buatan — T.A. 2025/2026
 Streamlit Application
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.ensemble import RandomForestClassifier
from scipy import stats as scipy_stats
from scipy.ndimage import gaussian_filter1d
from scipy.cluster.hierarchy import dendrogram, linkage
from kneed import KneeLocator

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Clustering Cacat Produk Manufaktur",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# WARNA RGB
# ============================================================
RGB_COLORS = [
    '#E63946', '#2196F3', '#4CAF50', '#FF9800',
    '#9C27B0', '#00BCD4', '#F44336', '#8BC34A'
]

SEED = 42
np.random.seed(SEED)

# ============================================================
# CSS CUSTOM
# ============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #E63946, #2196F3);
        padding: 20px 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
        text-align: center;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 5px solid #2196F3;
        padding: 15px 20px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .cluster-card {
        padding: 15px;
        border-radius: 10px;
        margin: 8px 0;
        font-weight: bold;
        text-align: center;
    }
    .high-risk  { background:#ffe0e0; border-left:5px solid #E63946; color:#c0392b; }
    .med-risk   { background:#fff3e0; border-left:5px solid #FF9800; color:#d35400; }
    .low-risk   { background:#e8f5e9; border-left:5px solid #4CAF50; color:#27ae60; }
    .section-header {
        background: #f0f4ff;
        padding: 10px 18px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 18px 0 10px 0;
        font-weight: bold;
        font-size: 1.05em;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🏭 Analisis Clustering Cacat Produk</h1>
    <p>Industri Manufaktur — UAS Project Kecerdasan Buatan T.A. 2025/2026</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/factory.png", width=80)
    st.title("⚙️ Konfigurasi")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📂 Upload Dataset CSV",
        type=["csv"],
        help="Upload file defects_data.csv"
    )

    st.markdown("---")
    st.subheader("🎛️ Parameter Clustering")

    k_manual = st.slider(
        "Jumlah Cluster (K)",
        min_value=2, max_value=8, value=3,
        help="Jumlah cluster untuk K-Means"
    )

    auto_k = st.checkbox("🔍 Cari K Optimal Otomatis", value=True,
                         help="Gunakan Silhouette Score untuk mencari K terbaik")

    st.markdown("---")
    st.subheader("📊 Tampilan Visualisasi")
    show_preprocessing = st.checkbox("Preprocessing Detail", value=True)
    show_3d            = st.checkbox("Plot PCA 3D", value=True)
    show_shap          = st.checkbox("SHAP Analysis", value=True)
    show_business      = st.checkbox("Analisis Bisnis", value=True)

    st.markdown("---")
    st.info("💡 Upload dataset CSV untuk memulai analisis")
    st.caption("Made for UAS — Project Kecerdasan Buatan")

# ============================================================
# FUNGSI PREPROCESSING
# ============================================================
@st.cache_data(show_spinner=False)
def run_preprocessing(df_raw):
    df = df_raw.copy()

    # --- Missing Value ---
    missing_info = {}
    for col in df.columns:
        pct = df[col].isnull().sum() / len(df) * 100
        missing_info[col] = round(pct, 2)
        if pct > 75:
            if df[col].dtype in [np.float64, np.int64]:
                from sklearn.impute import KNNImputer
                knn = KNNImputer(n_neighbors=5)
                df[[col]] = knn.fit_transform(df[[col]])
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        elif pct > 0:
            if df[col].dtype in [np.float64, np.int64]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    # --- Duplikasi ---
    dup_count = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # --- Outlier IQR ---
    num_cols = ['product_id', 'repair_cost']
    outlier_info = {}
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_info[col] = n_out
        df[col] = np.clip(df[col], lower, upper)

    # --- Noise Z-Score ---
    noise_info = {}
    for col in num_cols:
        z = np.abs(scipy_stats.zscore(df[col]))
        noisy = (z > 3).sum()
        noise_info[col] = int(noisy)
        if noisy > 0:
            idx = np.where(z > 3)[0]
            smoothed = gaussian_filter1d(df[col].values.astype(float), sigma=1)
            df.loc[idx, col] = smoothed[idx]

    # --- Encoding ---
    df_enc = df.copy()
    severity_order = {'Minor': 1, 'Moderate': 2, 'Critical': 3}
    df_enc['severity_enc'] = df_enc['severity'].map(severity_order)

    encoders = {}
    for col in ['defect_type', 'defect_location', 'inspection_method']:
        le = LabelEncoder()
        df_enc[f'{col}_enc'] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le

    # --- Ekstrak tanggal ---
    df_enc['defect_date_dt'] = pd.to_datetime(df_enc['defect_date'], errors='coerce')
    df_enc['defect_month']      = df_enc['defect_date_dt'].dt.month.fillna(1).astype(int)
    df_enc['defect_dayofweek']  = df_enc['defect_date_dt'].dt.dayofweek.fillna(0).astype(int)
    df_enc['defect_quarter']    = df_enc['defect_date_dt'].dt.quarter.fillna(1).astype(int)

    # --- Drop kolom ---
    drop_cols = ['defect_id', 'defect_date', 'defect_date_dt',
                 'defect_type', 'defect_location', 'severity', 'inspection_method']
    df_clean = df_enc.drop(columns=[c for c in drop_cols if c in df_enc.columns])

    # --- Feature Engineering ---
    df_clean['cost_per_severity']        = df_clean['repair_cost'] / df_clean['severity_enc']
    df_clean['risk_score']               = (df_clean['severity_enc'] * df_clean['repair_cost']
                                             / df_clean['repair_cost'].max())
    df_clean['inspection_severity_ratio'] = (df_clean['severity_enc']
                                              / (df_clean['inspection_method_enc'] + 1))
    df_clean.fillna(df_clean.median(numeric_only=True), inplace=True)

    # --- Scaling ---
    feature_cols = df_clean.columns.tolist()
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df_clean[feature_cols])
    df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    return (df, df_enc, df_clean, df_scaled, feature_cols,
            missing_info, dup_count, outlier_info, noise_info,
            scaler, encoders)


@st.cache_data(show_spinner=False)
def find_optimal_k(X, k_range=(2, 10)):
    silhouettes, db_scores, ch_scores, inertias = [], [], [], []
    K_list = list(range(k_range[0], k_range[1] + 1))
    for k in K_list:
        km = KMeans(n_clusters=k, init='k-means++', n_init=15,
                    max_iter=500, random_state=SEED)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        db_scores.append(davies_bouldin_score(X, labels))
        ch_scores.append(calinski_harabasz_score(X, labels))
    optimal_k = K_list[np.argmax(silhouettes)]
    return K_list, inertias, silhouettes, db_scores, ch_scores, optimal_k


@st.cache_data(show_spinner=False)
def run_clustering(X_array, k, feature_cols):
    # K-Means
    km = KMeans(n_clusters=k, init='k-means++', n_init=20,
                max_iter=500, random_state=SEED)
    km_labels = km.fit_predict(X_array)

    # Agglomerative
    agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
    agg_labels = agg.fit_predict(X_array)

    # Metrics
    sil  = silhouette_score(X_array, km_labels)
    db   = davies_bouldin_score(X_array, km_labels)
    ch   = calinski_harabasz_score(X_array, km_labels)

    # PCA
    pca2 = PCA(n_components=2, random_state=SEED)
    pca3 = PCA(n_components=3, random_state=SEED)
    X_pca2 = pca2.fit_transform(X_array)
    X_pca3 = pca3.fit_transform(X_array)
    centroids_pca2 = pca2.transform(km.cluster_centers_)

    # Feature importance (surrogate RF)
    rf = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1)
    rf.fit(X_array, km_labels)
    feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return (km, km_labels, agg_labels,
            sil, db, ch,
            X_pca2, X_pca3, centroids_pca2,
            pca2, pca3, feat_imp)


# ============================================================
# MAIN APP
# ============================================================
if uploaded_file is None:
    st.info("👈 Silakan upload file **defects_data.csv** melalui sidebar untuk memulai.")
    st.markdown("""
    ### 📌 Cara Penggunaan:
    1. Klik **Browse files** di sidebar kiri
    2. Upload file `defects_data.csv`
    3. Atur parameter clustering sesuai kebutuhan
    4. Klik **Jalankan Analisis**
    5. Lihat semua hasil di tab-tab yang tersedia

    ### 📊 Fitur Aplikasi:
    - ✅ Preprocessing lengkap (missing value, duplikasi, outlier, noise)
    - ✅ Otomatik cari K optimal (Elbow + Silhouette)
    - ✅ Visualisasi cluster PCA 2D & 3D
    - ✅ SHAP-style feature importance
    - ✅ Profil cluster & rekomendasi bisnis
    - ✅ Export hasil ke CSV
    """)
    st.stop()

# Load data
df_raw = pd.read_csv(uploaded_file)

st.success(f"✅ Dataset berhasil dimuat: **{df_raw.shape[0]} baris, {df_raw.shape[1]} kolom**")

# Tombol run
run_btn = st.button("🚀 Jalankan Analisis Lengkap", type="primary", use_container_width=True)

if not run_btn:
    st.markdown("### 👀 Preview Data")
    st.dataframe(df_raw.head(10), use_container_width=True)
    st.stop()

# ============================================================
# JALANKAN ANALISIS
# ============================================================
with st.spinner("⏳ Menjalankan preprocessing..."):
    (df_clean_raw, df_enc, df_clean, df_scaled,
     feature_cols, missing_info, dup_count,
     outlier_info, noise_info, scaler, encoders) = run_preprocessing(df_raw)

X = df_scaled.values

with st.spinner("🔍 Mencari K optimal..."):
    K_list, inertias, silhouettes, db_scores, ch_scores, optimal_k_auto = find_optimal_k(X)

final_k = optimal_k_auto if auto_k else k_manual

with st.spinner(f"🚀 Training model clustering (K={final_k})..."):
    (km_model, km_labels, agg_labels,
     sil_score, db_score, ch_score,
     X_pca2, X_pca3, centroids_pca2,
     pca2, pca3, feat_importance) = run_clustering(X, final_k, feature_cols)

# Gabungkan hasil ke df original
df_result = df_raw.copy()
df_result['cluster'] = km_labels
df_result['risk_score'] = df_clean['risk_score'].values
df_result['repair_cost_clean'] = df_clean_raw['repair_cost'].values

# ============================================================
# TAB LAYOUT
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Data & Preprocessing",
    "📐 Penentuan K Optimal",
    "🗺️  Visualisasi Cluster",
    "🔬 Analisis Mendalam",
    "💼 Bisnis & Export"
])

# ============================================================
# TAB 1: DATA & PREPROCESSING
# ============================================================
with tab1:
    st.markdown('<div class="section-header">📋 Ringkasan Preprocessing</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data Awal",    f"{df_raw.shape[0]:,}")
    col2.metric("Setelah Preprocessing", f"{df_scaled.shape[0]:,}")
    col3.metric("Fitur Final",        f"{len(feature_cols)}")
    col4.metric("Missing Value",      f"{sum(v > 0 for v in missing_info.values())} kolom")

    if show_preprocessing:
        # Missing Value
        st.markdown('<div class="section-header">❓ Missing Value</div>', unsafe_allow_html=True)
        mv_df = pd.DataFrame({
            'Kolom': list(missing_info.keys()),
            'Missing (%)': list(missing_info.values()),
            'Status': ['✅ Bersih' if v == 0 else ('⚠️ Imputasi KNN' if v > 75 else '⚠️ Imputasi Median') for v in missing_info.values()]
        })
        st.dataframe(mv_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 3))
        colors_mv = [RGB_COLORS[0] if v > 0 else RGB_COLORS[1] for v in missing_info.values()]
        ax.barh(list(missing_info.keys()), list(missing_info.values()), color=colors_mv)
        ax.axvline(75, color='red', linestyle='--', label='75%')
        ax.set_title('Persentase Missing Value per Kolom', fontweight='bold')
        ax.set_xlabel('%')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Outlier
        st.markdown('<div class="section-header">📊 Outlier (IQR Capping)</div>', unsafe_allow_html=True)
        oc1, oc2 = st.columns(2)

        num_cols_viz = ['product_id', 'repair_cost']
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
        for ax, col in zip(axes2, num_cols_viz):
            ax.boxplot(df_clean_raw[col], patch_artist=True,
                       boxprops=dict(facecolor=RGB_COLORS[1], alpha=0.7),
                       medianprops=dict(color=RGB_COLORS[0], linewidth=2))
            n_out = outlier_info.get(col, 0)
            ax.set_title(f'{col.replace("_"," ").title()}\n(Outlier di-cap: {n_out})', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # Distribusi fitur kategoris
        st.markdown('<div class="section-header">📊 Distribusi Fitur Kategoris</div>', unsafe_allow_html=True)
        cat_cols = ['defect_type', 'severity', 'defect_location', 'inspection_method']
        fig3, axes3 = plt.subplots(2, 2, figsize=(14, 8))
        for ax, col in zip(axes3.flatten(), cat_cols):
            counts = df_raw[col].value_counts()
            ax.bar(counts.index, counts.values,
                   color=RGB_COLORS[:len(counts)], edgecolor='white')
            ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
            ax.set_ylabel('Frekuensi')
            for i, (idx, val) in enumerate(counts.items()):
                ax.text(i, val + 2, str(val), ha='center', fontsize=10)
            ax.tick_params(axis='x', rotation=20)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        # Heatmap korelasi
        st.markdown('<div class="section-header">🔥 Heatmap Korelasi Fitur</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(12, 8))
        corr = df_scaled.corr()
        sns.heatmap(corr, annot=True, fmt='.2f',
                    cmap=sns.diverging_palette(220, 10, as_cmap=True),
                    center=0, linewidths=0.5, ax=ax4)
        ax4.set_title('Heatmap Korelasi (Data Scaled)', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

    # Preview data bersih
    st.markdown('<div class="section-header">📄 Preview Data Setelah Preprocessing</div>', unsafe_allow_html=True)
    st.dataframe(df_scaled.head(10), use_container_width=True)

# ============================================================
# TAB 2: PENENTUAN K OPTIMAL
# ============================================================
with tab2:
    st.markdown('<div class="section-header">📐 Penentuan Jumlah Cluster (K) Optimal</div>', unsafe_allow_html=True)

    st.info(f"🎯 K Optimal (Silhouette): **{optimal_k_auto}** | K yang Digunakan: **{final_k}**")

    fig5, axes5 = plt.subplots(2, 2, figsize=(14, 10))
    fig5.suptitle('Penentuan K Optimal untuk K-Means', fontsize=14, fontweight='bold')

    # Elbow
    axes5[0,0].plot(K_list, inertias, 'o-', color=RGB_COLORS[1], linewidth=2)
    axes5[0,0].axvline(final_k, color=RGB_COLORS[0], linestyle='--', label=f'K={final_k}')
    axes5[0,0].set_title('Elbow Method (Inertia)', fontweight='bold')
    axes5[0,0].set_xlabel('K')
    axes5[0,0].set_ylabel('Inertia (SSE)')
    axes5[0,0].legend()

    # Silhouette
    axes5[0,1].plot(K_list, silhouettes, 'o-', color=RGB_COLORS[2], linewidth=2)
    axes5[0,1].axvline(optimal_k_auto, color=RGB_COLORS[0], linestyle='--',
                        label=f'Optimal K={optimal_k_auto}')
    axes5[0,1].set_title('Silhouette Score (↑ lebih baik)', fontweight='bold')
    axes5[0,1].set_xlabel('K')
    axes5[0,1].set_ylabel('Silhouette Score')
    axes5[0,1].legend()

    # Davies-Bouldin
    axes5[1,0].plot(K_list, db_scores, 'o-', color=RGB_COLORS[3], linewidth=2)
    best_db_k = K_list[np.argmin(db_scores)]
    axes5[1,0].axvline(best_db_k, color=RGB_COLORS[0], linestyle='--', label=f'Best K={best_db_k}')
    axes5[1,0].set_title('Davies-Bouldin Index (↓ lebih baik)', fontweight='bold')
    axes5[1,0].set_xlabel('K')
    axes5[1,0].set_ylabel('DB Score')
    axes5[1,0].legend()

    # Calinski-Harabasz
    axes5[1,1].plot(K_list, ch_scores, 'o-', color=RGB_COLORS[4], linewidth=2)
    best_ch_k = K_list[np.argmax(ch_scores)]
    axes5[1,1].axvline(best_ch_k, color=RGB_COLORS[0], linestyle='--', label=f'Best K={best_ch_k}')
    axes5[1,1].set_title('Calinski-Harabasz Score (↑ lebih baik)', fontweight='bold')
    axes5[1,1].set_xlabel('K')
    axes5[1,1].set_ylabel('CH Score')
    axes5[1,1].legend()

    plt.tight_layout()
    st.pyplot(fig5)
    plt.close()

    # Tabel ringkasan
    st.markdown('<div class="section-header">📋 Tabel Skor per K</div>', unsafe_allow_html=True)
    k_df = pd.DataFrame({
        'K': K_list,
        'Inertia': [round(v, 1) for v in inertias],
        'Silhouette': [round(v, 4) for v in silhouettes],
        'Davies-Bouldin': [round(v, 4) for v in db_scores],
        'Calinski-Harabasz': [round(v, 1) for v in ch_scores]
    })
    k_df['Optimal?'] = k_df['K'].apply(lambda k: '✅ Best' if k == optimal_k_auto else '')
    st.dataframe(k_df, use_container_width=True)

# ============================================================
# TAB 3: VISUALISASI CLUSTER
# ============================================================
with tab3:
    # Metrik utama
    st.markdown('<div class="section-header">🏆 Metrik Evaluasi K-Means</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score", f"{sil_score:.4f}", help="Semakin mendekati 1 semakin baik")
    m2.metric("Davies-Bouldin",   f"{db_score:.4f}",  help="Semakin mendekati 0 semakin baik")
    m3.metric("Calinski-Harabasz",f"{ch_score:.1f}",  help="Semakin tinggi semakin baik")

    # PCA 2D
    st.markdown('<div class="section-header">🗺️  Visualisasi PCA 2D</div>', unsafe_allow_html=True)
    fig6, ax6 = plt.subplots(figsize=(10, 7))
    for c in range(final_k):
        mask = km_labels == c
        ax6.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                    c=RGB_COLORS[c % len(RGB_COLORS)],
                    label=f'Cluster {c} ({mask.sum()} data)',
                    s=40, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax6.scatter(centroids_pca2[:, 0], centroids_pca2[:, 1],
                c='black', s=250, marker='*', zorder=10, label='Centroid')
    ax6.set_title(f'K-Means Clustering — PCA 2D (K={final_k}, Silhouette={sil_score:.4f})',
                  fontweight='bold')
    ax6.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)')
    ax6.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)')
    ax6.legend()
    plt.tight_layout()
    st.pyplot(fig6)
    plt.close()

    # PCA 3D
    if show_3d:
        st.markdown('<div class="section-header">🌐 Visualisasi PCA 3D</div>', unsafe_allow_html=True)
        fig7 = plt.figure(figsize=(11, 8))
        ax7 = fig7.add_subplot(111, projection='3d')
        for c in range(final_k):
            mask = km_labels == c
            ax7.scatter(X_pca3[mask, 0], X_pca3[mask, 1], X_pca3[mask, 2],
                        c=RGB_COLORS[c % len(RGB_COLORS)],
                        label=f'Cluster {c}', s=25, alpha=0.6)
        centroids_pca3 = pca3.transform(km_model.cluster_centers_)
        ax7.scatter(centroids_pca3[:, 0], centroids_pca3[:, 1], centroids_pca3[:, 2],
                    c='black', s=300, marker='*', zorder=10, label='Centroid')
        ax7.set_title(f'K-Means — PCA 3D\n(Variance: {pca3.explained_variance_ratio_.sum()*100:.1f}%)',
                      fontweight='bold')
        ax7.set_xlabel('PC1')
        ax7.set_ylabel('PC2')
        ax7.set_zlabel('PC3')
        ax7.legend()
        plt.tight_layout()
        st.pyplot(fig7)
        plt.close()

    # Distribusi ukuran cluster
    st.markdown('<div class="section-header">📊 Distribusi Ukuran Cluster</div>', unsafe_allow_html=True)
    cluster_counts = pd.Series(km_labels).value_counts().sort_index()
    fig8, axes8 = plt.subplots(1, 2, figsize=(12, 5))
    axes8[0].bar([f'Cluster {c}' for c in cluster_counts.index],
                  cluster_counts.values,
                  color=RGB_COLORS[:len(cluster_counts)], edgecolor='white')
    axes8[0].set_title('Jumlah Data per Cluster', fontweight='bold')
    axes8[0].set_ylabel('Jumlah')
    for i, val in enumerate(cluster_counts.values):
        axes8[0].text(i, val + 2, str(val), ha='center', fontweight='bold')

    axes8[1].pie(cluster_counts.values,
                  labels=[f'Cluster {c}\n({v} data)' for c, v in zip(cluster_counts.index, cluster_counts.values)],
                  colors=RGB_COLORS[:len(cluster_counts)],
                  autopct='%1.1f%%', startangle=90)
    axes8[1].set_title('Proporsi Cluster', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig8)
    plt.close()

# ============================================================
# TAB 4: ANALISIS MENDALAM
# ============================================================
with tab4:
    # Feature Importance
    st.markdown('<div class="section-header">🔬 Feature Importance (Surrogate RF + SHAP-style)</div>', unsafe_allow_html=True)

    if show_shap:
        fig9, axes9 = plt.subplots(1, 2, figsize=(16, 6))
        fig9.suptitle('Feature Importance Analysis', fontsize=13, fontweight='bold')

        # Bar
        fi_sorted = feat_importance.sort_values(ascending=True)
        axes9[0].barh(fi_sorted.index,
                       fi_sorted.values,
                       color=[RGB_COLORS[i % len(RGB_COLORS)] for i in range(len(fi_sorted))],
                       edgecolor='white')
        axes9[0].set_title('Global Feature Importance', fontweight='bold')
        axes9[0].set_xlabel('Importance Score')

        # Cumulative
        fi_desc = feat_importance.sort_values(ascending=False)
        cum_imp = fi_desc.cumsum() / fi_desc.sum() * 100
        axes9[1].bar(range(len(fi_desc)), fi_desc.values,
                      color=[RGB_COLORS[i % len(RGB_COLORS)] for i in range(len(fi_desc))],
                      edgecolor='white')
        ax_twin = axes9[1].twinx()
        ax_twin.plot(range(len(fi_desc)), cum_imp.values, 'o-', color='black', linewidth=2)
        ax_twin.axhline(80, color=RGB_COLORS[0], linestyle='--')
        ax_twin.set_ylabel('Cumulative (%)')
        axes9[1].set_xticks(range(len(fi_desc)))
        axes9[1].set_xticklabels(fi_desc.index, rotation=45, ha='right')
        axes9[1].set_title('Cumulative Feature Importance', fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig9)
        plt.close()

        st.markdown("**🔝 Top 5 Fitur Paling Penting:**")
        for i, (feat, imp) in enumerate(feat_importance.head(5).items(), 1):
            st.write(f"  {i}. **{feat}** — {imp:.4f}")

    # Radar Chart
    st.markdown('<div class="section-header">🕸️  Radar Chart Profil Cluster</div>', unsafe_allow_html=True)
    radar_features = ['product_id', 'repair_cost', 'severity_enc',
                       'risk_score', 'cost_per_severity']
    radar_labels   = ['Product ID', 'Repair Cost', 'Severity', 'Risk Score', 'Cost/Severity']

    centroid_df = pd.DataFrame(
        scaler.inverse_transform(km_model.cluster_centers_),
        columns=feature_cols
    )
    centroid_radar = centroid_df[[f for f in radar_features if f in centroid_df.columns]].copy()
    radar_labels_used = [radar_labels[i] for i, f in enumerate(radar_features) if f in centroid_df.columns]
    for col in centroid_radar.columns:
        mn, mx = centroid_radar[col].min(), centroid_radar[col].max()
        centroid_radar[col] = (centroid_radar[col] - mn) / (mx - mn) if mx > mn else 0

    N = len(centroid_radar.columns)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig10, ax10 = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for i, row in centroid_radar.iterrows():
        vals = row.tolist() + [row.tolist()[0]]
        ax10.plot(angles, vals, 'o-', linewidth=2, color=RGB_COLORS[i], label=f'Cluster {i}')
        ax10.fill(angles, vals, alpha=0.15, color=RGB_COLORS[i])
    ax10.set_xticks(angles[:-1])
    ax10.set_xticklabels(radar_labels_used, fontsize=10, fontweight='bold')
    ax10.set_ylim(0, 1)
    ax10.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1))
    ax10.set_title('Radar Chart — Profil Cluster', fontweight='bold', pad=20)
    ax10.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig10)
    plt.close()

    # Heatmap Centroid
    st.markdown('<div class="section-header">🔥 Heatmap Centroid Cluster</div>', unsafe_allow_html=True)
    centroid_norm_df = pd.DataFrame(
        km_model.cluster_centers_,
        columns=feature_cols,
        index=[f'Cluster {i}' for i in range(final_k)]
    )
    fig11, ax11 = plt.subplots(figsize=(14, max(4, final_k * 1.5)))
    sns.heatmap(centroid_norm_df, annot=True, fmt='.3f',
                cmap=sns.diverging_palette(220, 10, as_cmap=True),
                center=0, linewidths=0.5, ax=ax11)
    ax11.set_title('Heatmap Centroid Cluster (Nilai Scaled)', fontweight='bold')
    ax11.set_xticklabels(ax11.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig11)
    plt.close()

    # Violin per cluster
    st.markdown('<div class="section-header">🎻 Distribusi Fitur Penting per Cluster</div>', unsafe_allow_html=True)
    top_feats = feat_importance.head(4).index.tolist()
    df_viz = df_clean.copy()
    df_viz['cluster'] = km_labels

    fig12, axes12 = plt.subplots(2, 2, figsize=(15, 10))
    for ax, feat in zip(axes12.flatten(), top_feats):
        cluster_data = [df_viz.loc[df_viz['cluster'] == c, feat].values for c in range(final_k)]
        vp = ax.violinplot(cluster_data, positions=range(final_k), showmeans=True)
        for j, pc in enumerate(vp['bodies']):
            pc.set_facecolor(RGB_COLORS[j % len(RGB_COLORS)])
            pc.set_alpha(0.7)
        ax.boxplot(cluster_data, positions=range(final_k), widths=0.1,
                   medianprops=dict(color='black', linewidth=2))
        ax.set_xticks(range(final_k))
        ax.set_xticklabels([f'Cluster {c}' for c in range(final_k)])
        ax.set_title(feat.replace('_', ' ').title(), fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig12)
    plt.close()

    # Crosstab
    st.markdown('<div class="section-header">📊 Komposisi Cluster vs Fitur Kategoris</div>', unsafe_allow_html=True)
    cat_cols_orig = ['defect_type', 'severity', 'defect_location', 'inspection_method']
    fig13, axes13 = plt.subplots(2, 2, figsize=(16, 12))
    for ax, col in zip(axes13.flatten(), cat_cols_orig):
        ct = pd.crosstab(df_result['cluster'], df_result[col], normalize='index') * 100
        ct.plot(kind='bar', ax=ax, color=RGB_COLORS[:len(ct.columns)], edgecolor='white')
        ax.set_title(f'Cluster vs {col.replace("_"," ").title()}', fontweight='bold')
        ax.set_xlabel('Cluster')
        ax.set_ylabel('%')
        ax.tick_params(axis='x', rotation=0)
        ax.legend(fontsize=9)
        for container in ax.containers:
            ax.bar_label(container, fmt='%.0f%%', fontsize=7, padding=1)
    plt.tight_layout()
    st.pyplot(fig13)
    plt.close()

# ============================================================
# TAB 5: BISNIS & EXPORT
# ============================================================
with tab5:
    if show_business:
        st.markdown('<div class="section-header">💼 Profil Cluster & Analisis Bisnis</div>', unsafe_allow_html=True)

        # Hitung profil
        cluster_profile = df_result.groupby('cluster').agg(
            Jumlah        = ('repair_cost_clean', 'count'),
            Avg_Cost      = ('repair_cost_clean', 'mean'),
            Total_Cost    = ('repair_cost_clean', 'sum'),
            Defect_Type   = ('defect_type', lambda x: x.mode()[0]),
            Severity      = ('severity',    lambda x: x.mode()[0]),
            Location      = ('defect_location', lambda x: x.mode()[0]),
            Method        = ('inspection_method', lambda x: x.mode()[0]),
        ).round(2)

        def get_risk_label(row):
            if row['Severity'] == 'Critical' and row['Avg_Cost'] > 500:
                return '🔴 HIGH RISK'
            elif row['Severity'] == 'Moderate':
                return '🟡 MEDIUM RISK'
            else:
                return '🟢 LOW RISK'

        cluster_profile['Risk Level'] = cluster_profile.apply(get_risk_label, axis=1)
        st.dataframe(cluster_profile, use_container_width=True)

        # Kartu per cluster
        st.markdown("**📌 Interpretasi per Cluster:**")
        for idx, row in cluster_profile.iterrows():
            risk = row['Risk Level']
            css_class = 'high-risk' if 'HIGH' in risk else ('med-risk' if 'MEDIUM' in risk else 'low-risk')
            st.markdown(f"""
            <div class="cluster-card {css_class}">
                Cluster {idx} — {risk}<br>
                <small>Tipe: {row['Defect_Type']} | Lokasi: {row['Location']} |
                Severity: {row['Severity']} | Avg Cost: Rp {row['Avg_Cost']:,.2f} |
                N={int(row['Jumlah'])}</small>
            </div>
            """, unsafe_allow_html=True)

        # Cost analysis
        st.markdown('<div class="section-header">💰 Analisis Biaya</div>', unsafe_allow_html=True)
        fig14, axes14 = plt.subplots(1, 3, figsize=(17, 5))
        fig14.suptitle('Analisis Biaya Perbaikan per Cluster', fontsize=13, fontweight='bold')

        cluster_profile_idx = cluster_profile.reset_index()
        x_labels = [f'Cluster {c}' for c in cluster_profile_idx['cluster']]

        for ax, col, title in zip(axes14,
                                   ['Total_Cost', 'Avg_Cost', 'Jumlah'],
                                   ['Total Cost', 'Rata-rata Cost', 'Jumlah Cacat']):
            bars = ax.bar(x_labels, cluster_profile_idx[col],
                           color=RGB_COLORS[:len(cluster_profile_idx)], edgecolor='white')
            ax.set_title(title, fontweight='bold')
            for bar, val in zip(bars, cluster_profile_idx[col]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
                        f'{val:,.0f}', ha='center', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig14)
        plt.close()

        # Rekomendasi
        st.markdown('<div class="section-header">💡 Rekomendasi Bisnis</div>', unsafe_allow_html=True)
        st.markdown("""
        | Cluster | Risk Level | Rekomendasi Aksi |
        |---------|-----------|-----------------|
        | HIGH RISK | 🔴 Kritikal | Inspeksi otomatis menyeluruh, alokasi anggaran perbaikan terbesar, audit proses produksi |
        | MEDIUM RISK | 🟡 Moderate | Tingkatkan frekuensi monitoring, lakukan preventive maintenance berkala |
        | LOW RISK | 🟢 Minor | Optimisasi proses standar, kurangi biaya inspeksi berlebihan |
        """)

    # Export
    st.markdown('<div class="section-header">📥 Export Hasil Clustering</div>', unsafe_allow_html=True)
    df_export = df_raw.copy()
    df_export['cluster_id']     = km_labels
    df_export['risk_score']     = df_clean['risk_score'].values
    df_export['cluster_agglom'] = agg_labels

    def assign_label(cid):
        row = cluster_profile.loc[cid] if cid in cluster_profile.index else None
        if row is None:
            return 'UNKNOWN'
        if '🔴' in row['Risk Level']:
            return 'HIGH_RISK'
        elif '🟡' in row['Risk Level']:
            return 'MEDIUM_RISK'
        return 'LOW_RISK'

    try:
        df_export['risk_label'] = df_export['cluster_id'].apply(assign_label)
    except Exception:
        df_export['risk_label'] = 'N/A'

    st.dataframe(df_export.head(20), use_container_width=True)

    csv_out = df_export.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Hasil Clustering (CSV)",
        data=csv_out,
        file_name="defects_clustered_results.csv",
        mime="text/csv",
        use_container_width=True
    )

# Footer
st.markdown("---")
st.markdown(
    "<center><small>🏭 Analisis Clustering Cacat Produk Manufaktur — UAS Project Kecerdasan Buatan T.A. 2025/2026</small></center>",
    unsafe_allow_html=True
)
