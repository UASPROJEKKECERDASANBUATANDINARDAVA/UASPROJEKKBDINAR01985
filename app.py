"""
=============================================================
 ANALISIS CLUSTERING CACAT PRODUK INDUSTRI MANUFAKTUR
 UAS Project Kecerdasan Buatan — T.A. 2025/2026
 Streamlit Application — Auto Load Dataset
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
import io
import os

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Clustering Cacat Produk Manufaktur",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

RGB_COLORS = [
    '#E63946', '#2196F3', '#4CAF50', '#FF9800',
    '#9C27B0', '#00BCD4', '#F44336', '#8BC34A'
]
SEED = 42
np.random.seed(SEED)

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #E63946 0%, #2196F3 100%);
        padding: 24px 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 24px;
        text-align: center;
    }
    .main-header h1 { margin: 0; font-size: 2em; }
    .main-header p  { margin: 6px 0 0 0; opacity: 0.9; }
    .metric-box {
        background: #f8f9fa;
        border-left: 5px solid #2196F3;
        padding: 14px 18px;
        border-radius: 8px;
        margin: 6px 0;
    }
    .section-title {
        background: #f0f4ff;
        padding: 10px 16px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 18px 0 10px 0;
        font-weight: bold;
    }
    .high-risk { background:#ffe0e0; border-left:5px solid #E63946;
                 color:#c0392b; padding:12px; border-radius:8px; margin:6px 0; }
    .med-risk  { background:#fff3e0; border-left:5px solid #FF9800;
                 color:#d35400; padding:12px; border-radius:8px; margin:6px 0; }
    .low-risk  { background:#e8f5e9; border-left:5px solid #4CAF50;
                 color:#27ae60; padding:12px; border-radius:8px; margin:6px 0; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🏭 Analisis Clustering Cacat Produk Manufaktur</h1>
    <p>UAS Project Kecerdasan Buatan — T.A. 2025/2026</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.title("⚙️ Konfigurasi")
    st.markdown("---")

    # Sumber data
    st.subheader("📂 Sumber Data")
    data_source = st.radio(
        "Pilih sumber data:",
        ["📁 Gunakan dataset bawaan", "📤 Upload CSV sendiri"]
    )

    uploaded_file = None
    if data_source == "📤 Upload CSV sendiri":
        uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

    st.markdown("---")
    st.subheader("🎛️ Parameter Clustering")
    auto_k = st.checkbox("🔍 Cari K Optimal Otomatis", value=True)
    k_manual = st.slider("Jumlah Cluster (K)", min_value=2, max_value=8, value=3)

    st.markdown("---")
    st.subheader("📊 Tampilan")
    show_preproc  = st.checkbox("Preprocessing Detail", value=True)
    show_3d       = st.checkbox("Plot PCA 3D", value=True)
    show_shap     = st.checkbox("Feature Importance", value=True)
    show_business = st.checkbox("Analisis Bisnis", value=True)

    st.markdown("---")
    st.caption("🏭 UAS Kecerdasan Buatan T.A. 2025/2026")

# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data(show_spinner=False)
def load_builtin_data():
    """Load dataset bawaan dari repo GitHub"""
    # Coba baca dari folder yang sama dengan app.py
    possible_paths = [
        "defects_data.csv",
        "defects_data__3_.csv",
        os.path.join(os.path.dirname(__file__), "defects_data.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None

# Tentukan data yang dipakai
df_raw = None

if data_source == "📁 Gunakan dataset bawaan":
    with st.spinner("📂 Memuat dataset bawaan..."):
        df_raw = load_builtin_data()
    if df_raw is None:
        st.error("❌ File `defects_data.csv` tidak ditemukan di repository. Pastikan file CSV sudah diupload ke GitHub bersama app.py")
        st.info("💡 Atau pilih opsi **'Upload CSV sendiri'** di sidebar")
        st.stop()
    else:
        st.success(f"✅ Dataset bawaan berhasil dimuat — {df_raw.shape[0]:,} baris, {df_raw.shape[1]} kolom")
else:
    if uploaded_file is None:
        st.info("👈 Silakan upload file CSV di sidebar untuk memulai.")
        st.stop()
    df_raw = pd.read_csv(uploaded_file)
    st.success(f"✅ Dataset berhasil diupload — {df_raw.shape[0]:,} baris, {df_raw.shape[1]} kolom")

# ============================================================
# PREPROCESSING
# ============================================================
@st.cache_data(show_spinner=False)
def run_preprocessing(data_bytes):
    df_raw = pd.read_csv(io.BytesIO(data_bytes))
    df = df_raw.copy()

    # Missing value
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

    # Duplikasi
    dup_count = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Outlier IQR
    num_cols = ['product_id', 'repair_cost']
    outlier_info = {}
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_info[col] = n_out
        df[col] = np.clip(df[col], lower, upper)

    # Noise
    noise_info = {}
    for col in num_cols:
        z = np.abs(scipy_stats.zscore(df[col]))
        noisy = int((z > 3).sum())
        noise_info[col] = noisy
        if noisy > 0:
            idx = np.where(z > 3)[0]
            smoothed = gaussian_filter1d(df[col].values.astype(float), sigma=1)
            df.loc[idx, col] = smoothed[idx]

    # Encoding
    df_enc = df.copy()
    severity_order = {'Minor': 1, 'Moderate': 2, 'Critical': 3}
    df_enc['severity_enc'] = df_enc['severity'].map(severity_order).fillna(1).astype(int)

    for col in ['defect_type', 'defect_location', 'inspection_method']:
        le = LabelEncoder()
        df_enc[f'{col}_enc'] = le.fit_transform(df_enc[col].astype(str))

    # Fitur waktu
    df_enc['defect_date_dt']   = pd.to_datetime(df_enc['defect_date'], errors='coerce')
    df_enc['defect_month']     = df_enc['defect_date_dt'].dt.month.fillna(1).astype(int)
    df_enc['defect_dayofweek'] = df_enc['defect_date_dt'].dt.dayofweek.fillna(0).astype(int)
    df_enc['defect_quarter']   = df_enc['defect_date_dt'].dt.quarter.fillna(1).astype(int)

    # Drop kolom
    drop_cols = ['defect_id', 'defect_date', 'defect_date_dt',
                 'defect_type', 'defect_location', 'severity', 'inspection_method']
    df_clean = df_enc.drop(columns=[c for c in drop_cols if c in df_enc.columns])

    # Feature Engineering
    df_clean['cost_per_severity']         = df_clean['repair_cost'] / df_clean['severity_enc']
    df_clean['risk_score']                = (df_clean['severity_enc'] * df_clean['repair_cost']
                                              / df_clean['repair_cost'].max())
    df_clean['inspection_severity_ratio'] = (df_clean['severity_enc']
                                              / (df_clean['inspection_method_enc'] + 1))
    df_clean.fillna(df_clean.median(numeric_only=True), inplace=True)

    # Scaling
    feature_cols = df_clean.columns.tolist()
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df_clean[feature_cols])
    df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    return (df, df_clean, df_scaled, feature_cols,
            missing_info, dup_count, outlier_info, noise_info, scaler)

# Jalankan preprocessing
with st.spinner("⏳ Menjalankan preprocessing..."):
    data_bytes = df_raw.to_csv(index=False).encode()
    (df_clean_raw, df_clean, df_scaled,
     feature_cols, missing_info, dup_count,
     outlier_info, noise_info, scaler) = run_preprocessing(data_bytes)

X = df_scaled.values

# ============================================================
# CARI K OPTIMAL
# ============================================================
@st.cache_data(show_spinner=False)
def find_optimal_k(X_bytes):
    X = np.frombuffer(X_bytes).reshape(-1, len(feature_cols))
    K_list = list(range(2, 10))
    silhouettes, db_scores, ch_scores, inertias = [], [], [], []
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

with st.spinner("🔍 Mencari K optimal..."):
    K_list, inertias, silhouettes, db_scores, ch_scores, optimal_k_auto = find_optimal_k(X.tobytes())

final_k = optimal_k_auto if auto_k else k_manual

# ============================================================
# CLUSTERING
# ============================================================
@st.cache_data(show_spinner=False)
def run_clustering(X_bytes, k, n_features):
    X = np.frombuffer(X_bytes).reshape(-1, n_features)
    km = KMeans(n_clusters=k, init='k-means++', n_init=20,
                max_iter=500, random_state=SEED)
    km_labels = km.fit_predict(X)

    agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
    agg_labels = agg.fit_predict(X)

    sil = silhouette_score(X, km_labels)
    db  = davies_bouldin_score(X, km_labels)
    ch  = calinski_harabasz_score(X, km_labels)

    pca2 = PCA(n_components=2, random_state=SEED)
    pca3 = PCA(n_components=3, random_state=SEED)
    X_pca2 = pca2.fit_transform(X)
    X_pca3 = pca3.fit_transform(X)
    centroids_pca2 = pca2.transform(km.cluster_centers_)

    rf = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1)
    rf.fit(X, km_labels)
    feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return (km, km_labels, agg_labels,
            sil, db, ch,
            X_pca2, X_pca3, centroids_pca2,
            pca2, pca3, feat_imp)

with st.spinner(f"🚀 Training K-Means (K={final_k})..."):
    (km_model, km_labels, agg_labels,
     sil_score, db_score, ch_score,
     X_pca2, X_pca3, centroids_pca2,
     pca2, pca3, feat_importance) = run_clustering(X.tobytes(), final_k, len(feature_cols))

df_result = df_raw.copy()
df_result['cluster']           = km_labels
df_result['risk_score']        = df_clean['risk_score'].values
df_result['repair_cost_clean'] = df_clean_raw['repair_cost'].values

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Data & Preprocessing",
    "📐 K Optimal",
    "🗺️ Visualisasi Cluster",
    "🔬 Analisis Mendalam",
    "💼 Bisnis & Export"
])

# ─────────────────────────────────────────────────────────────
# TAB 1
# ─────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">📋 Ringkasan Preprocessing</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Awal",       f"{df_raw.shape[0]:,}")
    c2.metric("Data Bersih",     f"{df_scaled.shape[0]:,}")
    c3.metric("Fitur Final",     f"{len(feature_cols)}")
    c4.metric("Duplikasi",       f"{dup_count}")

    st.markdown('<div class="section-title">👀 Preview Data Asli</div>', unsafe_allow_html=True)
    st.dataframe(df_raw.head(10), use_container_width=True)

    if show_preproc:
        st.markdown('<div class="section-title">❓ Missing Value</div>', unsafe_allow_html=True)
        mv_df = pd.DataFrame({
            'Kolom': list(missing_info.keys()),
            'Missing (%)': list(missing_info.values()),
            'Status': ['✅ Bersih' if v == 0 else '⚠️ Diimputasi' for v in missing_info.values()]
        })
        st.dataframe(mv_df, use_container_width=True)

        st.markdown('<div class="section-title">📊 Distribusi Fitur Kategoris</div>', unsafe_allow_html=True)
        cat_cols = ['defect_type', 'severity', 'defect_location', 'inspection_method']
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle('Distribusi Fitur Kategoris', fontsize=14, fontweight='bold')
        for ax, col in zip(axes.flatten(), cat_cols):
            counts = df_raw[col].value_counts()
            ax.bar(counts.index, counts.values,
                   color=RGB_COLORS[:len(counts)], edgecolor='white')
            ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
            ax.set_ylabel('Frekuensi')
            for i, v in enumerate(counts.values):
                ax.text(i, v + 2, str(v), ha='center', fontsize=10)
            ax.tick_params(axis='x', rotation=20)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown('<div class="section-title">🔥 Heatmap Korelasi</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(12, 7))
        sns.heatmap(df_scaled.corr(), annot=True, fmt='.2f',
                    cmap=sns.diverging_palette(220, 10, as_cmap=True),
                    center=0, linewidths=0.5, ax=ax2)
        ax2.set_title('Heatmap Korelasi Fitur (Setelah Preprocessing)', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# ─────────────────────────────────────────────────────────────
# TAB 2
# ─────────────────────────────────────────────────────────────
with tab2:
    st.info(f"🎯 K Optimal (Silhouette): **{optimal_k_auto}** | K yang Digunakan: **{final_k}**")

    fig3, axes3 = plt.subplots(2, 2, figsize=(14, 10))
    fig3.suptitle('Penentuan K Optimal', fontsize=14, fontweight='bold')

    axes3[0,0].plot(K_list, inertias, 'o-', color=RGB_COLORS[1], linewidth=2)
    axes3[0,0].axvline(final_k, color=RGB_COLORS[0], linestyle='--', label=f'K={final_k}')
    axes3[0,0].set_title('Elbow Method', fontweight='bold')
    axes3[0,0].set_xlabel('K'); axes3[0,0].set_ylabel('Inertia')
    axes3[0,0].legend()

    axes3[0,1].plot(K_list, silhouettes, 'o-', color=RGB_COLORS[2], linewidth=2)
    axes3[0,1].axvline(optimal_k_auto, color=RGB_COLORS[0], linestyle='--', label=f'Optimal K={optimal_k_auto}')
    axes3[0,1].set_title('Silhouette Score (↑ lebih baik)', fontweight='bold')
    axes3[0,1].set_xlabel('K'); axes3[0,1].set_ylabel('Score')
    axes3[0,1].legend()

    axes3[1,0].plot(K_list, db_scores, 'o-', color=RGB_COLORS[3], linewidth=2)
    axes3[1,0].axvline(K_list[np.argmin(db_scores)], color=RGB_COLORS[0], linestyle='--')
    axes3[1,0].set_title('Davies-Bouldin (↓ lebih baik)', fontweight='bold')
    axes3[1,0].set_xlabel('K'); axes3[1,0].set_ylabel('Score')

    axes3[1,1].plot(K_list, ch_scores, 'o-', color=RGB_COLORS[4], linewidth=2)
    axes3[1,1].axvline(K_list[np.argmax(ch_scores)], color=RGB_COLORS[0], linestyle='--')
    axes3[1,1].set_title('Calinski-Harabasz (↑ lebih baik)', fontweight='bold')
    axes3[1,1].set_xlabel('K'); axes3[1,1].set_ylabel('Score')

    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

    st.markdown('<div class="section-title">📋 Tabel Skor per K</div>', unsafe_allow_html=True)
    k_df = pd.DataFrame({
        'K': K_list,
        'Inertia': [round(v,1) for v in inertias],
        'Silhouette': [round(v,4) for v in silhouettes],
        'Davies-Bouldin': [round(v,4) for v in db_scores],
        'Calinski-Harabasz': [round(v,1) for v in ch_scores],
        'Optimal?': ['✅ Best' if k == optimal_k_auto else '' for k in K_list]
    })
    st.dataframe(k_df, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# TAB 3
# ─────────────────────────────────────────────────────────────
with tab3:
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score",    f"{sil_score:.4f}")
    m2.metric("Davies-Bouldin",      f"{db_score:.4f}")
    m3.metric("Calinski-Harabasz",   f"{ch_score:.1f}")

    st.markdown('<div class="section-title">🗺️ PCA 2D</div>', unsafe_allow_html=True)
    fig4, ax4 = plt.subplots(figsize=(10, 7))
    for c in range(final_k):
        mask = km_labels == c
        ax4.scatter(X_pca2[mask,0], X_pca2[mask,1],
                    c=RGB_COLORS[c % len(RGB_COLORS)],
                    label=f'Cluster {c} ({mask.sum()} data)',
                    s=40, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax4.scatter(centroids_pca2[:,0], centroids_pca2[:,1],
                c='black', s=250, marker='*', zorder=10, label='Centroid')
    ax4.set_title(f'K-Means PCA 2D — K={final_k} | Silhouette={sil_score:.4f}', fontweight='bold')
    ax4.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)')
    ax4.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)')
    ax4.legend()
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

    if show_3d:
        st.markdown('<div class="section-title">🌐 PCA 3D</div>', unsafe_allow_html=True)
        fig5 = plt.figure(figsize=(11, 8))
        ax5 = fig5.add_subplot(111, projection='3d')
        for c in range(final_k):
            mask = km_labels == c
            ax5.scatter(X_pca3[mask,0], X_pca3[mask,1], X_pca3[mask,2],
                        c=RGB_COLORS[c % len(RGB_COLORS)], label=f'Cluster {c}', s=25, alpha=0.6)
        centroids_pca3 = pca3.transform(km_model.cluster_centers_)
        ax5.scatter(centroids_pca3[:,0], centroids_pca3[:,1], centroids_pca3[:,2],
                    c='black', s=300, marker='*', zorder=10, label='Centroid')
        ax5.set_title('K-Means PCA 3D', fontweight='bold')
        ax5.legend()
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()

    st.markdown('<div class="section-title">📊 Distribusi Cluster</div>', unsafe_allow_html=True)
    cluster_counts = pd.Series(km_labels).value_counts().sort_index()
    fig6, axes6 = plt.subplots(1, 2, figsize=(12, 5))
    axes6[0].bar([f'Cluster {c}' for c in cluster_counts.index],
                  cluster_counts.values,
                  color=RGB_COLORS[:len(cluster_counts)], edgecolor='white')
    axes6[0].set_title('Jumlah Data per Cluster', fontweight='bold')
    for i, v in enumerate(cluster_counts.values):
        axes6[0].text(i, v + 2, str(v), ha='center', fontweight='bold')
    axes6[1].pie(cluster_counts.values,
                  labels=[f'Cluster {c}\n({v})' for c, v in zip(cluster_counts.index, cluster_counts.values)],
                  colors=RGB_COLORS[:len(cluster_counts)], autopct='%1.1f%%', startangle=90)
    axes6[1].set_title('Proporsi Cluster', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig6)
    plt.close()

# ─────────────────────────────────────────────────────────────
# TAB 4
# ─────────────────────────────────────────────────────────────
with tab4:
    if show_shap:
        st.markdown('<div class="section-title">🔬 Feature Importance</div>', unsafe_allow_html=True)
        fig7, axes7 = plt.subplots(1, 2, figsize=(16, 6))
        fig7.suptitle('Feature Importance Analysis', fontsize=13, fontweight='bold')

        fi_asc = feat_importance.sort_values(ascending=True)
        axes7[0].barh(fi_asc.index, fi_asc.values,
                       color=[RGB_COLORS[i % len(RGB_COLORS)] for i in range(len(fi_asc))],
                       edgecolor='white')
        axes7[0].set_title('Global Feature Importance', fontweight='bold')
        axes7[0].set_xlabel('Importance Score')

        fi_desc = feat_importance.sort_values(ascending=False)
        cum_imp = fi_desc.cumsum() / fi_desc.sum() * 100
        axes7[1].bar(range(len(fi_desc)), fi_desc.values,
                      color=[RGB_COLORS[i % len(RGB_COLORS)] for i in range(len(fi_desc))],
                      edgecolor='white')
        ax_t = axes7[1].twinx()
        ax_t.plot(range(len(fi_desc)), cum_imp.values, 'o-', color='black', linewidth=2)
        ax_t.axhline(80, color=RGB_COLORS[0], linestyle='--', label='80%')
        ax_t.set_ylabel('Cumulative (%)')
        axes7[1].set_xticks(range(len(fi_desc)))
        axes7[1].set_xticklabels(fi_desc.index, rotation=45, ha='right')
        axes7[1].set_title('Cumulative Feature Importance', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig7)
        plt.close()

        st.markdown("**🔝 Top 5 Fitur:**")
        for i, (f, v) in enumerate(feat_importance.head(5).items(), 1):
            st.write(f"{i}. **{f}** — {v:.4f}")

    # Radar Chart
    st.markdown('<div class="section-title">🕸️ Radar Chart Profil Cluster</div>', unsafe_allow_html=True)
    radar_feats = [f for f in ['product_id','repair_cost','severity_enc','risk_score','cost_per_severity']
                   if f in feature_cols]
    radar_labels = ['Product ID','Repair Cost','Severity','Risk Score','Cost/Severity'][:len(radar_feats)]

    centroid_df = pd.DataFrame(scaler.inverse_transform(km_model.cluster_centers_), columns=feature_cols)
    cr = centroid_df[radar_feats].copy()
    for col in cr.columns:
        mn, mx = cr[col].min(), cr[col].max()
        cr[col] = (cr[col] - mn) / (mx - mn) if mx > mn else 0

    N = len(radar_feats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]
    fig8, ax8 = plt.subplots(figsize=(7,7), subplot_kw=dict(polar=True))
    for i, row in cr.iterrows():
        vals = row.tolist() + [row.tolist()[0]]
        ax8.plot(angles, vals, 'o-', linewidth=2, color=RGB_COLORS[i], label=f'Cluster {i}')
        ax8.fill(angles, vals, alpha=0.15, color=RGB_COLORS[i])
    ax8.set_xticks(angles[:-1])
    ax8.set_xticklabels(radar_labels, fontsize=10, fontweight='bold')
    ax8.set_ylim(0, 1)
    ax8.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1))
    ax8.set_title('Radar Chart Profil Cluster', fontweight='bold', pad=20)
    plt.tight_layout()
    st.pyplot(fig8)
    plt.close()

    # Heatmap centroid
    st.markdown('<div class="section-title">🔥 Heatmap Centroid</div>', unsafe_allow_html=True)
    centroid_norm = pd.DataFrame(km_model.cluster_centers_, columns=feature_cols,
                                  index=[f'Cluster {i}' for i in range(final_k)])
    fig9, ax9 = plt.subplots(figsize=(14, max(4, final_k*1.5)))
    sns.heatmap(centroid_norm, annot=True, fmt='.3f',
                cmap=sns.diverging_palette(220, 10, as_cmap=True),
                center=0, linewidths=0.5, ax=ax9)
    ax9.set_title('Heatmap Centroid Cluster (Scaled)', fontweight='bold')
    ax9.set_xticklabels(ax9.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig9)
    plt.close()

    # Crosstab
    st.markdown('<div class="section-title">📊 Komposisi Cluster vs Fitur Kategoris</div>', unsafe_allow_html=True)
    cat_orig = ['defect_type','severity','defect_location','inspection_method']
    fig10, axes10 = plt.subplots(2, 2, figsize=(16, 12))
    for ax, col in zip(axes10.flatten(), cat_orig):
        ct = pd.crosstab(df_result['cluster'], df_result[col], normalize='index') * 100
        ct.plot(kind='bar', ax=ax, color=RGB_COLORS[:len(ct.columns)], edgecolor='white')
        ax.set_title(f'Cluster vs {col.replace("_"," ").title()}', fontweight='bold')
        ax.set_xlabel('Cluster'); ax.set_ylabel('%')
        ax.tick_params(axis='x', rotation=0)
        ax.legend(fontsize=9)
        for container in ax.containers:
            ax.bar_label(container, fmt='%.0f%%', fontsize=7, padding=1)
    plt.tight_layout()
    st.pyplot(fig10)
    plt.close()

# ─────────────────────────────────────────────────────────────
# TAB 5
# ─────────────────────────────────────────────────────────────
with tab5:
    if show_business:
        st.markdown('<div class="section-title">💼 Profil Cluster</div>', unsafe_allow_html=True)

        cluster_profile = df_result.groupby('cluster').agg(
            Jumlah      = ('repair_cost_clean','count'),
            Avg_Cost    = ('repair_cost_clean','mean'),
            Total_Cost  = ('repair_cost_clean','sum'),
            Defect_Type = ('defect_type', lambda x: x.mode()[0]),
            Severity    = ('severity',    lambda x: x.mode()[0]),
            Location    = ('defect_location', lambda x: x.mode()[0]),
            Method      = ('inspection_method', lambda x: x.mode()[0]),
        ).round(2)

        def risk_label(row):
            if row['Severity'] == 'Critical' and row['Avg_Cost'] > 500:
                return '🔴 HIGH RISK'
            elif row['Severity'] == 'Moderate':
                return '🟡 MEDIUM RISK'
            return '🟢 LOW RISK'

        cluster_profile['Risk Level'] = cluster_profile.apply(risk_label, axis=1)
        st.dataframe(cluster_profile, use_container_width=True)

        for idx, row in cluster_profile.iterrows():
            risk = row['Risk Level']
            css  = 'high-risk' if 'HIGH' in risk else ('med-risk' if 'MEDIUM' in risk else 'low-risk')
            st.markdown(f"""
            <div class="{css}">
                <b>Cluster {idx} — {risk}</b><br>
                Tipe: {row['Defect_Type']} | Lokasi: {row['Location']} |
                Severity: {row['Severity']} | Avg Cost: Rp {row['Avg_Cost']:,.2f} | N={int(row['Jumlah'])}
            </div>""", unsafe_allow_html=True)

        # Cost chart
        st.markdown('<div class="section-title">💰 Analisis Biaya</div>', unsafe_allow_html=True)
        fig11, axes11 = plt.subplots(1, 3, figsize=(17,5))
        fig11.suptitle('Analisis Biaya per Cluster', fontweight='bold')
        cp = cluster_profile.reset_index()
        xlabels = [f'Cluster {c}' for c in cp['cluster']]
        for ax, col, title in zip(axes11,
                                   ['Total_Cost','Avg_Cost','Jumlah'],
                                   ['Total Cost','Rata-rata Cost','Jumlah Cacat']):
            bars = ax.bar(xlabels, cp[col], color=RGB_COLORS[:len(cp)], edgecolor='white')
            ax.set_title(title, fontweight='bold')
            for bar, val in zip(bars, cp[col]):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                        f'{val:,.0f}', ha='center', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig11)
        plt.close()

        st.markdown('<div class="section-title">💡 Rekomendasi Bisnis</div>', unsafe_allow_html=True)
        st.markdown("""
        | Risk Level | Rekomendasi |
        |---|---|
        | 🔴 HIGH RISK | Inspeksi otomatis menyeluruh, prioritaskan anggaran perbaikan terbesar, audit proses produksi |
        | 🟡 MEDIUM RISK | Tingkatkan frekuensi monitoring, lakukan preventive maintenance berkala |
        | 🟢 LOW RISK | Optimisasi proses standar, kurangi biaya inspeksi berlebihan |
        """)

    # Export
    st.markdown('<div class="section-title">📥 Export Hasil</div>', unsafe_allow_html=True)
    df_export = df_raw.copy()
    df_export['cluster_id']     = km_labels
    df_export['risk_score']     = df_clean['risk_score'].values
    df_export['cluster_agglom'] = agg_labels

    st.dataframe(df_export.head(20), use_container_width=True)
    csv_out = df_export.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Hasil Clustering (CSV)",
        data=csv_out,
        file_name="defects_clustered_results.csv",
        mime="text/csv",
        use_container_width=True
    )

# Footer
st.markdown("---")
st.markdown(
    "<center><small>🏭 Clustering Cacat Produk Manufaktur — UAS Kecerdasan Buatan T.A. 2025/2026</small></center>",
    unsafe_allow_html=True
)
