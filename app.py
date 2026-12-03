"""Streamlit Web Application for IS388 Course 13 Evaluation & Deployment.

Supervised Learning: 3-Class Shareability Tier Prediction
  (MLPClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier)
Unsupervised Learning: Engagement Profile Segmentation
  (GaussianMixture & Birch with RobustScaler)
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_pipeline import (
    ARTIFACT_PATH,
    CLASS_ORDER,
    ROOT_ARTIFACT_PATH,
    UNSUP_COLS,
    train_and_evaluate,
)

st.set_page_config(
    page_title="IS388 — Prediksi Shareability & Segmentasi Engagement Iklim",
    page_icon="🌍",
    layout="wide",
)

HARI_MAP = {
    "Senin": 0,
    "Selasa": 1,
    "Rabu": 2,
    "Kamis": 3,
    "Jumat": 4,
    "Sabtu": 5,
    "Minggu": 6,
}


@st.cache_resource(show_spinner="Memuat model dan hasil evaluasi...")
def load_artifacts() -> dict:
    for candidate_path in (Path(ARTIFACT_PATH), Path(ROOT_ARTIFACT_PATH)):
        if candidate_path.exists():
            try:
                return joblib.load(candidate_path)
            except Exception:
                pass
    return train_and_evaluate()


arts = load_artifacts()
ui_opt = arts["ui_options"]
sup_df: pd.DataFrame = arts["sup_summary"]
gmm_sweep_df: pd.DataFrame = arts["gmm_sweep"]
unsup_cmp_df: pd.DataFrame = arts["unsup_compare"]
df_unsup_view: pd.DataFrame = arts["df_unsup_view"]
cluster_profile_df: pd.DataFrame = arts["cluster_profile"]
q33, q66 = ui_opt["share_thresholds"]

# --- SIDEBAR ---
with st.sidebar:
    st.header("📌 Informasi Proyek IS388")
    st.markdown(
        f"""
        **Topik:** Pola Engagement Media Sosial Bertema Keberlanjutan & Aksi Iklim  
        **Dataset:** `sustainability_social_media_posts.csv`  
        **Ukuran Data:** `{ui_opt['dataset_shape'][0]:,}` baris × `{ui_opt['dataset_shape'][1]}` kolom  

        **Batas Target Shareability (Tertil `engagement_shares`):**
        - **Low Share:** `≤ {int(q33):,}`
        - **Medium Share:** `{int(q33)+1:,} – {int(q66):,}`
        - **High Share:** `> {int(q66):,}`

        ---
        **Metode Unik (Berbeda dari Anggota Lain):**
        - **Supervised:** `MLPClassifier`, `ExtraTreesClassifier` (Regularized & Unconstrained), `AdaBoostClassifier`, `HistGradientBoostingClassifier` + `TruncatedSVD (LSA)` & `RobustScaler`
        - **Unsupervised:** `GaussianMixture (GMM)` & `BIRCH`
        """
    )

# --- HEADER ---
st.title("🌍 Prediksi Shareability & Segmentasi Engagement Unggahan Iklim")
st.warning(
    "⚠️ **Catatan Ilmiah & Akademik (Selaras Laporan Kelompok 1 Bab V):** "
    "Pada dataset ini, karakteristik metadata dan teks unggahan memiliki sinyal prediksi yang sangat lemah "
    "terhadap metrik interaksi (Kruskal-Wallis p > 0,95; korelasi followers |rho| < 0,01). "
    "Aplikasi ini dibangun untuk mendemonstrasikan implementasi, evaluasi numerik, diagnosis "
    "**Underfit / Overfit / Good Fit**, serta deployment model Supervised & Unsupervised Learning sesuai rubrik IS388."
)

tab_sup, tab_unsup, tab_eval = st.tabs(
    [
        "🎯 A. Supervised: Prediksi Shareability Tier",
        "🔬 B. Unsupervised: Segmentasi GMM & BIRCH",
        "📊 C. Evaluasi Model & Diagnosis Underfit/Overfit",
    ]
)

# ==============================================================================
# TAB A: SUPERVISED LEARNING
# ==============================================================================
with tab_sup:
    st.subheader("Supervised Learning — Klasifikasi 3-Kelas Tingkat Amplifikasi (`Shareability Tier`)")
    st.caption(
        "Mengoperasionalkan Business Insight 5 (memisahkan evaluasi shares sebagai ukuran amplifikasi pesan "
        "dari total engagement). Fitur teks (`post_text` + `call_to_action`) diekstrak memakai TF-IDF + TruncatedSVD (LSA)."
    )

    selectable_models = [m for m in sup_df["Model"].tolist() if not m.startswith("Baseline")]
    selected_model_name = st.selectbox(
        "Pilih Model Supervised",
        selectable_models,
        index=selectable_models.index("MLP Neural Network")
        if "MLP Neural Network" in selectable_models
        else 0,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        platform = st.selectbox("Platform", ui_opt["platforms"])
        climate_topic = st.selectbox("Topik Iklim", ui_opt["topics"])
        hashtag = st.selectbox("Hashtag", ui_opt["hashtags"])
        user_location = st.selectbox("Lokasi Pengguna", ui_opt["locations"])
        post_sentiment = st.selectbox("Sentimen Unggahan", ui_opt["sentiments"])

    with col_right:
        user_followers = st.number_input(
            "Jumlah Followers", min_value=0, max_value=5_000_000, value=500_000, step=10_000
        )
        bulan_post = st.slider("Bulan Unggah", min_value=1, max_value=12, value=6)
        hari_label = st.selectbox("Hari Unggah", list(HARI_MAP.keys()))
        call_to_action = st.selectbox("Call to Action (CTA)", ui_opt["sample_ctas"])
        post_text = st.text_area(
            "Teks Unggahan (Bahasa Inggris)",
            value=ui_opt["sample_texts"][0],
            height=110,
        )

    if st.button("🚀 Prediksi Shareability Tier", type="primary"):
        hari_idx = HARI_MAP[hari_label]
        input_row = pd.DataFrame(
            [
                {
                    "platform": platform,
                    "climate_topic": climate_topic,
                    "hashtag": hashtag,
                    "user_location": user_location,
                    "post_sentiment": post_sentiment,
                    "user_followers": float(user_followers),
                    "bulan_post": int(bulan_post),
                    "hari_post": int(hari_idx),
                    "is_weekend": int(hari_idx >= 5),
                    "panjang_teks": len(post_text),
                    "jumlah_kata": len(post_text.split()),
                    "panjang_cta": len(call_to_action),
                    "teks_gabungan": f"{post_text} {call_to_action}",
                }
            ]
        )

        pipe = arts["trained_models"][selected_model_name]
        pred_label = pipe.predict(input_row)[0]
        probs = pipe.predict_proba(input_row)[0]
        prob_df = pd.DataFrame(
            {"Kelas Shareability": pipe.classes_, "Probabilitas": probs}
        )
        prob_df["Kelas Shareability"] = pd.Categorical(
            prob_df["Kelas Shareability"], categories=CLASS_ORDER, ordered=True
        )
        prob_df = prob_df.sort_values("Kelas Shareability")

        res_c1, res_c2 = st.columns([1, 1.5])
        with res_c1:
            st.metric("Prediksi Tingkat Shareability", pred_label)
            row_info = sup_df[sup_df["Model"] == selected_model_name].iloc[0]
            st.info(
                f"**Model:** {selected_model_name}\n\n"
                f"**CV Val Macro F1:** `{row_info['CV Val F1']:.3f}`\n\n"
                f"**Status Fit:** `{row_info['Diagnosis Fit']}`"
            )
            st.caption(
                f"Fitur turunan: panjang teks = {len(post_text)} karakter, "
                f"{len(post_text.split())} kata, akhir pekan = {'Ya' if hari_idx >= 5 else 'Tidak'}."
            )

        with res_c2:
            fig_prob = px.bar(
                prob_df,
                x="Probabilitas",
                y="Kelas Shareability",
                orientation="h",
                text=prob_df["Probabilitas"].map(lambda v: f"{v:.1%}"),
                range_x=[0, 1],
                color="Kelas Shareability",
                title="Distribusi Probabilitas Prediksi per Kelas",
            )
            fig_prob.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig_prob, width="stretch")

# ==============================================================================
# TAB B: UNSUPERVISED LEARNING
# ==============================================================================
with tab_unsup:
    k_opt = arts["k_opt"]
    st.subheader(f"Unsupervised Learning — Segmentasi Probabilistik GMM (k={k_opt}) & BIRCH")
    st.caption(
        "Mengelompokkan profil interaksi menggunakan Gaussian Mixture Model (soft clustering berbasis probabilitas) "
        "dan BIRCH (hierarchical clustering tree) pada 4 metrik numerik yang diskalakan dengan RobustScaler."
    )

    u1, u2, u3, u4 = st.columns(4)
    in_likes = u1.number_input("Likes", min_value=0, max_value=20_000, value=5_000, step=100)
    in_shares = u2.number_input("Shares", min_value=0, max_value=5_000, value=1_200, step=50)
    in_comments = u3.number_input("Comments", min_value=0, max_value=5_000, value=750, step=50)
    in_followers = u4.number_input("Followers", min_value=0, max_value=5_000_000, value=900_000, step=25_000)

    user_num = pd.DataFrame(
        [
            {
                "engagement_likes": float(in_likes),
                "engagement_shares": float(in_shares),
                "engagement_comments": float(in_comments),
                "user_followers": float(in_followers),
            }
        ]
    )
    user_scaled = arts["unsup_scaler"].transform(user_num)
    gmm_pred = int(arts["gmm_final"].predict(user_scaled)[0])
    gmm_probs = arts["gmm_final"].predict_proba(user_scaled)[0]
    birch_pred = int(arts["birch_final"].predict(user_scaled)[0])
    user_pca = arts["pca_vis"].transform(user_scaled)[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Cluster GMM (Utama)", f"Cluster {gmm_pred}")
    m2.metric("Probabilitas Cluster Dominan", f"{gmm_probs[gmm_pred]:.1%}")
    m3.metric("Cluster BIRCH (Pembanding)", f"Cluster {birch_pred}")

    c_prob, c_pca = st.columns([1, 1.6])
    with c_prob:
        gmm_prob_df = pd.DataFrame(
            {
                "Cluster": [f"Cluster {i}" for i in range(k_opt)],
                "Probabilitas GMM": gmm_probs,
            }
        )
        fig_gmm_p = px.bar(
            gmm_prob_df,
            x="Cluster",
            y="Probabilitas GMM",
            text=gmm_prob_df["Probabilitas GMM"].map(lambda v: f"{v:.1%}"),
            range_y=[0, 1],
            title="Probabilitas Keanggotaan GMM (Soft Assignment)",
        )
        fig_gmm_p.update_layout(height=360)
        st.plotly_chart(fig_gmm_p, width="stretch")

    with c_pca:
        fig_pca = px.scatter(
            df_unsup_view,
            x="PC1",
            y="PC2",
            color="gmm_cluster",
            opacity=0.55,
            hover_data=["platform", "engagement_likes", "engagement_shares", "engagement_comments", "user_followers"],
            title=f"Proyeksi PCA 2D Cluster GMM (k={k_opt}) + Posisi Input Pengguna",
        )
        fig_pca.add_trace(
            go.Scatter(
                x=[user_pca[0]],
                y=[user_pca[1]],
                mode="markers+text",
                marker=dict(symbol="star", size=18, color="black", line=dict(width=2, color="yellow")),
                text=["Input Anda"],
                textposition="top center",
                name="Input Anda",
            )
        )
        fig_pca.update_layout(height=360)
        st.plotly_chart(fig_pca, width="stretch")

    st.markdown("#### Profil Rata-Rata Cluster GMM")
    st.dataframe(cluster_profile_df, width="stretch", hide_index=True)

# ==============================================================================
# TAB C: EVALUASI MODEL & DIAGNOSIS UNDERFIT / OVERFIT
# ==============================================================================
with tab_eval:
    st.subheader("Evaluasi Numerik & Diagnosis Underfit / Overfit / Good Fit (Rubrik IS388)")

    st.markdown("### 1. Supervised Learning — Pemilihan Metrik, Hasil Numerik & Diagnosis Fit")
    st.markdown(
        """
        - **Metode Evaluasi yang Dipilih:** Stratified 80/20 Hold-out Split & Stratified 5-Fold Cross-Validation (`return_train_score=True`),
          menggunakan **Macro F1-Score** sebagai metrik utama (adil untuk 3 kelas seimbang: `Low`, `Medium`, `High Share`),
          didampingi **Accuracy**, **ROC-AUC (OvR)**, **Confusion Matrix**, dan **Learning Curve**.
        - **Alasan Pemilihan:** `DummyClassifier` menjadi acuan dasar (tebakan kelas mayoritas: Accuracy `0,334`, Macro F1 `0,167`; tebakan acak 3 kelas seimbang setara `0,333`).
        """
    )

    st.dataframe(sup_df, width="stretch", hide_index=True)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        melt_df = sup_df.melt(
            id_vars=["Model", "Diagnosis Fit"],
            value_vars=["CV Train F1", "CV Val F1"],
            var_name="Split",
            value_name="Macro F1",
        )
        fig_gap = px.bar(
            melt_df,
            x="Model",
            y="Macro F1",
            color="Split",
            barmode="group",
            title="Perbandingan CV Train vs Validation Macro F1 (Cek Underfit vs Overfit)",
        )
        fig_gap.add_hline(y=0.333, line_dash="dash", annotation_text="Acuan Acak 3 Kelas (0,333)")
        fig_gap.update_layout(xaxis_tickangle=-25, height=400)
        st.plotly_chart(fig_gap, width="stretch")

    with col_e2:
        lc_fig = go.Figure()
        lc_colors = ["#1f77b4", "#2ca02c", "#d62728"]
        for idx, (m_name, lc) in enumerate(arts["learning_curves"].items()):
            color = lc_colors[idx % len(lc_colors)]
            lc_fig.add_trace(
                go.Scatter(
                    x=lc["train_sizes"],
                    y=lc["train_mean"],
                    mode="lines+markers",
                    name=f"{m_name} (Train)",
                    line=dict(color=color, dash="solid"),
                )
            )
            lc_fig.add_trace(
                go.Scatter(
                    x=lc["train_sizes"],
                    y=lc["val_mean"],
                    mode="lines+markers",
                    name=f"{m_name} (CV Val)",
                    line=dict(color=color, dash="dot"),
                )
            )
        lc_fig.update_layout(
            title="Learning Curve (Macro F1 vs Ukuran Data Latih)",
            xaxis_title="Jumlah Sampel Data Latih",
            yaxis_title="Macro F1-Score",
            yaxis_range=[0, 1.05],
            height=400,
        )
        st.plotly_chart(lc_fig, width="stretch")

    cm_model = st.selectbox("Lihat Confusion Matrix (Data Uji 20% = 629 Post) untuk Model:", sup_df["Model"].tolist())
    cm_arr = arts["confusion_matrices"][cm_model]
    fig_cm = px.imshow(
        cm_arr,
        x=CLASS_ORDER,
        y=CLASS_ORDER,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Label", y="True Label", color="Jumlah"),
        title=f"Confusion Matrix — {cm_model}",
    )
    fig_cm.update_layout(height=360)
    st.plotly_chart(fig_cm, width="stretch")

    st.success(
        "**Kesimpulan Diagnosis Supervised Learning:**\n"
        "1. **Underfit (High Bias):** `AdaBoost (Underfit Demo)` menghasilkan CV Train F1 = `0,227` dan CV Val F1 = `0,216` "
        "(gap kecil `0,011`, tetapi kedua skor jauh di bawah potensi model maupun tebakan acak 3 kelas `0,333`).\n"
        "2. **Underfit akibat Sinyal Data Lemah:** `MLP Neural Network` (Train `0,403`, Val `0,319`) dan `ExtraTrees (Regularized)` "
        "(Train `0,442`, Val `0,311`) tidak mampu menembus performa acak pada data validasi.\n"
        "3. **Overfit / Severe Overfit (High Variance):** `ExtraTrees (Unconstrained)` menghafal data latih dengan CV Train F1 = `1,000`, "
        "namun jatuh menjadi CV Val F1 = `0,319` (**gap = 0,681**). `HistGradientBoosting` juga mengalami overfit (Train `0,804` vs Val `0,333`, **gap = 0,472**).\n"
        "4. **Mengapa Tidak Tercapai Good Fit?** Karena dalam dataset `sustainability_social_media_posts.csv`, "
        "fitur metadata dan teks tidak memiliki hubungan kausal/statistik yang cukup kuat dengan jumlah shares (selaras dengan temuan Bab V.B–V.C Laporan Kelompok 1)."
    )

    st.divider()
    st.markdown("### 2. Unsupervised Learning — Evaluasi GMM (`k=2..12`) & Pembanding BIRCH")
    st.markdown(
        """
        - **Metode Evaluasi yang Dipilih:** **BIC & AIC** (pemilihan kompleksitas komponen GMM), **Train vs Test Log-Likelihood** (evaluasi generalisasi & potensi overfit pada model probabilistik),
          serta **Silhouette Score**, **Davies-Bouldin Index**, **Calinski-Harabasz Index**, dan **Adjusted Rand Index (ARI)** antar-algoritma (`GMM` vs `BIRCH`).
        """
    )

    u_e1, u_e2 = st.columns(2)
    with u_e1:
        fig_bic = px.line(
            gmm_sweep_df,
            x="k",
            y=["BIC", "AIC"],
            markers=True,
            title=f"Pemilihan Jumlah Komponen GMM (BIC Minimum di k={k_opt})",
        )
        fig_bic.update_layout(height=360)
        st.plotly_chart(fig_bic, width="stretch")

    with u_e2:
        fig_ll = px.line(
            gmm_sweep_df,
            x="k",
            y=["Train Log-Likelihood", "Test Log-Likelihood"],
            markers=True,
            title="GMM Train vs Test Log-Likelihood (Diagnosis Overfit Unsupervised)",
        )
        fig_ll.update_layout(height=360)
        st.plotly_chart(fig_ll, width="stretch")

    st.dataframe(gmm_sweep_df, width="stretch", hide_index=True)

    st.markdown(f"#### Perbandingan GMM vs BIRCH pada `k = {k_opt}` (ARI = `{arts['ari_gmm_birch']:.3f}`)")
    st.dataframe(unsup_cmp_df, width="stretch", hide_index=True)

    st.info(
        f"**Kesimpulan Diagnosis Unsupervised Learning:**\n"
        f"- **Pemilihan `k` Optimal:** Berdasarkan BIC terendah, `k = {k_opt}` dipilih (`BIC = {gmm_sweep_df.loc[gmm_sweep_df['k']==k_opt, 'BIC'].values[0]:,.1f}`).\n"
        f"- **Generalisasi (Train vs Test Log-Likelihood):** Pada `k = {k_opt}`, selisih Train vs Test Log-Likelihood sangat kecil (`{gmm_sweep_df.loc[gmm_sweep_df['k']==k_opt, 'LL Gap'].values[0]:.4f}`), "
        f"sehingga GMM tidak menghafal noise secara ekstrem; namun jika `k` diperbesar hingga `k = 12`, Train LL terus naik (`-3,0751`) sedangkan Test LL tertinggal (`-3,1837`, gap melebar menjadi `0,1086`) sebagai tanda awal **overfitting**.\n"
        f"- **Kualitas Pemisahan Cluster:** Nilai **Silhouette Score** berada di rentang `0,118 – 0,183` (< `0,25`), **Davies-Bouldin** > `1,3`, dan kesepakatan **GMM vs BIRCH** (`ARI = {arts['ari_gmm_birch']:.3f}`) rendah. "
        f"Artinya struktur cluster alami pada metrik engagement bersifat lemah (tersebar merata/seragam) sehingga hasil cluster dipakai sebagai ringkasan segmentasi profil interaksi, bukan pemisahan kelompok yang tegas."
    )
