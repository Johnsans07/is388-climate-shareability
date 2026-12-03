# IS388 Course 13 — Evaluation and Deployment

**Topik Proyek:** Analisis Pola Engagement Unggahan Media Sosial Bertema Keberlanjutan dan Aksi Iklim (`sustainability_social_media_posts.csv`)

## Ringkasan Model (Berbeda dari Anggota Kelompok Lain)
- **Supervised Learning (3-Class Shareability Tier: `Low Share`, `Medium Share`, `High Share` berdasarkan tertil `engagement_shares`):**
  - `DummyClassifier` (Baseline)
  - `AdaBoostClassifier` (Underfit Demo)
  - `MLPClassifier` (Neural Network)
  - `ExtraTreesClassifier` (Regularized & Unconstrained / Overfit Demo)
  - `HistGradientBoostingClassifier`
  - Preprocessing: `OneHotEncoder`, `RobustScaler`, `TfidfVectorizer` + `TruncatedSVD` (LSA)
- **Unsupervised Learning (4 Metrik Numerik dengan `RobustScaler`):**
  - `GaussianMixture` (GMM, `k=5` optimal berdasarkan BIC minimum)
  - `Birch` (`k=5`, pembanding hierarkis)

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python model_pipeline.py
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder proyek ini ke repository GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io/), login dengan GitHub.
3. Klik **Create app** -> pilih repository -> pilih branch `main` -> Main file path: `app.py` -> klik **Deploy**.
