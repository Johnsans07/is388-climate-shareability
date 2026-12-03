"""Training and evaluation pipeline for IS388 Course 13 deployment.

Models are intentionally distinct from other group members:
- Supervised (3-class Shareability Tier from engagement_shares tertiles):
  DummyClassifier, AdaBoostClassifier, MLPClassifier,
  ExtraTreesClassifier (Regularized & Unconstrained), HistGradientBoostingClassifier.
- Unsupervised (4 engagement/account numerical features with RobustScaler):
  GaussianMixture (GMM) and Birch.
"""

from __future__ import annotations

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sustainability_social_media_posts.csv"
ROOT_DATA_PATH = BASE_DIR / "sustainability_social_media_posts.csv"
MODELS_DIR = BASE_DIR / "models"
ARTIFACT_PATH = MODELS_DIR / "artifacts.joblib"
ROOT_ARTIFACT_PATH = BASE_DIR / "artifacts.joblib"

CAT_COLS = ["platform", "climate_topic", "hashtag", "user_location", "post_sentiment"]
NUM_COLS = [
    "user_followers",
    "bulan_post",
    "hari_post",
    "is_weekend",
    "panjang_teks",
    "jumlah_kata",
    "panjang_cta",
]
TEXT_COL = "teks_gabungan"
CLASS_ORDER = ["Low Share", "Medium Share", "High Share"]
UNSUP_COLS = [
    "engagement_likes",
    "engagement_shares",
    "engagement_comments",
    "user_followers",
]


def resolve_data_path(csv_path: Path = DATA_PATH) -> Path:
    """Locate CSV in data/ subfolder or repository root."""
    if csv_path.exists():
        return csv_path
    if ROOT_DATA_PATH.exists():
        return ROOT_DATA_PATH
    raise FileNotFoundError(
        f"Dataset tidak ditemukan di {csv_path} maupun {ROOT_DATA_PATH}. "
        "Pastikan sustainability_social_media_posts.csv sudah di-upload ke GitHub."
    )


def load_and_prepare_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load CSV and apply CRISP-DM preparation consistent with group report."""
    df = pd.read_csv(resolve_data_path(csv_path))
    text_columns = [
        "username",
        "platform",
        "hashtag",
        "post_text",
        "user_location",
        "post_sentiment",
        "climate_topic",
        "call_to_action",
    ]
    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()

    df["hashtag"] = df["hashtag"].str.lower()
    df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce")

    for col in UNSUP_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates().sort_values("post_id").reset_index(drop=True)
    df["total_engagement"] = (
        df["engagement_likes"] + df["engagement_shares"] + df["engagement_comments"]
    )
    df["bulan_post"] = df["post_date"].dt.month
    df["hari_post"] = df["post_date"].dt.day_of_week
    df["is_weekend"] = (df["hari_post"] >= 5).astype(int)
    df["panjang_teks"] = df["post_text"].str.len()
    df["jumlah_kata"] = df["post_text"].str.split().str.len()
    df["panjang_cta"] = df["call_to_action"].str.len()
    df[TEXT_COL] = df["post_text"] + " " + df["call_to_action"]

    # 3 balanced Shareability tiers based on tertiles of engagement_shares
    df["share_tier"] = pd.qcut(
        df["engagement_shares"], q=3, labels=CLASS_ORDER
    ).astype(str)
    return df


def build_supervised_preprocessor() -> ColumnTransformer:
    """Create feature pipeline using OneHotEncoder, RobustScaler, and TF-IDF + LSA."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", RobustScaler(), NUM_COLS),
            (
                "lsa",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=300, stop_words="english")),
                        ("svd", TruncatedSVD(n_components=10, random_state=RANDOM_STATE)),
                    ]
                ),
                TEXT_COL,
            ),
        ]
    )


def diagnose_fit(train_score: float, val_score: float, baseline_score: float, is_baseline: bool = False) -> str:
    """Classify model fit status objectively from train, validation, and baseline scores."""
    if is_baseline:
        return "Baseline Acuan"
    gap = train_score - val_score
    if gap >= 0.30:
        return "Severe Overfit (High Variance)"
    if gap >= 0.15:
        return "Overfit (High Variance)"
    if val_score <= baseline_score + 0.17 and train_score < 0.50:
        return "Underfit (High Bias)"
    if val_score <= 0.36 and train_score < 0.55:
        return "Underfit (Sinyal Data Lemah)"
    return "Good Fit"


def train_and_evaluate() -> dict:
    """Train all supervised & unsupervised models and collect evaluation artifacts."""
    df = load_and_prepare_data()
    share_q33, share_q66 = df["engagement_shares"].quantile([1 / 3, 2 / 3]).tolist()

    X = df[CAT_COLS + NUM_COLS + [TEXT_COL]]
    y = df["share_tier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "AdaBoost (Underfit Demo)": AdaBoostClassifier(
            n_estimators=20, learning_rate=0.1, random_state=RANDOM_STATE
        ),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1.0,
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
        "ExtraTrees (Regularized)": ExtraTreesClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
        "ExtraTrees (Unconstrained)": ExtraTreesClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained_models = {}
    sup_rows = []
    confusion_matrices = {}
    class_reports = {}

    baseline_cv_val = 0.0
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_supervised_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        trained_models[name] = pipe

        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)
        train_f1 = float(f1_score(y_train, y_train_pred, average="macro", zero_division=0))
        test_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
        test_acc = float(accuracy_score(y_test, y_test_pred))

        # Probability-based OvR ROC-AUC
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_test)
            # Align columns to pipe.classes_
            y_test_bin = pd.get_dummies(y_test).reindex(columns=pipe.classes_, fill_value=0).values
            test_auc = float(roc_auc_score(y_test_bin, probs, multi_class="ovr", average="macro"))
        else:
            test_auc = np.nan

        cv_res = cross_validate(
            pipe, X, y, cv=cv5, scoring="f1_macro", return_train_score=True
        )
        cv_train_f1 = float(cv_res["train_score"].mean())
        cv_val_f1 = float(cv_res["test_score"].mean())
        cv_val_std = float(cv_res["test_score"].std())

        if name.startswith("Baseline"):
            baseline_cv_val = cv_val_f1

        fit_status = diagnose_fit(
            cv_train_f1, cv_val_f1, baseline_cv_val, is_baseline=name.startswith("Baseline")
        )

        sup_rows.append(
            {
                "Model": name,
                "Train Macro F1 (80%)": round(train_f1, 3),
                "Test Macro F1 (20%)": round(test_f1, 3),
                "Test Accuracy": round(test_acc, 3),
                "Test ROC-AUC (OvR)": round(test_auc, 3),
                "CV Train F1": round(cv_train_f1, 3),
                "CV Val F1": round(cv_val_f1, 3),
                "CV Val SD": round(cv_val_std, 3),
                "Gap (CV Train - Val)": round(cv_train_f1 - cv_val_f1, 3),
                "Diagnosis Fit": fit_status,
            }
        )

        confusion_matrices[name] = confusion_matrix(
            y_test, y_test_pred, labels=CLASS_ORDER
        )
        class_reports[name] = classification_report(
            y_test, y_test_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        )

    sup_summary = pd.DataFrame(sup_rows)

    # Learning curves for 3 representative regimes: Underfit (AdaBoost), Regularized (MLP), Overfit (ExtraTrees Unconstrained)
    lc_data = {}
    lc_models = {
        "AdaBoost (Underfit)": candidates["AdaBoost (Underfit Demo)"],
        "MLP Neural Network": candidates["MLP Neural Network"],
        "ExtraTrees (Unconstrained / Overfit)": candidates["ExtraTrees (Unconstrained)"],
    }
    for label, clf in lc_models.items():
        pipe = Pipeline([("prep", build_supervised_preprocessor()), ("clf", clf)])
        sizes, tr_scores, val_scores = learning_curve(
            pipe,
            X,
            y,
            cv=cv5,
            train_sizes=np.linspace(0.2, 1.0, 5),
            scoring="f1_macro",
            n_jobs=-1,
        )
        lc_data[label] = {
            "train_sizes": sizes.tolist(),
            "train_mean": tr_scores.mean(axis=1).tolist(),
            "val_mean": val_scores.mean(axis=1).tolist(),
        }

    # --- UNSUPERVISED LEARNING: GMM + BIRCH ---
    X_unsup = df[UNSUP_COLS].copy()
    unsup_scaler = RobustScaler()
    X_unsup_scaled = unsup_scaler.fit_transform(X_unsup)
    Xu_train, Xu_test = train_test_split(
        X_unsup_scaled, test_size=0.20, random_state=RANDOM_STATE
    )

    gmm_sweep = []
    for k in range(2, 13):
        gmm_k = GaussianMixture(
            n_components=k, covariance_type="full", n_init=5, random_state=RANDOM_STATE
        ).fit(Xu_train)
        lbl_all = gmm_k.predict(X_unsup_scaled)
        tr_ll = float(gmm_k.score(Xu_train))
        te_ll = float(gmm_k.score(Xu_test))
        gmm_sweep.append(
            {
                "k": k,
                "Train Log-Likelihood": round(tr_ll, 4),
                "Test Log-Likelihood": round(te_ll, 4),
                "LL Gap": round(tr_ll - te_ll, 4),
                "BIC": round(float(gmm_k.bic(Xu_train)), 1),
                "AIC": round(float(gmm_k.aic(Xu_train)), 1),
                "Silhouette": round(float(silhouette_score(X_unsup_scaled, lbl_all)), 3),
                "Davies-Bouldin": round(float(davies_bouldin_score(X_unsup_scaled, lbl_all)), 3),
                "Calinski-Harabasz": round(float(calinski_harabasz_score(X_unsup_scaled, lbl_all)), 1),
            }
        )
    gmm_sweep_df = pd.DataFrame(gmm_sweep)

    # Optimal k based on lowest BIC
    k_opt = int(gmm_sweep_df.loc[gmm_sweep_df["BIC"].idxmin(), "k"])
    gmm_final = GaussianMixture(
        n_components=k_opt, covariance_type="full", n_init=10, random_state=RANDOM_STATE
    ).fit(X_unsup_scaled)
    gmm_labels = gmm_final.predict(X_unsup_scaled)

    birch_final = Birch(n_clusters=k_opt, threshold=0.35).fit(X_unsup_scaled)
    birch_labels = birch_final.predict(X_unsup_scaled)

    ari_gmm_birch = float(adjusted_rand_score(gmm_labels, birch_labels))

    unsup_compare_df = pd.DataFrame(
        [
            {
                "Algoritma": f"Gaussian Mixture Model (k={k_opt})",
                "Silhouette": round(float(silhouette_score(X_unsup_scaled, gmm_labels)), 3),
                "Davies-Bouldin": round(float(davies_bouldin_score(X_unsup_scaled, gmm_labels)), 3),
                "Calinski-Harabasz": round(float(calinski_harabasz_score(X_unsup_scaled, gmm_labels)), 1),
            },
            {
                "Algoritma": f"BIRCH (k={k_opt}, threshold=0.35)",
                "Silhouette": round(float(silhouette_score(X_unsup_scaled, birch_labels)), 3),
                "Davies-Bouldin": round(float(davies_bouldin_score(X_unsup_scaled, birch_labels)), 3),
                "Calinski-Harabasz": round(float(calinski_harabasz_score(X_unsup_scaled, birch_labels)), 1),
            },
        ]
    )

    pca_vis = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_unsup_scaled)
    pca_coords = pca_vis.transform(X_unsup_scaled)

    df_unsup_view = df[
        ["post_id", "platform", "post_sentiment", "climate_topic", *UNSUP_COLS, "total_engagement"]
    ].copy()
    df_unsup_view["gmm_cluster"] = [f"Cluster {c}" for c in gmm_labels]
    df_unsup_view["birch_cluster"] = [f"Cluster {c}" for c in birch_labels]
    df_unsup_view["PC1"] = pca_coords[:, 0]
    df_unsup_view["PC2"] = pca_coords[:, 1]

    cluster_profile = (
        df_unsup_view.groupby("gmm_cluster")[UNSUP_COLS + ["total_engagement"]]
        .agg(["count", "mean"])
    )
    # Build clean flat profile table
    profile_rows = []
    for cl in sorted(df_unsup_view["gmm_cluster"].unique()):
        sub = df_unsup_view[df_unsup_view["gmm_cluster"] == cl]
        profile_rows.append(
            {
                "Cluster": cl,
                "Jumlah Post": len(sub),
                "Persentase (%)": round(len(sub) / len(df_unsup_view) * 100, 1),
                "Rata-rata Likes": round(sub["engagement_likes"].mean(), 0),
                "Rata-rata Shares": round(sub["engagement_shares"].mean(), 0),
                "Rata-rata Comments": round(sub["engagement_comments"].mean(), 0),
                "Rata-rata Followers": round(sub["user_followers"].mean(), 0),
                "Rata-rata Total Engagement": round(sub["total_engagement"].mean(), 0),
            }
        )
    cluster_profile_df = pd.DataFrame(profile_rows)

    # Dropdown metadata for UI
    ui_options = {
        "platforms": sorted(df["platform"].unique().tolist()),
        "topics": sorted(df["climate_topic"].unique().tolist()),
        "hashtags": sorted(df["hashtag"].unique().tolist()),
        "locations": sorted(df["user_location"].unique().tolist()),
        "sentiments": sorted(df["post_sentiment"].unique().tolist()),
        "sample_texts": df["post_text"].head(5).tolist(),
        "sample_ctas": sorted(df["call_to_action"].unique().tolist())[:25],
        "share_thresholds": (round(share_q33, 1), round(share_q66, 1)),
        "dataset_shape": df.shape,
        "tier_counts": df["share_tier"].value_counts().to_dict(),
    }

    artifacts = {
        "trained_models": trained_models,
        "sup_summary": sup_summary,
        "confusion_matrices": confusion_matrices,
        "class_reports": class_reports,
        "learning_curves": lc_data,
        "unsup_scaler": unsup_scaler,
        "gmm_final": gmm_final,
        "birch_final": birch_final,
        "pca_vis": pca_vis,
        "gmm_sweep": gmm_sweep_df,
        "unsup_compare": unsup_compare_df,
        "ari_gmm_birch": ari_gmm_birch,
        "k_opt": k_opt,
        "df_unsup_view": df_unsup_view,
        "cluster_profile": cluster_profile_df,
        "ui_options": ui_options,
        "class_order": CLASS_ORDER,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, ARTIFACT_PATH, compress=3)
    return artifacts


if __name__ == "__main__":
    arts = train_and_evaluate()
    size_mb = os.path.getsize(ARTIFACT_PATH) / (1024 * 1024)
    print(f"Saved artifacts to {ARTIFACT_PATH} ({size_mb:.2f} MB)")
    print("\n=== SUPERVISED SUMMARY ===")
    print(arts["sup_summary"].to_string(index=False))
    print(f"\n=== UNSUPERVISED OPTIMAL k={arts['k_opt']} (ARI GMM vs BIRCH = {arts['ari_gmm_birch']:.3f}) ===")
    print(arts["unsup_compare"].to_string(index=False))
    print("\n=== CLUSTER PROFILE ===")
    print(arts["cluster_profile"].to_string(index=False))
