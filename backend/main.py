"""
CosmoLab: Laboratorio Virtual de Aprendizaje No Supervisado para Datos del SDSS
Backend FastAPI — Ingeniería de ML completa con Scikit-Learn
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import time
import warnings

warnings.filterwarnings("ignore")

app = FastAPI(
    title="CosmoLab API",
    description="Pipeline de ML No Supervisado sobre datos SDSS",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Modelos Pydantic
# ---------------------------------------------------------------------------

class MLRequest(BaseModel):
    algorithm: str = Field(..., pattern="^(kmeans|gmm)$")
    n_clusters: int = Field(..., ge=2, le=6)
    covariance_type: str = Field(default="full", pattern="^(spherical|tied|diag|full)$")

    @field_validator("covariance_type")
    @classmethod
    def validate_cov(cls, v: str, info) -> str:
        return v


class PointData(BaseModel):
    id: int
    pc1: float
    pc2: float
    cluster: int
    probability: float | None
    u: float
    g: float
    r: float
    i: float
    z: float
    redshift: float


class MetricsData(BaseModel):
    silhouette_score: float | None
    bic: float | None
    aic: float | None
    execution_time_ms: float
    pca_variance_pc1: float
    pca_variance_pc2: float
    pca_variance_cumulative: float
    n_samples: int
    n_clusters: int
    algorithm: str
    inertia: float | None


class MLResponse(BaseModel):
    points: list[PointData]
    metrics: MetricsData
    cluster_centers_pc: list[dict] | None


# ---------------------------------------------------------------------------
# Generación del dataset sintético SDSS (fotometría realista)
# ---------------------------------------------------------------------------

def generate_sdss_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """
    Genera un dataset SDSS fotométrico sintético con poblaciones estelares y galácticas
    estadísticamente realistas basadas en las distribuciones del SDSS DR17.
    
    Poblaciones:
      0 - Estrellas de la secuencia principal (azules-blancas)
      1 - Galaxias espirales tardías
      2 - Galaxias elípticas / quiescentas
      3 - Cuásares (QSOs) de alto redshift
    """
    rng = np.random.default_rng(seed)
    records = []

    # --- Población 0: Estrellas secuencia principal (n≈350) ---
    n0 = 350
    u0 = rng.normal(18.5, 0.8, n0)
    g0 = rng.normal(17.8, 0.7, n0)
    r0 = rng.normal(17.4, 0.6, n0)
    i0 = rng.normal(17.1, 0.6, n0)
    z0 = rng.normal(16.9, 0.6, n0)
    red0 = np.abs(rng.normal(0.0, 0.002, n0))
    for j in range(n0):
        records.append((u0[j], g0[j], r0[j], i0[j], z0[j], red0[j]))

    # --- Población 1: Galaxias espirales (n≈320) ---
    n1 = 320
    u1 = rng.normal(19.5, 1.0, n1)
    g1 = rng.normal(18.5, 0.9, n1)
    r1 = rng.normal(17.9, 0.8, n1)
    i1 = rng.normal(17.6, 0.7, n1)
    z1 = rng.normal(17.4, 0.7, n1)
    red1 = np.abs(rng.normal(0.08, 0.03, n1))
    for j in range(n1):
        records.append((u1[j], g1[j], r1[j], i1[j], z1[j], red1[j]))

    # --- Población 2: Galaxias elípticas (n≈280) ---
    n2 = 280
    u2 = rng.normal(20.8, 1.1, n2)
    g2 = rng.normal(19.2, 0.9, n2)
    r2 = rng.normal(18.3, 0.8, n2)
    i2 = rng.normal(17.8, 0.7, n2)
    z2 = rng.normal(17.5, 0.7, n2)
    red2 = np.abs(rng.normal(0.15, 0.05, n2))
    for j in range(n2):
        records.append((u2[j], g2[j], r2[j], i2[j], z2[j], red2[j]))

    # --- Población 3: Cuásares (n≈250) ---
    n3 = n_samples - n0 - n1 - n2
    u3 = rng.normal(21.5, 1.5, n3)
    g3 = rng.normal(20.8, 1.3, n3)
    r3 = rng.normal(20.3, 1.2, n3)
    i3 = rng.normal(20.0, 1.1, n3)
    z3 = rng.normal(19.7, 1.0, n3)
    red3 = rng.uniform(0.5, 2.5, n3)
    for j in range(n3):
        records.append((u3[j], g3[j], r3[j], i3[j], z3[j], red3[j]))

    df = pd.DataFrame(records, columns=["u", "g", "r", "i", "z", "redshift"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Pipeline de ML
# ---------------------------------------------------------------------------

def clip_outliers_iqr(df: pd.DataFrame, cols: list[str], k: float = 2.5) -> pd.DataFrame:
    """Recorte de outliers usando el rango intercuartílico."""
    df_clean = df.copy()
    for col in cols:
        q1, q3 = df_clean[col].quantile(0.25), df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        df_clean[col] = df_clean[col].clip(lower, upper)
    return df_clean


def run_ml_pipeline(req: MLRequest) -> MLResponse:
    t_start = time.perf_counter()

    # 1. Carga de datos
    df_raw = generate_sdss_dataset(n_samples=1200)
    feature_cols = ["u", "g", "r", "i", "z", "redshift"]

    # 2. Preprocesamiento robusto
    df_clean = clip_outliers_iqr(df_raw, feature_cols, k=2.5)
    df_clean.dropna(subset=feature_cols, inplace=True)
    X_raw = df_clean[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 3. Reducción de dimensionalidad — PCA a 2 componentes
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_pc1 = float(pca.explained_variance_ratio_[0])
    var_pc2 = float(pca.explained_variance_ratio_[1])
    var_cumulative = float(var_pc1 + var_pc2)

    n_samples = X_pca.shape[0]

    # 4. Modelado
    labels: np.ndarray
    probabilities: np.ndarray | None = None
    inertia: float | None = None
    bic_val: float | None = None
    aic_val: float | None = None
    silhouette_val: float | None = None
    cluster_centers_pc: list[dict] | None = None

    if req.algorithm == "kmeans":
        model = KMeans(
            n_clusters=req.n_clusters,
            init="k-means++",
            n_init=15,
            max_iter=500,
            random_state=42,
        )
        model.fit(X_pca)
        labels = model.labels_
        inertia = float(model.inertia_)

        # Silhouette score (costoso en n grande → muestra si n > 800)
        n_sil = min(n_samples, 800)
        idx = np.random.default_rng(42).choice(n_samples, n_sil, replace=False)
        silhouette_val = float(silhouette_score(X_pca[idx], labels[idx]))

        # Centros en espacio PCA
        cluster_centers_pc = [
            {"cluster": int(c), "pc1": float(model.cluster_centers_[c, 0]), "pc2": float(model.cluster_centers_[c, 1])}
            for c in range(req.n_clusters)
        ]

    else:  # GMM
        model = GaussianMixture(
            n_components=req.n_clusters,
            covariance_type=req.covariance_type,
            max_iter=300,
            n_init=5,
            random_state=42,
        )
        model.fit(X_pca)
        labels = model.predict(X_pca)
        probabilities = model.predict_proba(X_pca)  # shape (n, k)
        bic_val = float(model.bic(X_pca))
        aic_val = float(model.aic(X_pca))

    # 5. Construcción de la respuesta
    t_end = time.perf_counter()
    exec_ms = (t_end - t_start) * 1000.0

    points: list[PointData] = []
    for idx in range(n_samples):
        prob = None
        if probabilities is not None:
            lbl = int(labels[idx])
            prob = float(probabilities[idx, lbl])

        row = df_clean.iloc[idx]
        points.append(
            PointData(
                id=int(idx),
                pc1=float(X_pca[idx, 0]),
                pc2=float(X_pca[idx, 1]),
                cluster=int(labels[idx]),
                probability=prob,
                u=float(row["u"]),
                g=float(row["g"]),
                r=float(row["r"]),
                i=float(row["i"]),
                z=float(row["z"]),
                redshift=float(row["redshift"]),
            )
        )

    metrics = MetricsData(
        silhouette_score=silhouette_val,
        bic=bic_val,
        aic=aic_val,
        execution_time_ms=round(exec_ms, 2),
        pca_variance_pc1=round(var_pc1 * 100, 2),
        pca_variance_pc2=round(var_pc2 * 100, 2),
        pca_variance_cumulative=round(var_cumulative * 100, 2),
        n_samples=n_samples,
        n_clusters=req.n_clusters,
        algorithm=req.algorithm,
        inertia=inertia,
    )

    return MLResponse(points=points, metrics=metrics, cluster_centers_pc=cluster_centers_pc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "CosmoLab API v1.0"}


@app.post("/api/process-ml", response_model=MLResponse)
async def process_ml(req: MLRequest):
    try:
        result = run_ml_pipeline(req)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Error de validación ML: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno del pipeline: {exc}")
