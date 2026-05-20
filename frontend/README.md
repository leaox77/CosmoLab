# 🌌 CosmoLab
### Laboratorio Virtual de Aprendizaje No Supervisado · Datos SDSS

---

## Estructura de Carpetas

```
cosmolab/
├── backend/
│   ├── main.py              ← FastAPI + pipeline ML completo
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── CosmoLab.jsx     ← Componente React principal
    │   └── main.jsx         ← Entry point (Vite)
    ├── index.html
    ├── tailwind.config.js
    ├── vite.config.js
    └── package.json
```

---

## Backend — FastAPI

### Instalación

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API disponible en: `http://localhost:8000`  
Docs interactivos: `http://localhost:8000/docs`

### Endpoint principal

**POST** `/api/process-ml`

```json
{
  "algorithm": "kmeans",
  "n_clusters": 3,
  "covariance_type": "full"
}
```

**Respuesta:**
```json
{
  "points": [
    {
      "id": 0, "pc1": -1.23, "pc2": 0.45,
      "cluster": 1, "probability": null,
      "u": 18.5, "g": 17.8, "r": 17.4, "i": 17.1, "z": 16.9,
      "redshift": 0.0012
    }
  ],
  "metrics": {
    "silhouette_score": 0.4821,
    "bic": null, "aic": null,
    "execution_time_ms": 312.5,
    "pca_variance_pc1": 58.4,
    "pca_variance_pc2": 22.1,
    "pca_variance_cumulative": 80.5,
    "n_samples": 1187,
    "n_clusters": 3,
    "algorithm": "kmeans",
    "inertia": 2341.2
  },
  "cluster_centers_pc": [
    {"cluster": 0, "pc1": -2.1, "pc2": 0.3},
    {"cluster": 1, "pc1":  1.5, "pc2": -0.8},
    {"cluster": 2, "pc1":  0.2, "pc2":  2.1}
  ]
}
```

---

## Frontend — React + Vite + Tailwind

### Instalación

```bash
cd frontend
npm install
npm run dev
```

App disponible en: `http://localhost:5173`

---

## Pipeline ML — Detalle Técnico

| Paso | Técnica | Parámetros |
|------|---------|------------|
| Carga | Dataset SDSS sintético (DR17-like) | 1,200 objetos, 4 poblaciones |
| Outliers | IQR Clipping | k=2.5 |
| Escala | StandardScaler | μ=0, σ=1 por feature |
| Reducción | PCA | n_components=2 |
| Modelo A | KMeans++ | n_init=15, max_iter=500 |
| Modelo B | GaussianMixture | n_init=5, max_iter=300 |
| Métrica A | Silhouette Score | muestra n≤800 |
| Métrica B | BIC + AIC | escala con log-likelihood |

---

## Interpretación de Métricas

### K-Means
- **Silhouette Score ∈ [-1, 1]**: >0.5 = buenos clústeres, <0.25 = solapamiento
- **Inercia**: menor es mejor; buscar el "codo" al variar k

### GMM  
- **BIC/AIC**: valores menores = mejor ajuste con penalización por complejidad
- **Probabilidades**: opacidad de puntos refleja confianza de asignación
- **Covarianza full**: más flexible pero más costoso; spherical es el más simple

---

*CosmoLab v1.0 · FastAPI + Scikit-Learn + React + Recharts*