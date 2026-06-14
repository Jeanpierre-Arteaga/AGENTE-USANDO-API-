# -*- coding: utf-8 -*-
"""
clustering_core.py
==================
NÚCLEO METODOLÓGICO (sin interfaz gráfica) del proyecto de APRENDIZAJE NO
SUPERVISADO. Aquí viven todas las funciones "puras" de Machine Learning:
preprocesamiento, validación cruzada por submuestreo, grid search manual,
evaluación sobre el conjunto de prueba y utilidades de perfilado.

Se separa del GUI a propósito (principio de responsabilidad única):
  - Permite PROBAR la lógica de ML sin levantar Tkinter (testing automatizado).
  - Mantiene el archivo de interfaz limpio y legible.

Modelos de CAJA BLANCA usados:
  1) K-Means
  2) Agglomerative Clustering (clustering jerárquico aglomerativo)

NOTA METODOLÓGICA CLAVE
-----------------------
En aprendizaje NO supervisado no hay etiquetas, por lo tanto:
  * NO aplican accuracy / precision / recall / F1 (necesitan 'y' verdadero).
  * Se evalúa con MÉTRICAS INTERNAS: Silhouette, Davies-Bouldin, Calinski-Harabasz.
  * La "validación cruzada" se reinterpreta como ESTABILIDAD del clustering ante
    submuestreo repetido (media y desviación de las métricas internas).
  * El grid search se hace MANUAL (fuerza bruta), no con GridSearchCV, porque
    GridSearchCV puntúa contra etiquetas y, además, AgglomerativeClustering no
    posee método .predict() para datos nuevos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist, pdist
from scipy.cluster.hierarchy import linkage, cophenet


# ---------------------------------------------------------------------------
# 1.1  CARGA E IDENTIFICACIÓN DE VARIABLES
# ---------------------------------------------------------------------------
def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    """Carga un CSV a un DataFrame de pandas.

    Parameters
    ----------
    ruta_csv : str
        Ruta absoluta o relativa al archivo .csv descargado de Kaggle.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(ruta_csv)
    # Limpieza mínima de nombres de columnas (espacios sobrantes).
    df.columns = [str(c).strip() for c in df.columns]
    return df


def identificar_columnas(df: pd.DataFrame):
    """Clasifica columnas en numéricas y categóricas y propone una posible
    etiqueta de referencia (NO se usa para entrenar, solo para validación
    externa opcional con ARI / NMI).

    La heurística para 'columna etiqueta' busca nombres típicos
    (outcome, target, class, label, diagnosis, cardio, ...) o columnas de muy
    baja cardinalidad. El usuario SIEMPRE puede sobreescribir esta elección.

    Returns
    -------
    dict con llaves: numericas, categoricas, etiqueta_sugerida
    """
    numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    categoricas = df.select_dtypes(exclude=[np.number]).columns.tolist()

    candidatos = {"outcome", "target", "class", "label", "diagnosis",
                  "cardio", "result", "y"}
    etiqueta = None
    for c in df.columns:
        if c.lower() in candidatos:
            etiqueta = c
            break
    # Si no hubo coincidencia por nombre, buscamos una binaria entre numéricas.
    if etiqueta is None:
        for c in numericas:
            if df[c].nunique(dropna=True) == 2:
                etiqueta = c
                break

    return {"numericas": numericas,
            "categoricas": categoricas,
            "etiqueta_sugerida": etiqueta}


# ---------------------------------------------------------------------------
# 1.1  PREPROCESAMIENTO  (scaler ajustado SOLO con entrenamiento -> sin leakage)
# ---------------------------------------------------------------------------
def construir_preprocesador(num_cols, cat_cols) -> ColumnTransformer:
    """Crea un ColumnTransformer que:
      - Numéricas: imputa la MEDIANA + estandariza (z-score).
      - Categóricas: imputa la MODA + One-Hot Encoding.

    POR QUÉ EL ESCALADO ES CRÍTICO EN CLUSTERING:
    K-Means y el clustering jerárquico (con distancia euclídea) se basan en
    DISTANCIAS. Si una variable está en miles (p. ej. Insulina) y otra en
    decenas (p. ej. nº de embarazos), la primera DOMINA por completo el cálculo
    de distancias y el clustering se vuelve trivialmente dependiente de la
    escala, no de la estructura real. La estandarización pone todas las
    variables en una escala comparable (media 0, desv. 1).
    """
    transformadores = []
    if num_cols:
        pipe_num = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformadores.append(("num", pipe_num, num_cols))
    if cat_cols:
        pipe_cat = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformadores.append(("cat", pipe_cat, cat_cols))
    return ColumnTransformer(transformers=transformadores, remainder="drop")


def preparar_X(df: pd.DataFrame,
               num_cols,
               cat_cols,
               ceros_a_nan_cols=None) -> pd.DataFrame:
    """Devuelve solo las columnas de features, tratando ceros imposibles como
    NaN en las columnas clínicas indicadas.

    En el dataset Pima, columnas como Glucose, BloodPressure, SkinThickness,
    Insulin y BMI NO pueden ser 0 fisiológicamente: un 0 es en realidad un
    valor faltante codificado. Si no se corrige, el escalado y el clustering se
    sesgan. Por eso convertimos esos 0 a NaN para que el imputador los maneje.
    """
    cols = list(num_cols) + list(cat_cols)
    X = df[cols].copy()
    if ceros_a_nan_cols:
        for c in ceros_a_nan_cols:
            if c in X.columns:
                X[c] = X[c].replace(0, np.nan)
    return X


# ---------------------------------------------------------------------------
# UTILIDAD: cálculo seguro de métricas internas
# ---------------------------------------------------------------------------
def metricas_internas(X, etiquetas):
    """Calcula Silhouette, Davies-Bouldin y Calinski-Harabasz de forma segura.

    Devuelve np.nan si la partición es degenerada (un solo cluster o cada punto
    en su propio cluster), situación en la que las métricas no están definidas.

    Interpretación:
      - Silhouette  in [-1, 1]   -> MAYOR es mejor (cohesión vs separación).
      - Davies-Bouldin >= 0      -> MENOR es mejor (similitud intra/inter).
      - Calinski-Harabasz >= 0   -> MAYOR es mejor (dispersión entre/dentro).
    """
    etiquetas = np.asarray(etiquetas)
    n_clusters = len(set(etiquetas.tolist()))
    if n_clusters < 2 or n_clusters >= len(etiquetas):
        return {"silhouette": np.nan,
                "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(X, etiquetas)),
        "davies_bouldin": float(davies_bouldin_score(X, etiquetas)),
        "calinski_harabasz": float(calinski_harabasz_score(X, etiquetas)),
    }


# ---------------------------------------------------------------------------
# OPTIMIZACIÓN DE K: método del codo y análisis de silueta
# ---------------------------------------------------------------------------
def metodo_del_codo(X, k_min=2, k_max=10, random_state=42):
    """Inercia (suma de distancias intra-cluster al cuadrado) vs K.

    El 'codo' es el K a partir del cual añadir clusters ya casi no reduce la
    inercia: ese punto de rendimiento decreciente sugiere el K adecuado.
    """
    ks, inercias = [], []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(X)
        ks.append(k)
        inercias.append(float(km.inertia_))
    return ks, inercias


def curva_silueta(X, k_min=2, k_max=10, random_state=42):
    """Silhouette promedio vs K. El máximo sugiere el K con mejor separación."""
    ks, sils = [], []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        ks.append(k)
        sils.append(float(silhouette_score(X, labels)))
    return ks, sils


# ---------------------------------------------------------------------------
# 1.2  "VALIDACIÓN CRUZADA" PARA CLUSTERING = ESTABILIDAD POR SUBMUESTREO
# ---------------------------------------------------------------------------
def _fit_modelo(modelo, params, X):
    """Ajusta el modelo indicado con sus hiperparámetros y devuelve etiquetas."""
    if modelo == "kmeans":
        est = KMeans(n_clusters=params["n_clusters"],
                     init=params.get("init", "k-means++"),
                     n_init=params.get("n_init", 10),
                     random_state=params.get("random_state", 42))
        return est.fit_predict(X)
    elif modelo == "agglomerative":
        # sklearn >= 1.4 usa 'metric'; versiones viejas usaban 'affinity'.
        try:
            est = AgglomerativeClustering(
                n_clusters=params["n_clusters"],
                linkage=params.get("linkage", "ward"),
                metric=params.get("metric", "euclidean"))
        except TypeError:  # pragma: no cover  (compatibilidad hacia atrás)
            est = AgglomerativeClustering(
                n_clusters=params["n_clusters"],
                linkage=params.get("linkage", "ward"),
                affinity=params.get("metric", "euclidean"))
        return est.fit_predict(X)
    else:
        raise ValueError(f"Modelo desconocido: {modelo}")


def _es_particion_valida(etiquetas, tam_min_cluster):
    """Una partición es válida si tiene al menos 2 clústeres y NINGUNO es
    diminuto. Esto descarta soluciones DEGENERADAS típicas de los linkages
    'average'/'single'/'complete', que aíslan 1-2 valores atípicos en un
    micro-clúster e inflan artificialmente el Silhouette (con un
    Calinski-Harabasz ridículamente bajo). Un clúster que representa a un par de
    pacientes no es un perfil clínico, es ruido."""
    _, counts = np.unique(np.asarray(etiquetas), return_counts=True)
    return len(counts) >= 2 and counts.min() >= tam_min_cluster


def cv_estabilidad(modelo, params, X, n_repeticiones=10,
                   fraccion=0.8, random_state=42, min_frac_cluster=0.05):
    """Validación cruzada por SUBMUESTREO repetido (clustering stability).

    Idea: una configuración robusta debe producir métricas internas
    ESTABLES (alta media, baja desviación) al re-agrupar submuestras aleatorias
    del conjunto de entrenamiento. Esto sustituye al k-fold supervisado, que
    aquí no aplica por ausencia de etiquetas.

    'min_frac_cluster' fija el tamaño mínimo que debe tener el clúster más
    pequeño (como fracción de la submuestra) para que la partición se considere
    válida; las degeneradas se descartan para que NO contaminen el ranking.

    Returns
    -------
    dict con media y desviación de cada métrica interna a través de las
    repeticiones, p. ej. {'silhouette_mean':..., 'silhouette_std':..., ...}
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X)
    n = X.shape[0]
    tam = max(int(round(fraccion * n)), 10)
    tam_min_cluster = max(5, int(round(min_frac_cluster * tam)))

    acum = {"silhouette": [], "davies_bouldin": [], "calinski_harabasz": []}
    for i in range(n_repeticiones):
        idx = rng.choice(n, size=tam, replace=False)
        Xs = X[idx]
        # Cada submuestra usa una semilla distinta para no replicar la partición.
        p = dict(params)
        p["random_state"] = int(rng.integers(0, 10_000))
        etiquetas = _fit_modelo(modelo, p, Xs)
        # Descartar repeticiones con particiones degeneradas (micro-clústeres).
        if not _es_particion_valida(etiquetas, tam_min_cluster):
            continue
        m = metricas_internas(Xs, etiquetas)
        for k in acum:
            if not np.isnan(m[k]):
                acum[k].append(m[k])

    resumen = {}
    for k, vals in acum.items():
        if vals:
            resumen[f"{k}_mean"] = float(np.mean(vals))
            resumen[f"{k}_std"] = float(np.std(vals))
        else:
            resumen[f"{k}_mean"] = np.nan
            resumen[f"{k}_std"] = np.nan
    return resumen


# ---------------------------------------------------------------------------
# OPTIMIZACIÓN: GRID SEARCH MANUAL (fuerza bruta) con métricas internas + CV
# ---------------------------------------------------------------------------
def _combinaciones_kmeans(k_min, k_max):
    """Genera todas las combinaciones de hiperparámetros de K-Means."""
    combos = []
    for k in range(k_min, k_max + 1):
        for init in ("k-means++", "random"):
            for n_init in (10, 20):
                combos.append({"n_clusters": k, "init": init, "n_init": n_init})
    return combos


def _combinaciones_agglo(k_min, k_max):
    """Genera combinaciones de hiperparámetros del jerárquico aglomerativo.

    RESTRICCIÓN IMPORTANTE: linkage='ward' SOLO admite metric='euclidean'.
    El grid respeta esa regla para no producir errores ni configuraciones
    metodológicamente inválidas.
    """
    combos = []
    for k in range(k_min, k_max + 1):
        for linkage in ("ward", "complete", "average"):
            if linkage == "ward":
                metrics = ("euclidean",)
            else:
                metrics = ("euclidean", "manhattan", "cosine")
            for metric in metrics:
                combos.append({"n_clusters": k,
                               "linkage": linkage,
                               "metric": metric})
    return combos


def grid_search_manual(modelo, X_train, k_min=2, k_max=8,
                       n_repeticiones=10, fraccion=0.8, random_state=42,
                       min_frac_cluster=0.05):
    """GRID SEARCH MANUAL (sin GridSearchCV).

    Recorre TODAS las combinaciones de hiperparámetros con bucles explícitos,
    evalúa cada una con validación cruzada por submuestreo (estabilidad) y se
    queda con la mejor según el Silhouette PROMEDIO (criterio primario);
    Davies-Bouldin promedio se usa como desempate (menor es mejor).

    POR QUÉ MANUAL Y NO GridSearchCV:
      1) GridSearchCV optimiza un 'score' que, por defecto, compara predicciones
         contra etiquetas verdaderas (paradigma supervisado). Aquí no hay 'y'.
      2) GridSearchCV usa K-Fold + .predict() sobre el fold de validación.
         AgglomerativeClustering NO implementa .predict(): no puede asignar
         puntos nuevos. El esquema supervisado simplemente no encaja.
      3) El criterio de selección correcto es una MÉTRICA INTERNA de clustering,
         no un error respecto a etiquetas.

    Returns
    -------
    (resultados, mejor) donde:
      resultados : lista de dicts (params + métricas CV) ordenada por silhouette.
      mejor      : el dict con la mejor configuración.
    """
    if modelo == "kmeans":
        combos = _combinaciones_kmeans(k_min, k_max)
    elif modelo == "agglomerative":
        combos = _combinaciones_agglo(k_min, k_max)
    else:
        raise ValueError(f"Modelo desconocido: {modelo}")

    resultados = []
    for params in combos:
        cv = cv_estabilidad(modelo, params, X_train,
                            n_repeticiones=n_repeticiones,
                            fraccion=fraccion, random_state=random_state,
                            min_frac_cluster=min_frac_cluster)
        fila = dict(params)
        fila.update(cv)
        resultados.append(fila)

    # Orden: silhouette_mean DESC (mejor primero); NaN al final.
    def clave(f):
        sil = f.get("silhouette_mean", np.nan)
        db = f.get("davies_bouldin_mean", np.nan)
        sil = -np.inf if (sil is None or np.isnan(sil)) else sil
        db = np.inf if (db is None or np.isnan(db)) else db
        return (sil, -db)  # mayor silhouette, luego menor davies-bouldin

    resultados.sort(key=clave, reverse=True)
    mejor = resultados[0] if resultados else None
    return resultados, mejor


# ---------------------------------------------------------------------------
# 1.3  EVALUACIÓN SOBRE EL 20% DE PRUEBA
# ---------------------------------------------------------------------------
def evaluar_test_kmeans(X_train, X_test, best_params, random_state=42):
    """Entrena K-Means SOLO con train y 'predice' el test (asigna al centroide
    más cercano vía .predict). Luego calcula métricas internas en el test.

    Esto SÍ mide generalización del modelo entrenado: los centroides aprendidos
    en train se aplican a datos no vistos.
    """
    km = KMeans(n_clusters=best_params["n_clusters"],
                init=best_params.get("init", "k-means++"),
                n_init=best_params.get("n_init", 10),
                random_state=random_state)
    km.fit(X_train)
    etiquetas_test = km.predict(X_test)
    m = metricas_internas(X_test, etiquetas_test)
    return etiquetas_test, m, km


def evaluar_test_agglo(X_train, X_test, best_params):
    """Evalúa el jerárquico en el test resolviendo su limitación: como NO tiene
    .predict(), se ajusta en train, se calculan los CENTROIDES de cada cluster
    y los puntos de test se asignan al centroide más cercano (nearest-centroid).

    Es una aproximación estándar y defendible para 'proyectar' una partición
    jerárquica a datos nuevos sin re-entrenar el dendrograma completo.
    """
    etiquetas_train = _fit_modelo("agglomerative", best_params, X_train)

    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)
    clusters = sorted(set(etiquetas_train.tolist()))
    centroides = np.vstack([X_train[etiquetas_train == c].mean(axis=0)
                            for c in clusters])

    distancias = cdist(X_test, centroides)
    etiquetas_test = distancias.argmin(axis=1)
    m = metricas_internas(X_test, etiquetas_test)
    return etiquetas_train, etiquetas_test, m, centroides


def metricas_externas(etiquetas_pred, etiquetas_ref):
    """Métricas EXTERNAS (solo si existe una etiqueta de referencia que NO se
    usó para entrenar). Útiles para verificar si los clusters coinciden con una
    categoría clínica conocida.

      - Adjusted Rand Index (ARI) in [~-0.5, 1] -> corrige por azar.
      - NMI in [0, 1] -> información mutua normalizada.
    Ambas son invariantes a la permutación de las etiquetas de cluster.
    """
    etiquetas_pred = np.asarray(etiquetas_pred)
    etiquetas_ref = np.asarray(etiquetas_ref)
    return {
        "ARI": float(adjusted_rand_score(etiquetas_ref, etiquetas_pred)),
        "NMI": float(normalized_mutual_info_score(etiquetas_ref, etiquetas_pred)),
    }


# ---------------------------------------------------------------------------
# VISUALIZACIÓN / INTERPRETACIÓN
# ---------------------------------------------------------------------------
def proyeccion_pca(X, n_componentes=2, random_state=42):
    """Reduce a 2D con PCA para poder dibujar los clusters. Devuelve también la
    varianza explicada por cada componente (para el informe)."""
    pca = PCA(n_components=n_componentes, random_state=random_state)
    coords = pca.fit_transform(X)
    return coords, pca.explained_variance_ratio_


def perfil_clusters(df_features_originales: pd.DataFrame, etiquetas):
    """Describe cada cluster con la MEDIA de las variables ORIGINALES (sin
    escalar), que es lo interpretable clínicamente, más el tamaño de cada grupo.
    Esto es lo que convierte el clustering en 'caja blanca': cada grupo se
    explica por sus valores medios.
    """
    df = df_features_originales.copy()
    df = df.select_dtypes(include=[np.number])
    df["cluster"] = np.asarray(etiquetas)
    perfil = df.groupby("cluster").mean(numeric_only=True)
    perfil["n_pacientes"] = df.groupby("cluster").size()
    return perfil


# ---------------------------------------------------------------------------
# ENTRENAMIENTO FINAL Y PREDICCIÓN DE NUEVAS MUESTRAS
# ---------------------------------------------------------------------------
def entrenar_final_kmeans(X_train, best_params, random_state=42):
    """Entrena el K-Means definitivo con la mejor configuración hallada.
    Devuelve el estimador ajustado y las etiquetas de entrenamiento."""
    km = KMeans(n_clusters=best_params["n_clusters"],
                init=best_params.get("init", "k-means++"),
                n_init=best_params.get("n_init", 10),
                random_state=random_state)
    etiquetas = km.fit_predict(X_train)
    return km, etiquetas


def entrenar_final_agglo(X_train, best_params):
    """Entrena el jerárquico definitivo y calcula los CENTROIDES de cada cluster
    (necesarios para 'predecir' muestras nuevas, ya que el aglomerativo no posee
    método .predict()). Devuelve etiquetas de entrenamiento y matriz de
    centroides ordenada por id de cluster."""
    etiquetas = _fit_modelo("agglomerative", best_params, X_train)
    X_train = np.asarray(X_train)
    clusters = sorted(set(etiquetas.tolist()))
    centroides = np.vstack([X_train[etiquetas == c].mean(axis=0)
                            for c in clusters])
    return etiquetas, centroides


def predecir_kmeans(km, X_muestra):
    """Asigna una o más muestras (ya escaladas) al cluster de K-Means."""
    return km.predict(np.asarray(X_muestra).reshape(1, -1)
                      if np.asarray(X_muestra).ndim == 1
                      else np.asarray(X_muestra))


def predecir_agglo(centroides, X_muestra):
    """Asigna una o más muestras (ya escaladas) al cluster cuyo CENTROIDE de
    entrenamiento esté más cercano (nearest-centroid). Resuelve la ausencia de
    .predict() en el clustering jerárquico."""
    X = np.asarray(X_muestra)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    distancias = cdist(X, np.asarray(centroides))
    return distancias.argmin(axis=1)


def describir_clusters(perfil_df: pd.DataFrame):
    """Genera una interpretación legible de cada cluster comparando sus medias
    con el promedio global entre clusters. Marca las variables notablemente
    ALTAS o BAJAS (|z| > 0.6) para traducir el grupo a lenguaje clínico.

    Returns
    -------
    dict {id_cluster: texto interpretativo}
    """
    feats = [c for c in perfil_df.columns if c != "n_pacientes"]
    media_global = perfil_df[feats].mean(axis=0)
    desv_global = perfil_df[feats].std(axis=0).replace(0, 1.0)

    descripciones = {}
    for cl in perfil_df.index:
        z = (perfil_df.loc[cl, feats] - media_global) / desv_global
        altos = z[z > 0.6].sort_values(ascending=False).index.tolist()
        bajos = z[z < -0.6].sort_values().index.tolist()
        partes = []
        if altos:
            partes.append("valores ALTOS en " + ", ".join(altos[:3]))
        if bajos:
            partes.append("valores BAJOS en " + ", ".join(bajos[:3]))
        if not partes:
            partes.append("valores cercanos al promedio en todas las variables")
        n = int(perfil_df.loc[cl, "n_pacientes"])
        descripciones[int(cl)] = (f"Grupo con {'; '.join(partes)} "
                                  f"(n = {n} pacientes).")
    return descripciones


# ---------------------------------------------------------------------------
# MÉTRICA EXCLUSIVA DEL CLUSTERING JERÁRQUICO: CORRELACIÓN COPHENÉTICA
# ---------------------------------------------------------------------------
def correlacion_cophenetica(X, linkage_method="ward", metric="euclidean"):
    """Coeficiente de correlación cophenética del clustering jerárquico.

    Mide qué tan FIELMENTE el dendrograma conserva las distancias ORIGINALES
    entre los puntos: para cada par de observaciones compara su distancia real
    con la 'distancia cophenética' (la altura a la que ambas se fusionan en el
    árbol). Un valor cercano a 1 indica que el dendrograma es una buena
    representación de la estructura real de los datos; valores bajos indican
    que el árbol distorsiona las distancias.

    Es la métrica de calidad CLÁSICA y EXCLUSIVA del jerárquico (requiere un
    dendrograma), por lo que no tiene equivalente en K-Means.

    Parameters
    ----------
    X : matriz de observaciones ya escalada.
    linkage_method : 'ward', 'complete', 'average', 'single'.
    metric : distancia ('euclidean', 'manhattan'/'cityblock', 'cosine', ...).
             Nota: 'ward', 'centroid' y 'median' exigen distancia euclídea.

    Returns
    -------
    (coeficiente, Z) : el coeficiente cophenético (float en [-1, 1], idealmente
    cercano a 1) y la matriz de enlace Z (reutilizable para dibujar el
    dendrograma de forma consistente).
    """
    X = np.asarray(X)
    # scipy nombra 'cityblock' a la distancia Manhattan.
    if metric == "manhattan":
        metric = "cityblock"
    # Estos métodos solo están definidos con distancia euclídea en scipy.
    if linkage_method in ("ward", "centroid", "median"):
        metric = "euclidean"
    Z = linkage(X, method=linkage_method, metric=metric)
    distancias_originales = pdist(X, metric=metric)
    coef, _ = cophenet(Z, distancias_originales)
    return float(coef), Z


# ---------------------------------------------------------------------------
# NOMBRES SEMÁNTICOS, DATOS PARA RADAR Y CORRELACIONES (interpretación / EDA)
# ---------------------------------------------------------------------------
def nombrar_clusters(perfil_df: pd.DataFrame):
    """Genera una etiqueta corta e interpretable por clúster a partir de sus
    rasgos más distintivos (variables notablemente altas o bajas respecto al
    promedio entre clústeres). Convierte 'Clúster 0' en algo como
    '↑ Glucose · BMI', mucho más legible para el informe."""
    feats = [c for c in perfil_df.columns if c != "n_pacientes"]
    media = perfil_df[feats].mean(axis=0)
    desv = perfil_df[feats].std(axis=0).replace(0, 1.0)
    nombres = {}
    for cl in perfil_df.index:
        z = (perfil_df.loc[cl, feats] - media) / desv
        altos = z[z > 0.6].sort_values(ascending=False).index.tolist()
        bajos = z[z < -0.6].sort_values().index.tolist()
        if altos:
            nombres[int(cl)] = "↑ " + " · ".join(altos[:2])
        elif bajos:
            nombres[int(cl)] = "↓ " + " · ".join(bajos[:2])
        else:
            nombres[int(cl)] = "Perfil medio"
    return nombres


def datos_radar(perfil_df: pd.DataFrame):
    """Normaliza (min-max entre clústeres) las medias de cada variable para
    dibujar un radar comparativo. Devuelve (variables, dict cl -> valores)."""
    feats = [c for c in perfil_df.columns if c != "n_pacientes"]
    sub = perfil_df[feats]
    mn = sub.min(axis=0)
    rng = (sub.max(axis=0) - sub.min(axis=0)).replace(0, 1.0)
    norm = (sub - mn) / rng
    return feats, {int(cl): norm.loc[cl].values.tolist() for cl in norm.index}


def matriz_correlacion(df: pd.DataFrame, num_cols):
    """Matriz de correlaciones de Pearson de las variables numéricas (para el
    mapa de calor del análisis exploratorio)."""
    return df[list(num_cols)].corr()
