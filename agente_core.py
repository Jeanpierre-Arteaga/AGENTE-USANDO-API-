# -*- coding: utf-8 -*-
"""
agente_core.py
==============
CEREBRO DEL AGENTE INTELIGENTE (sin interfaz).

Reutiliza el modelo de CLUSTERING de caja blanca del proyecto previo
(clustering_core.py) y lo expone como un AGENTE conversacional: el usuario
pregunta en lenguaje natural y el agente:
  1) entiende la intención,
  2) consulta el MODELO REAL mediante "herramientas" (function calling), y
  3) redacta una explicación clara orientada a decisiones de salud.

Integra la API de IA generativa de Google (Gemini) con FUNCTION CALLING
AUTOMÁTICO. Si no hay clave de API, funciona igual en MODO LOCAL (sin nube)
con un enrutador de intenciones por palabras clave + plantillas. Así el agente
siempre responde, con o sin internet/clave (clave para la demo y la robustez).

¿Por qué un agente "con herramientas" y no solo un chatbot?
-----------------------------------------------------------
Un chatbot a secas inventaría perfiles. Aquí el modelo de lenguaje NO inventa:
está obligado a llamar funciones que devuelven los datos REALES del modelo de
clustering (perfiles, métricas, asignación). El LLM solo traduce de/ hacia
lenguaje natural. Esto se llama "agente aumentado con herramientas" (tool use).
"""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import clustering_core as cc

# La SDK de Gemini es OPCIONAL: el modo local funciona sin ella.
try:
    from google import genai
    from google.genai import types
    _GENAI_DISPONIBLE = True
except Exception:  # noqa: BLE001
    _GENAI_DISPONIBLE = False


SYSTEM_BASE = (
    "Eres un asistente experto en analítica de salud que explica los resultados "
    "de un modelo de CLUSTERING NO SUPERVISADO (K-Means y Clustering Jerárquico) "
    "entrenado sobre datos de pacientes. Respondes SIEMPRE en español, de forma "
    "clara y orientada a la toma de decisiones.\n"
    "REGLAS IMPORTANTES:\n"
    "- NO inventes números ni perfiles: usa SIEMPRE las herramientas para obtener "
    "datos reales del modelo y básate solo en lo que devuelven.\n"
    "- El modelo AGRUPA y ASIGNA; NO diagnostica. Si te piden un diagnóstico, "
    "aclara que solo puedes indicar a qué grupo/perfil se parece más el registro.\n"
    "- Los números de clúster son arbitrarios: compara por PERFIL, no por número.\n"
    "- Cuando des recomendaciones de salud, deja claro que son orientativas y "
    "generales, no consejo médico individual.\n"
    "FORMATO DE RESPUESTA (importante):\n"
    "- Estructura SIEMPRE la respuesta en viñetas breves que empiecen con «• », "
    "una idea por línea.\n"
    "- Usa frases cortas; evita párrafos largos y muros de texto.\n"
    "- Si comparas grupos o listas perfiles, usa una viñeta por grupo.\n"
    "- Deja una línea en blanco entre secciones para que se lea claro.\n"
)


class AgenteClustering:
    """Agente que envuelve el modelo de clustering y conversa sobre él."""

    def __init__(self):
        self.listo = False
        self.df = None
        self.num_cols = []
        self.cat_cols = []
        self.etiqueta = None
        self.preprocesador = None
        self.km = None
        self.cent_agglo = None
        self.perfil_km = None
        self.perfil_ag = None
        self.nombres_km = {}
        self.nombres_ag = {}
        self.metricas = {}
        self.best_km = self.best_ag = None
        # cliente LLM
        self._proveedor = "local"      # 'gemini' o 'local'
        self._api_key = None
        self._modelo_llm = "gemini-2.5-flash-lite"
        self._client = None
        self._chat = None

    # ===================================================================
    # ENTRENAMIENTO (reutiliza el pipeline del proyecto de clustering)
    # ===================================================================
    def entrenar(self, ruta_csv, etiqueta=None, test_size=0.2, k_min=2, k_max=6):
        df = cc.cargar_datos(ruta_csv)
        info = cc.identificar_columnas(df)
        et = etiqueta or info["etiqueta_sugerida"]
        self.etiqueta = et
        self.num_cols = [c for c in info["numericas"] if c != et]
        self.cat_cols = [c for c in info["categoricas"] if c != et]
        self.df = df

        # Columnas clínicas donde un 0 es en realidad un valor faltante (Pima).
        ceros = [c for c in ("Glucose", "BloodPressure", "SkinThickness",
                             "Insulin", "BMI") if c in self.num_cols]
        X = cc.preparar_X(df, self.num_cols, self.cat_cols, ceros_a_nan_cols=ceros)
        # Medianas (con ceros imposibles tratados como NaN) para autocompletar.
        self.medianas = {c: float(X[c].median()) for c in self.num_cols}
        ref = df[et].values if et and et in df.columns else None
        idx = np.arange(len(df))
        tr, te = train_test_split(idx, test_size=test_size, random_state=42,
                                  stratify=ref if ref is not None else None)
        self.preprocesador = cc.construir_preprocesador(self.num_cols, self.cat_cols)
        Xtr = self.preprocesador.fit_transform(X.iloc[tr])
        Xte = self.preprocesador.transform(X.iloc[te])

        _, self.best_km = cc.grid_search_manual("kmeans", Xtr, k_min, k_max)
        _, self.best_ag = cc.grid_search_manual("agglomerative", Xtr, k_min, k_max)
        self.km, lab_km = cc.entrenar_final_kmeans(Xtr, self.best_km)
        lab_ag, self.cent_agglo = cc.entrenar_final_agglo(Xtr, self.best_ag)

        self.perfil_km = cc.perfil_clusters(X.iloc[tr], lab_km)
        self.perfil_ag = cc.perfil_clusters(X.iloc[tr], lab_ag)
        self.nombres_km = cc.nombrar_clusters(self.perfil_km)
        self.nombres_ag = cc.nombrar_clusters(self.perfil_ag)

        # métricas internas (test) de AMBOS modelos
        mk = cc.metricas_internas(Xte, self.km.predict(Xte))
        _, _, m_ag, _ = cc.evaluar_test_agglo(Xtr, Xte, self.best_ag)
        self.metricas = {"kmeans": mk, "agglo": m_ag}
        # correlación cofenética (métrica propia del jerárquico)
        try:
            coph, _ = cc.correlacion_cophenetica(Xtr, self.best_ag.get("linkage", "ward"),
                                                 self.best_ag.get("metric", "euclidean"))
            self.metricas["cophenetica"] = coph
        except Exception:  # noqa: BLE001
            self.metricas["cophenetica"] = None
        # métricas externas (si hay etiqueta de referencia) de AMBOS modelos
        if ref is not None:
            self.metricas["externas_kmeans"] = cc.metricas_externas(lab_km, ref[tr])
            self.metricas["externas_agglo"] = cc.metricas_externas(lab_ag, ref[tr])
        self.listo = True
        self._chat = None  # fuerza reconstruir el contexto de Gemini si ya estaba conectado
        return self.resumen_modelo()

    # ===================================================================
    # HERRAMIENTAS (lo que el agente puede "hacer" sobre el modelo real)
    # ===================================================================
    def _perfil(self, modelo):
        return self.perfil_ag if str(modelo).lower().startswith(("jer", "agg")) else self.perfil_km

    def _nombres(self, modelo):
        return self.nombres_ag if str(modelo).lower().startswith(("jer", "agg")) else self.nombres_km

    def t_listar_perfiles(self) -> str:
        """Lista todos los clústeres de K-Means con su nombre semántico, tamaño
        y medias de las variables más relevantes."""
        if not self.listo:
            return "El modelo aún no está entrenado."
        p = self.perfil_km.round(2)
        nombres = self.nombres_km
        out = ["Perfiles de clústeres (K-Means):"]
        for cl, fila in p.iterrows():
            n = int(fila.get("n_pacientes", 0))
            vals = ", ".join(f"{c}={fila[c]}" for c in p.columns if c != "n_pacientes")
            out.append(f"- Clúster {cl} «{nombres.get(int(cl), '')}» (n={n}): {vals}")
        return "\n".join(out)

    def t_describir_cluster(self, modelo: str, numero: int) -> str:
        """Describe un clúster concreto. modelo: 'kmeans' o 'jerarquico'.
        numero: índice del clúster a describir."""
        if not self.listo:
            return "El modelo aún no está entrenado."
        perfil = self._perfil(modelo).round(2)
        nombres = self._nombres(modelo)
        if numero not in perfil.index:
            return f"No existe el clúster {numero}. Disponibles: {list(perfil.index)}."
        fila = perfil.loc[numero]
        n = int(fila.get("n_pacientes", 0))
        vals = "; ".join(f"{c} = {fila[c]}" for c in perfil.columns if c != "n_pacientes")
        return (f"Clúster {numero} «{nombres.get(int(numero), '')}» del modelo {modelo} "
                f"(n={n} pacientes). Medias por variable: {vals}.")

    def t_comparar_clusters(self, modelo: str) -> str:
        """Resume las diferencias entre los clústeres del modelo indicado
        ('kmeans' o 'jerarquico'), destacando en qué variable cada grupo es
        más alto o más bajo."""
        if not self.listo:
            return "El modelo aún no está entrenado."
        perfil = self._perfil(modelo)
        feats = [c for c in perfil.columns if c != "n_pacientes"]
        media = perfil[feats].mean(axis=0)
        out = [f"Comparación de clústeres ({modelo}):"]
        for cl in perfil.index:
            difs = (perfil.loc[cl, feats] - media).sort_values()
            bajo = difs.index[0]; alto = difs.index[-1]
            out.append(f"- Clúster {cl}: destaca por {alto} ALTO y {bajo} BAJO "
                       f"(n={int(perfil.loc[cl, 'n_pacientes'])}).")
        return "\n".join(out)

    def t_metricas(self) -> str:
        """Devuelve las métricas de calidad del clustering de AMBOS modelos
        (silhouette, Davies-Bouldin, Calinski-Harabasz; correlación cofenética
        del jerárquico; y, si hay etiqueta de referencia, ARI y NMI)."""
        if not self.listo:
            return "El modelo aún no está entrenado."

        def bloque(nombre, m, ext):
            t = (f"{nombre}: Silhouette={m.get('silhouette', float('nan')):.3f} (↑ mejor), "
                 f"Davies-Bouldin={m.get('davies_bouldin', float('nan')):.3f} (↓ mejor), "
                 f"Calinski-Harabasz={m.get('calinski_harabasz', float('nan')):.1f} (↑ mejor)")
            if ext:
                t += f"; ARI={ext['ARI']:.3f}, NMI={ext['NMI']:.3f} (vs etiqueta de referencia)"
            return t + "."

        lineas = ["Métricas de calidad (en el conjunto de prueba):"]
        lineas.append(bloque("K-Means", self.metricas.get("kmeans", {}),
                             self.metricas.get("externas_kmeans")))
        lineas.append(bloque("Jerárquico", self.metricas.get("agglo", {}),
                             self.metricas.get("externas_agglo")))
        coph = self.metricas.get("cophenetica")
        if coph is not None:
            lineas.append(f"Correlación cofenética (jerárquico) = {coph:.3f} "
                          f"(↑ mejor; mide qué tan fiel es el dendrograma a las distancias reales).")
        lineas.append("Nota: ARI/NMI bajos son normales en clustering no supervisado, porque la "
                      "etiqueta de referencia no es lo que el modelo intenta reproducir.")
        return "\n".join(lineas)

    def t_asignar_registro(self, valores_json: str) -> str:
        """Asigna un registro nuevo al clúster más parecido con AMBOS modelos.
        valores_json: cadena JSON con pares variable:valor, p. ej.
        '{"Glucose": 150, "BMI": 33, "Age": 45}'. Las variables que falten se
        completan con la mediana del conjunto de entrenamiento."""
        if not self.listo:
            return "El modelo aún no está entrenado."
        try:
            dado = json.loads(valores_json) if isinstance(valores_json, str) else dict(valores_json)
        except Exception:  # noqa: BLE001
            return "No pude leer los valores. Envíalos como JSON, p. ej. {\"Glucose\": 150}."
        fila = {}
        for c in self.num_cols:
            v = dado.get(c)
            fila[c] = [float(v)] if v is not None else [self.medianas.get(c, 0.0)]
        for c in self.cat_cols:
            v = dado.get(c)
            fila[c] = [v if v is not None else self.df[c].mode().iloc[0]]
        muestra = pd.DataFrame(fila)[self.num_cols + self.cat_cols]
        xs = self.preprocesador.transform(muestra)
        c_km = int(cc.predecir_kmeans(self.km, xs[0])[0])
        c_ag = int(cc.predecir_agglo(self.cent_agglo, xs[0])[0])
        return (f"El registro se asigna al clúster {c_km} «{self.nombres_km.get(c_km, '')}» "
                f"según K-Means, y al clúster {c_ag} «{self.nombres_ag.get(c_ag, '')}» "
                f"según el jerárquico. (Recordatorio: es una asignación por similitud, "
                f"no un diagnóstico.)")

    # ===================================================================
    # INFO PARA LA INTERFAZ
    # ===================================================================
    def resumen_modelo(self):
        if not self.listo:
            return {}
        return {
            "n_filas": int(len(self.df)),
            "n_variables": len(self.num_cols) + len(self.cat_cols),
            "k_kmeans": int(self.best_km.get("n_clusters", len(self.perfil_km))),
            "k_agglo": int(self.best_ag.get("n_clusters", len(self.perfil_ag))),
            "silhouette": self.metricas.get("kmeans", {}).get("silhouette"),
            "nombres_km": self.nombres_km,
            "variables": self.num_cols + self.cat_cols,
        }

    def preguntas_sugeridas(self):
        return [
            "¿Cuántos grupos encontró el modelo y cómo son?",
            "Describe las características del clúster 0.",
            "¿Qué diferencias hay entre los grupos?",
            "¿Qué tan bueno es el modelo según sus métricas?",
        ]

    def rangos_variables(self):
        """Para el panel interactivo: rango (min/max), valor por defecto (mediana)
        y tipo de cada variable, para construir sliders/selectores."""
        if not self.listo:
            return {}
        info = {}
        for c in self.num_cols:
            serie = pd.to_numeric(self.df[c], errors="coerce")
            lo = float(serie.min()); hi = float(serie.max())
            info[c] = {"tipo": "num", "min": lo, "max": hi if hi > lo else lo + 1,
                       "def": float(self.medianas.get(c, serie.median()))}
        for c in self.cat_cols:
            info[c] = {"tipo": "cat",
                       "opciones": sorted(self.df[c].dropna().astype(str).unique().tolist())}
        return info

    def analizar_paciente(self, valores: dict):
        """Análisis COMPLETO y local de un registro: asignación a clúster con
        ambos modelos, factores destacados (vs. el promedio de la población) y
        estrategias orientativas de salud. Devuelve un dict estructurado."""
        if not self.listo:
            return None
        # construir muestra
        fila = {}
        for c in self.num_cols:
            v = valores.get(c)
            fila[c] = [float(v)] if v is not None else [self.medianas.get(c, 0.0)]
        for c in self.cat_cols:
            v = valores.get(c)
            fila[c] = [v if v is not None else self.df[c].mode().iloc[0]]
        muestra = pd.DataFrame(fila)[self.num_cols + self.cat_cols]
        xs = self.preprocesador.transform(muestra)
        c_km = int(cc.predecir_kmeans(self.km, xs[0])[0])
        c_ag = int(cc.predecir_agglo(self.cent_agglo, xs[0])[0])

        # factores: comparar cada variable con media y desviación de la población
        factores = []
        for c in self.num_cols:
            serie = pd.to_numeric(self.df[c], errors="coerce")
            if c in ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"):
                serie = serie.replace(0, np.nan)
            mu = float(serie.mean()); sd = float(serie.std()) or 1.0
            val = float(fila[c][0]); z = (val - mu) / sd
            if z >= 0.7:
                factores.append((c, val, "alto", z))
            elif z <= -0.7:
                factores.append((c, val, "bajo", z))
        factores.sort(key=lambda t: abs(t[3]), reverse=True)

        # estrategias orientativas según factores clínicos elevados
        consejos = {
            "Glucose": "Control glucémico: seguimiento metabólico, reducir azúcares simples y evaluar prediabetes.",
            "BMI": "Manejo del peso: plan nutricional y actividad física regular.",
            "BloodPressure": "Monitoreo de presión arterial y reducción de sodio.",
            "Insulin": "Evaluar resistencia a la insulina con un especialista.",
            "Age": "Controles preventivos periódicos acordes a la edad.",
            "DiabetesPedigreeFunction": "Antecedente familiar relevante: tamizaje más frecuente.",
            "Pregnancies": "Considerar seguimiento gineco-obstétrico si corresponde.",
        }
        estrategias = [consejos[c] for c, _, tipo, _ in factores if tipo == "alto" and c in consejos]
        if not estrategias:
            estrategias = ["Perfil sin factores marcadamente elevados: mantener hábitos saludables "
                           "y controles de rutina."]

        return {
            "kmeans": (c_km, self.nombres_km.get(c_km, "")),
            "jerarquico": (c_ag, self.nombres_ag.get(c_ag, "")),
            "factores": factores,
            "estrategias": estrategias,
        }

    # ===================================================================
    # CONFIGURACIÓN DEL PROVEEDOR LLM
    # ===================================================================
    def configurar_llm(self, proveedor="local", api_key=None, modelo=None):
        self._proveedor = proveedor
        self._api_key = (api_key or "").strip() or None
        if modelo:
            self._modelo_llm = modelo
        self._client = None
        self._chat = None  # se recrea al primer mensaje

    def _herramientas(self):
        """Construye las herramientas como funciones con anotaciones y docstring
        (la SDK de Gemini las convierte en 'function declarations')."""
        ag = self

        def listar_perfiles_de_clusters() -> str:
            """Lista todos los clústeres con su nombre, tamaño y medias de variables."""
            return ag.t_listar_perfiles()

        def describir_cluster(modelo: str, numero: int) -> str:
            """Describe un clúster. modelo: 'kmeans' o 'jerarquico'; numero: índice del clúster."""
            return ag.t_describir_cluster(modelo, numero)

        def comparar_clusters(modelo: str) -> str:
            """Compara los clústeres del modelo ('kmeans' o 'jerarquico')."""
            return ag.t_comparar_clusters(modelo)

        def metricas_de_calidad() -> str:
            """Devuelve las métricas de calidad del clustering (silhouette, etc.)."""
            return ag.t_metricas()

        def asignar_registro(valores_json: str) -> str:
            """Asigna un registro nuevo a un clúster. valores_json: JSON con variable:valor."""
            return ag.t_asignar_registro(valores_json)

        return [listar_perfiles_de_clusters, describir_cluster,
                comparar_clusters, metricas_de_calidad, asignar_registro]

    def _system_instruction(self):
        vars_txt = ", ".join(self.num_cols + self.cat_cols) if self.listo else ""
        ks = ""
        if self.listo:
            ks = (f" El modelo K-Means encontró {len(self.perfil_km)} clústeres "
                  f"y el jerárquico {len(self.perfil_ag)}.")
        return SYSTEM_BASE + f"\nVariables disponibles del dataset: {vars_txt}.{ks}"

    # ===================================================================
    # RESPONDER (Gemini si hay clave; si no, modo local)
    # ===================================================================
    def responder(self, pregunta: str) -> str:
        if self._proveedor == "gemini" and self._api_key:
            try:
                return self._responder_gemini(pregunta)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                    aviso = ("⚠️ Alcancé el límite de peticiones por minuto del plan gratuito de "
                             "Gemini. Te respondo en modo local; espera ~1 minuto para volver a "
                             "usar Gemini (o usa el modelo gemini-2.5-flash-lite, que tiene más "
                             "límite).")
                else:
                    aviso = f"[No pude usar Gemini: {msg.splitlines()[0][:120]}. Respondo en modo local.]"
                return aviso + "\n\n" + self._responder_local(pregunta)
        return self._responder_local(pregunta)

    def _contexto_modelo(self) -> str:
        """Vuelca TODO el estado del modelo (perfiles de ambos modelos, sus
        diferencias y métricas) como texto, para dárselo a Gemini como única
        fuente de verdad. Así responde cualquier pregunta sin inventar y sin
        depender de llamadas a funciones."""
        bloques = ["=== DATOS REALES DEL MODELO (usa SOLO esto como fuente) ==="]
        for modelo, perfil, nombres in [("K-Means", self.perfil_km, self.nombres_km),
                                        ("Jerárquico", self.perfil_ag, self.nombres_ag)]:
            p = perfil.round(2)
            bloques.append(f"\nPerfiles del modelo {modelo}:")
            for cl, fila in p.iterrows():
                n = int(fila.get("n_pacientes", 0))
                vals = ", ".join(f"{c}={fila[c]}" for c in p.columns if c != "n_pacientes")
                bloques.append(f"  - Clúster {cl} «{nombres.get(int(cl), '')}» (n={n}): {vals}")
        bloques.append("\n" + self.t_comparar_clusters("kmeans"))
        bloques.append(self.t_comparar_clusters("jerarquico"))
        bloques.append("\n" + self.t_metricas())
        return "\n".join(bloques)

    def _responder_gemini(self, pregunta: str) -> str:
        if not _GENAI_DISPONIBLE:
            raise RuntimeError("Falta la librería google-genai (pip install google-genai).")
        if self._chat is None:
            self._client = genai.Client(api_key=self._api_key)
            sys_ins = self._system_instruction() + "\n\n" + self._contexto_modelo()
            self._chat = self._client.chats.create(
                model=self._modelo_llm,
                config=types.GenerateContentConfig(
                    system_instruction=sys_ins,
                    temperature=0.3),
            )
        resp = self._chat.send_message(pregunta)
        texto = (getattr(resp, "text", None) or "").strip()
        if not texto:  # respaldo: reconstruir desde las partes
            partes = []
            for cand in (getattr(resp, "candidates", None) or []):
                contenido = getattr(cand, "content", None)
                for parte in (getattr(contenido, "parts", None) or []):
                    t = getattr(parte, "text", None)
                    if t:
                        partes.append(t)
            texto = "\n".join(partes).strip()
        if not texto:
            # último recurso: responde con los datos reales (modo local)
            return self._responder_local(pregunta)
        return texto

    # ------- MODO LOCAL: enrutador de intención por palabras clave -------
    def _responder_local(self, pregunta: str) -> str:
        if not self.listo:
            return "Primero carga un dataset y entrena el modelo (botón de la izquierda)."
        q = pregunta.lower()
        import re
        modelo = "jerarquico" if ("jer" in q or "agglo" in q) else "kmeans"

        # ¿asignar un registro? (detecta pares variable: número)
        if any(p in q for p in ("pertenece", "asign", "qué grupo", "que grupo", "clasifi")):
            valores = {}
            for c in self.num_cols:
                m = re.search(rf"{c.lower()}\D{{0,8}}(\d+\.?\d*)", q)
                if m:
                    valores[c] = float(m.group(1))
            # sinónimos frecuentes
            for alias, col in {"glucosa": "Glucose", "edad": "Age", "imc": "BMI",
                               "insulina": "Insulin", "presion": "BloodPressure"}.items():
                m = re.search(rf"{alias}\D{{0,8}}(\d+\.?\d*)", q)
                if m and col in self.num_cols:
                    valores[col] = float(m.group(1))
            return self.t_asignar_registro(json.dumps(valores))

        if any(p in q for p in ("diferencia", "comparar", "compara", "distingue")):
            return self.t_comparar_clusters(modelo)
        if any(p in q for p in ("metric", "métric", "silueta", "calidad", "bueno", "evaluac")):
            return self.t_metricas()
        m = re.search(r"(?:cl[uú]ster|grupo|perfil)\s*(\d+)", q)
        if m:
            return self.t_describir_cluster(modelo, int(m.group(1)))
        if any(p in q for p in ("recomend", "consejo", "suger")):
            base = self.t_listar_perfiles()
            return (base + "\n\nOrientación general (no es consejo médico individual): los grupos "
                    "con glucosa/IMC elevados se beneficiarían de seguimiento metabólico y hábitos "
                    "de alimentación y actividad física; los grupos con valores cercanos a lo normal, "
                    "de prevención y controles periódicos.")
        # por defecto: panorama general
        return (self.t_listar_perfiles() + "\n\n" + self.t_metricas() +
                "\n\nPuedes preguntar por un clúster concreto, las diferencias entre grupos, "
                "o asignar un paciente dando sus valores.")