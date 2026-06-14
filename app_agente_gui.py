# -*- coding: utf-8 -*-
"""
app_agente_gui.py
=================
INTERFAZ DE CHAT del AGENTE INTELIGENTE sobre el modelo de clustering de salud.

Diseño OSCURO moderno (slate + violeta + cian, alto contraste): barra lateral
con estado del modelo y configuración, área de chat con burbujas y un PANEL
INTERACTIVO con sliders para analizar un paciente nuevo (asignación a clúster,
factores destacados y estrategias). Usa Gemini si se configura una clave; si no,
responde en MODO LOCAL. Ambos consultan el modelo REAL.

Ejecución (junto a agente_core.py y clustering_core.py):
    pip install scikit-learn scipy pandas matplotlib google-genai
    python app_agente_gui.py
"""

import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import agente_core as ac


# ===========================================================================
# PALETA OSCURA (teoría del color: base slate-violeta, primario violeta,
# acento cian casi complementario -> máximo contraste y legibilidad)
# ===========================================================================
BG        = "#13111C"   # fondo del chat (slate muy oscuro)
SIDEBAR   = "#0D0B14"   # barra lateral (más oscura)
SURFACE   = "#1C1A2B"   # tarjetas / burbuja del agente
SURFACE2  = "#272438"   # inputs / hover
PRIMARY   = "#8B5CF6"   # violeta (burbuja del usuario / acentos)
PRIMARY_D = "#7C3AED"
ACCENT    = "#22D3EE"   # cian (botones / resaltados)
ACCENT_D  = "#06B6D4"
OK        = "#34D399"   # esmeralda (estado ok)
WARN      = "#FBBF24"
DANGER    = "#F87171"
TEXT      = "#E9E7F2"   # texto claro
MUTED     = "#9A95B0"   # texto secundario
BORDER    = "#312D47"

FF = "Segoe UI"
F_TITLE = (FF, 16, "bold")
F_H     = (FF, 12, "bold")
F_BODY  = (FF, 10)
F_BOLD  = (FF, 10, "bold")
F_SMALL = (FF, 9)
F_TAG   = (FF, 8, "bold")

# Etiquetas en español para mostrar las variables (el modelo usa los nombres
# originales en inglés; esto es solo para la interfaz).
ETIQUETAS_ES = {
    "Pregnancies": "Embarazos",
    "Glucose": "Glucosa",
    "BloodPressure": "Presión arterial",
    "SkinThickness": "Pliegue cutáneo",
    "Insulin": "Insulina",
    "BMI": "IMC",
    "DiabetesPedigreeFunction": "Antecedente familiar (pedigrí)",
    "Age": "Edad",
}


class AgenteApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Agente IA · Segmentación de Pacientes")
        self.geometry("1200x800")
        self.minsize(1040, 700)
        self.configure(bg=BG)
        self.agente = ac.AgenteClustering()
        self._pensando = False
        self._setup_style()
        self._build_layout()

    # ------------------------------------------------------------- estilos
    def _setup_style(self):
        st = ttk.Style(self); st.theme_use("clam")
        st.configure("TFrame", background=BG)
        st.configure("Side.TFrame", background=SIDEBAR)
        st.configure("Chat.TFrame", background=BG)
        st.configure("TLabel", background=BG, foreground=TEXT, font=F_BODY)
        st.configure("Card.TLabel", background=SURFACE, foreground=TEXT, font=F_SMALL)

        st.configure("Primary.TButton", font=F_BOLD, foreground="white", background=PRIMARY,
                     borderwidth=0, padding=(12, 9))
        st.map("Primary.TButton", background=[("active", PRIMARY_D), ("disabled", "#4A4360")])
        st.configure("Accent.TButton", font=F_BOLD, foreground="#0A0A12", background=ACCENT,
                     borderwidth=0, padding=(14, 9))
        st.map("Accent.TButton", background=[("active", ACCENT_D), ("disabled", "#2A4A52")])
        st.configure("Chip.TButton", font=F_SMALL, foreground=TEXT, background=SURFACE,
                     borderwidth=0, padding=(8, 7))
        st.map("Chip.TButton", background=[("active", PRIMARY_D)])

        st.configure("Dark.TEntry", fieldbackground=SURFACE2, foreground=TEXT,
                     insertcolor=TEXT, borderwidth=0, padding=6)
        st.configure("Dark.Horizontal.TScale", background=SURFACE, troughcolor=SURFACE2,
                     borderwidth=0)
        st.map("Dark.Horizontal.TScale", background=[("active", SURFACE)])
        st.configure("TCombobox", fieldbackground=SURFACE2, background=SURFACE2,
                     foreground=TEXT, arrowcolor=TEXT)
        st.configure("Vertical.TScrollbar", background=SURFACE2, troughcolor=BG,
                     borderwidth=0, arrowcolor=MUTED)

    # ------------------------------------------------------------- layout
    def _build_layout(self):
        self._build_sidebar()
        main = ttk.Frame(self, style="TFrame"); main.pack(side="right", fill="both", expand=True)

        head = tk.Frame(main, bg=SURFACE, height=60); head.pack(fill="x"); head.pack_propagate(False)
        hin = tk.Frame(head, bg=SURFACE); hin.pack(fill="both", expand=True, padx=20, pady=9)
        tk.Label(hin, text="Asistente de Segmentación de Pacientes", bg=SURFACE, fg=TEXT,
                 font=F_H).pack(anchor="w")
        self.lbl_modo = tk.Label(hin, text="Modo local · carga un dataset para empezar",
                                 bg=SURFACE, fg=MUTED, font=F_SMALL); self.lbl_modo.pack(anchor="w")

        cont = tk.Frame(main, bg=BG); cont.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(cont, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(cont, orient="vertical", command=self.canvas.yview)
        self.chat = ttk.Frame(self.canvas, style="Chat.TFrame")
        self.win = self.canvas.create_window((0, 0), window=self.chat, anchor="nw")
        self.chat.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self.win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True, padx=(10, 0))
        sb.pack(side="right", fill="y")
        self.canvas.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units"))

        bottom = tk.Frame(main, bg=BG); bottom.pack(fill="x", padx=12, pady=12)
        caja = tk.Frame(bottom, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        caja.pack(fill="x")
        self.entry = tk.Text(caja, height=2, wrap="word", font=F_BODY, bd=0, bg=SURFACE,
                             fg=TEXT, insertbackground=TEXT, padx=12, pady=10)
        self.entry.pack(side="left", fill="both", expand=True)
        self.entry.bind("<Return>", self._on_return)
        self.btn_send = ttk.Button(caja, text="Enviar  ➤", style="Accent.TButton", command=self._enviar)
        self.btn_send.pack(side="right", padx=6, pady=6)

        self._add_bubble("¡Hola! Soy tu agente para interpretar la segmentación de pacientes. "
                         "Carga el dataset y entrena el modelo en el panel izquierdo, y luego "
                         "pregúntame por los grupos o ve el perfil de un paciente con el botón 🩺.", "agente")

    def _build_sidebar(self):
        side = tk.Frame(self, bg=SIDEBAR, width=330); side.pack(side="left", fill="y")
        side.pack_propagate(False)
        pad = tk.Frame(side, bg=SIDEBAR); pad.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(pad, text="🤖  Agente IA", bg=SIDEBAR, fg=TEXT, font=F_TITLE).pack(anchor="w")
        tk.Label(pad, text="Sobre el clustering (K-Means + Jerárquico)", bg=SIDEBAR, fg=MUTED,
                 font=F_SMALL).pack(anchor="w", pady=(0, 14))

        # estado del modelo
        c1 = tk.Frame(pad, bg=SURFACE); c1.pack(fill="x", pady=(0, 12))
        ce = tk.Frame(c1, bg=SURFACE); ce.pack(fill="x", padx=12, pady=12)
        tk.Label(ce, text="ESTADO DEL MODELO", bg=SURFACE, fg=MUTED, font=F_TAG).pack(anchor="w")
        self.lbl_estado = tk.Label(ce, text="● sin entrenar", bg=SURFACE, fg=DANGER, font=F_BOLD)
        self.lbl_estado.pack(anchor="w", pady=(4, 0))
        self.lbl_info = tk.Label(ce, text="", bg=SURFACE, fg=TEXT, font=F_SMALL, justify="left")
        self.lbl_info.pack(anchor="w")
        ttk.Button(ce, text="📂  Cargar dataset y entrenar", style="Primary.TButton",
                   command=self._entrenar).pack(fill="x", pady=(10, 4))
        self.btn_analizar = ttk.Button(ce, text="🩺  Perfil del paciente", style="Accent.TButton",
                                       command=self._panel_analizar, state="disabled")
        self.btn_analizar.pack(fill="x")

        # motor de respuesta
        c2 = tk.Frame(pad, bg=SURFACE); c2.pack(fill="x", pady=(0, 12))
        cc2 = tk.Frame(c2, bg=SURFACE); cc2.pack(fill="x", padx=12, pady=12)
        tk.Label(cc2, text="MOTOR DE RESPUESTA", bg=SURFACE, fg=MUTED, font=F_TAG).pack(anchor="w")
        self.var_prov = tk.StringVar(value="local")
        for txt, val in [("Local (sin conexión)", "local"), ("Gemini (IA generativa)", "gemini")]:
            tk.Radiobutton(cc2, text=txt, value=val, variable=self.var_prov, command=self._toggle_prov,
                           bg=SURFACE, fg=TEXT, selectcolor=SURFACE2, activebackground=SURFACE,
                           activeforeground=TEXT, font=F_SMALL, bd=0, highlightthickness=0).pack(anchor="w")
        self.frm_key = tk.Frame(cc2, bg=SURFACE)
        tk.Label(self.frm_key, text="API key (Google AI Studio):", bg=SURFACE, fg=MUTED,
                 font=F_SMALL).pack(anchor="w", pady=(8, 2))
        self.ent_key = ttk.Entry(self.frm_key, show="•", style="Dark.TEntry"); self.ent_key.pack(fill="x")
        tk.Label(self.frm_key, text="Modelo:", bg=SURFACE, fg=MUTED, font=F_SMALL).pack(anchor="w", pady=(8, 2))
        self.ent_modelo = ttk.Entry(self.frm_key, style="Dark.TEntry")
        self.ent_modelo.insert(0, "gemini-2.5-flash-lite"); self.ent_modelo.pack(fill="x")
        tk.Label(self.frm_key, text="flash-lite: 15 peticiones/min gratis", bg=SURFACE, fg=MUTED,
                 font=(FF, 8)).pack(anchor="w", pady=(2, 0))
        ttk.Button(self.frm_key, text="Conectar", style="Primary.TButton",
                   command=self._conectar).pack(fill="x", pady=(10, 0))

        tk.Label(pad, text="PREGUNTAS SUGERIDAS", bg=SIDEBAR, fg=MUTED, font=F_TAG).pack(anchor="w", pady=(4, 4))
        self.frm_chips = tk.Frame(pad, bg=SIDEBAR); self.frm_chips.pack(fill="x")

    # ------------------------------------------------------------- chat UI
    @staticmethod
    def _limpiar_md(texto):
        import re
        t = re.sub(r"\*\*(.+?)\*\*", r"\1", texto)
        t = re.sub(r"(?m)^\s*[\*\-]\s+", "• ", t)
        t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t)
        return t.replace("`", "").strip()

    def _fila(self):
        row = tk.Frame(self.chat, bg=BG); row.pack(fill="x", padx=16, pady=6)
        return row

    def _add_bubble(self, texto, autor):
        row = self._fila()
        if autor == "user":
            tk.Label(row, text=texto, bg=PRIMARY, fg="white", font=F_BODY, wraplength=520,
                     justify="left", padx=14, pady=10).pack(side="right")
        else:
            cont = tk.Frame(row, bg=BG); cont.pack(side="left", fill="x", expand=True)
            tk.Label(cont, text="Agente", bg=BG, fg=ACCENT, font=F_TAG).pack(anchor="w")
            self._render_rich(cont, texto)
        self._scroll_fin()
        return row

    def _insert_inline(self, txt, s, base=()):
        """Inserta texto procesando **negritas** y «nombres de clúster»."""
        import re
        patron = re.compile(r"\*\*(.+?)\*\*|«(.+?)»")
        pos = 0
        for m in patron.finditer(s):
            if m.start() > pos:
                txt.insert("end", s[pos:m.start()], base)
            if m.group(1) is not None:
                txt.insert("end", m.group(1), base + ("b",))
            else:
                txt.insert("end", "«" + m.group(2) + "»", base + ("name",))
            pos = m.end()
        if pos < len(s):
            txt.insert("end", s[pos:], base)

    def _render_rich(self, parent, texto):
        """Dibuja la respuesta del agente con formato (títulos, negritas,
        nombres de clúster, viñetas) usando un widget Text con etiquetas."""
        import re
        txt = tk.Text(parent, bg=SURFACE, fg=TEXT, font=F_BODY, wrap="word", bd=0,
                      highlightthickness=1, highlightbackground=BORDER, padx=14, pady=11,
                      width=72, height=1, cursor="arrow", spacing1=1, spacing3=3)
        txt.tag_configure("h", font=(FF, 12, "bold"), foreground=ACCENT, spacing1=9, spacing3=4)
        txt.tag_configure("b", font=(FF, 10, "bold"), foreground="#FFFFFF")
        txt.tag_configure("name", font=(FF, 10, "bold"), foreground=PRIMARY)
        txt.tag_configure("dot", foreground=ACCENT, font=(FF, 11, "bold"))
        txt.tag_configure("li", lmargin1=16, lmargin2=30, spacing3=3)
        txt.tag_configure("p", lmargin1=2, lmargin2=2)

        for raw in texto.split("\n"):
            line = raw.rstrip()
            if not line.strip():
                txt.insert("end", "\n"); continue
            # normalizar viñetas de markdown y encabezados
            line = re.sub(r"^\s*[\*\-]\s+", "• ", line)
            line = re.sub(r"^\s*#{1,6}\s*", "", line)
            es_titulo = (bool(re.match(r"^(Modelo |Métricas|Comparación|Veredicto|Perfiles)", line))
                         or (line.endswith(":") and "•" not in line and "=" not in line and len(line) < 55))
            if line.startswith("• "):
                txt.insert("end", "•  ", ("dot", "li"))
                self._insert_inline(txt, line[2:].strip(), base=("li",))
                txt.insert("end", "\n")
            elif es_titulo:
                self._insert_inline(txt, line, base=("h",))
                txt.insert("end", "\n")
            else:
                self._insert_inline(txt, line, base=("p",))
                txt.insert("end", "\n")

        txt.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units"))
        txt.configure(state="disabled")
        txt.pack(anchor="w")

        def _ajustar(t=txt):
            t.update_idletasks()
            try:
                n = int(t.count("1.0", "end-1c", "displaylines")[0])
            except Exception:  # noqa: BLE001
                n = int(t.index("end-1c").split(".")[0])
            t.configure(height=max(1, min(n, 60)))
            self.canvas.update_idletasks()
            self.canvas.yview_moveto(1.0)
        self.after_idle(_ajustar)
        return txt

    def _scroll_fin(self):
        self.canvas.update_idletasks()
        self.canvas.yview_moveto(1.0)

    def _on_return(self, ev):
        if not (ev.state & 0x0001):
            self._enviar(); return "break"

    def _enviar(self, texto=None):
        if self._pensando:
            return
        msg = (texto if texto is not None else self.entry.get("1.0", "end")).strip()
        if not msg:
            return
        self.entry.delete("1.0", "end")
        self._add_bubble(msg, "user")
        self._pensando = True
        self.btn_send.config(state="disabled")
        fila = self._add_bubble("escribiendo…", "agente")

        def trabajo():
            try:
                resp = self.agente.responder(msg)
            except Exception as e:  # noqa: BLE001
                resp = f"Ocurrió un error: {e}"
            def fin():
                fila.destroy()
                self._add_bubble(resp, "agente")
                self._pensando = False
                self.btn_send.config(state="normal")
            self.after(0, fin)
        threading.Thread(target=trabajo, daemon=True).start()

    # ------------------------------------------------- PANEL INTERACTIVO
    def _panel_analizar(self):
        if not self.agente.listo:
            messagebox.showinfo("Analizar", "Primero entrena el modelo."); return
        rangos = self.agente.rangos_variables()
        row = self._fila()
        cont = tk.Frame(row, bg=BG); cont.pack(side="left", fill="x", expand=True)
        tk.Label(cont, text="Agente", bg=BG, fg=ACCENT, font=F_TAG).pack(anchor="w")
        card = tk.Frame(cont, bg=SURFACE, highlightthickness=1, highlightbackground=PRIMARY)
        card.pack(anchor="w", fill="x")
        inner = tk.Frame(card, bg=SURFACE); inner.pack(fill="x", padx=16, pady=14)
        tk.Label(inner, text="🩺  Perfil del paciente", bg=SURFACE, fg=TEXT,
                 font=F_H).pack(anchor="w")
        tk.Label(inner, text="Ajusta los valores y pulsa «Ver perfil». Verás a qué grupo se asigna, "
                 "sus factores y estrategias orientativas.", bg=SURFACE, fg=MUTED,
                 font=F_SMALL, wraplength=560, justify="left").pack(anchor="w", pady=(0, 10))

        grid = tk.Frame(inner, bg=SURFACE); grid.pack(fill="x")
        widgets = {}
        numericas = [(c, r) for c, r in rangos.items() if r["tipo"] == "num"]
        for i, (col, r) in enumerate(numericas):
            celda = tk.Frame(grid, bg=SURFACE); celda.grid(row=i // 2, column=i % 2,
                                                           sticky="ew", padx=8, pady=5)
            cab = tk.Frame(celda, bg=SURFACE); cab.pack(fill="x")
            tk.Label(cab, text=self._es(col), bg=SURFACE, fg=TEXT, font=F_SMALL).pack(side="left")
            var = tk.DoubleVar(value=round(r["def"], 1))
            lblv = tk.Label(cab, text=f"{var.get():.1f}", bg=SURFACE, fg=ACCENT, font=F_BOLD)
            lblv.pack(side="right")
            ttk.Scale(celda, from_=r["min"], to=r["max"], orient="horizontal", variable=var,
                      style="Dark.Horizontal.TScale", length=240,
                      command=lambda v, l=lblv: l.config(text=f"{float(v):.1f}")).pack(fill="x")
            widgets[col] = ("num", var)
        grid.columnconfigure(0, weight=1); grid.columnconfigure(1, weight=1)

        for col, r in rangos.items():
            if r["tipo"] == "cat":
                celda = tk.Frame(inner, bg=SURFACE); celda.pack(fill="x", padx=8, pady=4)
                tk.Label(celda, text=self._es(col), bg=SURFACE, fg=TEXT, font=F_SMALL).pack(side="left")
                cb = ttk.Combobox(celda, values=r["opciones"], state="readonly", width=14)
                if r["opciones"]:
                    cb.set(r["opciones"][0])
                cb.pack(side="right"); widgets[col] = ("cat", cb)

        barra = tk.Frame(inner, bg=SURFACE); barra.pack(fill="x", pady=(12, 0))
        ttk.Button(barra, text="Ver perfil  →", style="Accent.TButton",
                   command=lambda: self._ejecutar_analisis(widgets)).pack(side="left")
        self._scroll_fin()

    def _es(self, col):
        return ETIQUETAS_ES.get(col, col)

    def _ejecutar_analisis(self, widgets):
        valores = {}
        for col, (tipo, w) in widgets.items():
            valores[col] = float(w.get()) if tipo == "num" else w.get()
        res = self.agente.analizar_paciente(valores)
        if not res:
            return
        self._card_resultado(res)

    def _card_resultado(self, res):
        row = self._fila()
        cont = tk.Frame(row, bg=BG); cont.pack(side="left", fill="x", expand=True)
        tk.Label(cont, text="Resultado", bg=BG, fg=ACCENT, font=F_TAG).pack(anchor="w")
        card = tk.Frame(cont, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(anchor="w", fill="x")
        inner = tk.Frame(card, bg=SURFACE); inner.pack(fill="x", padx=16, pady=14)

        tk.Label(inner, text="📊  Análisis del paciente", bg=SURFACE, fg=TEXT, font=F_H).pack(anchor="w")

        asign = tk.Frame(inner, bg=SURFACE); asign.pack(fill="x", pady=(8, 4))
        ck, nk = res["kmeans"]; ca, na = res["jerarquico"]
        self._badge(asign, f"K-Means → C{ck}  {nk}", PRIMARY)
        self._badge(asign, f"Jerárquico → C{ca}  {na}", ACCENT_D)

        tk.Label(inner, text="Factores destacados (vs. promedio de pacientes)", bg=SURFACE,
                 fg=MUTED, font=F_TAG).pack(anchor="w", pady=(10, 2))
        if res["factores"]:
            for c, v, tipo, z in res["factores"][:6]:
                color = DANGER if tipo == "alto" else ACCENT
                flecha = "↑" if tipo == "alto" else "↓"
                f = tk.Frame(inner, bg=SURFACE); f.pack(fill="x")
                tk.Label(f, text="●", bg=SURFACE, fg=color, font=(FF, 9)).pack(side="left")
                tk.Label(f, text=f"{self._es(c)}: {v:.1f}  {flecha} {tipo}", bg=SURFACE, fg=TEXT,
                         font=F_SMALL).pack(side="left", padx=(4, 0))
        else:
            tk.Label(inner, text="• Sin valores marcadamente fuera del promedio.", bg=SURFACE,
                     fg=TEXT, font=F_SMALL).pack(anchor="w")

        tk.Label(inner, text="Estrategias orientativas", bg=SURFACE, fg=MUTED,
                 font=F_TAG).pack(anchor="w", pady=(10, 2))
        for e in res["estrategias"]:
            f = tk.Frame(inner, bg=SURFACE); f.pack(fill="x", pady=1)
            tk.Label(f, text="✓", bg=SURFACE, fg=OK, font=F_BOLD).pack(side="left", anchor="n")
            tk.Label(f, text=e, bg=SURFACE, fg=TEXT, font=F_SMALL, wraplength=520,
                     justify="left").pack(side="left", padx=(6, 0))

        tk.Label(inner, text="Nota: es una asignación por similitud y una orientación general, "
                 "no un diagnóstico médico.", bg=SURFACE, fg=MUTED, font=(FF, 8),
                 wraplength=560, justify="left").pack(anchor="w", pady=(10, 0))
        self._scroll_fin()

    def _badge(self, parent, texto, color):
        tk.Label(parent, text=texto, bg=color, fg="#0A0A12", font=F_BOLD,
                 padx=10, pady=5).pack(side="left", padx=(0, 8))

    # ------------------------------------------------------------- acciones
    def _entrenar(self):
        ruta = filedialog.askopenfilename(title="Selecciona el CSV del dataset",
                                          filetypes=[("CSV", "*.csv"), ("Todos", "*.*")])
        if not ruta:
            return
        self.lbl_estado.config(text="● entrenando…", fg=WARN); self.update_idletasks()

        def trabajo():
            try:
                res = self.agente.entrenar(ruta)
            except Exception as e:  # noqa: BLE001
                self.after(0, lambda: (self.lbl_estado.config(text="● error", fg=DANGER),
                                       messagebox.showerror("Error al entrenar", str(e))))
                return
            self.after(0, lambda: self._modelo_listo(res))
        threading.Thread(target=trabajo, daemon=True).start()

    def _modelo_listo(self, res):
        self.lbl_estado.config(text="● modelo entrenado", fg=OK)
        sil = res.get("silhouette")
        self.lbl_info.config(text=f"{res['n_filas']} pacientes · {res['n_variables']} variables\n"
                                  f"K-Means: {res['k_kmeans']} grupos · Jerárquico: {res['k_agglo']} grupos\n"
                                  + (f"Silhouette: {sil:.3f}" if sil is not None else ""))
        self.btn_analizar.config(state="normal")
        for w in self.frm_chips.winfo_children():
            w.destroy()
        for q in self.agente.preguntas_sugeridas():
            ttk.Button(self.frm_chips, text=q, style="Chip.TButton",
                       command=lambda qq=q: self._enviar(qq)).pack(fill="x", pady=3)
        nombres = ", ".join(f"C{k}:{v}" for k, v in list(res.get("nombres_km", {}).items())[:3])
        self._add_bubble(f"Modelo entrenado ✓  Encontré {res['k_kmeans']} grupos con K-Means "
                         f"({nombres}). Pregúntame por sus perfiles o pulsa 🩺 para ver el perfil de un paciente.",
                         "agente")

    def _toggle_prov(self):
        if self.var_prov.get() == "gemini":
            self.frm_key.pack(fill="x", pady=(6, 0))
        else:
            self.frm_key.pack_forget()
            self.agente.configurar_llm("local")
            self.lbl_modo.config(text="Modo local (sin IA generativa)")

    def _conectar(self):
        key = self.ent_key.get().strip()
        if not key:
            messagebox.showinfo("Gemini", "Pega tu API key de Google AI Studio (es gratis)."); return
        self.agente.configurar_llm("gemini", api_key=key, modelo=self.ent_modelo.get().strip())
        self.lbl_modo.config(text=f"Conectado a Gemini ({self.ent_modelo.get().strip()})")
        self._add_bubble("Conectado a Gemini ✓ Mis respuestas serán más naturales, pero seguiré "
                         "basándome en los datos reales del modelo.", "agente")


if __name__ == "__main__":
    AgenteApp().mainloop()