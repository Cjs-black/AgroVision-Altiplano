"""
AgroVision Altiplano — Aplicación de Escritorio para Diagnóstico de Enfermedades en Hojas de Papa
Universidad Nacional del Altiplano — Puno (UNA-Puno) · E.P. Ingeniería de Sistemas
Motor de inferencia: Vision Transformer (ViT-B/16) cuantizado a ONNX INT8 con Mapa de Auto-Atención integrado.
"""

import json
import os
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageTk


# --- Paleta cromática (Altiplano Botánico / Profesional) ---
BG_MAIN      = "#F4F7F5"
BG_CARD      = "#FFFFFF"
BG_HEADER    = "#1B4332"
BG_SUBHEADER = "#2D6A4F"
ACCENT_GOLD  = "#D4A373"
TEXT_DARK    = "#1E293B"
TEXT_MUTED   = "#475569"
BORDER_COLOR = "#D8E2DC"

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def find_resource(filename: str) -> Path | None:
    base = get_base_dir()
    candidates = [
        base / filename,
        base / "modelo" / filename,
        base.parent / "models" / filename,
        base.parent / "04_Modelo" / filename,
        Path.cwd() / filename,
        Path.cwd() / "models" / filename,
        Path.cwd() / "04_Modelo" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def inferno_colormap(arr_01: np.ndarray) -> np.ndarray:
    """Mapa de color Inferno sin depender de matplotlib (rápido y ligero para .exe)."""
    # Puntos clave RGB del mapa Inferno
    anchors_x = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    anchors_r = np.array([0.00, 0.34, 0.74, 0.98, 0.99], dtype=np.float32)
    anchors_g = np.array([0.00, 0.06, 0.22, 0.55, 0.99], dtype=np.float32)
    anchors_b = np.array([0.02, 0.43, 0.33, 0.04, 0.64], dtype=np.float32)

    v = np.clip(arr_01, 0.0, 1.0)
    r = np.interp(v, anchors_x, anchors_r)
    g = np.interp(v, anchors_x, anchors_g)
    b = np.interp(v, anchors_x, anchors_b)
    return np.stack([r, g, b], axis=-1)


def preprocess_pil(pil_img: Image.Image) -> tuple[np.ndarray, Image.Image]:
    img = pil_img.convert("RGB")
    # Resize manteniendo proporción con lado menor = 256 y CenterCrop 224 (igual que eval_tfms)
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(round(h * 256 / w))
    else:
        new_h, new_w = 256, int(round(w * 256 / h))
    img_r = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - IMG_SIZE) // 2
    top = (new_h - IMG_SIZE) // 2
    cropped = img_r.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[None, ...]  # (1, 3, 224, 224)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr, cropped


def make_overlay(cropped_224: Image.Image, attn_14x14: np.ndarray, alpha: float = 0.50) -> Image.Image:
    hm_u8 = np.clip(attn_14x14 * 255.0, 0, 255).astype(np.uint8)
    hm_img = Image.fromarray(hm_u8).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    hm_norm = np.asarray(hm_img, dtype=np.float32) / 255.0
    colored = inferno_colormap(hm_norm)
    base = np.asarray(cropped_224, dtype=np.float32) / 255.0
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class AgroVisionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AgroVision Altiplano — Diagnóstico de Hojas de Papa (ViT-B/16 ONNX)")
        self.root.geometry("1220x780")
        self.root.minsize(1100, 700)
        self.root.configure(bg=BG_MAIN)

        self.session = None
        self.metadata = None
        self.class_names = []
        self.agro_info = {}

        self.current_img_path: Path | None = None
        self.current_cropped: Image.Image | None = None
        self.current_attn: np.ndarray | None = None
        self.current_probs: np.ndarray | None = None
        self.current_latency_ms: float = 0.0

        self.alpha_var = tk.DoubleVar(value=0.50)
        self.sample_var = tk.StringVar(value="Seleccionar muestra de prueba...")

        self._load_model_and_meta()
        self._build_ui()
        self._populate_samples()

    def _load_model_and_meta(self):
        model_path = find_resource("agrovision_vit_int8.onnx")
        meta_path = find_resource("model_metadata.json")

        if model_path is None or meta_path is None:
            messagebox.showerror(
                "Archivos del modelo no encontrados",
                "No se encontró 'agrovision_vit_int8.onnx' o 'model_metadata.json'.\n"
                "Asegúrate de mantener la estructura del proyecto (04_Modelo junto a 05_Aplicacion_Escritorio) "
                "o coloca ambos archivos junto al ejecutable."
            )
            self.root.destroy()
            sys.exit(1)

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.class_names = self.metadata["dataset"]["clases"]
        self.agro_info = self.metadata["agro_info"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _build_ui(self):
        # --- Encabezado institucional ---
        header = tk.Frame(self.root, bg=BG_HEADER, height=76)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left_h = tk.Frame(header, bg=BG_HEADER)
        left_h.pack(side="left", padx=22, pady=10)
        tk.Label(
            left_h, text="AgroVision Altiplano",
            font=("Segoe UI", 19, "bold"), fg="#FFFFFF", bg=BG_HEADER
        ).pack(anchor="w")
        tk.Label(
            left_h, text="Diagnóstico Inteligente de Enfermedades en Hojas de Papa · UNA-Puno · Ingeniería de Sistemas",
            font=("Segoe UI", 9), fg="#D8F3DC", bg=BG_HEADER
        ).pack(anchor="w")

        right_h = tk.Frame(header, bg=BG_SUBHEADER, padx=14, pady=8)
        right_h.pack(side="right", padx=22, pady=14)
        onnx_m = self.metadata.get("onnx_int8", {})
        badge_txt = f"ViT-B/16 ONNX INT8 · Acc {onnx_m.get('test_acc', 0)*100:.1f}% · {onnx_m.get('size_int8_mb', 84.8):.0f} MB"
        tk.Label(right_h, text=badge_txt, font=("Segoe UI", 9, "bold"), fg="#FFFFFF", bg=BG_SUBHEADER).pack()

        # --- Barra de acciones ---
        toolbar = tk.Frame(self.root, bg="#E9F0EC", height=54, highlightbackground=BORDER_COLOR, highlightthickness=1)
        toolbar.pack(fill="x", side="top")
        toolbar.pack_propagate(False)

        btn_open = tk.Button(
            toolbar, text="  Cargar Imagen de Hoja  ", command=self.open_image_dialog,
            font=("Segoe UI", 10, "bold"), bg=BG_SUBHEADER, fg="#FFFFFF",
            activebackground=BG_HEADER, activeforeground="#FFFFFF", relief="flat", cursor="hand2", padx=12, pady=6
        )
        btn_open.pack(side="left", padx=(20, 10), pady=9)

        tk.Label(toolbar, text="o probar muestra real (Test):", font=("Segoe UI", 9), bg="#E9F0EC", fg=TEXT_MUTED).pack(side="left", padx=(6, 6))
        self.sample_combo = ttk.Combobox(toolbar, textvariable=self.sample_var, state="readonly", width=28, font=("Segoe UI", 9))
        self.sample_combo.pack(side="left", padx=(0, 12), pady=12)
        self.sample_combo.bind("<<ComboboxSelected>>", self._on_sample_selected)

        tk.Label(toolbar, text="Opacidad atención:", font=("Segoe UI", 9), bg="#E9F0EC", fg=TEXT_MUTED).pack(side="left", padx=(10, 4))
        slider = tk.Scale(
            toolbar, from_=0.0, to=0.85, resolution=0.05, orient="horizontal",
            variable=self.alpha_var, command=self._on_alpha_change,
            bg="#E9F0EC", highlightthickness=0, troughcolor="#CBD5E1", length=110, showvalue=False
        )
        slider.pack(side="left", padx=(0, 12))

        btn_export = tk.Button(
            toolbar, text="  Exportar Diagnóstico (PNG)  ", command=self.export_report_png,
            font=("Segoe UI", 9, "bold"), bg="#FFFFFF", fg=BG_HEADER,
            activebackground="#D8F3DC", relief="solid", bd=1, cursor="hand2", padx=10, pady=5
        )
        btn_export.pack(side="right", padx=20, pady=9)

        # --- Cuerpo principal (2 columnas) ---
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill="both", expand=True, padx=18, pady=14)
        body.columnconfigure(0, weight=58)
        body.columnconfigure(1, weight=42)
        body.rowconfigure(0, weight=1)

        # Columna Izquierda: Imágenes + Barras de probabilidad
        left_col = tk.Frame(body, bg=BG_MAIN)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_col.rowconfigure(0, weight=55)
        left_col.rowconfigure(1, weight=45)
        left_col.columnconfigure(0, weight=1)

        # Card imágenes
        img_card = tk.Frame(left_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=14, pady=12)
        img_card.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        img_card.columnconfigure(0, weight=1)
        img_card.columnconfigure(1, weight=1)

        tk.Label(img_card, text="1. Fotografía de la Hoja (224×224)", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT_DARK).grid(row=0, column=0, pady=(0, 6))
        tk.Label(img_card, text="2. Mapa de Auto-Atención ViT-B/16 (XAI)", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT_DARK).grid(row=0, column=1, pady=(0, 6))

        self.lbl_orig = tk.Label(img_card, bg="#EEF2F0", text="Carga una hoja\npara iniciar", fg=TEXT_MUTED, font=("Segoe UI", 10), width=36, height=15)
        self.lbl_orig.grid(row=1, column=0, padx=8, pady=4)

        self.lbl_attn = tk.Label(img_card, bg="#EEF2F0", text="Mapa de atención\n[CLS] → 14×14 parches", fg=TEXT_MUTED, font=("Segoe UI", 10), width=36, height=15)
        self.lbl_attn.grid(row=1, column=1, padx=8, pady=4)

        self.lbl_file_info = tk.Label(img_card, text="Listo para analizar fotografías de hojas de papa (JPG, PNG, BMP, WEBP).", font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_file_info.grid(row=2, column=0, columnspan=2, pady=(6, 0))

        # Card probabilidades
        prob_card = tk.Frame(left_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=14, pady=10)
        prob_card.grid(row=1, column=0, sticky="nsew")
        top_p = tk.Frame(prob_card, bg=BG_CARD)
        top_p.pack(fill="x")
        tk.Label(top_p, text="Distribución de Probabilidades (7 Clases Fitopatológicas)", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT_DARK).pack(side="left")
        self.lbl_latency = tk.Label(top_p, text="Latencia CPU: -- ms", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=BG_SUBHEADER)
        self.lbl_latency.pack(side="right")

        self.prob_canvas = tk.Canvas(prob_card, bg=BG_CARD, highlightthickness=0, height=205)
        self.prob_canvas.pack(fill="both", expand=True, pady=(6, 0))

        # Columna Derecha: Panel de Diagnóstico y Recomendaciones Agronómicas
        right_col = tk.Frame(body, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=18, pady=16)
        right_col.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        tk.Label(right_col, text="RESULTADO DEL DIAGNÓSTICO", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w")

        self.lbl_diag_es = tk.Label(right_col, text="En espera de imagen...", font=("Segoe UI", 17, "bold"), bg=BG_CARD, fg=BG_HEADER, wraplength=430, justify="left")
        self.lbl_diag_es.pack(anchor="w", pady=(4, 2))

        self.lbl_diag_en = tk.Label(right_col, text="Selecciona una muestra o carga una foto desde tu PC", font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_diag_en.pack(anchor="w")

        pill_row = tk.Frame(right_col, bg=BG_CARD)
        pill_row.pack(fill="x", pady=(10, 12))
        self.lbl_conf_pill = tk.Label(pill_row, text="Confianza: -- %", font=("Segoe UI", 10, "bold"), bg="#E2E8F0", fg=TEXT_DARK, padx=12, pady=5)
        self.lbl_conf_pill.pack(side="left", padx=(0, 8))
        self.lbl_sev_pill = tk.Label(pill_row, text="Severidad: --", font=("Segoe UI", 10, "bold"), bg="#E2E8F0", fg=TEXT_DARK, padx=12, pady=5)
        self.lbl_sev_pill.pack(side="left")

        ttk.Separator(right_col, orient="horizontal").pack(fill="x", pady=6)

        tk.Label(right_col, text="Agente causal probable:", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DARK).pack(anchor="w", pady=(4, 1))
        self.lbl_agente = tk.Label(right_col, text="--", font=("Segoe UI", 10, "italic"), bg=BG_CARD, fg=TEXT_MUTED, wraplength=430, justify="left")
        self.lbl_agente.pack(anchor="w", pady=(0, 8))

        tk.Label(right_col, text="Síntomas visuales característicos:", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DARK).pack(anchor="w", pady=(2, 1))
        self.lbl_sintomas = tk.Label(right_col, text="--", font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_DARK, wraplength=430, justify="left")
        self.lbl_sintomas.pack(anchor="w", pady=(0, 10))

        tk.Label(right_col, text="Recomendaciones Agronómicas (Altiplano / Puno):", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=BG_HEADER).pack(anchor="w", pady=(4, 4))

        self.rec_frame = tk.Frame(right_col, bg="#F8FAF9", highlightbackground="#DCE7E0", highlightthickness=1, padx=12, pady=10)
        self.rec_frame.pack(fill="both", expand=True)
        self.lbl_recs = tk.Label(self.rec_frame, text="Las acciones de manejo integrado aparecerán aquí tras el análisis.", font=("Segoe UI", 9), bg="#F8FAF9", fg=TEXT_DARK, wraplength=410, justify="left")
        self.lbl_recs.pack(anchor="nw")

        footer = tk.Label(
            right_col,
            text="Autor: Carlos Javier Rosales Arocutipa · UNA-Puno\nNota: Herramienta de apoyo al diagnóstico; confirme casos críticos con un agrónomo.",
            font=("Segoe UI", 8), bg=BG_CARD, fg="#64748B", justify="left"
        )
        footer.pack(anchor="w", pady=(10, 0))

    def _populate_samples(self):
        samples_dir = get_base_dir() / "muestras_prueba"
        if not samples_dir.exists():
            samples_dir = get_base_dir().parent / "05_Aplicacion_Escritorio" / "muestras_prueba"
        self.sample_map = {}
        if samples_dir.exists():
            files = sorted(samples_dir.glob("*.jpg"))
            for f in files:
                self.sample_map[f.name] = f
            self.sample_combo["values"] = list(self.sample_map.keys())
            if files:
                # Cargar automáticamente una muestra de Phytopthora (tizón tardío) al iniciar
                default_name = next((n for n in self.sample_map if "Phytopthora" in n), files[0].name)
                self.sample_var.set(default_name)
                self.root.after(150, lambda: self.analyze_image(self.sample_map[default_name]))

    def _on_sample_selected(self, _event=None):
        name = self.sample_var.get()
        if name in self.sample_map:
            self.analyze_image(self.sample_map[name])

    def open_image_dialog(self):
        path = filedialog.askopenfilename(
            title="Seleccionar fotografía de hoja de papa",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos los archivos", "*.*")]
        )
        if path:
            self.analyze_image(Path(path))

    def _on_alpha_change(self, _val=None):
        if self.current_cropped is not None and self.current_attn is not None:
            self._render_images()

    def analyze_image(self, path: Path):
        try:
            pil_img = Image.open(path)
        except Exception as e:
            messagebox.showerror("Error al abrir imagen", f"No se pudo leer el archivo:\n{e}")
            return

        inp, cropped = preprocess_pil(pil_img)
        t0 = time.perf_counter()
        logits, attn_map = self.session.run(None, {"image": inp})
        dt_ms = (time.perf_counter() - t0) * 1000.0

        probs = softmax(logits[0])
        self.current_img_path = path
        self.current_cropped = cropped
        self.current_attn = attn_map[0]
        self.current_probs = probs
        self.current_latency_ms = dt_ms

        self._render_images()
        self._render_diagnosis()
        self._render_prob_bars()

    def _render_images(self):
        disp_size = (268, 268)
        orig_disp = self.current_cropped.resize(disp_size, Image.Resampling.LANCZOS)
        overlay_img = make_overlay(self.current_cropped, self.current_attn, alpha=self.alpha_var.get())
        attn_disp = overlay_img.resize(disp_size, Image.Resampling.LANCZOS)

        self._tk_orig = ImageTk.PhotoImage(orig_disp)
        self._tk_attn = ImageTk.PhotoImage(attn_disp)
        self.lbl_orig.configure(image=self._tk_orig, text="", width=disp_size[0], height=disp_size[1])
        self.lbl_attn.configure(image=self._tk_attn, text="", width=disp_size[0], height=disp_size[1])
        self.lbl_file_info.configure(text=f"Archivo analizado: {self.current_img_path.name}  |  Entrada: 224×224 RGB  |  Motor: ONNX Runtime CPU")

    def _render_diagnosis(self):
        top_idx = int(np.argmax(self.current_probs))
        cls_en = self.class_names[top_idx]
        conf = float(self.current_probs[top_idx]) * 100.0
        info = self.agro_info[cls_en]
        color = info["color_hex"]

        self.lbl_diag_es.configure(text=info["nombre_es"], fg=color)
        self.lbl_diag_en.configure(text=f"Clase del modelo: {cls_en}")
        self.lbl_conf_pill.configure(text=f"Confianza: {conf:.1f} %", bg=color, fg="#FFFFFF")
        self.lbl_sev_pill.configure(text=f"Severidad: {info['severidad']}", bg="#1E293B" if info["severidad"] == "CRÍTICA" else "#E2E8F0", fg="#FFFFFF" if info["severidad"] == "CRÍTICA" else TEXT_DARK)
        self.lbl_agente.configure(text=info["agente"])
        self.lbl_sintomas.configure(text=info["sintomas"])
        recs_text = "\n\n".join(f"{i}. {r}" for i, r in enumerate(info["recomendaciones"], 1))
        self.lbl_recs.configure(text=recs_text)
        self.lbl_latency.configure(text=f"Latencia CPU: {self.current_latency_ms:.1f} ms")

    def _render_prob_bars(self):
        c = self.prob_canvas
        c.delete("all")
        c.update_idletasks()
        w = max(c.winfo_width(), 560)
        order = np.argsort(-self.current_probs)
        top_idx = int(order[0])

        y = 8
        row_h = 27
        label_w = 185
        pct_w = 62
        bar_max_w = max(w - label_w - pct_w - 20, 180)

        short_map = {
            "Bacteria": "Bacteriana",
            "Fungi": "Fúngica",
            "Healthy": "Hoja Sana",
            "Nematode": "Nematodos",
            "Pest": "Plagas",
            "Phytopthora": "Tizón Tardío",
            "Virus": "Virosis",
        }
        for idx in order:
            cls_en = self.class_names[int(idx)]
            prob = float(self.current_probs[int(idx)])
            info = self.agro_info[cls_en]
            label = f"{cls_en} ({short_map.get(cls_en, cls_en)})"
            bar_color = info["color_hex"] if int(idx) == top_idx else "#94A3B8"
            font_lbl = ("Segoe UI", 9, "bold") if int(idx) == top_idx else ("Segoe UI", 9)

            c.create_text(4, y + 10, text=label, anchor="w", font=font_lbl, fill=TEXT_DARK)
            c.create_rectangle(label_w, y + 3, label_w + bar_max_w, y + 18, fill="#EEF2F0", outline="")
            fill_w = max(int(bar_max_w * prob), 2)
            c.create_rectangle(label_w, y + 3, label_w + fill_w, y + 18, fill=bar_color, outline="")
            c.create_text(label_w + bar_max_w + 8, y + 10, text=f"{prob*100:5.1f}%", anchor="w", font=font_lbl, fill=TEXT_DARK)
            y += row_h

    def export_report_png(self, out_path: Path | None = None):
        if self.current_cropped is None or self.current_probs is None:
            messagebox.showinfo("Sin diagnóstico", "Primero analiza una imagen de hoja.")
            return
        if out_path is None:
            chosen = filedialog.asksaveasfilename(
                title="Guardar reporte visual",
                defaultextension=".png",
                initialfile=f"diagnostico_{self.current_img_path.stem}.png",
                filetypes=[("Imagen PNG", "*.png")]
            )
            if not chosen:
                return
            out_path = Path(chosen)

        # Renderizar tarjeta limpia de reporte con PIL
        W, H = 960, 560
        img = Image.new("RGB", (W, H), "#FFFFFF")
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 72], fill=BG_HEADER)
        try:
            f_title = ImageFont.truetype("segoeui.ttf", 24)
            f_bold  = ImageFont.truetype("segoeuib.ttf", 18)
            f_text  = ImageFont.truetype("segoeui.ttf", 14)
            f_small = ImageFont.truetype("segoeui.ttf", 12)
        except Exception:
            f_title = f_bold = f_text = f_small = ImageFont.load_default()

        draw.text((24, 18), "AgroVision Altiplano — Reporte de Diagnóstico Foliar (ViT-B/16)", fill="#FFFFFF", font=f_title)

        orig = self.current_cropped.resize((240, 240), Image.Resampling.LANCZOS)
        over = make_overlay(self.current_cropped, self.current_attn, alpha=self.alpha_var.get()).resize((240, 240), Image.Resampling.LANCZOS)
        img.paste(orig, (24, 110))
        img.paste(over, (284, 110))
        draw.text((24, 88), "Hoja original (224×224)", fill=TEXT_DARK, font=f_small)
        draw.text((284, 88), "Mapa de Auto-Atención ViT-B/16", fill=TEXT_DARK, font=f_small)

        top_idx = int(np.argmax(self.current_probs))
        cls_en = self.class_names[top_idx]
        info = self.agro_info[cls_en]
        conf = float(self.current_probs[top_idx]) * 100.0

        draw.text((555, 92), f"Diagnóstico: {info['nombre_es']}", fill=info["color_hex"], font=f_bold)
        draw.text((555, 122), f"Clase: {cls_en} | Confianza: {conf:.1f}% | Severidad: {info['severidad']}", fill=TEXT_DARK, font=f_text)
        draw.text((555, 150), f"Agente: {info['agente']}", fill=TEXT_MUTED, font=f_small)
        draw.text((555, 180), "Recomendaciones agronómicas:", fill=BG_HEADER, font=f_bold)

        y_txt = 210
        for i, rec in enumerate(info["recomendaciones"], 1):
            words = f"{i}. {rec}".split()
            line = ""
            for wd in words:
                test = (line + " " + wd).strip()
                if len(test) > 48:
                    draw.text((555, y_txt), line, fill=TEXT_DARK, font=f_small)
                    y_txt += 19
                    line = "   " + wd
                else:
                    line = test
            if line:
                draw.text((555, y_txt), line, fill=TEXT_DARK, font=f_small)
                y_txt += 24

        # Barras de probabilidad en la parte inferior izquierda
        draw.text((24, 372), f"Probabilidades (latencia CPU: {self.current_latency_ms:.1f} ms):", fill=TEXT_DARK, font=f_small)
        y_b = 396
        for idx in np.argsort(-self.current_probs):
            c_en = self.class_names[int(idx)]
            p = float(self.current_probs[int(idx)])
            draw.text((24, y_b), f"{c_en:<12}", fill=TEXT_DARK, font=f_small)
            draw.rectangle([135, y_b + 2, 445, y_b + 14], fill="#EEF2F0")
            draw.rectangle([135, y_b + 2, 135 + max(int(310 * p), 2), y_b + 14], fill=self.agro_info[c_en]["color_hex"] if int(idx) == top_idx else "#94A3B8")
            draw.text((455, y_b), f"{p*100:5.1f}%", fill=TEXT_DARK, font=f_small)
            y_b += 20

        img.save(out_path)
        if out_path is not None and "--capture" not in sys.argv:
            messagebox.showinfo("Reporte guardado", f"Reporte exportado correctamente en:\n{out_path}")


def main():
    root = tk.Tk()
    app = AgroVisionApp(root)

    # Modo de verificación automatizada para pruebas y captura de pantalla real de la ventana
    if "--capture" in sys.argv:
        idx = sys.argv.index("--capture")
        sample_img = Path(sys.argv[idx + 1])
        out_shot = Path(sys.argv[idx + 2])
        out_card = Path(sys.argv[idx + 3]) if len(sys.argv) > idx + 3 else None

        def _do_capture():
            app.analyze_image(sample_img)
            root.update_idletasks()
            root.update()
            if out_card is not None:
                app.export_report_png(out_card)
            try:
                import ctypes
                from ctypes import wintypes
                user32 = ctypes.windll.user32
                gdi32 = ctypes.windll.gdi32
                hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                hwndDC = user32.GetWindowDC(hwnd)
                mfcDC = gdi32.CreateCompatibleDC(hwndDC)
                saveBitMap = gdi32.CreateCompatibleBitmap(hwndDC, w, h)
                gdi32.SelectObject(mfcDC, saveBitMap)
                user32.PrintWindow(hwnd, mfcDC, 2)  # PW_RENDERFULLCONTENT
                class BITMAPINFOHEADER(ctypes.Structure):
                    _fields_ = [
                        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
                    ]
                bmi = BITMAPINFOHEADER()
                bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
                bmi.biWidth = w
                bmi.biHeight = -h
                bmi.biPlanes = 1
                bmi.biBitCount = 32
                buf = ctypes.create_string_buffer(w * h * 4)
                gdi32.GetDIBits(mfcDC, saveBitMap, 0, h, buf, ctypes.byref(bmi), 0)
                shot = Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1)
                shot.save(out_shot)
                gdi32.DeleteObject(saveBitMap)
                gdi32.DeleteDC(mfcDC)
                user32.ReleaseDC(hwnd, hwndDC)
            except Exception as e:
                print("PrintWindow warning:", e)
            root.destroy()

        root.after(700, _do_capture)

    root.mainloop()


if __name__ == "__main__":
    main()
