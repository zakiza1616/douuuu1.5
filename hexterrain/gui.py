"""
Interface graphique pour hexterrain.aggregator
Interface avec onglets : Input Data, Vector Data, Analysis
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import sys
import queue
import json
from pathlib import Path
import time
import numpy as np
import rasterio
from .aggregator import process_hex_grid


class VectorLayer:
    """Représente une couche vectorielle"""
    def __init__(self, file_path="", feature_type="other"):
        self.file_path = file_path
        self.feature_type = feature_type  # road, obstacle, water, vegetation, forbidden, other


class HexAggregatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hexagonal Terrain Analysis Tool")
        self.root.geometry("900x750")
        
        # Variables
        self.dem_path = tk.StringVar()
        self.output_dir = tk.StringVar(value="output")
        self.hex_size = tk.DoubleVar(value=100.0)
        
        # Liste des couches vectorielles
        self.vector_layers = []
        
        # Poids pour le coût de mouvement
        self.slope_weight = tk.DoubleVar(value=1.0)
        self.road_weight = tk.DoubleVar(value=-0.8)
        self.obstacle_weight = tk.DoubleVar(value=5.0)
        self.water_weight = tk.DoubleVar(value=50.0)
        self.vegetation_weight = tk.DoubleVar(value=1.5)
        self.forbidden_weight = tk.DoubleVar(value=9999.0)
        # Mode d'analyse (complet / rapide)
        self.analysis_mode = tk.StringVar(value="full")  # "full" ou "fast"
        # Option pour construire le graphe ou non
        self.build_graph = tk.BooleanVar(value=False)
        
        # Format de sortie
        self.output_format = tk.StringVar(value="GeoPackage")
        
        # Statut et progression
        self.status_text = tk.StringVar(value="Ready")
        self.progress_value = tk.IntVar(value=0)
        self.progress_state_text = tk.StringVar(value="")
        self.is_processing = False
        self.processing_start_time = None
        self.elapsed_time_text = tk.StringVar(value="Elapsed time: 00:00:00")
        self.estimated_hex_text = tk.StringVar(value="Estimated hexagons: N/A")
        self.estimated_hex_warning = tk.StringVar(value="")
        self.progress_log_lines = []  # Pour stocker les lignes du log
        self.stage_progress_labels = {}
        self.stage_display_names = {
            "DEM & slope": "DEM & slope",
            "road_pct": "Road coverage",
            "obstacle_pct": "Obstacle coverage",
            "water_pct": "Water coverage",
            "vegetation_pct": "Vegetation coverage",
            "forbidden_pct": "Forbidden zones",
            "dist_to_road": "Distance to roads",
            "visibility_index": "Visibility index",
        }
        
        self.is_dark_mode = False
        self.style = ttk.Style()
        
        # Créer l'interface
        self.create_widgets()
        
    def apply_theme(self):
        """Applique le thème clair ou sombre"""
        if self.is_dark_mode:
            bg_color = "#2d2d2d"
            fg_color = "#ffffff"
            entry_bg = "#3d3d3d"
            entry_fg = "#ffffff"
            select_bg = "#007acc"
            
            self.style.theme_use('clam')
            self.style.configure(".", background=bg_color, foreground=fg_color)
            self.style.configure("TLabel", background=bg_color, foreground=fg_color)
            self.style.configure("TButton", background="#404040", foreground=fg_color, borderwidth=1)
            self.style.map("TButton", background=[("active", "#505050")])
            self.style.configure("TEntry", fieldbackground=entry_bg, foreground=entry_fg)
            self.style.configure("TFrame", background=bg_color)
            self.style.configure("TLabelframe", background=bg_color, foreground=fg_color)
            self.style.configure("TLabelframe.Label", background=bg_color, foreground=fg_color)
            self.style.configure("TCheckbutton", background=bg_color, foreground=fg_color)
            self.style.configure("TRadiobutton", background=bg_color, foreground=fg_color)
            self.style.configure("TNotebook", background=bg_color, tabmargins=[2, 5, 2, 0])
            self.style.configure("TNotebook.Tab", background="#404040", foreground=fg_color, padding=[10, 2])
            self.style.map("TNotebook.Tab", background=[("selected", "#505050")], expand=[("selected", [1, 1, 1, 0])])
            
            self.root.configure(bg=bg_color)
            self.progress_log.config(bg="#1e1e1e", fg="#d4d4d4", insertbackground="white")
        else:
            self.style.theme_use('default')
            self.root.configure(bg="SystemButtonFace")
            self.progress_log.config(bg="#f5f5f5", fg="#333333", insertbackground="black")

    def toggle_theme(self):
        """Bascule entre mode clair et sombre"""
        self.is_dark_mode = not self.is_dark_mode
        self.apply_theme()
        
    def create_widgets(self):
        # Notebook (onglets)
        # Notebook principal (Input / Vector) + frame séparé pour Analysis
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Onglet 1: Input Data
        self.tab1 = ttk.Frame(self.notebook, padding="15")
        self.notebook.add(self.tab1, text="1. Input Data")
        self.create_input_tab()

        # Onglet 2: Vector Data
        self.tab2 = ttk.Frame(self.notebook, padding="15")
        self.notebook.add(self.tab2, text="2. Vector Data")
        self.create_vector_tab()

        # Section analysis: multi-pane layout (top configs, bottom progress/logs)
        self.analysis_container = ttk.Frame(self.root)
        self.analysis_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.create_analysis_tab()
        self.apply_theme()
        
    def create_input_tab(self):
        """Crée l'onglet Input Data"""
        # Section DEM
        dem_frame = ttk.LabelFrame(self.tab1, text="Digital Elevation Model (DEM)", padding="10")
        dem_frame.pack(fill=tk.X, pady=5)
        
        dem_entry_frame = ttk.Frame(dem_frame)
        dem_entry_frame.pack(fill=tk.X)
        
        self.dem_entry = ttk.Entry(dem_entry_frame, textvariable=self.dem_path, width=60)
        self.dem_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.dem_entry.insert(0, "Select DEM file (*.tif)")
        self.dem_entry.config(foreground="gray")
        self.dem_entry.bind("<FocusIn>", self.on_dem_focus_in)
        self.dem_entry.bind("<FocusOut>", self.on_dem_focus_out)
        
        ttk.Button(dem_entry_frame, text="Browse...", command=self.browse_dem).pack(side=tk.LEFT)
        
        # Section Hexagon Settings
        hex_frame = ttk.LabelFrame(self.tab1, text="Hexagon Settings", padding="10")
        hex_frame.pack(fill=tk.X, pady=5)
        
        hex_size_frame = ttk.Frame(hex_frame)
        hex_size_frame.pack(fill=tk.X)
        
        ttk.Label(hex_size_frame, text="Hexagon Size (meters):").pack(side=tk.LEFT, padx=(0, 10))
        
        hex_size_entry = ttk.Spinbox(
            hex_size_frame,
            from_=1.0,
            to=10000.0,
            textvariable=self.hex_size,
            width=15,
            increment=10.0,
            command=self.on_hex_size_changed,
        )
        hex_size_entry.pack(side=tk.LEFT)
        hex_size_entry.bind("<KeyRelease>", lambda e: self.on_hex_size_changed())
        hex_size_entry.bind("<FocusOut>", lambda e: self.on_hex_size_changed())
        ttk.Label(hex_size_frame, text="m").pack(side=tk.LEFT, padx=(5, 0))
        
        # Section Output Settings
        output_frame = ttk.LabelFrame(self.tab1, text="Output Settings", padding="10")
        output_frame.pack(fill=tk.X, pady=5)
        
        output_entry_frame = ttk.Frame(output_frame)
        output_entry_frame.pack(fill=tk.X)
        
        ttk.Label(output_entry_frame, text="Output Directory:").pack(side=tk.LEFT, padx=(0, 10))
        output_entry = ttk.Entry(output_entry_frame, textvariable=self.output_dir, width=40)
        output_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        ttk.Button(output_entry_frame, text="Browse...", command=self.browse_output_dir).pack(side=tk.LEFT)
        
    def create_vector_tab(self):
        """Crée l'onglet Vector Data"""
        # Titre
        title_label = ttk.Label(self.tab2, text="Vector Data Layers for Analysis", 
                               font=("Arial", 11, "bold"))
        title_label.pack(anchor=tk.W, pady=(0, 10))
        
        # Frame pour les couches (scrollable)
        layers_frame = ttk.Frame(self.tab2)
        layers_frame.pack(fill=tk.BOTH, expand=True)
        
        # Canvas et scrollbar pour le scroll
        canvas = tk.Canvas(layers_frame)
        scrollbar = ttk.Scrollbar(layers_frame, orient="vertical", command=canvas.yview)
        self.layers_scrollable_frame = ttk.Frame(canvas)
        
        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        self.layers_scrollable_frame.bind("<Configure>", configure_scroll_region)
        
        canvas_window = canvas.create_window((0, 0), window=self.layers_scrollable_frame, anchor="nw")
        
        def configure_canvas_width(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_window, width=canvas_width)
        
        canvas.bind("<Configure>", configure_canvas_width)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bouton Add Vector Layer
        add_button = ttk.Button(self.tab2, text="Add Vector Layer...", command=self.add_vector_layer)
        add_button.pack(pady=10)
        
        # Container pour les couches (utiliser le frame scrollable)
        self.layers_container = self.layers_scrollable_frame
        
    def toggle_advanced_options(self):
        """Affiche ou masque les options avancées"""
        if self.show_advanced.get():
            self.weights_frame.pack(fill=tk.X, pady=5, after=self.analysis_container.winfo_children()[0].winfo_children()[0])
        else:
            self.weights_frame.pack_forget()

    def create_analysis_tab(self):
        """Crée la section Analysis avec une disposition à deux volets."""
        # Diviser l'espace en deux colonnes : paramètres (gauche) / suivi (droite)
        self.analysis_container.columnconfigure(0, weight=2)
        self.analysis_container.columnconfigure(1, weight=3)

        params_frame = ttk.LabelFrame(self.analysis_container, text="Analysis Parameters", padding="12")
        params_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        status_frame = ttk.LabelFrame(self.analysis_container, text="Progress & Detailed Tasks", padding="12")
        status_frame.grid(row=0, column=1, sticky="nsew")
        status_frame.rowconfigure(3, weight=1)  # laisser la log prendre la hauteur restante
        
        # Advanced Options Toggle
        self.show_advanced = tk.BooleanVar(value=False)
        advanced_toggle = ttk.Checkbutton(
            params_frame, 
            text="Show Advanced Options (Weights)", 
            variable=self.show_advanced,
            command=self.toggle_advanced_options
        )
        advanced_toggle.pack(anchor=tk.W, pady=(0, 5))

        # Movement Cost Weights (Hidden by default)
        self.weights_frame = ttk.LabelFrame(params_frame, text="Movement Cost Weights", padding="10")
        # self.weights_frame.pack(fill=tk.X, pady=5) # Don't pack initially
        
        # Créer les champs de poids avec spinners
        weights = [
            ("Slope Weight:", self.slope_weight),
            ("Road Weight (Bonus):", self.road_weight),
            ("Obstacle Weight:", self.obstacle_weight),
            ("Water Weight:", self.water_weight),
            ("Vegetation Weight:", self.vegetation_weight),
            ("Forbidden Zone Weight:", self.forbidden_weight),
        ]
        
        for i, (label, var) in enumerate(weights):
            row_frame = ttk.Frame(self.weights_frame)
            row_frame.pack(fill=tk.X, pady=2)
            
            ttk.Label(row_frame, text=label, width=25, anchor=tk.W).pack(side=tk.LEFT, padx=(0, 10))
            
            spinbox = ttk.Spinbox(row_frame, from_=-99999.0, to=99999.0, 
                                 textvariable=var, width=15, increment=0.1)
            spinbox.pack(side=tk.LEFT)

        # Analysis mode (level of detail) + graph option
        mode_frame = ttk.LabelFrame(params_frame, text="Analysis Mode", padding="10")
        mode_frame.pack(fill=tk.X, pady=5)

        # Detail level (full / fast)
        left_mode_frame = ttk.Frame(mode_frame)
        left_mode_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Label(left_mode_frame, text="Detail level:").pack(side=tk.LEFT, padx=(0, 10))
        mode_combo = ttk.Combobox(
            left_mode_frame,
            textvariable=self.analysis_mode,
            values=["full", "fast"],
            state="readonly",
            width=10,
        )
        mode_combo.pack(side=tk.LEFT)
        ttk.Label(
            left_mode_frame,
            text="full = use all vector layers, fast = DEM + slope only",
            foreground="gray",
        ).pack(side=tk.LEFT, padx=(10, 0))

        # Build graph on/off
        graph_frame = ttk.Frame(mode_frame)
        graph_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        graph_checkbox = ttk.Checkbutton(
            graph_frame,
            text="Build movement graph",
            variable=self.build_graph,
        )
        graph_checkbox.pack(side=tk.RIGHT, padx=(0, 10))
        
        # Output Format
        format_frame = ttk.Frame(params_frame)
        format_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(format_frame, text="Output Format:").pack(side=tk.LEFT, padx=(0, 10))
        format_combo = ttk.Combobox(
            format_frame,
            textvariable=self.output_format,
            values=["GeoPackage", "Shapefile"],
            state="readonly",
            width=15,
        )
        format_combo.pack(side=tk.LEFT, padx=(0, 20))
        
        # Estimation du nombre d'hexagones
        estimation_frame = ttk.Frame(params_frame)
        estimation_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.estimated_hex_label = ttk.Label(
            estimation_frame,
            textvariable=self.estimated_hex_text,
            foreground="gray",
        )
        self.estimated_hex_label.pack(anchor=tk.W)
        
        self.estimated_hex_warning_label = ttk.Label(
            estimation_frame,
            textvariable=self.estimated_hex_warning,
            foreground="red",
            font=("Arial", 9, "bold"),
        )
        self.estimated_hex_warning_label.pack(anchor=tk.W)
        
        # Progress and Status
        progress_frame = ttk.Frame(status_frame)
        progress_frame.grid(row=0, column=0, sticky="ew")
        
        progress_bar_frame = ttk.Frame(progress_frame)
        progress_bar_frame.pack(fill=tk.X)
        
        self.progress_bar = ttk.Progressbar(progress_bar_frame, mode='determinate', 
                                           variable=self.progress_value, maximum=100)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        self.progress_label = ttk.Label(progress_bar_frame, text="0%")
        self.progress_label.pack(side=tk.LEFT)
        
        # État de progression détaillé (court)
        self.progress_state_label = ttk.Label(progress_frame, textvariable=self.progress_state_text, 
                                             foreground="blue", font=("Arial", 9, "bold"))
        self.progress_state_label.pack(anchor=tk.W, pady=(5, 0))
        
        self.status_label = ttk.Label(progress_frame, textvariable=self.status_text)
        self.status_label.pack(anchor=tk.W, pady=(2, 0))
        
        # Temps écoulé
        self.elapsed_time_label = ttk.Label(
            progress_frame,
            textvariable=self.elapsed_time_text,
            foreground="#555555",
        )
        self.elapsed_time_label.pack(anchor=tk.W, pady=(2, 0))
        
        # Sous-progressions détaillées par étape (affichées sous forme de texte)
        # detailed tasks list (combinaison d'un treeview simple)
        detailed_frame = ttk.Frame(status_frame)
        detailed_frame.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        detailed_frame.rowconfigure(0, weight=1)

        self.sub_progress_frame = ttk.LabelFrame(detailed_frame, text="Detailed Tasks", padding="6")
        self.sub_progress_frame.grid(row=0, column=0, sticky="nsew")
        
        # Boutons (placés AU-DESSUS du journal pour rester visibles même sur petits écrans)
        buttons_frame = ttk.Frame(status_frame)
        buttons_frame.grid(row=2, column=0, sticky="ew", pady=(5, 5))
        
        self.run_button = ttk.Button(
            buttons_frame,
            text="Run Analysis",
            command=self.start_processing,
            state=tk.NORMAL,
        )
        self.run_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.cancel_button = ttk.Button(
            buttons_frame,
            text="Cancel",
            command=self.cancel_processing,
            state=tk.DISABLED,
        )
        self.cancel_button.pack(side=tk.LEFT)
        
        # Theme Toggle
        self.theme_btn = ttk.Button(buttons_frame, text="🌓 Theme", command=self.toggle_theme, width=8)
        self.theme_btn.pack(side=tk.RIGHT, padx=5)
        
        # Log Export
        self.export_log_btn = ttk.Button(buttons_frame, text="💾 Log", command=self.export_log, width=8)
        self.export_log_btn.pack(side=tk.RIGHT, padx=5)
        
        # Config buttons
        ttk.Separator(buttons_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        self.save_btn = ttk.Button(buttons_frame, text="Save Config", command=self.save_config)
        self.save_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.load_btn = ttk.Button(buttons_frame, text="Load Config", command=self.load_config)
        self.load_btn.pack(side=tk.LEFT)
        
        # Journal de progression détaillé (scrollable)
        log_frame = ttk.LabelFrame(status_frame, text="Progress Log", padding="6")
        log_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        
        self.progress_log = scrolledtext.ScrolledText(
            log_frame,
            height=10,
            width=80,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#f5f5f5",
            fg="#333333",
        )
        self.progress_log.pack(fill=tk.BOTH, expand=True)
        self.progress_log.config(state=tk.DISABLED)  # Read-only
        
    def on_dem_focus_in(self, event):
        if self.dem_entry.get() == "Select DEM file (*.tif)":
            self.dem_entry.delete(0, tk.END)
            self.dem_entry.config(foreground="black")
    
    def on_dem_focus_out(self, event):
        if not self.dem_entry.get():
            self.dem_entry.insert(0, "Select DEM file (*.tif)")
            self.dem_entry.config(foreground="gray")
    
    def browse_dem(self):
        filename = filedialog.askopenfilename(
            title="Select DEM file",
            filetypes=[("GeoTIFF", "*.tif *.tiff"), ("All files", "*.*")]
        )
        if filename:
            self.dem_path.set(filename)
            self.dem_entry.config(foreground="black")
            # Mettre à jour l'estimation des hexagones quand le DEM change
            self.update_estimated_hex_count()
    
    def browse_output_dir(self):
        dirname = filedialog.askdirectory(title="Select Output Directory")
        if dirname:
            self.output_dir.set(dirname)
    
    def add_vector_layer(self):
        """Ajoute une nouvelle couche vectorielle"""
        filename = filedialog.askopenfilename(
            title="Select Vector Layer",
            filetypes=[("Shapefile", "*.shp"), ("GeoPackage", "*.gpkg"), ("All files", "*.*")]
        )
        if filename:
            layer = VectorLayer(file_path=filename, feature_type="other")
            self.vector_layers.append(layer)
            self.refresh_vector_layers()
    
    def remove_vector_layer(self, index):
        """Supprime une couche vectorielle"""
        if 0 <= index < len(self.vector_layers):
            self.vector_layers.pop(index)
            self.refresh_vector_layers()
    
    def refresh_vector_layers(self):
        """Rafraîchit l'affichage des couches vectorielles"""
        # Supprimer tous les widgets existants
        for widget in self.layers_container.winfo_children():
            widget.destroy()
        
        # Recréer les widgets pour chaque couche
        for i, layer in enumerate(self.vector_layers):
            self.create_vector_layer_widget(i, layer)
    
    def create_vector_layer_widget(self, index, layer):
        """Crée un widget pour une couche vectorielle"""
        row_frame = ttk.Frame(self.layers_container)
        row_frame.pack(fill=tk.X, pady=5)
        
        # File
        ttk.Label(row_frame, text="File:").pack(side=tk.LEFT, padx=(0, 5))
        file_entry = ttk.Entry(row_frame, width=30)
        file_entry.insert(0, Path(layer.file_path).name)
        file_entry.pack(side=tk.LEFT, padx=(0, 10))
        file_entry.config(state="readonly")
        
        # Feature Type
        ttk.Label(row_frame, text="Feature Type:").pack(side=tk.LEFT, padx=(0, 5))
        feature_type_combo = ttk.Combobox(row_frame, 
                                         values=["road", "obstacle", "water", "vegetation", "forbidden", "other"],
                                         state="readonly", width=15)
        feature_type_combo.set(layer.feature_type)
        feature_type_combo.pack(side=tk.LEFT, padx=(0, 10))
        
        # Callback pour mettre à jour le type
        def update_type(event=None):
            layer.feature_type = feature_type_combo.get()
        feature_type_combo.bind("<<ComboboxSelected>>", update_type)
        
        # Bouton supprimer (X rouge)
        def make_remove_command(idx):
            return lambda: self.remove_vector_layer(idx)
        
        remove_btn = tk.Button(row_frame, text="✕", fg="red", bg="white", 
                               relief=tk.FLAT, width=3, height=1,
                               command=make_remove_command(index))
        remove_btn.pack(side=tk.LEFT)
    
    def validate_inputs(self):
        """Valide les entrées"""
        if not self.dem_path.get() or self.dem_path.get() == "Select DEM file (*.tif)":
            messagebox.showerror("Error", "Please select a DEM file")
            return False
        
        if not Path(self.dem_path.get()).exists():
            messagebox.showerror("Error", "DEM file does not exist")
            return False
        
        if not self.output_dir.get():
            messagebox.showerror("Error", "Please specify an output directory")
            return False
        
        try:
            hex_size = self.hex_size.get()
            if hex_size <= 0:
                raise ValueError("Hexagon size must be positive")
        except:
            messagebox.showerror("Error", "Invalid hexagon size")
            return False
        
        # Vérifier les fichiers vectoriels
        for i, layer in enumerate(self.vector_layers):
            if not Path(layer.file_path).exists():
                messagebox.showerror("Error", f"Vector layer {i+1} file does not exist")
                return False
        
        return True

    def on_hex_size_changed(self):
        """Callback when hex size spinner changes"""
        try:
            hex_size = float(self.hex_size.get())
            if hex_size <= 0:
                return
        except Exception:
            return
        # Mettre à jour l'estimation sans bloquer l'UI
        self.update_estimated_hex_count()

    def update_estimated_hex_count(self):
        """Estime le nombre d'hexagones à partir du DEM et de la taille des hex"""
        dem_path = self.dem_path.get()
        try:
            hex_size = float(self.hex_size.get())
            if hex_size <= 0:
                raise ValueError
        except Exception:
            self.estimated_hex_text.set("Estimated hexagons: invalid hex size")
            self.estimated_hex_warning.set("")
            self.estimated_hex_label.configure(foreground="red")
            return

        if (not dem_path) or dem_path == "Select DEM file (*.tif)" or not Path(dem_path).exists():
            self.estimated_hex_text.set("Estimated hexagons: N/A (select DEM first)")
            self.estimated_hex_warning.set("")
            self.estimated_hex_label.configure(foreground="gray")
            return

        try:
            with rasterio.open(dem_path) as src:
                bounds = src.bounds
                width = bounds.right - bounds.left
                height = bounds.top - bounds.bottom

            # Aire approximative de la scène
            area = max(width, 0) * max(height, 0)
            if area <= 0:
                raise ValueError

            # Aire d'un hexagone régulier (approximation)
            hex_area = (np.sqrt(3) / 2.0) * (hex_size ** 2)
            if hex_area <= 0:
                raise ValueError

            estimated = int(area / hex_area)
            self.estimated_hex_text.set(f"Estimated hexagons: {estimated:,}")

            if estimated > 1_000_000:
                self.estimated_hex_label.configure(foreground="orange")
                self.estimated_hex_warning.set(
                    "Warning: very high number of hexagons, processing may be long.\n"
                    "Consider increasing hexagon size to reduce processing time."
                )
            else:
                self.estimated_hex_label.configure(foreground="green")
                self.estimated_hex_warning.set("")
        except Exception:
            self.estimated_hex_text.set("Estimated hexagons: N/A (could not read DEM)")
            self.estimated_hex_warning.set("")
            self.estimated_hex_label.configure(foreground="gray")

    def reset_stage_progress(self, stages):
        """Configure les libellés textuels pour chaque étape."""
        def setup():
            for widget in self.sub_progress_frame.winfo_children():
                widget.destroy()
            self.stage_progress_labels = {}
            for stage in stages:
                display_name = self.stage_display_names.get(stage, stage)
                text_var = tk.StringVar(value=f"{display_name}: waiting...")
                label = ttk.Label(
                    self.sub_progress_frame,
                    textvariable=text_var,
                    anchor=tk.W,
                    padding=4,
                )
                label.pack(fill=tk.X, pady=2)
                self.stage_progress_labels[stage] = text_var
        self.root.after(0, setup)

    def update_stage_progress(self, stage, completed, total):
        """Met à jour le texte détaillé pour une étape."""
        if stage not in self.stage_progress_labels:
            return
        percent = 0
        if total > 0:
            percent = min(100, int((completed / total) * 100))

        def apply():
            text_var = self.stage_progress_labels.get(stage)
            if not text_var:
                return
            display_name = self.stage_display_names.get(stage, stage)
            text_var.set(f"{display_name}: {percent}% ({completed}/{total})")
        self.root.after(0, apply)
    
    def get_output_path(self):
        """Génère le chemin de sortie"""
        output_dir = Path(self.output_dir.get())
        output_dir.mkdir(parents=True, exist_ok=True)
        
        dem_name = Path(self.dem_path.get()).stem
        if self.output_format.get() == "GeoPackage":
            return str(output_dir / f"{dem_name}_hex_grid.gpkg")
        else:  # Shapefile
            return str(output_dir / f"{dem_name}_hex_grid.shp")
    
    def group_vector_layers(self):
        """Groupe les couches vectorielles par type"""
        grouped = {
            "road": [],
            "obstacle": [],
            "water": [],
            "vegetation": [],
            "forbidden": [],
            "other": []
        }
        
        for layer in self.vector_layers:
            if layer.feature_type in grouped:
                grouped[layer.feature_type].append(layer.file_path)
        
        return grouped
    
    def export_log(self):
        """Exporte le journal de progression vers un fichier texte"""
        content = self.progress_log.get(1.0, tk.END)
        if not content.strip():
            messagebox.showinfo("Info", "Log is empty.")
            return
            
        filename = filedialog.asksaveasfilename(
            title="Export Log",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("Success", "Log exported successfully.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export log:\n{e}")

    def save_config(self):
        """Save current configuration to a JSON file"""
        config = {
            "dem_path": self.dem_path.get(),
            "output_dir": self.output_dir.get(),
            "hex_size": self.hex_size.get(),
            "slope_weight": self.slope_weight.get(),
            "road_weight": self.road_weight.get(),
            "obstacle_weight": self.obstacle_weight.get(),
            "water_weight": self.water_weight.get(),
            "vegetation_weight": self.vegetation_weight.get(),
            "forbidden_weight": self.forbidden_weight.get(),
            "analysis_mode": self.analysis_mode.get(),
            "build_graph": self.build_graph.get(),
            "output_format": self.output_format.get(),
            "vector_layers": [
                {"path": layer.file_path, "type": layer.feature_type}
                for layer in self.vector_layers
            ]
        }
        
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'w') as f:
                    json.dump(config, f, indent=4)
                messagebox.showinfo("Success", "Configuration saved successfully.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save configuration:\n{e}")

    def load_config(self):
        """Load configuration from a JSON file"""
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    config = json.load(f)
                
                # Restore values
                self.dem_path.set(config.get("dem_path", ""))
                if self.dem_path.get() and self.dem_path.get() != "Select DEM file (*.tif)":
                    self.dem_entry.config(foreground="black")
                
                self.output_dir.set(config.get("output_dir", "output"))
                self.hex_size.set(config.get("hex_size", 100.0))
                self.slope_weight.set(config.get("slope_weight", 1.0))
                self.road_weight.set(config.get("road_weight", -0.8))
                self.obstacle_weight.set(config.get("obstacle_weight", 5.0))
                self.water_weight.set(config.get("water_weight", 50.0))
                self.vegetation_weight.set(config.get("vegetation_weight", 1.5))
                self.forbidden_weight.set(config.get("forbidden_weight", 9999.0))
                self.analysis_mode.set(config.get("analysis_mode", "full"))
                self.build_graph.set(config.get("build_graph", False))
                self.output_format.set(config.get("output_format", "GeoPackage"))
                
                # Restore vector layers
                self.vector_layers = []
                for layer_data in config.get("vector_layers", []):
                    layer = VectorLayer(
                        file_path=layer_data.get("path", ""),
                        feature_type=layer_data.get("type", "other")
                    )
                    self.vector_layers.append(layer)
                self.refresh_vector_layers()
                
                # Trigger updates
                self.on_hex_size_changed()
                
                messagebox.showinfo("Success", "Configuration loaded successfully.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load configuration:\n{e}")
    
    def process_in_thread(self):
        """Lance le traitement dans un thread séparé"""
        try:
            self.is_processing = True
            self.status_text.set("Processing...")
            # Initialiser le chronomètre
            self.processing_start_time = time.time()
            self.update_elapsed_time()
            self.progress_value.set(0)
            self.progress_state_text.set("Initializing...")
            
            # Vider le journal de progression
            self.progress_log.config(state=tk.NORMAL)
            self.progress_log.delete(1.0, tk.END)
            self.progress_log.insert(tk.END, "=== Analysis Started ===\n")
            self.progress_log.config(state=tk.DISABLED)
            
            # Préparer les paramètres
            dem_path = self.dem_path.get()
            hex_size = self.hex_size.get()
            output_path = self.get_output_path()
            
            # Grouper les couches vectorielles
            grouped_layers = self.group_vector_layers()

            # Selon le mode d'analyse, utiliser ou ignorer les couches vectorielles lourdes
            mode = self.analysis_mode.get()
            if mode == "fast":
                # Mode rapide: ignorer toutes les couches vectorielles (routes, obstacles, eau, végétation, interdites)
                roads_path = None
                obstacles_path = None
                water_path = None
                vegetation_path = None
                forbidden_path = None
                self.update_progress(
                    None,
                    "Fast mode: skipping vector-based fractions (roads/obstacles/water/vegetation/forbidden)",
                    "Fast mode selected: only DEM aggregation and slope will be computed (no vector fractions).",
                )
            else:
                # Mode complet: utiliser la première couche de chaque type (on pourrait combiner plusieurs couches du même type)
                roads_path = grouped_layers["road"][0] if grouped_layers["road"] else None
                obstacles_path = grouped_layers["obstacle"][0] if grouped_layers["obstacle"] else None
                water_path = grouped_layers["water"][0] if grouped_layers["water"] else None
                vegetation_path = grouped_layers["vegetation"][0] if grouped_layers["vegetation"] else None
                forbidden_path = grouped_layers["forbidden"][0] if grouped_layers["forbidden"] else None
            
            # Préparer les étapes pour la progression détaillée
            stages = ["DEM & slope"]
            if roads_path:
                stages.append("road_pct")
            if obstacles_path:
                stages.append("obstacle_pct")
            if water_path:
                stages.append("water_pct")
            if vegetation_path:
                stages.append("vegetation_pct")
            if forbidden_path:
                stages.append("forbidden_pct")
            self.reset_stage_progress(stages)
            
            base_cost = 1.0
            
            # Rediriger stdout pour capturer les messages
            progress_queue = queue.Queue()
            
            # Sauvegarder stdout original
            original_stdout = sys.stdout
            
            # Classe pour capturer stdout et mettre à jour la progression
            class ProgressWriter:
                def __init__(self, queue_ref):
                    self.queue = queue_ref
                    self.buffer = ""
                
                def write(self, text):
                    self.buffer += text
                    if '\n' in self.buffer:
                        lines = self.buffer.split('\n')
                        for line in lines[:-1]:
                            if line.strip():
                                # Envoyer toutes les lignes au log
                                self.queue.put(('log', line.strip()))
                                
                                # Extraire l'état de progression pour l'affichage court
                                if 'Étape' in line:
                                    # Extraire le texte de l'étape
                                    step_text = line.strip()
                                    self.queue.put(('step', step_text))
                                elif '→' in line or 'hexagones' in line or 'nœuds' in line or 'nodes' in line:
                                    # Message de progression important
                                    progress_text = line.strip()
                                    self.queue.put(('progress', progress_text))
                        self.buffer = lines[-1]
                
                def flush(self):
                    # Envoyer le buffer restant s'il y en a
                    if self.buffer.strip():
                        self.queue.put(('log', self.buffer.strip()))
                        self.buffer = ""
            
            progress_writer = ProgressWriter(progress_queue)

            def stage_progress_callback(stage, completed, total):
                self.update_stage_progress(stage, completed, total)
            
            try:
                # Lancer le traitement dans un thread avec capture de stdout
                def run_processing():
                    sys.stdout = progress_writer
                    try:
                        hex_gdf, graph = process_hex_grid(
                            dem_path=dem_path,
                            hex_size=hex_size,
                            output_path=output_path,
                            roads_path=roads_path,
                            obstacles_path=obstacles_path,
                            water_path=water_path,
                            vegetation_path=vegetation_path,
                            forbidden_path=forbidden_path,
                            base_cost=base_cost,
                            w_slope=self.slope_weight.get(),
                            w_road=self.road_weight.get(),
                            w_obstacle=self.obstacle_weight.get(),
                            w_water=self.water_weight.get(),
                            w_vegetation=self.vegetation_weight.get(),
                            w_forbidden=self.forbidden_weight.get(),
                            build_graph=self.build_graph.get(),
                            progress_callback=stage_progress_callback,
                        )
                        progress_queue.put(('done', (hex_gdf, graph)))
                    except Exception as e:
                        progress_queue.put(('error', str(e)))
                    finally:
                        sys.stdout = original_stdout
                
                # Démarrer le traitement
                processing_thread = threading.Thread(target=run_processing, daemon=True)
                processing_thread.start()
                
                # Surveiller la queue de progression
                hex_gdf = None
                graph = None
                steps_completed = 0
                total_steps = 8  # Nombre approximatif d'étapes
                last_progress_update = 0
                
                # Initialiser le log
                self.update_progress(0, "Initializing...", "Starting analysis...")
                
                while True:
                    try:
                        # Vérifier la queue avec timeout
                        item = progress_queue.get(timeout=0.1)
                        msg_type, data = item
                        
                        if msg_type == 'log':
                            # Ajouter toutes les lignes au journal détaillé
                            self.update_progress(None, None, data)
                        elif msg_type == 'step':
                            steps_completed += 1
                            progress = int(10 + (steps_completed / total_steps) * 80)
                            # Mettre à jour l'état court et le log
                            self.update_progress(progress, data, data)
                            last_progress_update = progress
                        elif msg_type == 'progress':
                            # Mettre à jour le texte de progression court
                            self.update_progress(None, data, data)
                        elif msg_type == 'done':
                            hex_gdf, graph = data
                            self.update_progress(100, "Finalizing...", "Analysis completed successfully!")
                            break
                        elif msg_type == 'error':
                            self.update_progress(None, "Error occurred", f"ERROR: {data}")
                            raise Exception(data)
                    except queue.Empty:
                        # Vérifier si le thread est toujours actif
                        if not processing_thread.is_alive():
                            # Thread terminé mais pas de message 'done' - probablement une erreur
                            if hex_gdf is None:
                                self.update_progress(None, "Error", "Processing thread ended unexpectedly")
                            break
                        # Mettre à jour la progression même si pas de nouveau message (pour montrer que ça avance)
                        continue
                
                if hex_gdf is not None:
                    def show_success():
                        self.progress_value.set(100)
                        self.progress_label.config(text="100%")
                        self.progress_state_text.set("Analysis completed successfully!")
                        self.status_text.set("Ready")
                        
                        # Ajouter le résumé au log
                        self.progress_log.config(state=tk.NORMAL)
                        self.progress_log.insert(tk.END, "\n=== Analysis Completed ===\n")
                        self.progress_log.insert(tk.END, f"Grid: {len(hex_gdf)} hexagons\n")
                        if graph is not None:
                            self.progress_log.insert(tk.END, f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges\n")
                        else:
                            self.progress_log.insert(tk.END, "Graph: Skipped (not constructed)\n")
                        self.progress_log.insert(tk.END, f"Output file: {output_path}\n")
                        self.progress_log.see(tk.END)
                        self.progress_log.config(state=tk.DISABLED)
                        
                        graph_info = ""
                        if graph is not None:
                            graph_info = f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges\n\n"
                        else:
                            graph_info = "Graph: Skipped (not constructed)\n\n"
                        
                        messagebox.showinfo("Success", 
                            f"Analysis completed successfully!\n\n"
                            f"Grid: {len(hex_gdf)} hexagons\n"
                            f"{graph_info}"
                            f"Output file:\n{output_path}")
                    self.root.after(0, show_success)
                else:
                    raise Exception("Processing completed but no results returned")
            
            except Exception as e:
                error_text = str(e)
                def show_error():
                    self.status_text.set("Error")
                    error_msg = f"Error during processing: {error_text}"
                    
                    # Ajouter l'erreur au log
                    self.progress_log.config(state=tk.NORMAL)
                    self.progress_log.insert(tk.END, f"\n=== ERROR ===\n{error_msg}\n")
                    import traceback
                    traceback_text = traceback.format_exc()
                    self.progress_log.insert(tk.END, traceback_text)
                    self.progress_log.see(tk.END)
                    self.progress_log.config(state=tk.DISABLED)
                    
                    messagebox.showerror("Error", error_msg)
                    print(traceback_text)
                self.root.after(0, show_error)
        
        finally:
            def reset_ui():
                self.is_processing = False
                self.processing_start_time = None
                self.run_button.config(state=tk.NORMAL)
                self.cancel_button.config(state=tk.DISABLED)
                if self.status_text.get() in ["Processing...", "Error"]:
                    self.progress_value.set(0)
                    self.progress_label.config(text="0%")
                    self.progress_state_text.set("")
                    self.status_text.set("Ready")
                    # Ne pas vider le log, le garder pour référence
            self.root.after(0, reset_ui)
    
    def update_progress(self, value=None, state_text="", log_text=""):
        """Met à jour la barre de progression et l'état (thread-safe)"""
        def update():
            if value is not None:
                self.progress_value.set(value)
                self.progress_label.config(text=f"{value}%")
            if state_text:
                self.progress_state_text.set(state_text)
            if log_text:
                # Ajouter au journal
                self.progress_log.config(state=tk.NORMAL)
                timestamp = ""
                try:
                    from datetime import datetime
                    timestamp = datetime.now().strftime("%H:%M:%S") + " - "
                except:
                    pass
                self.progress_log.insert(tk.END, f"{timestamp}{log_text}\n")
                self.progress_log.see(tk.END)
                self.progress_log.config(state=tk.DISABLED)
        
        # Utiliser after pour exécuter dans le thread principal
        self.root.after(0, update)

    def update_elapsed_time(self):
        """Met à jour le texte du temps écoulé pendant le traitement"""
        if not self.processing_start_time:
            self.elapsed_time_text.set("Elapsed time: 00:00:00")
            return

        elapsed = int(time.time() - self.processing_start_time)
        hours = elapsed // 3600
        minutes = (elapsed % 3600) // 60
        seconds = elapsed % 60
        self.elapsed_time_text.set(f"Elapsed time: {hours:02d}:{minutes:02d}:{seconds:02d}")

        if self.is_processing:
            # Rafraîchir chaque seconde
            self.root.after(1000, self.update_elapsed_time)
    
    def start_processing(self):
        """Démarre le traitement"""
        if not self.validate_inputs():
            return
        
        # Désactiver le bouton Run et activer Cancel
        self.run_button.config(state=tk.DISABLED)
        self.cancel_button.config(state=tk.NORMAL)
        
        # Lancer dans un thread séparé
        thread = threading.Thread(target=self.process_in_thread, daemon=True)
        thread.start()
    
    def cancel_processing(self):
        """Annule le traitement"""
        # Pour l'instant, on ne peut pas vraiment annuler un thread Python
        # On peut juste réinitialiser l'interface
        self.is_processing = False
        self.processing_start_time = None
        self.status_text.set("Ready")
        self.progress_value.set(0)
        self.progress_label.config(text="0%")
        self.run_button.config(state=tk.NORMAL)
        self.cancel_button.config(state=tk.DISABLED)
        messagebox.showinfo("Info", "Processing will complete current operation.")


def main():
    root = tk.Tk()
    app = HexAggregatorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()