"""
hex_aggregator.py

Génère une grille hexagonale sur l'emprise du DEM,
agrège le DEM (z_mean, z_min, z_max, z_std),
calcule la pente (slope_mean, slope_max),
estime la fraction de couverture par routes et obstacles (à partir de vecteurs),
calcule un move_cost composite,
construit un graphe de mouvement (NetworkX) et exporte la grille avec attributs dans un GeoPackage,
fournit une fonction LOS simple entre deux centroids.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import mask
from rasterio.features import rasterize
from shapely.geometry import Point, Polygon, GeometryCollection
from shapely.ops import transform, unary_union, nearest_points
from shapely.strtree import STRtree
import pyproj
import networkx as nx
from typing import Tuple, Optional, List, Callable
import warnings
import multiprocessing as mp
from functools import partial
from joblib import Parallel, delayed
from joblib import parallel
from tqdm import tqdm
from contextlib import contextmanager
warnings.filterwarnings('ignore')


def generate_hexagonal_grid(bounds: Tuple[float, float, float, float], 
                            hex_size: float, 
                            crs: str) -> gpd.GeoDataFrame:
    """
    Génère une grille hexagonale couvrant les bounds spécifiés.
    
    Parameters:
    -----------
    bounds : tuple (minx, miny, maxx, maxy)
        Emprise de la zone d'étude
    hex_size : float
        Distance entre centres d'hex (ou apothème) en mètres
    crs : str
        Système de coordonnées (ex: 'EPSG:32632' pour UTM 32N)
    
    Returns:
    --------
    gpd.GeoDataFrame avec colonnes geometry (polygones hex) et hex_id
    """
    minx, miny, maxx, maxy = bounds
    
    # Calcul des paramètres hexagonaux
    # hex_size = distance entre centres
    # Pour un hex régulier: apothème = hex_size * sqrt(3) / 2
    apothem = hex_size * np.sqrt(3) / 2
    radius = hex_size / np.sqrt(3)
    
    # Espacement entre hex
    dx = hex_size
    dy = hex_size * np.sqrt(3) / 2
    
    hexagons = []
    hex_ids = []
    
    # Générer les hexagons
    y = miny
    row = 0
    while y < maxy + dy:
        x = minx
        # Décalage pour les lignes impaires (nid d'abeille)
        if row % 2 == 1:
            x += hex_size / 2
        
        col = 0
        while x < maxx + dx:
            # Créer les 6 sommets de l'hexagone
            # Commencer par le haut et tourner dans le sens anti-horaire
            vertices = []
            for i in range(6):
                # Commencer à -90 degrés (haut) et tourner dans le sens anti-horaire
                angle = -np.pi / 2 + np.pi / 3 * i
                vx = x + radius * np.cos(angle)
                vy = y + radius * np.sin(angle)
                vertices.append((vx, vy))
            
            # Créer le polygone et s'assurer qu'il est valide
            hex_poly = Polygon(vertices)
            if not hex_poly.is_valid:
                hex_poly = hex_poly.buffer(0)  # Corriger les polygones invalides
            
            hexagons.append(hex_poly)
            hex_ids.append(f"hex_{row:05d}_{col:05d}")  # Format avec zéros pour tri correct
            
            x += dx
            col += 1
        
        y += dy
        row += 1
    
    gdf = gpd.GeoDataFrame({
        'hex_id': hex_ids,
        'geometry': hexagons
    }, crs=crs)
    
    # Trier par hex_id pour garantir un ordre cohérent
    gdf = gdf.sort_values('hex_id').reset_index(drop=True)
    
    return gdf


def compute_slope_array(
    dem_array: np.ndarray,
                       transform: rasterio.Affine,
    resolution: float,
) -> np.ndarray:
    """
    Calcule la pente (en degrés) pour chaque pixel du DEM.
    
    Parameters:
    -----------
    dem_array : np.ndarray
        Tableau numpy du DEM
    transform : rasterio.Affine
        Transformation géographique
    resolution : float
        Résolution du raster en mètres
    
    Returns:
    --------
    np.ndarray de pentes en degrés
    """
    # Calculer les gradients (direction x / y) en utilisant la résolution
    dy, dx = np.gradient(dem_array, resolution)
    
    # Pente en radians: atan(sqrt(dx^2 + dy^2))
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    
    # Convertir en degrés
    slope_deg = np.degrees(slope_rad)
    
    return slope_deg


def _process_single_hexagon_terrain(
    hex_geom,
    dem_path: str,
) -> Tuple[float, float, float, float, float, float]:
    """
    Traite un seul hexagone pour extraire les attributs de terrain (DEM + pente).
    Cette fonction est auto‑contenue pour être utilisée en parallèle avec joblib.

    Parameters
    ----------
    hex_geom : shapely.geometry.base.BaseGeometry
        Géométrie de l'hexagone (dans le même CRS que le DEM).
    dem_path : str
        Chemin vers le DEM (GeoTIFF).

    Returns
    -------
    Tuple[float, float, float, float, float, float]
        (z_mean, z_min, z_max, z_std, slope_mean, slope_max)
        Si l'hexagone est hors du raster ou en cas d'erreur, retourne uniquement des NaN.
    """
    try:
        with rasterio.open(dem_path) as src:
            try:
                # Découper le DEM sous l'hexagone
                out_image, out_transform = mask.mask(
                    src,
                    [hex_geom],
                    crop=True,
                    all_touched=True,
                )
            except ValueError:
                # Hexagone en dehors de l'emprise du raster
                return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

            dem = out_image[0]  # Premier band

            # Filtrer les valeurs NoData
            if src.nodata is not None:
                valid_mask = (~np.isnan(dem)) & (dem != src.nodata)
            else:
                valid_mask = ~np.isnan(dem)

            valid_data = dem[valid_mask]
            if valid_data.size == 0:
                return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

            z_mean = float(np.mean(valid_data))
            z_min = float(np.min(valid_data))
            z_max = float(np.max(valid_data))
            z_std = float(np.std(valid_data))

            # Calculer la pente pour ce sous‑raster
            resolution = abs(out_transform[0])
            slope_array = compute_slope_array(dem, out_transform, resolution)
            valid_slopes = slope_array[valid_mask]
            valid_slopes = valid_slopes[~np.isnan(valid_slopes)]

            if valid_slopes.size == 0:
                slope_mean = np.nan
                slope_max = np.nan
            else:
                slope_mean = float(np.mean(valid_slopes))
                slope_max = float(np.max(valid_slopes))

            return z_mean, z_min, z_max, z_std, slope_mean, slope_max

    except Exception:
        # En cas d'erreur inattendue, renvoyer des NaN pour ne pas interrompre le traitement
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)


@contextmanager
def joblib_progress(
    total: int,
    desc: str = "",
    progress_hook: Optional[Callable[[int, int], None]] = None,
):
    """
    Context manager to integrate joblib.Parallel with either tqdm (CLI)
    or a custom progress callback (GUI).

    Parameters
    ----------
    total : int
        Total number of tasks.
    desc : str
        Description for tqdm display.
    progress_hook : Optional[Callable[[int, int], None]]
        If provided, called with (completed, total). When set, tqdm output
        is disabled to avoid duplicate information.
    """
    disable_tqdm = progress_hook is not None
    pbar = tqdm(total=total, desc=desc, leave=False, disable=disable_tqdm)
    counter = {"value": 0}

    class _BatchCallback(parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            counter["value"] += self.batch_size
            if counter["value"] > total:
                counter["value"] = total
            if progress_hook:
                progress_hook(counter["value"], total)
            else:
                pbar.update(self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = parallel.BatchCompletionCallBack
    parallel.BatchCompletionCallBack = _BatchCallback
    try:
        yield pbar
    finally:
        parallel.BatchCompletionCallBack = old_callback
        if not progress_hook:
            pbar.close()


def aggregate_terrain_attributes(
    hex_gdf: gpd.GeoDataFrame,
    dem_path: str,
    progress_hook: Optional[Callable[[int, int], None]] = None,
) -> gpd.GeoDataFrame:
    """
    Agrège les attributs de terrain (DEM + pente) pour chaque hexagone.

    Cette version utilise joblib.Parallel pour distribuer les traitements
    sur tous les cœurs disponibles et tqdm pour afficher une barre de progression.

    Parameters
    ----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale.
    dem_path : str
        Chemin vers le fichier DEM (GeoTIFF).

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame d'entrée avec les colonnes suivantes ajoutées :
        - z_mean, z_min, z_max, z_std
        - slope_mean, slope_max
    """
    # S'assurer que les géométries sont dans le même CRS que le DEM
    with rasterio.open(dem_path) as src:
        dem_crs = src.crs

    hex_reprojected = hex_gdf.to_crs(dem_crs)

    geoms = list(hex_reprojected.geometry)
    total_hex = len(geoms)
    print(f"  Processing {total_hex} hexagons in parallel for terrain attributes...")

    desc = "  → Aggregating DEM & slope"
    with joblib_progress(total_hex, desc=desc, progress_hook=progress_hook):
        results = Parallel(n_jobs=-1)(
            delayed(_process_single_hexagon_terrain)(geom, dem_path)
            for geom in geoms
        )

    # Décompresser les résultats en listes distinctes
    if results:
        (
            z_means,
            z_mins,
            z_maxs,
            z_stds,
            slope_means,
            slope_maxs,
        ) = map(list, zip(*results))
    else:
        # Aucun hexagone
        z_means = z_mins = z_maxs = z_stds = slope_means = slope_maxs = []

    # Assigner les colonnes au GeoDataFrame original (même ordre d'index)
    hex_gdf = hex_gdf.copy()
    hex_gdf["z_mean"] = z_means
    hex_gdf["z_min"] = z_mins
    hex_gdf["z_max"] = z_maxs
    hex_gdf["z_std"] = z_stds
    hex_gdf["slope_mean"] = slope_means
    hex_gdf["slope_max"] = slope_maxs

    return hex_gdf







def compute_road_fraction(hex_gdf: gpd.GeoDataFrame,
                         roads_path: Optional[str] = None,
                         roads_gdf: Optional[gpd.GeoDataFrame] = None,
                         dem_path: str = None,
                         progress_hook: Optional[Callable[[int, int], None]] = None) -> gpd.GeoDataFrame:
    """
    Calcule la fraction de chaque hexagone couverte par des routes.
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale
    roads_path : str, optional
        Chemin vers fichier vectoriel de routes
    roads_gdf : gpd.GeoDataFrame, optional
        GeoDataFrame de routes (alternative à roads_path)
    dem_path : str
        Chemin vers le DEM (pour obtenir la résolution et CRS)
    
    Returns:
    --------
    gpd.GeoDataFrame avec colonne road_pct ajoutée
    """
    # Utilise la nouvelle fonction générique basée sur la rasterisation
    if dem_path is None:
        raise ValueError("dem_path must be provided for compute_road_fraction")

    return aggregate_vector_layer(
        hex_gdf=hex_gdf,
        dem_path=dem_path,
        vector_path=roads_path,
        vector_gdf=roads_gdf,
        column_name="road_pct",
        progress_hook=progress_hook,
    )


def _vector_coverage_for_hexagon(
    hex_geom,
    burn_array: np.ndarray,
    dem_transform: rasterio.Affine,
) -> float:
    """
    Calcule la couverture (en %) d'une couche vectorielle déjà rasterisée (burn_array)
    pour un seul hexagone.

    Parameters
    ----------
    hex_geom : shapely.geometry.base.BaseGeometry
        Géométrie de l'hexagone (même CRS que le DEM).
    burn_array : np.ndarray
        Raster binaire (0/1) indiquant la présence de la couche vectorielle.
    dem_transform : rasterio.Affine
        Transformation affine du DEM / burn_array.

    Returns
    -------
    float
        Pourcentage de couverture de la couche vectorielle dans l'hexagone (0–100).
    """
    try:
        window = rasterio.windows.from_bounds(
            *hex_geom.bounds,
            transform=dem_transform,
        )
        window = window.round_lengths().round_offsets()

        row_start = max(0, int(window.row_off))
        row_end = min(burn_array.shape[0], int(window.row_off + window.height))
        col_start = max(0, int(window.col_off))
        col_end = min(burn_array.shape[1], int(window.col_off + window.width))

        if row_end <= row_start or col_end <= col_start:
            return 0.0

        sub_array = burn_array[row_start:row_end, col_start:col_end]
        if sub_array.size == 0:
            return 0.0

        # Moyenne de 0/1 -> fraction de pixels couverts
        coverage = float(sub_array.mean()) * 100.0
        return coverage
    except Exception:
        return 0.0


def aggregate_vector_layer(
    hex_gdf: gpd.GeoDataFrame,
    dem_path: str,
    vector_path: Optional[str] = None,
    vector_gdf: Optional[gpd.GeoDataFrame] = None,
    column_name: str = "coverage_pct",
    progress_hook: Optional[Callable[[int, int], None]] = None,
) -> gpd.GeoDataFrame:
    """
    Agrège une couche vectorielle en calculant, pour chaque hexagone, la
    fraction de surface couverte par cette couche.

    Implémentation optimisée :
    - Rasterisation de la couche vectorielle sur la grille du DEM (0/1).
    - Calcul de statistiques zonales sur le raster binaire (moyenne -> % couverture).
    - Traitement en parallèle avec joblib.Parallel et barre de progression tqdm.

    Parameters
    ----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale.
    dem_path : str
        Chemin vers le DEM (utilisé comme référence pour la rasterisation).
    vector_path : Optional[str], default None
        Chemin vers le fichier vectoriel.
    vector_gdf : Optional[gpd.GeoDataFrame], default None
        GeoDataFrame déjà chargé (alternative à vector_path).
    column_name : str, default "coverage_pct"
        Nom de la colonne de sortie dans hex_gdf.

    Returns
    -------
    gpd.GeoDataFrame
        Grille hexagonale avec une nouvelle colonne `column_name` contenant
        la fraction de couverture (0–100).
    """
    if vector_path is None and vector_gdf is None:
        # Pas de couche fournie, initialiser à 0
        hex_gdf = hex_gdf.copy()
        hex_gdf[column_name] = 0.0
        return hex_gdf

    # Lire le DEM pour obtenir shape / transform / CRS
    with rasterio.open(dem_path) as src:
        dem_crs = src.crs
        dem_transform = src.transform
        dem_shape = src.shape

    # Charger la couche vectorielle
    if vector_gdf is not None:
        vectors = vector_gdf.copy()
    else:
        vectors = gpd.read_file(vector_path)

    # Reprojeter vers le CRS du DEM
    vectors = vectors.to_crs(dem_crs)

    if vectors.empty:
        hex_gdf = hex_gdf.copy()
        hex_gdf[column_name] = 0.0
        return hex_gdf

    # Créer un raster binaire pour la couche vectorielle
    print(f"  Rasterizing vector layer for '{column_name}' aggregation...")
    burn_array = rasterize(
        [(geom, 1) for geom in vectors.geometry if geom is not None and not geom.is_empty],
        out_shape=dem_shape,
        transform=dem_transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    )

    # S'assurer que les hexagones sont dans le même CRS
    hex_reprojected = hex_gdf.to_crs(dem_crs)
    geoms = list(hex_reprojected.geometry)
    total_hex = len(geoms)
    print(f"  Processing {total_hex} hexagons in parallel for '{column_name}'...")

    desc = f"  → Aggregating {column_name}"
    with joblib_progress(total_hex, desc=desc, progress_hook=progress_hook):
        results = Parallel(n_jobs=-1)(
            delayed(_vector_coverage_for_hexagon)(geom, burn_array, dem_transform)
            for geom in geoms
        )

    hex_gdf = hex_gdf.copy()
    hex_gdf[column_name] = results
    return hex_gdf


def compute_obstacle_fraction(hex_gdf: gpd.GeoDataFrame,
                             obstacles_path: Optional[str] = None,
                             obstacles_gdf: Optional[gpd.GeoDataFrame] = None) -> gpd.GeoDataFrame:
    """
    Calcule la fraction de chaque hexagone occupée par des obstacles (bâtiments, murs, etc.).
    Version optimisée utilisant spatial join.
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale
    obstacles_path : str, optional
        Chemin vers fichier vectoriel d'obstacles
    obstacles_gdf : gpd.GeoDataFrame, optional
        GeoDataFrame d'obstacles
    
    Returns:
    --------
    gpd.GeoDataFrame avec colonne obstacle_pct ajoutée
    """
    # Pour compatibilité ascendante : si aucun chemin n'est fourni, renvoyer 0
    if obstacles_path is None and obstacles_gdf is None:
        hex_gdf = hex_gdf.copy()
        hex_gdf["obstacle_pct"] = 0.0
        return hex_gdf
    
    # On exige désormais un DEM pour la rasterisation ; cette fonction est
    # principalement utilisée via process_hex_grid qui fournit dem_path.
    raise ValueError(
        "compute_obstacle_fraction is now handled via aggregate_vector_layer "
        "with explicit dem_path; use aggregate_vector_layer or the higher‑level "
        "process_hex_grid which prend déjà en charge cette logique."
    )


def compute_nearest_distance(hex_gdf: gpd.GeoDataFrame,
                             vector_path: str,
                             column_name: str = "dist_to_feature") -> gpd.GeoDataFrame:
    """
    Calcule la distance euclidienne depuis le centre de chaque hexagone
    jusqu'à la géométrie la plus proche dans vector_path.
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale
    vector_path : str
        Chemin vers le fichier vectoriel cible
    column_name : str
        Nom de la colonne de distance à ajouter
        
    Returns:
    --------
    gpd.GeoDataFrame avec la nouvelle colonne de distance (en mètres)
    """
    if not vector_path:
        hex_gdf = hex_gdf.copy()
        hex_gdf[column_name] = np.nan
        return hex_gdf

    # Charger les vecteurs
    vectors = gpd.read_file(vector_path)
    if vectors.empty:
        hex_gdf = hex_gdf.copy()
        hex_gdf[column_name] = np.nan
        return hex_gdf
        
    # S'assurer que tout est dans le même CRS (celui des hexagones)
    if vectors.crs != hex_gdf.crs:
        vectors = vectors.to_crs(hex_gdf.crs)
        
    # Construire l'index spatial (STRtree) pour les vecteurs
    # On utilise les géométries directement
    geoms = list(vectors.geometry)
    tree = STRtree(geoms)
    
    # Préparer les centroïdes des hexagones
    centroids = hex_gdf.geometry.centroid
    
    distances = []
    
    # Pour chaque centroïde, trouver le plus proche voisin dans l'arbre
    # query_nearest retourne l'index de la géométrie la plus proche
    # Note: Shapely 2.0+
    indices = tree.query_nearest(centroids)
    
    # indices est un tableau [2, N] où la première ligne est l'index du point (centroid)
    # et la deuxième ligne est l'index de la géométrie dans 'geoms'
    
    # Cependant, query_nearest peut retourner plusieurs voisins si équidistants.
    # On veut juste la distance.
    
    # Une façon plus simple avec Shapely 2.0 vectorisé :
    # tree.query_nearest(geometry) retourne les indices.
    # Mais pour avoir la distance, il faut calculer distance(point, geom).
    
    # Itération optimisée ou vectorisée si possible.
    # Avec Shapely 2.0, on peut faire:
    nearest_geom_indices = tree.nearest(centroids)
    
    # nearest retourne l'index de la géométrie la plus proche pour chaque input
    for i, centroid in enumerate(centroids):
        nearest_idx = nearest_geom_indices[i]
        nearest_geom = geoms[nearest_idx]
        dist = centroid.distance(nearest_geom)
        distances.append(dist)
        
    hex_gdf = hex_gdf.copy()
    hex_gdf[column_name] = distances
    return hex_gdf


def compute_visibility_index(hex_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Calcule un indice de visibilité heuristique (0-100).
    Basé sur l'altitude relative (z_mean) et le couvert végétal/obstacles.
    
    Formule heuristique :
    Visibilité = (Altitude Normalisée * 0.6) + ((1 - Végétation) * 0.3) + ((1 - Obstacles) * 0.1)
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Doit contenir z_mean, vegetation_pct (optionnel), obstacle_pct (optionnel)
        
    Returns:
    --------
    gpd.GeoDataFrame avec colonne 'visibility_index'
    """
    hex_gdf = hex_gdf.copy()
    
    # 1. Normaliser l'altitude (0-1) sur l'ensemble de la zone
    z_min = hex_gdf['z_mean'].min()
    z_max = hex_gdf['z_mean'].max()
    
    if pd.isna(z_min) or pd.isna(z_max) or (z_max == z_min):
        z_norm = 0.5
    else:
        z_norm = (hex_gdf['z_mean'] - z_min) / (z_max - z_min)
        
    # 2. Facteurs de pénalité (0-1)
    # Végétation : 100% -> 1.0
    veg_factor = hex_gdf.get('vegetation_pct', 0).fillna(0) / 100.0
    obs_factor = hex_gdf.get('obstacle_pct', 0).fillna(0) / 100.0
    
    # 3. Calcul du score
    # Plus on est haut, mieux on voit.
    # Moins il y a de végétation/obstacles, mieux on voit.
    
    score = (z_norm * 0.6) + ((1.0 - veg_factor) * 0.3) + ((1.0 - obs_factor) * 0.1)
    
    # Convertir en 0-100
    hex_gdf['visibility_index'] = np.clip(score * 100.0, 0, 100)
    
    return hex_gdf


def compute_move_cost(hex_gdf: gpd.GeoDataFrame,
                     base_cost: float = 1.0,
                     w_slope: float = 1.0,
                     w_road: float = -0.8,
                     w_obstacle: float = 5.0,
                     w_water: float = 50.0,
                     w_vegetation: float = 1.5,
                     w_forbidden: float = 9999.0) -> gpd.GeoDataFrame:
    """
    Calcule un coût de mouvement composite pour chaque hexagone.
    
    Formule: move_cost = base * (1 + w_slope * slope_factor 
                                  + w_road * road_pct/100 
                                  + w_obstacle * obstacle_pct/100
                                  + w_water * water_pct/100
                                  + w_vegetation * vegetation_pct/100
                                  + w_forbidden * forbidden_pct/100)
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Doit contenir slope_mean, road_pct, obstacle_pct, water_pct, vegetation_pct, forbidden_pct
    base_cost : float
        Coût de base
    w_slope, w_road, w_obstacle, w_water, w_vegetation, w_forbidden : float
        Poids des différents facteurs
    
    Returns:
    --------
    gpd.GeoDataFrame avec colonne move_cost ajoutée
    """
    # Normaliser les facteurs (0..1)
    # Pente: normaliser entre 0 et 45 degrés
    slope_max = 45.0
    slope_factor = np.clip(hex_gdf['slope_mean'].fillna(0) / slope_max, 0, 1)
    
    # Routes: bonus (négatif = réduction du coût)
    road_pct = np.clip(hex_gdf.get('road_pct', 0).fillna(0) / 100.0, 0, 1)
    
    # Obstacles, eau, végétation, zones interdites: pénalités
    obstacle_pct = np.clip(hex_gdf.get('obstacle_pct', 0).fillna(0) / 100.0, 0, 1)
    water_pct = np.clip(hex_gdf.get('water_pct', 0).fillna(0) / 100.0, 0, 1)
    vegetation_pct = np.clip(hex_gdf.get('vegetation_pct', 0).fillna(0) / 100.0, 0, 1)
    forbidden_pct = np.clip(hex_gdf.get('forbidden_pct', 0).fillna(0) / 100.0, 0, 1)
    
    # Calculer le coût
    # Note: w_road est négatif (bonus), les autres sont positifs (pénalités)
    move_cost = base_cost * (
        1.0 + 
        w_slope * slope_factor + 
        w_road * road_pct + 
        w_obstacle * obstacle_pct +
        w_water * water_pct +
        w_vegetation * vegetation_pct +
        w_forbidden * forbidden_pct
    )
    
    # S'assurer que le coût est positif
    move_cost = np.maximum(move_cost, 0.1)
    
    hex_gdf['move_cost'] = move_cost
    return hex_gdf


def compute_los(hex_center_a: Point,
               hex_center_b: Point,
               dem_path: str,
               observer_height: float = 1.7,
               target_height: float = 1.7,
               sample_distance: float = 5.0,
               source_crs: str = 'EPSG:4326') -> Tuple[bool, float]:
    """
    Calcule la ligne de vue (LOS) entre deux centres d'hexagones.
    
    Parameters:
    -----------
    hex_center_a : Point
        Centre de l'hexagone observateur
    hex_center_b : Point
        Centre de l'hexagone cible
    dem_path : str
        Chemin vers le DEM
    observer_height : float
        Hauteur de l'observateur en mètres
    target_height : float
        Hauteur de la cible en mètres
    sample_distance : float
        Distance d'échantillonnage le long de la ligne (mètres)
    source_crs : str
        CRS des points d'entrée (par défaut EPSG:4326)
    
    Returns:
    --------
    Tuple (is_visible: bool, min_clearance: float)
        min_clearance est la distance minimale entre la ligne de vue et le terrain
    """
    with rasterio.open(dem_path) as src:
        # Reprojeter les points vers le CRS du DEM
        transformer = pyproj.Transformer.from_crs(
            source_crs,
            src.crs,
            always_xy=True
        )
        
        ax, ay = transformer.transform(hex_center_a.x, hex_center_a.y)
        bx, by = transformer.transform(hex_center_b.x, hex_center_b.y)
        
        # Distance totale
        total_distance = np.sqrt((bx - ax)**2 + (by - ay)**2)
        
        if np.isnan(total_distance):
            return False, 0.0

        # Nombre de points d'échantillonnage
        n_samples = int(total_distance / sample_distance) + 1
        
        # Coordonnées des points d'échantillonnage
        x_samples = np.linspace(ax, bx, n_samples)
        y_samples = np.linspace(ay, by, n_samples)
        
        # Altitudes du terrain aux points d'échantillonnage
        terrain_heights = []
        for x, y in zip(x_samples, y_samples):
            # Échantillonner le DEM à ce point
            row, col = rasterio.transform.rowcol(src.transform, x, y)
            if 0 <= row < src.height and 0 <= col < src.width:
                terrain_heights.append(src.read(1)[row, col])
            else:
                terrain_heights.append(np.nan)
        
        terrain_heights = np.array(terrain_heights)
        
        # Altitude de l'observateur et de la cible
        obs_alt = terrain_heights[0] + observer_height
        tgt_alt = terrain_heights[-1] + target_height
        
        # Calculer l'angle de la ligne de vue
        angle_to_target = np.arctan2(tgt_alt - obs_alt, total_distance)
        
        # Vérifier si des points intermédiaires bloquent la vue
        is_visible = True
        min_clearance = float('inf')
        
        for i in range(1, n_samples - 1):
            distance_to_point = (i / (n_samples - 1)) * total_distance
            expected_height = obs_alt + distance_to_point * np.tan(angle_to_target)
            actual_height = terrain_heights[i]
            
            if not np.isnan(actual_height):
                clearance = expected_height - actual_height
                min_clearance = min(min_clearance, clearance)
                
                if actual_height > expected_height:
                    is_visible = False
        
        if np.isinf(min_clearance):
            min_clearance = 0.0
    
    return is_visible, min_clearance


def build_movement_graph(hex_gdf: gpd.GeoDataFrame,
                        hex_size: float) -> nx.Graph:
    """
    Construit un graphe NetworkX où les nœuds sont les centres d'hex
    et les arcs relient les hexagones voisins (6 voisins).
    
    Optimisé avec spatial index (sindex) pour éviter la complexité O(N^2).
    
    Parameters:
    -----------
    hex_gdf : gpd.GeoDataFrame
        Grille hexagonale avec colonne move_cost
    hex_size : float
        Taille des hexagones (distance entre centres)
    
    Returns:
    --------
    nx.Graph avec attributs:
        - nœuds: hex_id, geometry (Point), move_cost
        - arcs: weight (coût de mouvement)
    """
    G = nx.Graph()
    
    # 1. Ajouter les nœuds
    # On itère une seule fois pour créer tous les nœuds
    for idx, row in hex_gdf.iterrows():
        center = row.geometry.centroid
        move_cost = row.get('move_cost', 1.0)
        
        G.add_node(
            row['hex_id'],
            geometry=center,
            move_cost=move_cost,
            x=center.x,
            y=center.y
        )
    
    # 2. Ajouter les arcs entre voisins
    # Utiliser l'index spatial pour trouver les voisins efficacement
    print("  Building spatial index for graph generation...")
    sindex = hex_gdf.sindex
    
    # Facteur de tolérance pour "touches" (les polygones peuvent avoir de micro-gaps)
    # On utilise une petite buffer ou simplement 'touches' si la topologie est parfaite.
    # Avec des hexagones générés mathématiquement, 'touches' devrait fonctionner, 
    # mais 'intersects' avec un buffer très léger est plus robuste.
    # Ici, on va utiliser la méthode des centroïdes + distance comme avant, 
    # mais accélérée par sindex.
    
    # Rayon de recherche = hex_size * 1.1 (un peu plus que la distance entre centres)
    search_radius = hex_size * 1.1
    
    print("  Connecting neighbors...")
    
    # Pour chaque hexagone, on cherche les voisins potentiels dans le rayon
    # On peut itérer sur les géométries
    
    # Optimisation vectorisée possible, mais restons lisibles et robustes pour l'instant.
    # On utilise query_bulk si disponible (GeoPandas récent) ou boucle.
    
    # Créons des points centroïdes pour la recherche
    centroids = hex_gdf.geometry.centroid
    
    # Pour chaque centroïde, trouver les autres centroïdes dans le rayon search_radius
    # buffer(search_radius) sur les points -> cercles
    # query sur sindex
    
    # Approche plus directe : pour chaque polygone, quels sont les voisins qui le touchent ?
    # C'est le plus fiable pour une grille.
    
    # Utilisons 'touches' via sindex
    # Note: sindex.query(geometry, predicate='touches')
    
    # Pour éviter de recalculer, on itère sur les index
    for idx, geom in tqdm(enumerate(hex_gdf.geometry), total=len(hex_gdf), desc="  → Graph edges"):
        hex_id = hex_gdf.iloc[idx]['hex_id']
        
        # Trouver les candidats qui touchent cette géométrie
        # Note: 'touches' est strict. Si micro-gap, ça rate.
        # Alternative: buffer très fin.
        candidate_idxs = sindex.query(geom.buffer(hex_size * 0.1), predicate='intersects')
        
        for cand_idx in candidate_idxs:
            if cand_idx == idx:
                continue
                
            neighbor_id = hex_gdf.iloc[cand_idx]['hex_id']
            
            # Éviter les doublons (graphe non orienté)
            if G.has_edge(hex_id, neighbor_id):
                continue
                
            # Vérifier la distance réelle entre centres pour être sûr (cas des coins)
            # Distance attendue ~ hex_size
            dist = centroids.iloc[idx].distance(centroids.iloc[cand_idx])
            
            if dist < hex_size * 1.2: # Tolérance
                # Ajouter l'arc
                cost_a = G.nodes[hex_id]['move_cost']
                cost_b = G.nodes[neighbor_id]['move_cost']
                
                # Poids = distance * coût moyen
                # Distance réelle 'dist' ou théorique 'hex_size' ? 
                # Utilisons la distance réelle pour précision
                edge_weight = (cost_a + cost_b) / 2.0 * dist
                
                G.add_edge(hex_id, neighbor_id, weight=edge_weight)
    
    return G


def process_hex_grid(dem_path: str,
                    hex_size: float,
                    output_path: str,
                    roads_path: Optional[str] = None,
                    obstacles_path: Optional[str] = None,
                    water_path: Optional[str] = None,
                    vegetation_path: Optional[str] = None,
                    forbidden_path: Optional[str] = None,
                    base_cost: float = 1.0,
                    w_slope: float = 1.0,
                    w_road: float = -0.8,
                    w_obstacle: float = 5.0,
                    w_water: float = 50.0,
                    w_vegetation: float = 1.5,
                    w_forbidden: float = 9999.0,
                    build_graph: bool = True,
                    progress_callback: Optional[Callable[[str, int, int], None]] = None
                    ) -> Tuple[gpd.GeoDataFrame, Optional[nx.Graph]]:
    """
    Pipeline complet: génère la grille hex, agrège toutes les données,
    calcule les attributs et construit le graphe.
    
    Parameters:
    -----------
    dem_path : str
        Chemin vers le DEM
    hex_size : float
        Taille des hexagones en mètres
    output_path : str
        Chemin de sortie pour le GeoPackage
    roads_path : str, optional
        Chemin vers couche vectorielle de routes
    obstacles_path : str, optional
        Chemin vers couche vectorielle d'obstacles
    base_cost : float
        Coût de mouvement de base
    
    Returns:
    --------
    Tuple (hex_gdf, movement_graph)
    """
    print("Étape 1: Lecture du DEM et génération de la grille hexagonale...")
    with rasterio.open(dem_path) as src:
        bounds = src.bounds
        crs = src.crs
    
    hex_gdf = generate_hexagonal_grid(bounds, hex_size, crs)
    num_hex = len(hex_gdf)
    print(f"  → {num_hex} hexagones générés")
    
    # Avertir si le nombre est très grand
    if num_hex > 1000000:
        print(f"  ⚠ Warning: Large number of hexagons ({num_hex:,}).")
        print(f"    Processing may take a long time. Consider increasing hex_size.")
        print(f"    Using parallel processing to speed up...")
    
    print("Étape 2: Agrégation du DEM et calcul de la pente (parallèle)...")
    terrain_hook = (lambda completed, total: progress_callback("DEM & slope", completed, total)) if progress_callback else None
    hex_gdf = aggregate_terrain_attributes(hex_gdf, dem_path, progress_hook=terrain_hook)
    print("  → Attributs DEM (z_mean, z_min, z_max, z_std) et pentes (slope_mean, slope_max) calculés")
    
    if roads_path:
        print("Étape 4: Calcul de la fraction de routes...")
        road_hook = (lambda completed, total: progress_callback("road_pct", completed, total)) if progress_callback else None
        hex_gdf = compute_road_fraction(hex_gdf, roads_path=roads_path, dem_path=dem_path, progress_hook=road_hook)
        print("  → Fraction de routes calculée (road_pct)")
    else:
        hex_gdf['road_pct'] = 0.0
        
    # Calculer la distance aux routes (si routes présentes)
    if roads_path:
        print("Étape 4b: Calcul de la distance aux routes...")
        hex_gdf = compute_nearest_distance(hex_gdf, roads_path, column_name="dist_to_road")
        print("  → Distance aux routes calculée (dist_to_road)")
    else:
        hex_gdf["dist_to_road"] = np.nan
    
    # Calculer les fractions pour chaque type
    if obstacles_path:
        print("Étape 5a: Calcul de la fraction d'obstacles (rasterisation)...")
        obstacle_hook = (lambda completed, total: progress_callback("obstacle_pct", completed, total)) if progress_callback else None
        hex_gdf = aggregate_vector_layer(
            hex_gdf,
            dem_path=dem_path,
            vector_path=obstacles_path,
            vector_gdf=None,
            column_name="obstacle_pct",
            progress_hook=obstacle_hook,
        )
        print("  → Fraction d'obstacles calculée (obstacle_pct)")
    else:
        hex_gdf["obstacle_pct"] = 0.0
    
    if water_path:
        print("Étape 5b: Calcul de la fraction d'eau (rasterisation)...")
        water_hook = (lambda completed, total: progress_callback("water_pct", completed, total)) if progress_callback else None
        hex_gdf = aggregate_vector_layer(
            hex_gdf,
            dem_path=dem_path,
            vector_path=water_path,
            vector_gdf=None,
            column_name="water_pct",
            progress_hook=water_hook,
        )
        print("  → Fraction d'eau calculée (water_pct)")
    else:
        hex_gdf["water_pct"] = 0.0
    
    if vegetation_path:
        print("Étape 5c: Calcul de la fraction de végétation (rasterisation)...")
        vegetation_hook = (lambda completed, total: progress_callback("vegetation_pct", completed, total)) if progress_callback else None
        hex_gdf = aggregate_vector_layer(
            hex_gdf,
            dem_path=dem_path,
            vector_path=vegetation_path,
            vector_gdf=None,
            column_name="vegetation_pct",
            progress_hook=vegetation_hook,
        )
        print("  → Fraction de végétation calculée (vegetation_pct)")
    else:
        hex_gdf["vegetation_pct"] = 0.0
    
    if forbidden_path:
        print("Étape 5d: Calcul de la fraction de zones interdites (rasterisation)...")
        forbidden_hook = (lambda completed, total: progress_callback("forbidden_pct", completed, total)) if progress_callback else None
        hex_gdf = aggregate_vector_layer(
            hex_gdf,
            dem_path=dem_path,
            vector_path=forbidden_path,
            vector_gdf=None,
            column_name="forbidden_pct",
            progress_hook=forbidden_hook,
        )
        print("  → Fraction de zones interdites calculée (forbidden_pct)")
    else:
        hex_gdf["forbidden_pct"] = 0.0

    print("Étape 5e: Calcul de l'indice de visibilité...")
    hex_gdf = compute_visibility_index(hex_gdf)
    print("  → Indice de visibilité calculé (visibility_index)")
    
    print("Étape 6: Calcul du coût de mouvement...")
    hex_gdf = compute_move_cost(
        hex_gdf,
        base_cost=base_cost,
        w_slope=w_slope,
        w_road=w_road,
        w_obstacle=w_obstacle,
        w_water=w_water,
        w_vegetation=w_vegetation,
        w_forbidden=w_forbidden,
    )
    print("  → Coût de mouvement calculé (move_cost)")
    
    # Étape 7: construction optionnelle du graphe
    if build_graph:
        print("Étape 7: Construction du graphe de mouvement...")
        movement_graph = build_movement_graph(hex_gdf, hex_size)
        print(
            f"  → Graphe construit: {movement_graph.number_of_nodes()} nœuds, "
            f"{movement_graph.number_of_edges()} arcs"
        )
    else:
        print("Étape 7: Construction du graphe de mouvement (désactivée)...")
        movement_graph = None
        print("  → Construction du graphe ignorée (skipped)")
    
    print(f"Étape 8: Export vers {output_path}...")
    # S'assurer que les données sont triées avant l'export
    if 'hex_id' in hex_gdf.columns:
        hex_gdf = hex_gdf.sort_values('hex_id').reset_index(drop=True)
    
    if output_path.endswith('.gpkg'):
        hex_gdf.to_file(output_path, driver='GPKG', layer='hex_grid')
    else:
        hex_gdf.to_file(output_path, driver='ESRI Shapefile')
    print("  → Export terminé")
    
    return hex_gdf, movement_graph


if __name__ == "__main__":
    # Exemple d'utilisation
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python hex_aggregator.py <dem_path> <hex_size> <output_path> [roads_path] [obstacles_path]")
        print("\nExemple:")
        print("  python hex_aggregator.py dem.tif 100 output.gpkg roads.shp obstacles.shp")
        sys.exit(1)
    
    dem_path = sys.argv[1]
    hex_size = float(sys.argv[2])
    output_path = sys.argv[3]
    roads_path = sys.argv[4] if len(sys.argv) > 4 else None
    obstacles_path = sys.argv[5] if len(sys.argv) > 5 else None
    
    hex_gdf, graph = process_hex_grid(
        dem_path=dem_path,
        hex_size=hex_size,
        output_path=output_path,
        roads_path=roads_path,
        obstacles_path=obstacles_path
    )
    
    print("\n✓ Traitement terminé avec succès!")
    print(f"  Grille: {len(hex_gdf)} hexagones")
    if graph is not None:
        print(f"  Graphe: {graph.number_of_nodes()} nœuds, {graph.number_of_edges()} arcs")
    else:
        print("  Graphe: Ignoré (non construit)")

