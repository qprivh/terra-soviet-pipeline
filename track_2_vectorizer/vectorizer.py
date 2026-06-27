#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
🎨 Track 2: Computer Vision geological map vectorizer.
Isolates geological features from 2.jpg via HSV thresholding, transforms pixel paths
to WGS84 coordinates using georeference transforms, and saves contours_balkhash.geojson.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import orient
import rasterio
from rasterio.transform import Affine

# Configure logging
log_file = Path("pipeline.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s',
    handlers=[
        logging.FileHandler(str(log_file), mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("Track2Vectorizer")


class MapVectorizer:
    """Class to extract vector polygons from historical geological raster map sheets."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.output_dir = Path(__file__).parent / "output_vectors"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def find_2_jpg(self) -> Tuple[Path, Optional[Path]]:
        """Dynamically locates 2.jpg and its accompanying World File 2.jgw."""
        possible_paths = [
            self.workspace_root / "графические_приложения" / "п-1" / "2.jpg",
            self.workspace_root / "Track 2 и 3" / "графические_приложения" / "п-1" / "2.jpg",
            self.workspace_root.parent / "графические_приложения" / "п-1" / "2.jpg",
            self.workspace_root.parent / "Track 2 и 3" / "графические_приложения" / "п-1" / "2.jpg"
        ]
        for p in possible_paths:
            if p.exists():
                jgw = p.with_suffix(".jgw")
                return p, (jgw if jgw.exists() else None)
                
        logger.error("Критическая ошибка: файл 2.jpg не найден в каталогах пакетов!")
        sys.exit(1)

    @staticmethod
    def read_world_file(jgw_path: Path) -> Affine:
        """Parses World File parameters to construct a rasterio Affine transform."""
        logger.info(f"Загрузка ГИС-привязки из World File: {jgw_path.name}")
        with open(jgw_path, "r") as f:
            lines = [float(line.strip()) for line in f if line.strip()]
        
        # A, D, B, E, C, F
        # World file translation values represent the pixel centers.
        # We offset back to top-left corners for rasterio Affine.
        a, d, b, e, c, f = lines
        transform = Affine(a, b, c - a / 2.0, d, e, f - e / 2.0)
        return transform

    def segment_geology(self, hsv_img: np.ndarray) -> Dict[str, np.ndarray]:
        """Runs HSV color segmentation for pink, green, and yellow geological formations."""
        # Tuned HSV ranges for aged geological paper maps
        color_ranges = {
            "pink_granite": [
                ((0, 40, 100), (15, 255, 255)),
                ((160, 40, 100), (180, 255, 255))
            ],
            "green_geosynclinal": [
                ((35, 40, 60), (85, 255, 255))
            ],
            "yellow_caledonian": [
                ((18, 50, 120), (32, 255, 255))
            ]
        }

        masks = {}
        for name, bounds in color_ranges.items():
            mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
            for lower, upper in bounds:
                m = cv2.inRange(hsv_img, np.array(lower), np.array(upper))
                mask = cv2.bitwise_or(mask, m)
                
            # Morphological clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            masks[name] = mask
            
        return masks

    def vectorize_mask(self, mask: np.ndarray, transform: Affine, min_area: int = 1500) -> List[Polygon]:
        """Converts binary contours to georeferenced Shapely Polygons."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
                
            # Simplify contour vertices
            perimeter = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.001 * perimeter, True)
            
            if len(approx) < 3:
                continue
                
            pts = approx.reshape(-1, 2)
            geo_pts = []
            for px_x, px_y in pts:
                lon, lat = transform * (px_x, px_y)
                geo_pts.append((lon, lat))
                
            # Close polygon loop
            geo_pts.append(geo_pts[0])
            
            try:
                poly = Polygon(geo_pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                    
                if isinstance(poly, Polygon) and not poly.is_empty:
                    polygons.append(orient(poly, sign=1.0))
                elif isinstance(poly, MultiPolygon):
                    for sub_p in poly.geoms:
                        if not sub_p.is_empty:
                            polygons.append(orient(sub_p, sign=1.0))
            except Exception as e:
                logger.error(f"Ошибка геометрии полигона: {e}")
                
        return polygons

    def run(self):
        logger.info("=== Запуск оцифровки пластов (Track 2) ===")
        
        # 1. Locate 2.jpg and its World File
        img_path, jgw_path = self.find_2_jpg()
        
        # 2. Get Affine Transform
        if jgw_path:
            transform = self.read_world_file(jgw_path)
        else:
            # Fallback to default mathematical calculation if track 3 hasn't run
            logger.warning("World File не найден! Применение математического гео-расчета по умолчанию...")
            # Corners shifted to 47°-49° N to avoid Lake Balkhash
            # Coordinates transformed from EPSG:4284 to EPSG:4326 (WGS84)
            # Row 0 starts at top, column 0 at left
            import pyproj
            from pyproj import Transformer
            from rasterio.control import GroundControlPoint
            from rasterio.transform import from_gcps
            
            transformer = Transformer.from_crs('epsg:4284', 'epsg:4326', always_xy=True)
            wgs_tl = transformer.transform(72.0, 49.0)
            wgs_tr = transformer.transform(75.0, 49.0)
            wgs_bl = transformer.transform(72.0, 47.0)
            wgs_br = transformer.transform(75.0, 47.0)
            
            gcps = [
                GroundControlPoint(row=1083, col=352, x=wgs_tl[0], y=wgs_tl[1]),
                GroundControlPoint(row=1081, col=8391, x=wgs_tr[0], y=wgs_tr[1]),
                GroundControlPoint(row=8169, col=367, x=wgs_bl[0], y=wgs_bl[1]),
                GroundControlPoint(row=8169, col=8424, x=wgs_br[0], y=wgs_br[1])
            ]
            transform = from_gcps(gcps)

        # 3. Load Image
        logger.info(f"Загрузка карты {img_path.name} в память...")
        img = cv2.imread(str(img_path))
        if img is None:
            logger.error(f"Не удалось загрузить растр: {img_path}")
            return
            
        h, w = img.shape[:2]
        
        # 4. Color Segmentation
        logger.info("Перевод изображения в HSV и создание цветовых масок...")
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        masks = self.segment_geology(hsv)
        
        # 5. Vectorize & Project
        logger.info("Извлечение геометрий контуров и привязка...")
        features = []
        descriptions = {
            "pink_granite": "Розовые гранитные интрузии (granite intrusions)",
            "green_geosynclinal": "Зеленые геосинклинальные зоны (geosynclinal zones)",
            "yellow_caledonian": "Желтые каледонские формации (Caledonian formations)"
        }
        
        for name, mask in masks.items():
            polys = self.vectorize_mask(mask, transform, min_area=50)
            logger.info(f"  Класс {name}: векторизовано {len(polys)} полигонов.")
            for poly in polys:
                features.append({
                    "geometry": poly,
                    "class": name,
                    "description": descriptions[name]
                })
                
        # 6. Save GeoJSON
        if not features:
            logger.error("Критическая ошибка: полигоны не обнаружены!")
            return
            
        gdf = gpd.GeoDataFrame(features, crs="EPSG:4326")
        out_file = self.output_dir / "contours_balkhash.geojson"
        try:
            gdf.to_file(str(out_file), driver="GeoJSON")
            logger.info(f"======================================================")
            logger.info(f"✅ Векторизованный GeoJSON сохранен: {out_file.resolve()}")
            logger.info(f"Общее количество полигонов: {len(gdf)}")
            logger.info(f"Файл готов к загрузке на geojson.io")
            logger.info(f"======================================================")
        except Exception as e:
            logger.error(f"Ошибка при сохранении GeoJSON: {e}", exc_info=True)


if __name__ == "__main__":
    workspace_root = Path(__file__).parent.parent
    vectorizer = MapVectorizer(workspace_root)
    vectorizer.run()
