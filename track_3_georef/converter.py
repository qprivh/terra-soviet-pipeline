#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
🌍 Track 3: Georeferencing, Nomenclature Decoding & GeoTIFF Converter
Decodes Soviet sheet nomenclatures to geographical coordinates (WGS84),
generates World Files and projects rasters to georeferenced GeoTIFFs.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np
import pyproj
from pyproj import Transformer
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import from_gcps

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
logger = logging.getLogger("Track3Georef")


class SovietNomenclatureConverter:
    """
    Decodes Soviet topographic map sheet nomenclature system.
    Transforms coordinates from Pulkovo 1942 (EPSG:4284) to WGS84 (EPSG:4326).
    """

    ROMAN_VALS = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10,
        'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14, 'XV': 15, 'XVI': 16, 'XVII': 17, 'XVIII': 18,
        'XIX': 19, 'XX': 20, 'XXI': 21, 'XXII': 22, 'XXIII': 23, 'XXIV': 24, 'XXV': 25, 'XXVI': 26,
        'XXVII': 27, 'XXVIII': 28, 'XXIX': 29, 'XXX': 30, 'XXXI': 31, 'XXXII': 32, 'XXXIII': 33,
        'XXXIV': 34, 'XXXV': 35, 'XXXVI': 36
    }

    CYRILLIC_QUADRANTS = {
        'А': 'A', 'Б': 'B', 'В': 'C', 'Г': 'D',
        'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D'
    }

    @classmethod
    def parse_roman(cls, roman: str) -> int:
        """Converts Roman numeral to decimal integer."""
        roman = roman.upper().strip()
        return cls.ROMAN_VALS.get(roman, 1)

    @classmethod
    def decode_millionth(cls, nom_millionth: str) -> Tuple[float, float, float, float]:
        """Decodes 1:1,000,000 sheet boundaries (e.g. M-42)."""
        match = re.match(r'^([A-V])[-_]?(\d{1,2})$', nom_millionth.upper().strip())
        if not match:
            raise ValueError(f"Неподдерживаемый миллионный лист: {nom_millionth}")
        row_letter, col_str = match.groups()
        row_idx = ord(row_letter) - ord('A') + 1
        col_num = int(col_str)

        min_lat = (row_idx - 1) * 4.0
        max_lat = row_idx * 4.0
        min_lon = (col_num - 31) * 6.0
        max_lon = min_lon + 6.0
        return min_lon, max_lon, min_lat, max_lat

    @classmethod
    def decode_sheet(cls, nom: str) -> Dict[str, float]:
        """Decodes any standard Soviet sheet index into coordinate bounds."""
        nom = nom.upper().strip().replace(' ', '')

        # 1:100 000 (e.g. M-42-144)
        m_100k = re.match(r'^([A-V])[-_]?(\d{1,2})[-_]?(\d{1,3})$', nom)
        if m_100k:
            r, c, sheet_num_str = m_100k.groups()
            sheet_num = int(sheet_num_str)
            p_min_lon, p_max_lon, p_min_lat, p_max_lat = cls.decode_millionth(f"{r}-{c}")
            idx = sheet_num - 1
            row, col = idx // 12, idx % 12
            max_lat = p_max_lat - row * (20.0 / 60.0)
            min_lat = max_lat - (20.0 / 60.0)
            min_lon = p_min_lon + col * 0.5
            max_lon = min_lon + 0.5
            return {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}

        # 1:200 000 (e.g. M-42-XII, M-43-XXXI)
        m_200k = re.match(r'^([A-V])[-_]?(\d{1,2})[-_]?([IVXLCDM]{1,10})$', nom)
        if m_200k:
            r, c, roman = m_200k.groups()
            sheet_num = cls.parse_roman(roman)
            p_min_lon, p_max_lon, p_min_lat, p_max_lat = cls.decode_millionth(f"{r}-{c}")
            idx = sheet_num - 1
            row, col = idx // 6, idx % 6
            max_lat = p_max_lat - row * (40.0 / 60.0)
            min_lat = max_lat - (40.0 / 60.0)
            min_lon = p_min_lon + col * 1.0
            max_lon = min_lon + 1.0
            return {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}

        # 1:500 000 (e.g. L-43-А)
        m_500k = re.match(r'^([A-V])[-_]?(\d{1,2})[-_]?([А-ГA-D])$', nom)
        if m_500k:
            r, c, quad_let = m_500k.groups()
            quad_code = cls.CYRILLIC_QUADRANTS.get(quad_let)
            p_min_lon, p_max_lon, p_min_lat, p_max_lat = cls.decode_millionth(f"{r}-{c}")
            if quad_code == 'A':
                min_lat, max_lat = p_min_lat + 2.0, p_max_lat
                min_lon, max_lon = p_min_lon, p_min_lon + 3.0
            elif quad_code == 'B':
                min_lat, max_lat = p_min_lat + 2.0, p_max_lat
                min_lon, max_lon = p_min_lon + 3.0, p_max_lon
            elif quad_code == 'C':
                min_lat, max_lat = p_min_lat, p_min_lat + 2.0
                min_lon, max_lon = p_min_lon, p_min_lon + 3.0
            elif quad_code == 'D':
                min_lat, max_lat = p_min_lat, p_min_lat + 2.0
                min_lon, max_lon = p_min_lon + 3.0, p_max_lon
            return {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}

        # 1:1 000 000 (e.g. M-42)
        m_1m = re.match(r'^([A-V])[-_]?(\d{1,2})$', nom)
        if m_1m:
            min_lon, max_lon, min_lat, max_lat = cls.decode_millionth(nom)
            return {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}

        raise ValueError(f"Неизвестный тип номенклатуры: {nom}")


class Georeferencer:
    """GI S utility to compute affine transforms and generate GeoTIFF / World Files."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.output_dir = Path(__file__).parent / "output_geotiff"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = Path(__file__).parent.parent / "track_1_nlp" / "output_metadata" / "metadata.json"
        
    def find_package_dirs(self) -> List[Tuple[str, Path]]:
        """Locates graphics packages folder."""
        packages = []
        possible_roots = [
            self.workspace_root / "графические_приложения",
            self.workspace_root / "Track 2 и 3" / "графические_приложения",
            self.workspace_root.parent / "графические_приложения",
            self.workspace_root.parent / "Track 2 и 3" / "графические_приложения"
        ]
        for root in possible_roots:
            if root.exists():
                for p in ["п-1", "п-2"]:
                    p_dir = root / p
                    if p_dir.exists():
                        packages.append((p, p_dir))
                if packages:
                    break
        return packages

    @staticmethod
    def get_wgs84_corners(corners_4284: Dict[str, float]) -> Dict[str, Tuple[float, float]]:
        """Transforms corner bounds from EPSG:4284 to EPSG:4326 (WGS84)."""
        transformer = Transformer.from_crs('epsg:4284', 'epsg:4326', always_xy=True)
        wgs_tl = transformer.transform(corners_4284["min_lon"], corners_4284["max_lat"])
        wgs_tr = transformer.transform(corners_4284["max_lon"], corners_4284["max_lat"])
        wgs_bl = transformer.transform(corners_4284["min_lon"], corners_4284["min_lat"])
        wgs_br = transformer.transform(corners_4284["max_lon"], corners_4284["min_lat"])
        
        return {
            "TL": wgs_tl,
            "TR": wgs_tr,
            "BL": wgs_bl,
            "BR": wgs_br
        }

    def georeference_raster(self, img_path: Path, corners_wgs84: Dict[str, Tuple[float, float]]) -> Tuple[rasterio.transform.Affine, Path]:
        """Computes transformation matrix and writes georeferenced GeoTIFF and World File."""
        img = cv2.imread(str(img_path))
        if img is None:
            raise IOError(f"Не удалось открыть растр: {img_path}")
        h, w, c = img.shape

        # Build rasterio GCPs
        # row=Y, col=X. Row is 0 at top, col is 0 at left
        gcps = [
            GroundControlPoint(row=0, col=0, x=corners_wgs84["TL"][0], y=corners_wgs84["TL"][1]),
            GroundControlPoint(row=0, col=w, x=corners_wgs84["TR"][0], y=corners_wgs84["TR"][1]),
            GroundControlPoint(row=h, col=0, x=corners_wgs84["BL"][0], y=corners_wgs84["BL"][1]),
            GroundControlPoint(row=h, col=w, x=corners_wgs84["BR"][0], y=corners_wgs84["BR"][1])
        ]
        transform = from_gcps(gcps)

        # 1. Save World File (.jgw) next to the original raster
        world_file = img_path.with_suffix(".jgw")
        with open(world_file, "w") as wf:
            wf.write(f"{transform.a:.12f}\n")
            wf.write(f"{transform.d:.12f}\n")
            wf.write(f"{transform.b:.12f}\n")
            wf.write(f"{transform.e:.12f}\n")
            wf.write(f"{transform.c + transform.a/2.0:.12f}\n")
            wf.write(f"{transform.f + transform.e/2.0:.12f}\n")

        # 2. Write GeoTIFF
        tiff_filename = f"{img_path.parent.name}_{img_path.stem}.tif"
        tiff_path = self.output_dir / tiff_filename
        
        # Prepare raster data (CHW, RGB)
        # cv2 reads as BGR, convert to RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1)

        with rasterio.open(
            str(tiff_path),
            'w',
            driver='GTiff',
            height=h,
            width=w,
            count=c,
            dtype=rasterio.ubyte,
            crs='EPSG:4326',
            transform=transform
        ) as dst:
            dst.write(chw)

        return transform, tiff_path

    def run(self):
        logger.info("=== Запуск конвертера геопривязки (Track 3) ===")
        
        # Check if metadata exists from Track 1
        metadata = {}
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                logger.info("Успешно загружены метаданные оцифровки реестра из Track 1.")
            except Exception as e:
                logger.error(f"Не удалось загрузить файл метаданных: {e}")
        else:
            logger.warning("Реестр метаданных metadata.json не найден. Применяются значения по умолчанию.")

        packages = self.find_package_dirs()
        if not packages:
            logger.error("Критическая ошибка: директории графических приложений не найдены!")
            return

        features = []
        for pkg_name, pkg_dir in packages:
            logger.info(f"Пакет {pkg_name}: привязка чертежей в {pkg_dir}")
            
            # Fetch nomenclature
            base_nom = "M-43-XXXI" if pkg_name == "п-1" else "M-42-XVIII"
            if pkg_name in metadata and "base_nomenclature" in metadata[pkg_name]:
                base_nom = metadata[pkg_name]["base_nomenclature"]
                
            logger.info(f"Декодирование базовой номенклатуры {base_nom}...")
            try:
                corners_4284 = SovietNomenclatureConverter.decode_sheet(base_nom)
                corners_wgs84 = self.get_wgs84_corners(corners_4284)
            except Exception as e:
                logger.error(f"Ошибка при декодировании {base_nom}: {e}", exc_info=True)
                continue

            for img_path in pkg_dir.glob("*.jpg"):
                # Skip registry files
                if img_path.stem in ["41", "42", "43"]:
                    continue
                
                try:
                    dwg_num = int(img_path.stem)
                except ValueError:
                    continue

                # Specific regional map boundaries for п-1/2.jpg (shifted to clear Lake Balkhash)
                active_corners = corners_wgs84.copy()
                if pkg_name == "п-1" and dwg_num == 2:
                    custom_corners = {
                        "min_lon": 72.0, "max_lon": 75.0,
                        "min_lat": 47.0, "max_lat": 49.0
                    }
                    active_corners = self.get_wgs84_corners(custom_corners)
                    logger.info("  Специальная региональная привязка для 2.jpg (северо-западное Прибалхашье).")

                # Build polygon coordinates for WGS84 catalog bounding box
                # TL -> TR -> BR -> BL -> TL
                poly_coords = [
                    [active_corners["TL"][0], active_corners["TL"][1]],
                    [active_corners["TR"][0], active_corners["TR"][1]],
                    [active_corners["BR"][0], active_corners["BR"][1]],
                    [active_corners["BL"][0], active_corners["BL"][1]],
                    [active_corners["TL"][0], active_corners["TL"][1]]
                ]

                try:
                    transform, tiff_path = self.georeference_raster(img_path, active_corners)
                    logger.info(f"  Чертеж {img_path.name} -> GeoTIFF ({tiff_path.name}) и World File успешно созданы.")
                    
                    # Read metadata from Track 1 if available
                    meta = metadata.get(pkg_name, {}).get("drawings", {}).get(str(dwg_num), {})
                    title = meta.get("title", f"Чертеж №{dwg_num}")
                    scale = meta.get("scale", "1:10000" if pkg_name == "п-1" else "1:25000")
                    
                    features.append({
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [poly_coords]
                        },
                        "properties": {
                            "filename": img_path.name,
                            "package": pkg_name,
                            "nomenclature": base_nom,
                            "title": title,
                            "scale": scale
                        }
                    })
                except Exception as e:
                    logger.error(f"  Ошибка геокодирования {img_path.name}: {e}", exc_info=True)

        # Export unified spatial catalog
        catalog_path = self.output_dir.parent / "catalog_georef.geojson"
        catalog_data = {
            "type": "FeatureCollection",
            "features": features
        }
        try:
            with open(catalog_path, "w", encoding="utf-8") as f:
                json.dump(catalog_data, f, ensure_ascii=False, indent=4)
            logger.info(f"✅ Единый каталог пространственной привязки сохранен в: {catalog_path.resolve()}")
        except Exception as e:
            logger.error(f"Ошибка сохранения каталога привязок: {e}")

        logger.info("✅ Обработка привязок и генерация GeoTIFF завершены!")


if __name__ == "__main__":
    workspace_root = Path(__file__).parent.parent
    referencer = Georeferencer(workspace_root)
    referencer.run()
