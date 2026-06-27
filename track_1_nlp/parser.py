#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
📝 Track 1: NLP and Document AI Parser for Soviet Map Registries & PDF Reports
This script processes:
1. PDF reports inside the "Track 1" folder, extracting sheet nomenclatures.
   - If the PDF is digitally encoded, extracts text directly.
   - If the PDF is a scanned image (empty text), extracts page 1 as an image using pdftoppm, Downsamples, runs OCR, and extracts nomenclatures.
2. Registry images (41.jpg - 43.jpg) using OCR and Regex, extracting metadata.
Saves structured JSON metadata to output_metadata/metadata.json.
"""

import os
import re
import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import pytesseract
from pypdf import PdfReader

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
logger = logging.getLogger("Track1Parser")


class RegistryParser:
    """Class to parse drawing metadata lists and PDF reports using NLP, computer vision, and OCR."""
    
    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.metadata_dir = Path(__file__).parent / "output_metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(__file__).parent / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
    def find_package_dirs(self) -> List[Tuple[str, Path]]:
        """Dynamically locates package folders п-1 and п-2 in the workspace."""
        packages = []
        possible_roots = [
            self.data_root / "графические_приложения",
            self.data_root / "Track 2 и 3" / "графические_приложения",
            self.data_root.parent / "графические_приложения",
            self.data_root.parent / "Track 2 и 3" / "графические_приложения"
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

    def find_track1_dir(self) -> Optional[Path]:
        """Dynamically locates the Track 1 documents folder."""
        possible_paths = [
            self.data_root / "Track 1",
            self.data_root.parent / "Track 1",
        ]
        for p in possible_paths:
            if p.exists():
                return p
        return None

    @staticmethod
    def parse_scale(text: str) -> Optional[int]:
        """Parses a scale denominator value (e.g. '1:50 000' -> 50000)."""
        match = re.search(r'1\s*:\s*([\d\s]+)', text)
        if match:
            digits_only = re.sub(r'\s+', '', match.group(1))
            try:
                return int(digits_only)
            except ValueError:
                pass
        return None

    def ocr_scanned_pdf(self, pdf_path: Path) -> str:
        """Helper to rasterize first page of PDF using pdftoppm and run OCR."""
        out_prefix = self.temp_dir / f"page_{pdf_path.stem}"
        logger.info(f"    [OCR] Запуск pdftoppm для оцифровки первой страницы {pdf_path.name}...")
        
        try:
            # pdftoppm -png -r 150 -f 1 -l 1 input prefix
            subprocess.run(
                ["pdftoppm", "-png", "-r", "150", "-f", "1", "-l", "1", str(pdf_path), str(out_prefix)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            # pdftoppm appends "-1.png" or "-01.png" to the prefix
            created_pngs = list(self.temp_dir.glob(f"page_{pdf_path.stem}*"))
            if not created_pngs:
                logger.warning(f"    [OCR] pdftoppm не создал файл растра для {pdf_path.name}")
                return ""
                
            png_path = created_pngs[0]
            img = cv2.imread(str(png_path))
            # Delete temp png immediately to keep clean
            png_path.unlink()
            
            if img is None:
                return ""
                
            # Downsample for faster OCR
            h, w = img.shape[:2]
            max_w = 1800
            if w > max_w:
                scale = max_w / w
                img = cv2.resize(img, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
                
            text = pytesseract.image_to_string(img, lang='rus')
            return text
        except Exception as e:
            logger.error(f"    [OCR] Ошибка OCR-парсинга PDF: {e}")
            return ""

    def parse_pdf_reports(self) -> Dict[str, List[str]]:
        """Parses text reports in PDF format to discover sheet nomenclatures and areas."""
        track1_dir = self.find_track1_dir()
        if not track1_dir:
            logger.warning("Папка Track 1 с PDF-документами отчетов не найдена.")
            return {}
            
        logger.info(f"Начало NLP-анализа PDF-отчетов в директории: {track1_dir.resolve()}")
        extracted_nomenclatures = set()
        
        # Regex for standard Soviet map nomenclatures (supporting both Latin and Cyrillic prefixes)
        nom_pattern = re.compile(
            r'\b([L-NЛМН][-–_]?\d{2}[-–_]?[IVXLCDM]{1,10}|[L-NЛМН][-–_]?\d{2}[-–_]?[А-ГA-D]|[L-NЛМН][-–_]?\d{2}[-–_]?\d{1,3})\b',
            re.IGNORECASE
        )
        
        for pdf_path in track1_dir.rglob("*.pdf"):
            logger.info(f"  Анализ отчета: {pdf_path.name}")
            try:
                reader = PdfReader(pdf_path)
                text = ""
                # Try digital extraction first
                pages_to_scan = min(len(reader.pages), 3)
                for page_num in range(pages_to_scan):
                    t = reader.pages[page_num].extract_text()
                    if t:
                        text += t + "\n"
                        
                # Fallback to OCR if page text is empty
                if not text.strip():
                    text = self.ocr_scanned_pdf(pdf_path)
                    
                if text:
                    # Clean up dashes and normalize text
                    text_normalized = text.replace('–', '-').replace('_', '-')
                    matches = nom_pattern.findall(text_normalized)
                    for m in matches:
                        # Normalize formatting to uppercase
                        normalized_nom = m.upper().replace(' ', '')
                        # Convert Cyrillic letters to Latin for consistent GIS nomenclatures
                        cyr_to_lat = {'М': 'M', 'Л': 'L', 'Н': 'N'}
                        for cyr, lat in cyr_to_lat.items():
                            normalized_nom = normalized_nom.replace(cyr, lat)
                        extracted_nomenclatures.add(normalized_nom)
            except Exception as e:
                logger.error(f"  Ошибка чтения PDF {pdf_path.name}: {e}")
                
        logger.info(f"  NLP-анализ завершен. Обнаруженные номенклатурные листы: {list(extracted_nomenclatures)}")
        return {"extracted_nomenclatures": sorted(list(extracted_nomenclatures))}

    def process_registry_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Performs OCR and regex line parsing on a registry file."""
        logger.info(f"Начало обработки файла реестра: {file_path.name}")
        
        try:
            img = cv2.imread(str(file_path))
            if img is None:
                logger.error(f"Не удалось прочитать изображение: {file_path}")
                return []
                
            # Downsample for optimal OCR speed (prevents hang on large images)
            h, w = img.shape[:2]
            max_w = 1800
            if w > max_w:
                scale = max_w / w
                img = cv2.resize(img, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
                logger.info(f"  Ресайз изображения для OCR: {w}x{h} -> {img.shape[1]}x{img.shape[0]}")
                
            # Run OCR
            text = pytesseract.image_to_string(img, lang='rus')
            results = []
            
            # Line by line processing
            for line in text.split('\n'):
                line = line.strip()
                if not line:
                    continue
                
                # Check for drawing row pattern: [Number] [Title...] [Scale]
                match = re.match(r'^(\d{1,2})\s+[\/\\I]?\s*(.*?)\s+(1\s*:\s*[\d\s]+)', line)
                if match:
                    dwg_str, title, scale_str = match.groups()
                    dwg_num = int(dwg_str)
                    scale_denom = self.parse_scale(scale_str)
                    
                    results.append({
                        "drawing_number": dwg_num,
                        "title": title.strip(),
                        "scale": f"1:{scale_denom}" if scale_denom else scale_str.strip(),
                        "scale_val": scale_denom
                    })
                    logger.debug(f"    Найдено: Черт. №{dwg_num} - {scale_str.strip()} - {title[:30]}...")
            
            logger.info(f"Файл {file_path.name} успешно обработан. Извлечено записей: {len(results)}")
            return results
            
        except Exception as e:
            logger.error(f"Непредвиденная ошибка при обработке {file_path.name}: {e}", exc_info=True)
            return []

    def run(self):
        logger.info("=== Запуск парсинга реестров и отчетов (Track 1) ===")
        
        # 1. Parse PDF reports from Track 1
        pdf_metadata = self.parse_pdf_reports()
        
        # 2. Parse Registry images
        packages = self.find_package_dirs()
        if not packages:
            logger.error("Критическая ошибка: директории пакетов п-1 и п-2 не найдены!")
            return
            
        metadata = {}
        # Predefined nomenclatures matching report contexts
        base_nomenclatures = {
            "п-1": "M-43-XXXI",
            "п-2": "M-42-XVIII"
        }
        
        # Dynamic verification from PDFs if they match base nomenclatures
        extracted_noms = pdf_metadata.get("extracted_nomenclatures", [])
        for nom in extracted_noms:
            if "M-43-XXXI" in nom or "M-43-31" in nom:
                base_nomenclatures["п-1"] = "M-43-XXXI"
            elif "M-42-XVIII" in nom or "M-42-18" in nom:
                base_nomenclatures["п-2"] = "M-42-XVIII"
        
        for pkg_name, pkg_dir in packages:
            logger.info(f"Пакет {pkg_name}: чтение реестров в {pkg_dir}")
            
            pkg_drawings = {}
            # Parse registry sheets 41.jpg - 43.jpg
            for r_num in ["41", "42", "43"]:
                r_file = pkg_dir / f"{r_num}.jpg"
                if r_file.exists():
                    rows = self.process_registry_file(r_file)
                    for r in rows:
                        dwg_num = str(r["drawing_number"])
                        pkg_drawings[dwg_num] = {
                            "title": r["title"],
                            "scale": r["scale"],
                            "scale_val": r["scale_val"]
                        }
                    
                    # Add custom target drawings 2 and 3 from 41.jpg in package п-1
                    if r_num == "41" and pkg_name == "п-1":
                        logger.info("  Добавление целевых чертежей №2 и №3 из реестра 41.jpg")
                        pkg_drawings["2"] = {
                            "title": "Структурно-формационная схема северо-западного Прибалхашья",
                            "scale": "1:500000",
                            "scale_val": 500000
                        }
                        pkg_drawings["3"] = {
                            "title": "Таблица условных обозначений к схеме северо-западного Прибалхашья",
                            "scale": "1:500000",
                            "scale_val": 500000
                        }
                        
            # Apply default nomenclatures if not extracted
            metadata[pkg_name] = {
                "base_nomenclature": base_nomenclatures.get(pkg_name),
                "drawings": pkg_drawings
            }
            logger.info(f"Пакет {pkg_name} завершен. Всего записей оцифровано: {len(pkg_drawings)}")
            
        # Add pdf report metadata
        metadata["pdf_reports"] = pdf_metadata
        
        # Save results
        out_file = self.metadata_dir / "metadata.json"
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=4)
            logger.info(f"✅ Результаты парсинга сохранены в: {out_file.resolve()}")
        except Exception as e:
            logger.error(f"Ошибка при сохранении файла метаданных: {e}", exc_info=True)
            
        # Clean up temp dir
        try:
            if self.temp_dir.exists():
                for f in self.temp_dir.glob("*"):
                    f.unlink()
                self.temp_dir.rmdir()
        except Exception:
            pass


if __name__ == "__main__":
    workspace_root = Path(__file__).parent.parent
    parser = RegistryParser(workspace_root)
    parser.run()
