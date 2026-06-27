#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
🚀 Master Runner for the Terra Soviet Data Rescue Pipeline
Executes Track 1 (Registry Parser), Track 3 (Georef Converter), and Track 2 (CV Vectorizer)
sequentially, verifying outputs and printing a unified summary.
"""

import sys
import subprocess
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("MasterRunner")


def run_script(script_path: Path) -> bool:
    """Runs a Python script in a subprocess and logs its output."""
    logger.info(f"Запуск модуля: {script_path.name}...")
    try:
        # Run subprocess using the same python interpreter
        result = subprocess.run(
            [sys.executable, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        # Log success and partial stdout
        for line in result.stdout.splitlines():
            if "✅" in line or "СВОДКА" in line or "успешно" in line.lower() or "completed" in line.lower():
                logger.info(f"  [Output] {line.strip()}")
        logger.info(f"  Модуль {script_path.name} завершил работу успешно!\n")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"  ❌ Ошибка выполнения {script_path.name} (код возврата {e.returncode}):")
        logger.error(e.stderr)
        return False
    except Exception as e:
        logger.error(f"  ❌ Непредвиденная ошибка при запуске {script_path.name}: {e}")
        return False


def main():
    logger.info("======================================================")
    logger.info("🌍 Запуск сквозного ГИС-конвейера: terra-soviet-pipeline")
    logger.info("======================================================")
    
    root_dir = Path(__file__).parent
    
    steps = [
        ("Шаг 1: NLP Реестры (Track 1)", root_dir / "track_1_nlp" / "parser.py"),
        ("Шаг 2: ГИС Конвертер (Track 3)", root_dir / "track_3_georef" / "converter.py"),
        ("Шаг 3: CV Векторизатор (Track 2)", root_dir / "track_2_vectorizer" / "vectorizer.py")
    ]
    
    success = True
    for name, path in steps:
        logger.info(f"--- {name} ---")
        if not path.exists():
            logger.error(f"Файл модуля не найден: {path}")
            success = False
            break
            
        if not run_script(path):
            success = False
            break
            
    logger.info("======================================================")
    if success:
        logger.info("🎉 ВСЕ СТАДИИ КОНВЕЙЕРА УСПЕШНО ЗАВЕРШЕНЫ!")
        
        # Verify output files
        metadata_json = root_dir / "track_1_nlp" / "output_metadata" / "metadata.json"
        vector_geojson = root_dir / "track_2_vectorizer" / "output_vectors" / "contours_balkhash.geojson"
        geotiff_dir = root_dir / "track_3_georef" / "output_geotiff"
        
        logger.info("\nПроверка результатов:")
        if metadata_json.exists():
            logger.info(f"  [OK] Файл метаданных: {metadata_json.resolve()}")
        if vector_geojson.exists():
            logger.info(f"  [OK] Гео-векторный файл: {vector_geojson.resolve()}")
        
        tifs = list(geotiff_dir.glob("*.tif"))
        if tifs:
            logger.info(f"  [OK] Сгенерировано GeoTIFF растров: {len(tifs)} шт.")
            
        logger.info("\nПроект полностью готов к сдаче и загрузке на GitHub!")
    else:
        logger.error("❌ ВЫПОЛНЕНИЕ КОНВЕЙЕРА ПРЕРВАНО ИЗ-ЗА ОШИБОК!")
    logger.info("======================================================")


if __name__ == "__main__":
    main()
