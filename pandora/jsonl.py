"""Lectura y escritura de archivos JSONL (un objeto JSON por línea)."""
import json
from pathlib import Path


def leer_jsonl(ruta):
    """Entrega los objetos del archivo uno a uno, sin cargarlo entero en memoria.

    Ejemplo:
        for ejemplo in leer_jsonl("datos/identidad.jsonl"):
            print(ejemplo["conversations"])
    """
    with Path(ruta).open(encoding="utf-8") as archivo:
        for linea in archivo:
            if linea.strip():
                yield json.loads(linea)


def escribir_linea(archivo, objeto: dict):
    """Añade un objeto como una línea a un archivo JSONL ya abierto.

    Ejemplo:
        with open("datos/chat.jsonl", "w", encoding="utf-8") as archivo:
            escribir_linea(archivo, {"text": "Hola"})
    """
    archivo.write(json.dumps(objeto, ensure_ascii=False) + "\n")
