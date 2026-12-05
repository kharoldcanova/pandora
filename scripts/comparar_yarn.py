"""Compara el error del modelo en textos largos con y sin YaRN.

Uso:
    uv run scripts/comparar_yarn.py --longitud 1536

¿Nuevo en el tema? Lee primero guia/18-yarn.md
"""
import argparse
from pathlib import Path

import torch

from pandora.entrenamiento import anadir_desde, cargar_partida
from pandora.jsonl import leer_jsonl
from pandora.rutas import RUTA_PREENTRENAMIENTO, RUTA_TOKENIZADOR
from pandora.tokenizador import Tokenizador


def textos_largos(tokenizador, ruta, longitud: int, cantidad: int):
    """Une fragmentos seguidos hasta formar textos de la longitud pedida.

    Ejemplo:
        textos = list(textos_largos(tokenizador, ruta, 1024, 8))
    """
    ids, hechos = [], 0
    for ejemplo in leer_jsonl(ruta):
        ids += tokenizador.codificar(ejemplo["text"] + "\n")
        if len(ids) >= longitud:
            yield torch.tensor([ids[:longitud]])
            ids, hechos = [], hechos + 1
            if hechos >= cantidad:
                return


@torch.no_grad()
def main():
    """Mide la pérdida de la segunda mitad (la zona no vista) con cada factor.

    Ejemplo:
        uv run scripts/comparar_yarn.py --factores 1 2 4
    """
    parser = argparse.ArgumentParser(description="Comparar YaRN", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_desde(parser, "preentrenado")
    parser.add_argument("--datos", type=Path, default=RUTA_PREENTRENAMIENTO)
    parser.add_argument("--tokenizador", type=Path, default=RUTA_TOKENIZADOR)
    parser.add_argument("--longitud", type=int, default=1536)
    parser.add_argument("--cantidad", type=int, default=20)
    parser.add_argument("--factores", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizador = Tokenizador(args.tokenizador)
    textos = list(textos_largos(tokenizador, args.datos, args.longitud, args.cantidad))
    if not textos:
        parser.error("No hay texto suficiente para esa longitud.")
    for factor in args.factores:
        modelo = cargar_partida(parser, args.desde, factor_yarn=factor).to(args.dispositivo).eval()
        mitad, total = args.longitud // 2, 0.0
        for ids in textos:
            ids = ids.to(args.dispositivo)
            etiquetas = ids.clone()
            etiquetas[:, :mitad] = -100
            total += modelo(ids, etiquetas=etiquetas)[1].item()
        print(f"factor YaRN {factor}: pérdida en la segunda mitad = {total / len(textos):.4f}")


if __name__ == "__main__":
    main()
