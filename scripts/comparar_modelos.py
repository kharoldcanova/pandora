"""Compara varios modelos preentrenados con el mismo examen.

Para cada modelo muestra:
    - su tamaño (parámetros, capas y ancho),
    - su pérdida en textos que no leyó durante el entrenamiento (cuanto más baja, mejor),
    - la velocidad a la que escribe,
    - cómo continúa las mismas frases, sin azar (temperatura 0).

El examen solo es justo si los modelos se entrenaron con los mismos datos, la
misma semilla y cortados con --max_pasos antes de terminar la primera época.

Uso:
    uv run scripts/comparar_modelos.py salidas/pesos/forma_256x8.pth salidas/pesos/forma_192x15.pth

¿Nuevo en el tema? Lee primero guia/21-forma-del-modelo.md
"""
import argparse
import time
from pathlib import Path

import torch

from pandora.conversacion import INICIOS_BASE, responder
from pandora.datos import DatasetPreentrenamiento
from pandora.entrenamiento import ejemplos_no_vistos, perdida_media
from pandora.modelo import Pandora
from pandora.rutas import RUTA_PREENTRENAMIENTO, RUTA_TOKENIZADOR
from pandora.tokenizador import Tokenizador


def escribir_continuaciones(modelo, tokenizador, max_tokens: int):
    """Continúa cada frase de prueba sin azar. Devuelve (textos, tokens por segundo).

    Ejemplo:
        textos, velocidad = escribir_continuaciones(modelo, tokenizador, max_tokens=40)
    """
    textos, tokens, reloj = [], 0, time.time()
    for inicio in INICIOS_BASE:
        texto = responder(modelo, tokenizador, [{"role": "user", "content": inicio}], max_tokens=max_tokens,
                          base=True, temperatura=0, penalizacion_repeticion=1.1)
        textos.append(inicio + texto)
        tokens += len(tokenizador.codificar(texto))
    return textos, tokens / max(time.time() - reloj, 1e-9)


def main():
    """Evalúa cada modelo indicado y muestra una tabla comparativa.

    Ejemplo:
        uv run scripts/comparar_modelos.py salidas/pesos/*.pth --ejemplos 500
    """
    parser = argparse.ArgumentParser(description="Compara modelos con el mismo examen",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("pesos", nargs="+", type=Path, help="archivos de pesos que se comparan")
    parser.add_argument("--datos", type=Path, default=RUTA_PREENTRENAMIENTO)
    parser.add_argument("--tokenizador", type=Path, default=RUTA_TOKENIZADOR)
    parser.add_argument("--ejemplos", type=int, default=2000, help="textos del examen")
    parser.add_argument("--max_len", type=int, default=512, help="igual que en el preentrenamiento")
    parser.add_argument("--semilla", type=int, default=42, help="la misma que usó el entrenamiento")
    parser.add_argument("--max_tokens", type=int, default=40, help="tokens de cada continuación")
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    for ruta in args.pesos:
        if not ruta.exists():
            parser.error(f"No existe {ruta}.")
    tokenizador = Tokenizador(args.tokenizador)
    dataset = DatasetPreentrenamiento(args.datos, tokenizador, args.max_len)
    examen = ejemplos_no_vistos(len(dataset), args.ejemplos, args.semilla)

    filas, muestras = [], {}
    for ruta in args.pesos:
        modelo = Pandora.cargar(ruta, args.dispositivo)
        config = modelo.config
        print(f"Examinando {ruta.stem}...", flush=True)
        perdida = perdida_media(modelo, dataset, examen)
        textos, velocidad = escribir_continuaciones(modelo, tokenizador, args.max_tokens)
        filas.append((ruta.stem, modelo.num_parametros() / 1e6, config.num_capas, config.hidden_size,
                      perdida, velocidad))
        muestras[ruta.stem] = textos
        del modelo
        torch.cuda.empty_cache()

    print(f"\nExamen: {len(examen):,} textos del final de la primera época. Un modelo cortado con "
          "--max_pasos no los leyó; uno que completó la época, sí (para él el examen es más fácil).\n")
    print(f"{'modelo':<22}{'parámetros':>12}{'capas':>7}{'ancho':>7}{'pérdida':>10}{'tokens/s':>10}")
    for nombre, millones, capas, ancho, perdida, velocidad in sorted(filas, key=lambda fila: fila[4]):
        print(f"{nombre:<22}{millones:>11.2f}M{capas:>7}{ancho:>7}{perdida:>10.4f}{velocidad:>10.0f}")

    for numero, inicio in enumerate(INICIOS_BASE):
        print(f"\n--- {inicio}")
        for nombre, textos in muestras.items():
            print(f"[{nombre}] {textos[numero]}")


if __name__ == "__main__":
    main()
