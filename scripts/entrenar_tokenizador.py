"""Paso 2: entrena un tokenizer BPE con texto en español.

BPE (Byte Pair Encoding) empieza con bytes sueltos y va uniendo las parejas más
frecuentes: "q"+"u" -> "qu", "qu"+"e" -> "que"... hasta llenar el vocabulario.

OJO: el modelo aprende sobre los números de ESTE tokenizer. Si lo vuelves a
entrenar, tendrás que reentrenar el modelo desde cero.

Adaptado de trainer/train_tokenizer.py de MiniMind (Apache 2.0).

Uso:
    uv run scripts/entrenar_tokenizador.py

¿Nuevo en el tema? Lee primero guia/02-tokenizador.md
"""
import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pandora.jsonl import leer_jsonl
from pandora.rutas import RUTA_CHAT, RUTA_PREENTRENAMIENTO, RUTA_TOKENIZADOR
from pandora.tokenizador import TOKENS_ESPECIALES, Tokenizador


def leer_textos(rutas: list, max_caracteres: int):
    """Entrega, uno a uno, textos de varios JSONL (formato "text" o "conversations").

    max_caracteres se aplica a cada archivo.

    Ejemplo:
        for texto in leer_textos([Path("datos/chat.jsonl")], 1_000_000):
            ...
    """
    for ruta in rutas:
        usados = 0
        for ejemplo in leer_jsonl(ruta):
            if usados >= max_caracteres:
                break
            if "text" in ejemplo:
                texto = ejemplo["text"]
            else:
                texto = "\n".join(mensaje["content"] for mensaje in ejemplo["conversations"])
            usados += len(texto)
            yield texto


def entrenar(rutas: list, destino: Path, vocab_size: int, max_caracteres: int):
    """Entrena el tokenizer y lo guarda en destino.

    Ejemplo:
        entrenar([Path("datos/chat.jsonl")], Path("salidas/tokenizador/tokenizer.json"), 6400, 10**8)
    """
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    entrenador = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # garantiza que ningún carácter quede fuera
        special_tokens=TOKENS_ESPECIALES,
    )
    tokenizer.train_from_iterator(leer_textos(rutas, max_caracteres), trainer=entrenador)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destino))


def main():
    """Lee las opciones, entrena el tokenizer y muestra un ejemplo de su resultado.

    Ejemplo:
        uv run scripts/entrenar_tokenizador.py --vocab_size 6400
    """
    parser = argparse.ArgumentParser(description="Entrena un tokenizer en español")
    parser.add_argument("--datos", type=Path, nargs="+",
                        default=[RUTA_PREENTRENAMIENTO, RUTA_CHAT])
    parser.add_argument("--destino", type=Path, default=RUTA_TOKENIZADOR)
    parser.add_argument("--vocab_size", type=int, default=6400)
    parser.add_argument("--max_caracteres", type=int, default=100_000_000, help="texto usado de cada archivo")
    parser.add_argument("--sobrescribir", action="store_true", help="reemplazar un tokenizer existente")
    args = parser.parse_args()

    if args.destino.exists() and not args.sobrescribir:
        parser.error(f"{args.destino} ya existe. Los pesos entrenados dependen de él; "
                     "usa --sobrescribir si de verdad quieres reemplazarlo.")
    entrenar(args.datos, args.destino, args.vocab_size, args.max_caracteres)

    tokenizador_nuevo = Tokenizador(args.destino)
    ejemplo = "El pingüino comió una piña en España. ¿Qué más pasó?"
    ids = tokenizador_nuevo.codificar(ejemplo)
    print(f"\nVocabulario: {tokenizador_nuevo.vocab_size}")
    print(f"Ejemplo: {len(ejemplo)} caracteres -> {len(ids)} tokens")
    print([tokenizador_nuevo.decodificar([i]) for i in ids])
    print("Ida y vuelta correcta:", tokenizador_nuevo.decodificar(ids) == ejemplo)


if __name__ == "__main__":
    main()
