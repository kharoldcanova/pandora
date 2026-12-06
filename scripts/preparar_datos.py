"""Paso 1: descarga datos en español de Hugging Face y los deja en formato JSONL.

Genera:
    datos/preentrenamiento.jsonl   una línea por fragmento: {"text": "..."}
    datos/chat.jsonl               una línea por diálogo:   {"conversations": [...]}

Uso:
    uv run scripts/preparar_datos.py
    uv run scripts/preparar_datos.py --max_caracteres 2000000 --max_chat 500   # prueba rápida

¿Nuevo en el tema? Lee primero guia/01-datos.md
"""
import argparse
import hashlib
import random
import re
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from pandora.charlas import generar_charlas
from pandora.datos import es_conversacion_valida
from pandora.jsonl import escribir_linea, leer_jsonl
from pandora.rutas import DIR_DATOS, RUTA_CHARLAS_GENERADAS, RUTA_IDENTIDAD

# Apartados finales de Wikipedia que son listas de enlaces, no texto útil.
APARTADOS_FINALES = re.compile(
    r"\n(Referencias|Véase también|Enlaces externos|Bibliografía|Notas|Notas y referencias)\s*\n"
)
PALABRAS_ES = set("de la el que en y los las una un por para es con del se su como qué cuál cómo "
                  "este esta son al lo más o no".split())
PALABRAS_OTRAS = set("the and is of to what are you with this that which le les des je est vous dans "
                     "pour une avec".split())


def parece_espanol(texto: str) -> bool:
    """Filtro sencillo: descarta textos que claramente están en inglés o francés.

    Ejemplo:
        parece_espanol("¿Cuál es la capital de España?")   # True
        parece_espanol("What is the capital of France?")   # False
    """
    palabras = re.findall(r"[a-záéíóúüñ]+", texto.lower())
    propias = sum(palabra in PALABRAS_ES for palabra in palabras) + len(re.findall(r"[ñ¿¡áíóú]", texto.lower()))
    ajenas = sum(palabra in PALABRAS_OTRAS for palabra in palabras)
    return propias > ajenas


def fragmentar(texto: str, max_caracteres: int):
    """Divide un texto largo en fragmentos, cortando por párrafos o frases.

    Así no se pierde la mayor parte de cada artículo al truncarlo en el entrenamiento.

    Ejemplo:
        list(fragmentar("Uno.\\nDos.", max_caracteres=100))  # ["Uno.\\nDos."]
    """
    trozos = []
    for parrafo in texto.split("\n"):
        parrafo = parrafo.strip()
        if not parrafo:
            continue
        if len(parrafo) <= max_caracteres:
            trozos.append(parrafo)
        else:
            trozos.extend(re.split(r"(?<=[.!?])\s+", parrafo))
    actual = ""
    for trozo in trozos:
        trozo = trozo[:max_caracteres]
        if actual and len(actual) + len(trozo) + 1 > max_caracteres:
            yield actual
            actual = ""
        actual = f"{actual}\n{trozo}" if actual else trozo
    if actual:
        yield actual


def leer_wikipedia():
    """Entrega uno a uno los artículos de Wikipedia en español (CC BY-SA).

    Wikipedia viene repartida en 13 archivos; cada uno se descarga solo cuando
    hace falta y queda en la caché de Hugging Face (~/.cache/huggingface).

    Ejemplo:
        articulo = next(leer_wikipedia())  # texto del primer artículo
    """
    for numero in range(13):
        ruta = hf_hub_download("wikimedia/wikipedia", f"20231101.es/train-{numero:05d}-of-00013.parquet",
                               repo_type="dataset")
        for lote in pq.ParquetFile(ruta).iter_batches(batch_size=500, columns=["text"]):
            yield from lote.column("text").to_pylist()


def preparar_preentrenamiento(ruta: Path, max_caracteres: int, tam_fragmento: int):
    """Trocea artículos de Wikipedia en español hasta reunir max_caracteres.

    Ejemplo:
        preparar_preentrenamiento(Path("datos/preentrenamiento.jsonl"), 1_000_000, 1400)
    """
    total, lineas, siguiente_aviso = 0, 0, 0
    with ruta.open("w", encoding="utf-8") as archivo:
        for articulo in leer_wikipedia():
            texto = APARTADOS_FINALES.split(articulo)[0]
            for fragmento in fragmentar(texto, tam_fragmento):
                if len(fragmento) < 100:
                    continue
                escribir_linea(archivo, {"text": fragmento})
                total += len(fragmento)
                lineas += 1
            if total >= siguiente_aviso:
                print(f"  {total / 1e6:,.0f} de {max_caracteres / 1e6:,.0f} millones de caracteres", flush=True)
                siguiente_aviso += max(max_caracteres // 20, 1)
            if total >= max_caracteres:
                break
    print(f"Preentrenamiento: {lineas:,} fragmentos en {ruta}")


def dialogo(pregunta: str, respuesta: str) -> list:
    """Construye una conversación de un turno.

    Ejemplo:
        dialogo("Hola", "¡Hola!")
    """
    return [{"role": "user", "content": (pregunta or "").strip()},
            {"role": "assistant", "content": (respuesta or "").strip()}]


def limpiar_turnos(mensajes: list) -> list:
    """Deja solo los mensajes de usuario y asistente, sin espacios sobrantes.

    El mensaje de sistema se quita porque el entrenamiento ya añade los suyos (ver pandora/datos.py).

    Ejemplo:
        limpiar_turnos([{"role": "system", "content": "..."}, {"role": "user", "content": " Hola "}])
        # [{"role": "user", "content": "Hola"}]
    """
    return [{"role": mensaje["role"], "content": (mensaje["content"] or "").strip()}
            for mensaje in mensajes if mensaje["role"] in ("user", "assistant")]


def leer_alpaca(limite=None):
    """Genera diálogos de un turno de Alpaca en español (CC BY 4.0).

    Ejemplo:
        conversacion = next(leer_alpaca())
    """
    for fila in islice(load_dataset("bertin-project/alpaca-spanish", split="train"), limite):
        entrada = (fila["input"] or "").strip()
        pregunta = f"{fila['instruction']}\n\n{entrada}" if entrada else fila["instruction"]
        yield dialogo(pregunta, fila["output"])


def leer_aya(limite=None):
    """Genera diálogos de un turno escritos por personas en español (Apache 2.0).

    Ejemplo:
        conversacion = next(leer_aya())
    """
    filas = load_dataset("CohereLabs/aya_dataset", split="train")
    filas = filas.filter(lambda fila: fila["language_code"] == "spa")
    for fila in islice(filas, limite):
        yield dialogo(fila["inputs"], fila["targets"])


def leer_dolly(limite=None):
    """Genera diálogos de un turno de Dolly traducido al español (CC BY-SA 3.0).

    Ejemplo:
        conversacion = next(leer_dolly())
    """
    filas = load_dataset("argilla/databricks-dolly-15k-curated-multilingual", split="es")
    for fila in islice(filas, limite):
        contexto = (fila["context"] or "").strip()
        instruccion = fila["instruction"] or ""
        pregunta = f"{instruccion}\n\n{contexto}" if contexto else instruccion
        yield dialogo(pregunta, fila["response"])


def leer_oasst(limite=None):
    """Genera conversaciones de OpenAssistant en español, de uno a tres turnos (Apache 2.0).

    Las escribieron voluntarios: unos hacían de usuario y otros de asistente.

    Ejemplo:
        conversacion = next(leer_oasst())
    """
    for fila in islice(load_dataset("bertin-project/oasst2_es_instruct_hf", split="train"), limite):
        yield limpiar_turnos(fila["instruction"])


def leer_charlas(limite=None):
    """Genera charlas casuales de varios turnos: la parte "everyday-conversations" de SmolTalk en español.

    Es una traducción del original en inglés (Apache 2.0); la traducción no declara licencia.
    Solo hay unas 300, pero son justo el estilo que buscamos: saludos, planes, gustos.

    Ejemplo:
        conversacion = next(leer_charlas())
    """
    leidas = 0
    for numero in range(3):
        ruta = hf_hub_download("latam-gpt/es-smoltalk", f"data/train-{numero:05d}-of-00003.parquet",
                               repo_type="dataset")
        filas = pq.read_table(ruta, columns=["messages"], filters=[("source", "==", "everyday-conversations")])
        for fila in filas.to_pylist():
            if limite is not None and leidas >= limite:
                return
            conversacion = limpiar_turnos(fila["messages"])
            # Error de la traducción: a veces el usuario abre con la frase del asistente.
            if conversacion and "puedo ayudarte" in conversacion[0]["content"]:
                conversacion[0]["content"] = "Hola"
            leidas += 1
            yield conversacion


def leer_plantillas(limite=None):
    """Genera charlas casuales hechas con plantillas (ver pandora/charlas.py).

    Ejemplo:
        conversacion = next(leer_plantillas())
    """
    yield from generar_charlas(limite or 15_000)


def leer_generadas(limite=None):
    """Lee las charlas escritas por un modelo de Ollama (ver scripts/generar_charlas.py), si existen.

    Ejemplo:
        conversacion = next(leer_generadas())
    """
    if not RUTA_CHARLAS_GENERADAS.exists():
        print("  (no hay charlas generadas: ver guia/23-destilacion-datos.md)")
        return
    for fila in islice(leer_jsonl(RUTA_CHARLAS_GENERADAS), limite):
        yield fila["conversations"]


# Fuentes de conversación y cuánto pesa cada una: 1 = todas una vez, 5 = cada una
# cinco veces, 0.5 = la mitad. Las charlas casuales son pocas, así que se repiten; las
# preguntas tipo examen de Alpaca se reducen para que no ahoguen a la charla.
FUENTES_CHAT = [
    ("alpaca", leer_alpaca, 0.5),
    ("aya", leer_aya, 1),
    ("dolly", leer_dolly, 1),
    ("oasst", leer_oasst, 1),
    ("charlas", leer_charlas, 5),
    ("plantillas", leer_plantillas, 1),
    ("generadas", leer_generadas, 2),
]


def ajustar_cantidad(conversaciones: list, peso: float, azar: random.Random) -> list:
    """Repite o recorta una lista según su peso.

    Ejemplo:
        ajustar_cantidad(["a", "b"], 1.5, random.Random(0))  # ["a", "b", "b"] (una al azar extra)
    """
    copias, fraccion = int(peso), peso - int(peso)
    return conversaciones * copias + azar.sample(conversaciones, round(len(conversaciones) * fraccion))


def preparar_chat(ruta: Path, max_chat, max_caracteres: int, repetir_identidad: int):
    """Une los datasets de conversación, los limpia y añade los ejemplos de identidad.

    max_chat limita las filas leídas de cada fuente (útil para pruebas).

    Ejemplo:
        preparar_chat(Path("datos/chat.jsonl"), None, 2000, 50)
    """
    vistos, conversaciones, azar = set(), [], random.Random(42)
    for nombre, lector, peso in FUENTES_CHAT:
        validas = []
        for conversacion in lector(max_chat):
            junto = "\n".join(mensaje["content"] for mensaje in conversacion)
            huella = hashlib.md5(junto.encode()).digest()
            # Los diálogos demasiado largos se descartan: truncados no enseñan nada.
            if (not es_conversacion_valida(conversacion) or len(junto) > max_caracteres
                    or huella in vistos or not parece_espanol(junto)):
                continue
            vistos.add(huella)
            validas.append(conversacion)
        conversaciones.extend(ajustar_cantidad(validas, peso, azar))
        varios_turnos = sum(len(conversacion) > 2 for conversacion in validas)
        print(f"  {nombre}: {len(validas):,} diálogos ({varios_turnos:,} de varios turnos) x {peso}")

    identidad = [ejemplo["conversations"] for ejemplo in leer_jsonl(RUTA_IDENTIDAD)]
    conversaciones.extend(identidad * repetir_identidad)
    print(f"  identidad: {len(identidad)} diálogos x {repetir_identidad}")

    with ruta.open("w", encoding="utf-8") as archivo:
        for conversacion in conversaciones:
            escribir_linea(archivo, {"conversations": conversacion})
    print(f"Chat: {len(conversaciones):,} diálogos en {ruta}")


def main():
    """Lee las opciones de la consola y prepara los datos pedidos.

    Ejemplo:
        uv run scripts/preparar_datos.py --solo chat
    """
    parser = argparse.ArgumentParser(description="Descarga y prepara datos en español")
    parser.add_argument("--salida", type=Path, default=DIR_DATOS, help="carpeta de salida")
    parser.add_argument("--solo", choices=["todo", "preentrenamiento", "chat"], default="todo")
    parser.add_argument("--max_caracteres", type=int, default=800_000_000,
                        help="cantidad de texto de Wikipedia para preentrenar")
    parser.add_argument("--tam_fragmento", type=int, default=1500, help="caracteres por fragmento")
    parser.add_argument("--max_chat", type=int, default=None, help="filas máximas por dataset de chat")
    parser.add_argument("--max_caracteres_chat", type=int, default=2000, help="longitud máxima de un diálogo")
    parser.add_argument("--repetir_identidad", type=int, default=20,
                        help="veces que se repiten los ejemplos de identidad")
    args = parser.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    if args.solo in ("todo", "chat"):
        print("Preparando datos de chat...")
        preparar_chat(args.salida / "chat.jsonl", args.max_chat, args.max_caracteres_chat, args.repetir_identidad)
    if args.solo in ("todo", "preentrenamiento"):
        print("Preparando datos de preentrenamiento...")
        preparar_preentrenamiento(args.salida / "preentrenamiento.jsonl", args.max_caracteres, args.tam_fragmento)


if __name__ == "__main__":
    main()
