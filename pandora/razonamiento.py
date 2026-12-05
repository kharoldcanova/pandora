"""Razonamiento con etiquetas <think>: pensar "en voz alta" antes de contestar.

El modelo aprende a escribir primero sus pasos entre <think> y </think>, y
después la respuesta. Aquí se separan las dos partes y se mide si acierta.

¿Nuevo en el tema? Lee primero guia/12-razonamiento.md
"""
import re

from pandora.conversacion import responder
from pandora.jsonl import leer_jsonl
from pandora.tokenizador import PENSAR_FIN, PENSAR_INICIO


def separar_razonamiento(texto: str):
    """Divide lo escrito en (razonamiento, respuesta).

    Ejemplo:
        separar_razonamiento("<think>2+2=4</think> Es 4")  # ("2+2=4", "Es 4")
    """
    if PENSAR_FIN not in texto:
        return "", texto.replace(PENSAR_INICIO, "").strip()
    razon, respuesta = texto.split(PENSAR_FIN, 1)
    return razon.replace(PENSAR_INICIO, "").strip(), respuesta.strip()


def ultimo_numero(texto: str):
    """Devuelve el último número que aparece en un texto (o None).

    Ejemplo:
        ultimo_numero("2 + 3 = 5.")  # "5"
    """
    numeros = re.findall(r"-?\d+", texto)
    return numeros[-1] if numeros else None


def medir_aciertos(modelo, tokenizador, ruta, cantidad: int = 100, contestar=None) -> float:
    """Fracción de preguntas cuyo resultado final es correcto.

    El archivo tiene el formato de datos/refuerzo.jsonl. contestar(mensajes)
    permite sustituir la forma de responder (lo usa el agente).

    Ejemplo:
        medir_aciertos(modelo, tokenizador, "datos/refuerzo_examen.jsonl", cantidad=50)
    """
    aciertos, total = 0, 0
    for ejemplo in leer_jsonl(ruta):
        if total >= cantidad:
            break
        mensajes = ejemplo["conversations"]
        if contestar:
            texto = contestar(mensajes)
        else:
            texto = responder(modelo, tokenizador, mensajes, max_tokens=96, temperatura=0)
        aciertos += ultimo_numero(separar_razonamiento(texto)[1]) == ejemplo["respuesta"]
        total += 1
    return aciertos / max(total, 1)
