"""Fábrica de ejemplos de cuentas en español, para los temas avanzados.

Usamos cuentas porque la respuesta correcta se puede comprobar sola, sin que
nadie revise. Así podemos enseñar a razonar, a preferir respuestas, a mejorar
con premios y a usar una calculadora, sin descargar datos nuevos.

¿Nuevo en el tema? Lee primero guia/12-razonamiento.md
"""
import json
import random

from pandora.tokenizador import LLAMADA_FIN, LLAMADA_INICIO

OPERACIONES = {"+": ("sumar", "más"), "-": ("restar", "menos"), "*": ("multiplicar", "por")}


def crear_cuenta(azar: random.Random) -> dict:
    """Inventa una cuenta sencilla y calcula su resultado.

    Ejemplo:
        crear_cuenta(random.Random(1))  # {"a": 18, "signo": "+", "b": 73, "resultado": 91, ...}
    """
    signo = azar.choice(list(OPERACIONES))
    a, b = azar.randint(2, 99), azar.randint(2, 9 if signo == "*" else 99)
    if signo == "-" and b > a:
        a, b = b, a
    resultado = {"+": a + b, "-": a - b, "*": a * b}[signo]
    pregunta = f"¿Cuánto es {a} {OPERACIONES[signo][1]} {b}?"
    return {"a": a, "signo": signo, "b": b, "resultado": resultado, "pregunta": pregunta}


def mensaje(quien: str, texto: str, razonamiento: str = "") -> dict:
    """Crea un mensaje de conversación (siempre con las mismas claves).

    Ejemplo:
        mensaje("assistant", "Es 4.", "2 + 2 = 4")
    """
    return {"role": quien, "content": texto, "reasoning_content": razonamiento}


def ejemplo_razonamiento(cuenta: dict) -> dict:
    """Respuesta que primero explica el procedimiento y luego contesta.

    Ejemplo:
        ejemplo_razonamiento(cuenta)
    """
    verbo = OPERACIONES[cuenta["signo"]][0]
    razon = (f"Tengo que {verbo} {cuenta['a']} y {cuenta['b']}. "
             f"{cuenta['a']} {cuenta['signo']} {cuenta['b']} = {cuenta['resultado']}.")
    return {"conversations": [mensaje("user", cuenta["pregunta"]),
                              mensaje("assistant", f"La respuesta es {cuenta['resultado']}.", razon)]}


def ejemplo_directo(cuenta: dict) -> dict:
    """La misma respuesta sin explicar nada, para comparar si razonar ayuda.

    Ejemplo:
        ejemplo_directo(cuenta)
    """
    return {"conversations": [mensaje("user", cuenta["pregunta"]),
                              mensaje("assistant", f"La respuesta es {cuenta['resultado']}.")]}


def ejemplo_preferencia(cuenta: dict, azar: random.Random) -> dict:
    """Un par para DPO: la respuesta buena y una con el resultado equivocado.

    Ejemplo:
        ejemplo_preferencia(cuenta, random.Random(1))
    """
    error = cuenta["resultado"] + azar.choice([-11, -10, -2, -1, 1, 2, 10, 11])
    pregunta = mensaje("user", cuenta["pregunta"])
    return {"chosen": [pregunta, mensaje("assistant", f"La respuesta es {cuenta['resultado']}.")],
            "rejected": [pregunta, mensaje("assistant", f"La respuesta es {error}.")]}


def ejemplo_refuerzo(cuenta: dict) -> dict:
    """Solo la pregunta y la solución, para premiar al modelo si acierta.

    Ejemplo:
        ejemplo_refuerzo(cuenta)
    """
    return {"conversations": [mensaje("user", cuenta["pregunta"])], "respuesta": str(cuenta["resultado"])}


def ejemplo_herramienta(cuenta: dict) -> dict:
    """Conversación en la que el modelo pide la calculadora y usa su resultado.

    Ejemplo:
        ejemplo_herramienta(cuenta)
    """
    expresion = f"{cuenta['a']} {cuenta['signo']} {cuenta['b']}"
    llamada = json.dumps({"name": "calculadora", "arguments": {"expresion": expresion}}, ensure_ascii=False)
    return {"conversations": [
        mensaje("user", cuenta["pregunta"]),
        mensaje("assistant", f"{LLAMADA_INICIO}\n{llamada}\n{LLAMADA_FIN}"),
        mensaje("tool", str(cuenta["resultado"])),
        mensaje("assistant", f"La respuesta es {cuenta['resultado']}."),
    ]}
