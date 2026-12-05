"""Herramientas y agentes: el modelo pide ayuda a un programa y usa el resultado.

El modelo no ejecuta nada. Solo escribe una petición:

    <tool_call>{"name": "calculadora", "arguments": {"expresion": "12 * 3"}}</tool_call>

Nuestro programa la lee, hace el trabajo y le devuelve el resultado. Repetir
esto hasta llegar a la respuesta es lo que se llama un "agente".

Adaptado de trainer/train_agent.py, rollout_engine.py y scripts/eval_toolcall.py
de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/17-agentes.md
"""
import ast
import datetime
import json
import operator
import re

from pandora.conversacion import responder
from pandora.datos import codificar_conversacion
from pandora.refuerzo import recompensa
from pandora.tokenizador import LLAMADA_FIN, LLAMADA_INICIO

OPERADORES = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculadora(expresion: str) -> str:
    """Calcula sumas, restas, multiplicaciones y divisiones de forma segura.

    No usa eval(): solo acepta números y esas cuatro operaciones, así un texto
    malintencionado escrito por el modelo no puede ejecutar nada.

    Ejemplo:
        calculadora("12 * (3 + 1)")  # "48"
    """
    def resolver(nodo):
        """Resuelve una parte de la cuenta.

        Ejemplo:
            resolver(ast.parse("1+1", mode="eval").body)  # 2
        """
        if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
            return nodo.value
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in OPERADORES:
            return OPERADORES[type(nodo.op)](resolver(nodo.left), resolver(nodo.right))
        if isinstance(nodo, ast.UnaryOp) and isinstance(nodo.op, ast.USub):
            return -resolver(nodo.operand)
        raise ValueError("solo se admiten números y + - * /")

    if len(expresion) > 100:
        raise ValueError("expresión demasiado larga")
    resultado = resolver(ast.parse(expresion, mode="eval").body)
    return str(int(resultado) if float(resultado).is_integer() else round(resultado, 6))


def fecha_actual() -> str:
    """Devuelve la fecha de hoy.

    Ejemplo:
        fecha_actual()  # "2026-12-03"
    """
    return datetime.date.today().isoformat()


HERRAMIENTAS = {"calculadora": calculadora, "fecha_actual": fecha_actual}


def buscar_llamada(texto: str):
    """Busca una petición de herramienta en lo escrito. Devuelve un dict o None.

    Ejemplo:
        buscar_llamada('<tool_call>{"name": "fecha_actual", "arguments": {}}</tool_call>')
    """
    hallado = re.search(f"{LLAMADA_INICIO}(.*?){LLAMADA_FIN}", texto, re.DOTALL)
    if not hallado:
        return None
    try:
        llamada = json.loads(hallado.group(1))
    except json.JSONDecodeError:
        return None
    return llamada if isinstance(llamada, dict) and "name" in llamada else None


def ejecutar(llamada: dict) -> str:
    """Ejecuta una petición. Solo funcionan las herramientas de la lista.

    Los fallos se devuelven como texto, para que el modelo pueda verlos.

    Ejemplo:
        ejecutar({"name": "calculadora", "arguments": {"expresion": "2+2"}})  # "4"
    """
    funcion = HERRAMIENTAS.get(str(llamada.get("name")))
    if funcion is None:
        return "error: herramienta desconocida"
    try:
        return funcion(**llamada.get("arguments", {}))
    except (ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError) as error:
        return f"error: {error}"


def conversar_con_herramientas(modelo, tokenizador, mensajes: list, max_vueltas: int = 3,
                               max_tokens: int = 96, **muestreo) -> list:
    """Deja que el modelo responda, ejecutando las herramientas que pida.

    Devuelve la conversación completa, con las peticiones y sus resultados.

    Ejemplo:
        conversar_con_herramientas(modelo, tokenizador, [{"role": "user", "content": "¿Cuánto es 7 por 8?"}])
    """
    mensajes = list(mensajes)
    for _ in range(max_vueltas):
        texto = responder(modelo, tokenizador, mensajes, max_tokens=max_tokens, **muestreo)
        mensajes.append({"role": "assistant", "content": texto})
        llamada = buscar_llamada(texto)
        if llamada is None:
            break
        mensajes.append({"role": "tool", "content": ejecutar(llamada)})
    return mensajes


def muestrear_agente(modelo, tokenizador, ejemplo: dict, opciones) -> list:
    """Intentos de agente para GRPO: varias conversaciones completas, puntuadas.

    Se premia acertar, y un poco más haber pedido bien la herramienta. Los
    resultados de la herramienta no se aprenden: no los escribe el modelo.

    Ejemplo:
        intentos = muestrear_agente(modelo, tokenizador, ejemplo, args)
    """
    intentos = []
    entrenando = modelo.training
    for _ in range(opciones.muestras):
        conversacion = conversar_con_herramientas(modelo, tokenizador, ejemplo["conversations"],
                                                  max_tokens=opciones.max_respuesta,
                                                  temperatura=opciones.temperatura, top_p=0.95)
        ids, etiquetas = codificar_conversacion(tokenizador, conversacion, opciones.max_len)
        largo = int((ids != tokenizador.id_relleno).sum())
        ids, etiquetas = ids[:largo].tolist(), etiquetas[:largo].tolist()
        uso_bien = any(mensaje["role"] == "tool" and not mensaje["content"].startswith("error")
                       for mensaje in conversacion)
        puntos = recompensa(conversacion[-1]["content"], ejemplo["respuesta"]) + 0.3 * uso_bien
        if all(etiqueta == -100 for etiqueta in etiquetas):
            continue
        intentos.append({"ids": ids, "etiquetas": etiquetas, "texto": conversacion[-1]["content"],
                         "recompensa": puntos})
    modelo.train(entrenando)
    return intentos
