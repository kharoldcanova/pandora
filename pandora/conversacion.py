"""Usar un modelo ya entrenado para conversar.

Lo comparten el chat de la terminal, el servidor API, la web y el agente, para
no escribir lo mismo cuatro veces.

¿Nuevo en el tema? Lee primero guia/05-chat.md
"""
from pathlib import Path

import torch

from pandora.lora import cargar_lora
from pandora.modelo import Pandora
from pandora.rutas import DIR_PESOS, RUTA_TOKENIZADOR
from pandora.tokenizador import FIN, Tokenizador, formatear_chat

# Frases de prueba fijas, para comparar modelos siempre con lo mismo.
PREGUNTAS = [
    "¿Quién eres?",
    "¿Por qué el cielo es azul?",
    "¿Cuál es la capital de Colombia?",
    "Explica qué es la fotosíntesis.",
    "Dame tres consejos para estudiar mejor.",
]
INICIOS_BASE = ["La fotosíntesis es", "España es un país", "El sistema solar está formado por"]


def anadir_opciones_modelo(parser):
    """Añade las opciones de consola para elegir y ajustar el modelo.

    Ejemplo:
        anadir_opciones_modelo(parser)
    """
    parser.add_argument("--pesos", default=DIR_PESOS / "chat.pth", help="modelo que se va a usar")
    parser.add_argument("--tokenizador", default=RUTA_TOKENIZADOR)
    parser.add_argument("--lora", default=None, help="adaptador LoRA que se pone encima (guia/08)")
    parser.add_argument("--yarn", type=float, default=1.0, help="factor YaRN para textos largos (guia/18)")
    parser.add_argument("--precision_completa", action="store_true",
                        help="en GPU, no reducir el modelo a media precisión")
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")


def cargar_para_usar(parser, args):
    """Carga modelo y tokenizador listos para conversar. Devuelve (modelo, tokenizador).

    Ejemplo:
        modelo, tokenizador = cargar_para_usar(parser, parser.parse_args())
    """
    for ruta in (args.pesos, args.lora):
        if ruta and not Path(ruta).exists():
            parser.error(f"No existe {ruta}. Entrena primero ese modelo.")
    tokenizador = Tokenizador(args.tokenizador)
    ajustes = {"factor_yarn": args.yarn} if args.yarn > 1 else {}
    modelo = Pandora.cargar(args.pesos, **ajustes)
    if args.lora:
        cargar_lora(modelo, args.lora)
    modelo.to(args.dispositivo).eval()
    if str(args.dispositivo).startswith("cuda") and not args.precision_completa:
        modelo.half()  # cada número ocupa la mitad: menos memoria de la tarjeta gráfica
    return modelo, tokenizador


def preparar_entrada(tokenizador, mensajes: list, max_tokens: int, base: bool = False) -> list:
    """Convierte la conversación en ids, olvidando lo más antiguo si no cabe.

    En modo base no hay formato de chat: el modelo solo continúa el último texto.

    Ejemplo:
        ids = preparar_entrada(tokenizador, [{"role": "user", "content": "Hola"}], 512)
    """
    if base:
        return [tokenizador.id_inicio] + tokenizador.codificar(mensajes[-1]["content"])[-max_tokens:]
    mensajes = list(mensajes)
    while True:
        ids = tokenizador.codificar(formatear_chat(mensajes, abrir_respuesta=True))
        if len(ids) <= max_tokens or len(mensajes) == 1:
            return ids[-max_tokens:]
        mensajes = mensajes[1:]


def texto_generado(tokenizador, ids: list) -> str:
    """Decodifica lo escrito por el modelo, dejando visibles <think> y <tool_call>.

    Ejemplo:
        texto_generado(tokenizador, nuevos)
    """
    return tokenizador.decodificar(ids, saltar_especiales=False).replace(FIN, "")


def responder(modelo, tokenizador, mensajes: list, max_tokens: int = 256, base: bool = False,
              al_escribir=None, **muestreo) -> str:
    """Genera la respuesta a una conversación.

    al_escribir(trozo): función opcional que recibe el texto según va saliendo.
    muestreo: temperatura, top_p, penalizacion_repeticion...

    Ejemplo:
        responder(modelo, tokenizador, [{"role": "user", "content": "Hola"}], temperatura=0.5)
    """
    max_tokens = max(1, min(max_tokens, modelo.config.max_posiciones // 2))
    ids = preparar_entrada(tokenizador, mensajes, modelo.config.max_posiciones - max_tokens, base)
    entrada = torch.tensor([ids], device=next(modelo.parameters()).device)
    nuevos, escrito = [], ""

    def avisar(token: int):
        """Entrega la parte nueva del texto sin cortar caracteres a la mitad.

        Ejemplo:
            avisar(145)
        """
        nonlocal escrito
        nuevos.append(token)
        texto = texto_generado(tokenizador, nuevos)
        # "�" indica una letra (por ejemplo, con tilde) repartida en varios tokens.
        if al_escribir and not texto.endswith("�"):
            al_escribir(texto[len(escrito):])
            escrito = texto

    modelo.generar(entrada, max_tokens=max_tokens, id_fin=tokenizador.id_fin, al_generar=avisar, **muestreo)
    return texto_generado(tokenizador, nuevos)
