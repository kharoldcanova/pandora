"""Paso 5: conversa con tu modelo.

Adaptado de eval_llm.py de MiniMind (Apache 2.0).

Uso:
    uv run scripts/chatear.py                                   # chat interactivo
    uv run scripts/chatear.py --pruebas                         # preguntas de ejemplo
    uv run scripts/chatear.py --pesos salidas/pesos/preentrenado.pth --base   # solo continuar texto

¿Nuevo en el tema? Lee primero guia/05-chat.md
"""
import argparse
import time

from pandora.conversacion import anadir_opciones_modelo, cargar_para_usar, responder

PREGUNTAS = [
    "¿Quién eres?",
    "¿Por qué el cielo es azul?",
    "¿Cuál es la capital de Colombia?",
    "Explica qué es la fotosíntesis.",
    "Dame tres consejos para estudiar mejor.",
]
INICIOS_BASE = ["La fotosíntesis es", "España es un país", "El sistema solar está formado por"]


def contestar_en_pantalla(modelo, tokenizador, historial: list, args) -> str:
    """Genera la respuesta y la va escribiendo en pantalla mientras se produce.

    Ejemplo:
        texto = contestar_en_pantalla(modelo, tokenizador, [{"role": "user", "content": "Hola"}], args)
    """
    trozos = []

    def mostrar(trozo: str):
        """Imprime un fragmento y lo cuenta.

        Ejemplo:
            mostrar("Hola")
        """
        trozos.append(trozo)
        print(trozo, end="", flush=True)

    reloj = time.time()
    texto = responder(modelo, tokenizador, historial, max_tokens=args.max_tokens, base=args.base,
                      al_escribir=mostrar, temperatura=args.temperatura, top_p=args.top_p,
                      penalizacion_repeticion=args.penalizacion)
    cantidad = len(tokenizador.codificar(texto))
    print(f"\n  [{cantidad} tokens, {cantidad / max(time.time() - reloj, 1e-9):.0f} tokens/s]\n")
    return texto


def main():
    """Carga el modelo y abre el chat (o ejecuta las preguntas de prueba).

    Ejemplo:
        uv run scripts/chatear.py --temperatura 0.6 --turnos 3
    """
    parser = argparse.ArgumentParser(description="Conversa con Pandora",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_opciones_modelo(parser)
    parser.add_argument("--pruebas", action="store_true", help="responder preguntas de ejemplo y salir")
    parser.add_argument("--base", action="store_true", help="modo continuar texto (modelo preentrenado)")
    parser.add_argument("--turnos", type=int, default=0, help="turnos anteriores que recuerda")
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--temperatura", type=float, default=0.7, help="0 = siempre lo más probable")
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--penalizacion", type=float, default=1.1, help="penalización por repetirse")
    args = parser.parse_args()

    modelo, tokenizador = cargar_para_usar(parser, args)
    total = sum(parametro.numel() for parametro in modelo.parameters())
    print(f"Pandora lista ({total / 1e6:.1f}M parámetros). Escribe 'salir' para terminar.\n")

    preguntas = iter(INICIOS_BASE if args.base else PREGUNTAS) if args.pruebas else None
    historial = []
    while True:
        try:
            if preguntas:
                pregunta = next(preguntas)
                print(f"Tú: {pregunta}")
            else:
                pregunta = input("Tú: ").strip()
        except (StopIteration, EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() == "salir":
            break
        if not pregunta:
            continue
        historial = historial[-2 * args.turnos:] if args.turnos else []
        historial.append({"role": "user", "content": pregunta})
        print("Pandora: " + (pregunta if args.base else ""), end="", flush=True)
        respuesta = contestar_en_pantalla(modelo, tokenizador, historial, args)
        historial.append({"role": "assistant", "content": respuesta})


if __name__ == "__main__":
    main()
