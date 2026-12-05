"""Conversa con un modelo que puede usar herramientas (calculadora y fecha).

Uso:
    uv run scripts/agente.py                 # conversar
    uv run scripts/agente.py --evaluar 100   # medir cuántas cuentas acierta usándolas

¿Nuevo en el tema? Lee primero guia/17-agentes.md
"""
import argparse

from pandora.conversacion import anadir_opciones_modelo, cargar_para_usar
from pandora.herramientas import conversar_con_herramientas
from pandora.razonamiento import medir_aciertos
from pandora.rutas import DIR_PESOS, RUTA_EXAMEN


def main():
    """Abre el chat con herramientas, o pasa el examen.

    Ejemplo:
        uv run scripts/agente.py --pesos salidas/pesos/agente.pth
    """
    parser = argparse.ArgumentParser(description="Agente con herramientas",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    anadir_opciones_modelo(parser)
    parser.add_argument("--evaluar", type=int, default=0, help="preguntas de examen (0 = conversar)")
    parser.add_argument("--examen", default=RUTA_EXAMEN)
    parser.set_defaults(pesos=DIR_PESOS / "agente.pth")
    args = parser.parse_args()
    modelo, tokenizador = cargar_para_usar(parser, args)

    def contestar(mensajes: list) -> str:
        """Devuelve la última respuesta tras usar las herramientas que hagan falta.

        Ejemplo:
            contestar([{"role": "user", "content": "¿Cuánto es 3 más 4?"}])
        """
        return conversar_con_herramientas(modelo, tokenizador, mensajes, temperatura=0)[-1]["content"]

    if args.evaluar:
        aciertos = medir_aciertos(modelo, tokenizador, args.examen, args.evaluar, contestar)
        print(f"Aciertos con herramientas: {aciertos:.1%} de {args.evaluar} preguntas")
        return
    print("Escribe 'salir' para terminar.\n")
    while True:
        try:
            pregunta = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() == "salir":
            break
        if not pregunta:
            continue
        for mensaje in conversar_con_herramientas(modelo, tokenizador, [{"role": "user", "content": pregunta}],
                                                  temperatura=0)[1:]:
            etiqueta = "Herramienta" if mensaje["role"] == "tool" else "Pandora"
            print(f"{etiqueta}: {mensaje['content']}")


if __name__ == "__main__":
    main()
