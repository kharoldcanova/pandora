"""GRPO (Group Relative Policy Optimization).

Para cada pregunta se prueban varias respuestas. Cada una se compara con la
media de su grupo: las mejores que la media se refuerzan y las peores se
debilitan. No hace falta ningún modelo extra que juzgue.

Adaptado de trainer/train_grpo.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/16-grpo.md
"""
import torch

from pandora.refuerzo import (
    distancia_a_referencia,
    muestrear_respuestas,
    puntuar_intentos,
)


def ventajas_de_grupo(recompensas):
    """Cuánto mejor (+) o peor (-) que la media de su grupo es cada respuesta.

    Ejemplo:
        ventajas_de_grupo(torch.tensor([1.0, 0.0]))  # positivo, negativo
    """
    # El 0.1 evita agrandar diferencias insignificantes cuando casi todas puntúan igual.
    return (recompensas - recompensas.mean()) / (recompensas.std(unbiased=False) + 0.1)


def crear_perdida_grpo(referencia, tokenizador, opciones, muestrear=muestrear_respuestas):
    """Crea la función de pérdida GRPO.

    muestrear permite cambiar cómo se generan los intentos (lo usa el agente).

    Ejemplo:
        calcular = crear_perdida_grpo(referencia, tokenizador, args)
        entrenar(modelo, dataset, args, calcular_perdida=calcular, agrupar=list)
    """
    referencia.eval().requires_grad_(False)

    def calcular(modelo, preguntas, precision):
        """Genera intentos, los puntúa y refuerza los que superan a su grupo.

        Ejemplo:
            perdida, metricas = calcular(modelo, [ejemplo], precision)
        """
        referencia.to(next(modelo.parameters()).device)
        perdidas, premios = [], []
        for pregunta in preguntas:
            intentos = muestrear(modelo, tokenizador, pregunta, opciones)
            recompensas = torch.tensor([intento["recompensa"] for intento in intentos],
                                       device=next(modelo.parameters()).device)
            medias, por_token, mascara = puntuar_intentos(modelo, intentos, tokenizador.id_relleno, precision)
            with torch.no_grad():
                por_token_ref = puntuar_intentos(referencia, intentos, tokenizador.id_relleno, precision)[1]
            ventajas = ventajas_de_grupo(recompensas)
            correa = distancia_a_referencia(por_token, por_token_ref, mascara)
            perdidas.append(-(ventajas * medias).mean() + opciones.coef_referencia * correa)
            premios.append(recompensas.mean().item())
        return torch.stack(perdidas).mean(), {"recompensa": sum(premios) / len(premios)}

    return calcular
