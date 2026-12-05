"""PPO (Proximal Policy Optimization) con modelo "actor" y modelo "crítico".

El actor escribe respuestas. El crítico aprende a adivinar qué premio sacará el
actor en cada pregunta. Si una respuesta gana más de lo esperado, se refuerza.
"Proximal" significa que cada cambio se limita para no dar saltos bruscos.

Adaptado de trainer/train_ppo.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/15-ppo.md
"""
import copy

import torch
from torch import nn

from pandora.refuerzo import (
    distancia_a_referencia,
    muestrear_respuestas,
    puntuar_intentos,
)


class ActorCritico(nn.Module):
    """Junta el modelo que escribe (actor) con el que predice premios (crítico).

    Ejemplo:
        pareja = ActorCritico(Pandora.cargar("salidas/pesos/chat.pth"))
    """

    def __init__(self, actor):
        """El crítico empieza como copia del actor, con una salida de un solo número.

        Ejemplo:
            ActorCritico(modelo)
        """
        super().__init__()
        self.actor = actor
        self.critico = copy.deepcopy(actor)
        self.valor = nn.Linear(actor.config.hidden_size, 1)
        nn.init.zeros_(self.valor.weight)
        nn.init.zeros_(self.valor.bias)
        self.config = actor.config

    def estimar_premio(self, ids_pregunta):
        """El crítico adivina el premio antes de ver la respuesta.

        Ejemplo:
            pareja.estimar_premio(torch.tensor([[1, 5, 9]]))  # un número
        """
        estados = self.critico.pensar(ids_pregunta)[0]
        return self.valor(estados[:, -1].float()).squeeze()


def perdida_recortada(nuevas, antiguas, ventajas, recorte: float = 0.2):
    """Refuerza lo bueno, pero sin premiar cambios mayores que el recorte.

    Ejemplo:
        perdida_recortada(torch.zeros(2), torch.zeros(2), torch.tensor([1.0, -1.0]))  # 0
    """
    razon = torch.exp(nuevas - antiguas)
    limitada = torch.clamp(razon, 1 - recorte, 1 + recorte)
    return -torch.min(razon * ventajas, limitada * ventajas).mean()


def crear_perdida_ppo(referencia, tokenizador, opciones, muestrear=muestrear_respuestas):
    """Crea la función de pérdida PPO. Cada tanda de respuestas se aprovecha varias veces.

    Ejemplo:
        entrenar(pareja, dataset, args, calcular_perdida=crear_perdida_ppo(referencia, tokenizador, args))
    """
    referencia.eval().requires_grad_(False)
    guardado = {"usos": 0}

    def calcular(pareja, preguntas, precision):
        """Genera (o reutiliza) respuestas y calcula la pérdida de actor y crítico.

        Ejemplo:
            perdida, metricas = calcular(pareja, [ejemplo], precision)
        """
        dispositivo = next(pareja.parameters()).device
        referencia.to(dispositivo)
        if guardado["usos"] == 0:
            guardado["tandas"] = []
            for pregunta in preguntas:
                intentos = muestrear(pareja.actor, tokenizador, pregunta, opciones)
                with torch.no_grad():
                    antiguas = puntuar_intentos(pareja.actor, intentos, tokenizador.id_relleno, precision)[0]
                    fijas = puntuar_intentos(referencia, intentos, tokenizador.id_relleno, precision)[1]
                guardado["tandas"].append((intentos, antiguas, fijas))
        guardado["usos"] = (guardado["usos"] + 1) % opciones.reutilizar

        perdidas, premios, errores = [], [], []
        for intentos, antiguas, fijas in guardado["tandas"]:
            recompensas = torch.tensor([intento["recompensa"] for intento in intentos], device=dispositivo)
            prompt = intentos[0]["ids"][:intentos[0]["etiquetas"].count(-100)]
            with precision:
                esperado = pareja.estimar_premio(torch.tensor([prompt], device=dispositivo))
            ventajas = recompensas - esperado.detach()  # premio obtenido menos el esperado
            medias, por_token, mascara = puntuar_intentos(pareja.actor, intentos, tokenizador.id_relleno, precision)
            actor = perdida_recortada(medias, antiguas, ventajas, opciones.recorte)
            critico = (esperado.float() - recompensas.mean()) ** 2
            correa = distancia_a_referencia(por_token, fijas, mascara)
            perdidas.append(actor + 0.5 * critico + opciones.coef_referencia * correa)
            premios.append(recompensas.mean().item())
            errores.append(critico.item())
        return torch.stack(perdidas).mean(), {"recompensa": sum(premios) / len(premios),
                                              "error_critico": sum(errores) / len(errores)}

    return calcular
