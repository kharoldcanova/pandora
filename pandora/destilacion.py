"""Destilación: un modelo pequeño (alumno) aprende imitando a uno mayor (maestro).

Además de la respuesta correcta, el alumno ve cuánta probabilidad daba el
maestro a CADA token posible. Esa información es más rica que un "bien o mal".

Adaptado de trainer/train_distillation.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/13-destilacion.md
"""
import torch
import torch.nn.functional as F


def perdida_imitacion(logits_alumno, logits_maestro, mascara, temperatura: float = 1.5):
    """Diferencia (divergencia KL) entre lo que opinan alumno y maestro.

    temperatura mayor que 1 "suaviza" las opiniones, para ver también las
    opciones secundarias del maestro.

    Ejemplo:
        perdida_imitacion(logits_a, logits_m, mascara)  # 0 si son idénticos
    """
    alumno = F.log_softmax(logits_alumno.float() / temperatura, dim=-1)
    maestro = F.log_softmax(logits_maestro.float() / temperatura, dim=-1)
    por_token = F.kl_div(alumno, maestro, log_target=True, reduction="none").sum(-1)
    return (por_token * mascara).sum() / mascara.sum().clamp(min=1) * temperatura ** 2


def crear_perdida_destilacion(maestro, alfa: float = 0.5, temperatura: float = 1.5):
    """Crea la función de pérdida para el bucle de entrenamiento.

    alfa reparte la importancia: 1 = solo los datos, 0 = solo el maestro.

    Ejemplo:
        entrenar(alumno, dataset, args, calcular_perdida=crear_perdida_destilacion(maestro))
    """
    maestro.eval().requires_grad_(False)

    def calcular(modelo, lote, precision):
        """Mezcla la pérdida normal con la de imitar al maestro.

        Ejemplo:
            perdida, metricas = calcular(alumno, (ids, etiquetas), precision)
        """
        ids, etiquetas = lote
        maestro.to(ids.device)
        with precision:
            logits, normal, _ = modelo(ids, etiquetas=etiquetas)
            with torch.no_grad():
                logits_maestro = maestro(ids)[0]
        mascara = (etiquetas[:, 1:] != -100).float()
        imitacion = perdida_imitacion(logits[:, :-1], logits_maestro[:, :-1], mascara, temperatura)
        total = alfa * normal + (1 - alfa) * imitacion
        return total, {"datos": normal.item(), "imitacion": imitacion.item()}

    return calcular
