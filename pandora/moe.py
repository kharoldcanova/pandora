"""MoE (Mixture of Experts, "mezcla de expertos").

En vez de una sola red feed-forward hay varias, los "expertos". Un "enrutador"
decide, para cada token, cuál lo procesa. El modelo tiene más parámetros, pero
en cada token solo trabaja una parte.

Adaptado de MOEFeedForward en model/model_minimind.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/19-moe.md
"""
import torch
import torch.nn.functional as F
from torch import nn


class MezclaDeExpertos(nn.Module):
    """Sustituye al feed-forward por varios expertos y un enrutador.

    Ejemplo:
        red = MezclaDeExpertos(Configuracion(usar_moe=True), FeedForward)
        salida = red(torch.randn(1, 10, 256))
    """

    def __init__(self, config, crear_experto):
        """Crea el enrutador y los expertos. crear_experto(config) construye cada uno.

        Ejemplo:
            MezclaDeExpertos(config, FeedForward)
        """
        super().__init__()
        self.num_expertos = config.num_expertos
        self.expertos_por_token = config.expertos_por_token
        self.coef_auxiliar = config.coef_aux_moe
        self.enrutador = nn.Linear(config.hidden_size, config.num_expertos, bias=False)
        self.expertos = nn.ModuleList([crear_experto(config) for _ in range(config.num_expertos)])
        self.perdida_auxiliar = None

    def forward(self, estados):
        """Envía cada token a sus expertos y combina las respuestas.

        Al entrenar calcula además una "pérdida auxiliar" que empuja a repartir
        el trabajo, para que no lo haga siempre el mismo experto.

        Ejemplo:
            salida = red(estados)  # misma forma que estados
        """
        lote, secuencia, dim = estados.shape
        planos = estados.reshape(-1, dim)
        probabilidades = F.softmax(self.enrutador(planos).float(), dim=-1)
        pesos, elegidos = torch.topk(probabilidades, k=self.expertos_por_token, dim=-1)
        if self.expertos_por_token > 1:
            pesos = pesos / pesos.sum(dim=-1, keepdim=True)
        else:
            # Hacia delante el peso vale 1; el "truco" deja que el enrutador aprenda.
            pesos = pesos - pesos.detach() + 1.0
        salida = torch.zeros_like(planos)
        for numero, experto in enumerate(self.expertos):
            mascara = elegidos == numero
            if mascara.any():
                tokens = mascara.any(dim=-1).nonzero().flatten()
                parte = experto(planos[tokens]) * pesos[mascara].view(-1, 1)
                salida.index_add_(0, tokens, parte.to(salida.dtype))
            elif self.training:
                # Un experto sin trabajo debe participar igualmente (con cero) al entrenar.
                salida[0, 0] += 0 * sum(parametro.sum() for parametro in experto.parameters())
        if self.training:
            carga = F.one_hot(elegidos, self.num_expertos).float().mean(dim=(0, 1))
            self.perdida_auxiliar = ((carga * probabilidades.mean(0)).sum()
                                     * self.num_expertos * self.coef_auxiliar)
        else:
            self.perdida_auxiliar = None
        return salida.view(lote, secuencia, dim)
