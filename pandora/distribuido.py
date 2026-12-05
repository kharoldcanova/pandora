"""Entrenamiento repartido entre varias tarjetas gráficas (o varios procesos).

La herramienta "torchrun" abre varias copias del programa. Cada copia entrena
con una parte distinta de los datos y, tras cada paso, todas ponen en común lo
aprendido (lo hace DistributedDataParallel).

Se activa solo: si no usas torchrun, estas funciones no cambian nada.

¿Nuevo en el tema? Lee primero guia/20-varias-gpu.md
"""
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def iniciar(dispositivo: str):
    """Prepara la comunicación entre copias. Devuelve (número, total, dispositivo).

    Ejemplo:
        numero, total, dispositivo = iniciar("cuda")  # sin torchrun: (0, 1, cuda)
    """
    if "RANK" not in os.environ:
        return 0, 1, torch.device(dispositivo)
    en_gpu = torch.device(dispositivo).type == "cuda"
    dist.init_process_group(backend="nccl" if en_gpu else "gloo")
    if en_gpu:
        tarjeta = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(tarjeta)
        dispositivo = f"cuda:{tarjeta}"
    return dist.get_rank(), dist.get_world_size(), torch.device(dispositivo)


def es_principal() -> bool:
    """True solo en la primera copia: es la única que escribe en pantalla y guarda.

    Ejemplo:
        if es_principal():
            print("hola una sola vez")
    """
    return int(os.environ.get("RANK", 0)) == 0


def repartir(lotes: list, numero: int, total: int) -> list:
    """Da a cada copia su parte de los lotes, todas la misma cantidad.

    Ejemplo:
        repartir([1, 2, 3, 4, 5], numero=1, total=2)  # [2, 4]
    """
    return lotes[: len(lotes) // total * total][numero::total]


def envolver(modelo, dispositivo, total: int):
    """Envuelve el modelo para que las copias sincronicen sus correcciones.

    Ejemplo:
        ejecutable = envolver(modelo, dispositivo, total=2)
    """
    if total == 1:
        return modelo
    tarjetas = [dispositivo.index] if dispositivo.type == "cuda" else None
    return DistributedDataParallel(modelo, device_ids=tarjetas)


def cerrar():
    """Termina la comunicación entre copias, si la había.

    Ejemplo:
        cerrar()
    """
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
