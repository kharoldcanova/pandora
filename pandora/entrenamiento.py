"""Piezas comunes de entrenamiento: semilla, learning rate, checkpoints y bucle.

El ciclo que se repite miles de veces es:

    1. el modelo predice          (forward)
    2. se mide el error           (pérdida o "loss")
    3. se calculan los gradientes (backward): cómo cambiar cada peso para fallar menos
    4. el optimizador ajusta los pesos

Adaptado de trainer/trainer_utils.py y trainer/train_*.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/04-entrenamiento.md
"""
import argparse
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pandora import distribuido
from pandora.modelo import Pandora
from pandora.registro import Registro
from pandora.rutas import (
    DIR_CHECKPOINTS,
    DIR_PESOS,
    DIR_REGISTROS,
    RAIZ,
    RUTA_TOKENIZADOR,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def fijar_semilla(semilla: int):
    """Fija los generadores aleatorios para poder repetir un experimento.

    Ejemplo:
        fijar_semilla(42)
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def tasa_aprendizaje(paso: int, pasos_totales: int, lr: float, calentamiento: float = 0.0) -> float:
    """Learning rate del paso actual: sube linealmente y baja en forma de coseno.

    Es el tamaño de la corrección que se aplica a los pesos. Termina en el 10 % de lr.

    Ejemplo:
        tasa_aprendizaje(500, 1000, 5e-4, calentamiento=0.02)
    """
    subida = max(1, int(calentamiento * pasos_totales)) if calentamiento > 0 else 0
    if subida and paso <= subida:
        return lr * paso / subida
    angulo = math.pi * (paso - subida) / max(1, pasos_totales - subida)
    return lr * (0.1 + 0.45 * (1 + math.cos(angulo)))


def crear_argumentos(descripcion: str, **valores) -> argparse.ArgumentParser:
    """Crea las opciones de consola comunes a los dos entrenamientos.

    Los valores por defecto de cada script se pasan como argumentos con nombre.

    Ejemplo:
        parser = crear_argumentos("Preentrenamiento", datos="datos/preentrenamiento.jsonl",
                                  nombre="preentrenado", epocas=1, batch_size=32,
                                  acumulacion=4, lr=5e-4, max_len=512)
    """
    parser = argparse.ArgumentParser(description=descripcion,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--datos", type=Path, default=RAIZ / valores["datos"], help="archivo JSONL")
    parser.add_argument("--nombre", default=valores["nombre"], help="nombre de los pesos resultantes")
    parser.add_argument("--tokenizador", type=Path, default=RUTA_TOKENIZADOR)
    parser.add_argument("--dir_pesos", type=Path, default=DIR_PESOS)
    parser.add_argument("--dir_checkpoints", type=Path, default=DIR_CHECKPOINTS)
    parser.add_argument("--epocas", type=int, default=valores["epocas"], help="vueltas completas a los datos")
    parser.add_argument("--batch_size", type=int, default=valores["batch_size"], help="ejemplos por lote")
    parser.add_argument("--acumulacion", type=int, default=valores["acumulacion"],
                        help="lotes que se suman antes de actualizar los pesos")
    parser.add_argument("--lr", type=float, default=valores["lr"], help="learning rate máximo")
    parser.add_argument("--calentamiento", type=float, default=0.02, help="fracción de pasos de subida del lr")
    parser.add_argument("--recorte_gradiente", type=float, default=1.0, help="límite a la norma del gradiente")
    parser.add_argument("--max_len", type=int, default=valores["max_len"], help="tokens por ejemplo")
    parser.add_argument("--max_pasos", type=int, default=0, help="cortar antes (0 = sin límite)")
    parser.add_argument("--mostrar_cada", type=int, default=100, help="pasos entre mensajes")
    parser.add_argument("--guardar_cada", type=int, default=1000, help="pasos entre guardados")
    parser.add_argument("--reanudar", action="store_true", help="continuar desde el último checkpoint")
    parser.add_argument("--sobrescribir", action="store_true", help="empezar de nuevo aunque ya haya checkpoint")
    parser.add_argument("--compilar", action="store_true",
                        help="acelerar con torch.compile (tarda más en arrancar)")
    parser.add_argument("--num_workers", type=int, default=4, help="procesos que preparan datos")
    parser.add_argument("--dir_registros", type=Path, default=DIR_REGISTROS, help="dónde anotar las métricas")
    parser.add_argument("--wandb", action="store_true", help="enviar también las métricas a wandb")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def ruta_checkpoint(args) -> Path:
    """Ruta del archivo que permite reanudar un entrenamiento.

    Ejemplo:
        ruta_checkpoint(args)  # salidas/checkpoints/preentrenado.pth
    """
    return args.dir_checkpoints / f"{args.nombre}.pth"


def ruta_pesos(args) -> Path:
    """Ruta de los pesos listos para usar el modelo.

    Ejemplo:
        ruta_pesos(args)  # salidas/pesos/preentrenado.pth
    """
    return args.dir_pesos / f"{args.nombre}.pth"


def comprobar_checkpoint(parser, args):
    """Detiene el script si las opciones chocan con lo que ya hay guardado.

    Evita borrar un entrenamiento sin querer, o reanudar uno que no existe.

    Ejemplo:
        comprobar_checkpoint(parser, parser.parse_args())
    """
    existe = ruta_checkpoint(args).exists()
    if args.reanudar and not existe:
        parser.error(f"No hay checkpoint en {ruta_checkpoint(args)}; quita --reanudar.")
    if existe and not (args.reanudar or args.sobrescribir):
        parser.error(f"Ya existe {ruta_checkpoint(args)}. Usa --reanudar para continuar "
                     "o --sobrescribir para empezar de nuevo.")


def cargar_partida(parser, ruta: Path, **ajustes) -> Pandora:
    """Carga los pesos de los que parte un entrenamiento, o avisa de cómo crearlos.

    Ejemplo:
        modelo = cargar_partida(parser, Path("salidas/pesos/chat.pth"))
    """
    if not ruta.exists():
        parser.error(f"No existe {ruta}. Entrena primero ese modelo (ver la guía) o indica otro con --desde.")
    return Pandora.cargar(ruta, **ajustes)


def anadir_desde(parser, nombre: str):
    """Añade la opción --desde, que indica de qué pesos se parte.

    Ejemplo:
        anadir_desde(parser, "chat")  # por defecto salidas/pesos/chat.pth
    """
    parser.add_argument("--desde", type=Path, default=DIR_PESOS / f"{nombre}.pth", help="pesos de partida")


def guardar_seguro(guardar, destino: Path):
    """Escribe en un archivo temporal y luego lo renombra.

    Así un corte a media escritura no estropea el guardado anterior.

    Ejemplo:
        guardar_seguro(modelo.guardar, Path("salidas/pesos/chat.pth"))
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp")
    guardar(temporal)
    temporal.replace(destino)


def guardar_progreso(modelo, optimizador, escalador, epoca: int, paso: int, args, guardar_pesos,
                     procesos: int = 1):
    """Guarda los pesos para usar el modelo y un checkpoint para reanudar.

    Ejemplo:
        guardar_progreso(modelo, optimizador, escalador, 0, 1000, args, modelo.guardar)
    """
    estado = {
        "config": asdict(modelo.config),
        "modelo": modelo.state_dict(),
        "optimizador": optimizador.state_dict(),
        "escalador": escalador.state_dict(),
        "epoca": epoca,
        "paso": paso,
        "batch_size": args.batch_size,
        "procesos": procesos,
    }
    guardar_seguro(guardar_pesos, ruta_pesos(args))
    guardar_seguro(lambda ruta: torch.save(estado, ruta), ruta_checkpoint(args))


def elegir_precision(en_gpu: bool):
    """Elige el tipo de número "corto" con el que entrenar en la tarjeta gráfica.

    bfloat16 es el preferido. Si la tarjeta no lo calcula de forma nativa (solo
    imitándolo, que es lento), se usa float16. Sin GPU se devuelve float32.

    Ejemplo:
        elegir_precision(en_gpu=True)  # torch.bfloat16 en una RTX 3050
    """
    if not en_gpu:
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def perdida_lenguaje(modelo, lote, precision):
    """La pérdida normal: predecir el siguiente token. Devuelve (pérdida, métricas).

    DPO, destilación, PPO y GRPO usan el mismo bucle cambiando solo esta función.

    Ejemplo:
        perdida, metricas = perdida_lenguaje(modelo, (ids, etiquetas), nullcontext())
    """
    ids, etiquetas = lote
    with precision:
        _, perdida, _ = modelo(ids, etiquetas=etiquetas)
    return perdida, {}


def mover(lote, dispositivo):
    """Envía los tensores de un lote a la tarjeta gráfica; lo demás no cambia.

    Ejemplo:
        ids, etiquetas = mover((ids, etiquetas), torch.device("cuda"))
    """
    if isinstance(lote, torch.Tensor):
        return lote.to(dispositivo, non_blocking=True)
    if isinstance(lote, (tuple, list)):
        return [mover(parte, dispositivo) for parte in lote]
    return lote


def orden_de_epoca(total: int, semilla: int, epoca: int) -> torch.Tensor:
    """Orden en que se leen los ejemplos en una época. Depende solo de la semilla y la época.

    Así reanudar no repite datos, y se puede saber qué ejemplos no llegó a ver
    un entrenamiento cortado con --max_pasos (ver ejemplos_no_vistos).

    Ejemplo:
        orden_de_epoca(5, semilla=42, epoca=0)  # por ejemplo tensor([2, 0, 4, 1, 3])
    """
    return torch.randperm(total, generator=torch.Generator().manual_seed(semilla + epoca))


def ejemplos_no_vistos(total: int, cantidad: int, semilla: int = 42) -> list:
    """Los últimos ejemplos que se leerían en la primera época.

    Un entrenamiento cortado antes de terminar esa época nunca los vio, así que
    sirven de examen justo: mide si el modelo generaliza, no si memoriza.

    Ejemplo:
        indices = ejemplos_no_vistos(len(dataset), cantidad=2000)
    """
    return orden_de_epoca(total, semilla, 0)[-cantidad:].tolist()


@torch.no_grad()
def perdida_media(modelo, dataset, indices: list, batch_size: int = 32) -> float:
    """Pérdida media del modelo en los ejemplos indicados, sin entrenar.

    Es el "examen": cuanto más baja, mejor predice el siguiente token.

    Ejemplo:
        perdida_media(modelo, dataset, ejemplos_no_vistos(len(dataset), 2000))  # p. ej. 3.58
    """
    dispositivo = next(modelo.parameters()).device
    entrenando = modelo.training
    modelo.eval()
    total, tokens = 0.0, 0
    for inicio in range(0, len(indices), batch_size):
        ids, etiquetas = (torch.stack(partes).to(dispositivo)
                          for partes in zip(*(dataset[i] for i in indices[inicio:inicio + batch_size])))
        with torch.autocast(dispositivo.type, enabled=dispositivo.type == "cuda"):
            perdida = modelo(ids, etiquetas=etiquetas)[1]
        # Se pondera por tokens que cuentan, para que un lote corto no pese igual que uno largo.
        cuentan = int((etiquetas[:, 1:] != -100).sum())
        total, tokens = total + perdida.item() * cuentan, tokens + cuentan
    modelo.train(entrenando)
    return total / max(tokens, 1)


def entrenar(modelo, dataset, args, calcular_perdida=perdida_lenguaje, guardar_pesos=None, agrupar=None):
    """Bucle de entrenamiento usado por todos los scripts.

    Incluye: precisión mixta (menos memoria), acumulación de gradiente (simula
    lotes grandes), recorte de gradiente (evita saltos bruscos), registro de
    métricas, reanudación y reparto entre varias tarjetas.

    calcular_perdida(modelo, lote, precision): devuelve (pérdida, métricas).
    guardar_pesos(ruta): cómo guardar el resultado (por defecto, modelo.guardar).
    agrupar: cómo juntar ejemplos en un lote (por defecto, apilar tensores).

    Ejemplo:
        entrenar(modelo, DatasetChat(args.datos, tokenizador, args.max_len), args)
    """
    numero, procesos, dispositivo = distribuido.iniciar(args.dispositivo)
    principal = distribuido.es_principal()
    modelo.to(dispositivo).train()
    en_gpu = dispositivo.type == "cuda"
    # Optimizaciones: cada una está explicada en guia/06-optimizaciones.md
    tipo = elegir_precision(en_gpu)
    precision_mixta = torch.autocast("cuda", dtype=tipo) if en_gpu else nullcontext()
    escalador = torch.amp.GradScaler("cuda", enabled=en_gpu and tipo == torch.float16)
    entrenables = [parametro for parametro in modelo.parameters() if parametro.requires_grad]
    optimizador = torch.optim.AdamW(entrenables, lr=args.lr, fused=en_gpu)

    epoca_inicial, paso_inicial = 0, 0
    if args.reanudar:
        estado = torch.load(ruta_checkpoint(args), map_location="cpu")
        modelo.load_state_dict(estado["modelo"])
        optimizador.load_state_dict(estado["optimizador"])
        if estado["escalador"]:
            escalador.load_state_dict(estado["escalador"])
        epoca_inicial = estado["epoca"]
        ejemplos_hechos = estado["paso"] * estado["batch_size"] * estado.get("procesos", 1)
        paso_inicial = ejemplos_hechos // (args.batch_size * procesos)

    if args.compilar and modelo.config.usar_moe:
        print("MoE no se puede compilar bien: se entrena sin --compilar.")
    elif args.compilar:
        # PyTorch traduce el modelo a código más rápido. Se hace "dentro" del mismo
        # objeto, así los archivos guardados no cambian y se puede reanudar sin problema.
        modelo.compile()
        if principal:
            print("Compilación activada: los primeros pasos tardarán más.")
    ejecutable = distribuido.envolver(modelo, dispositivo, procesos)

    pasos_por_epoca = math.ceil(len(dataset) / args.batch_size)
    if procesos > 1:
        pasos_por_epoca = pasos_por_epoca // procesos
    pasos_totales = pasos_por_epoca * args.epocas
    registro = None
    if principal:
        if args.reanudar:
            print(f"Reanudando en la época {epoca_inicial + 1}, paso {paso_inicial}")
        total = sum(parametro.numel() for parametro in modelo.parameters())
        print(f"Modelo: {total / 1e6:.2f}M parámetros ({sum(p.numel() for p in entrenables) / 1e6:.2f}M "
              f"se entrenan) | {len(dataset):,} ejemplos | {pasos_por_epoca:,} pasos por época")
        registro = Registro(args.dir_registros / f"{args.nombre}.jsonl", continuar=args.reanudar,
                            usar_wandb=args.wandb, ajustes={k: str(v) for k, v in vars(args).items()})

    hechos = 0
    for epoca in range(epoca_inicial, args.epocas):
        orden = orden_de_epoca(len(dataset), args.semilla, epoca)
        saltar = paso_inicial if epoca == epoca_inicial else 0
        lotes = [lote.tolist() for lote in orden.split(args.batch_size)]
        lotes = distribuido.repartir(lotes, numero, procesos)[saltar:]
        cargador = DataLoader(dataset, batch_sampler=lotes, num_workers=args.num_workers,
                              pin_memory=en_gpu, collate_fn=agrupar)
        reloj, tokens_vistos, ultimo_guardado = time.time(), 0, saltar

        for paso, lote in enumerate(cargador, start=saltar + 1):
            lote = mover(lote, dispositivo)
            lr = tasa_aprendizaje(epoca * pasos_por_epoca + paso, pasos_totales, args.lr, args.calentamiento)
            for grupo in optimizador.param_groups:
                grupo["lr"] = lr

            perdida, metricas = calcular_perdida(ejecutable, lote, precision_mixta)
            escalador.scale(perdida / args.acumulacion).backward()
            if isinstance(lote[0], torch.Tensor):
                tokens_vistos += lote[0].numel() * procesos
            hechos += 1

            fin_de_epoca = paso == pasos_por_epoca
            limite = args.max_pasos and hechos >= args.max_pasos
            actualizar = paso % args.acumulacion == 0 or fin_de_epoca or limite
            if actualizar:
                escalador.unscale_(optimizador)
                torch.nn.utils.clip_grad_norm_(entrenables, args.recorte_gradiente)
                escalador.step(optimizador)
                escalador.update()
                optimizador.zero_grad(set_to_none=True)

            if principal and (paso % args.mostrar_cada == 0 or fin_de_epoca or limite):
                transcurrido = time.time() - reloj
                velocidad = tokens_vistos / transcurrido
                restante = (pasos_por_epoca - paso) * transcurrido / (paso - saltar) / 60
                extras = "".join(f" | {nombre} {valor:.3f}" for nombre, valor in metricas.items())
                ritmo = f" | {velocidad:,.0f} tokens/s" if tokens_vistos else ""
                print(f"época {epoca + 1}/{args.epocas} paso {paso}/{pasos_por_epoca} | "
                      f"pérdida {perdida.item():.4f}{extras} | lr {lr:.2e}{ritmo} | "
                      f"faltan {restante:.0f} min de época", flush=True)
                registro.anotar({"paso": epoca * pasos_por_epoca + paso, "perdida": perdida.item(),
                                 "lr": lr, **metricas})

            # Solo se guarda justo después de actualizar, para no perder gradientes acumulados.
            if actualizar and (paso - ultimo_guardado >= args.guardar_cada or fin_de_epoca or limite):
                if principal:
                    guardar_progreso(modelo, optimizador, escalador, epoca, paso, args,
                                     guardar_pesos or modelo.guardar, procesos)
                ultimo_guardado = paso
            if limite:
                break
        if args.max_pasos and hechos >= args.max_pasos:
            break
    if principal:
        registro.cerrar()
        motivo = "Detenido por --max_pasos" if args.max_pasos and hechos >= args.max_pasos else "Entrenamiento terminado"
        print(f"{motivo}. Pesos en {ruta_pesos(args)}")
    distribuido.cerrar()
