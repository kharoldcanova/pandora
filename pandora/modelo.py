"""El modelo Pandora: un Transformer "decoder-only" escrito en PyTorch puro.

Recorrido de los datos (léelo junto al código):

    ids de tokens -> embedding -> N bloques (atención + red feed-forward) -> norma -> logits

Los "logits" son una puntuación por cada token del vocabulario: cuanto más alta,
más probable cree el modelo que sea el siguiente token.

Adaptado de model/model_minimind.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/03-modelo.md
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from pandora.moe import MezclaDeExpertos
from pandora.yarn import estirar_frecuencias


@dataclass
class Configuracion:
    """Hiperparámetros que definen la forma del modelo.

    Ejemplo:
        config = Configuracion(hidden_size=256, num_capas=8)
    """

    vocab_size: int = 6400          # número de tokens distintos que conoce el modelo
    hidden_size: int = 256          # tamaño del vector que representa cada token
    num_capas: int = 8              # número de bloques Transformer apilados
    num_cabezas: int = 0            # cabezas de atención para las consultas (Q); 0 = una por cada 32 de ancho
    num_cabezas_kv: int = 0         # cabezas para claves y valores (K, V); 0 = la mitad. Ver repetir_kv
    intermediate_size: int = 0      # ancho interno del feed-forward (0 = calcularlo)
    max_posiciones: int = 4096      # longitud máxima de secuencia
    rope_theta: float = 1e6         # base de las frecuencias de RoPE
    rms_norm_eps: float = 1e-6      # evita dividir entre cero en RMSNorm
    dropout: float = 0.0            # fracción de activaciones apagadas al entrenar
    atencion_rapida: bool = True    # usar la atención optimizada de PyTorch cuando se pueda
    usar_moe: bool = False          # mezcla de expertos en lugar de un solo feed-forward
    num_expertos: int = 4           # cuántos expertos hay (solo con usar_moe)
    expertos_por_token: int = 1     # cuántos trabajan en cada token
    coef_aux_moe: float = 5e-4      # fuerza con la que se pide repartir el trabajo
    factor_yarn: float = 1.0        # mayor que 1: estirar posiciones para textos largos
    longitud_original_yarn: int = 512  # longitud de los textos con los que se entrenó

    def __post_init__(self):
        """Completa los valores derivados y comprueba que las dimensiones encajen.

        Ejemplo:
            Configuracion(hidden_size=256).intermediate_size  # 832
            Configuracion(hidden_size=192).num_cabezas        # 6
        """
        if not self.intermediate_size:
            self.intermediate_size = math.ceil(self.hidden_size * math.pi / 64) * 64
        if not self.num_cabezas:
            # Cada cabeza mira el texto con un vector de 32 números. Así, al hacer
            # el modelo más estrecho, hay menos cabezas pero ninguna se queda diminuta.
            if self.hidden_size % 32:
                raise ValueError("hidden_size debe ser múltiplo de 32 (o indica num_cabezas)")
            self.num_cabezas = self.hidden_size // 32
        if not self.num_cabezas_kv:
            # La mitad si se puede repartir en parejas; si no, una por cabeza.
            self.num_cabezas_kv = self.num_cabezas // 2 if self.num_cabezas % 2 == 0 else self.num_cabezas
        if self.hidden_size % self.num_cabezas:
            raise ValueError("hidden_size debe ser múltiplo de num_cabezas")
        if self.num_cabezas % self.num_cabezas_kv:
            raise ValueError("num_cabezas debe ser múltiplo de num_cabezas_kv")

    @property
    def head_dim(self) -> int:
        """Tamaño del vector que procesa cada cabeza de atención.

        Ejemplo:
            Configuracion(hidden_size=256, num_cabezas=8).head_dim  # 32
        """
        return self.hidden_size // self.num_cabezas


class RMSNorm(nn.Module):
    """Normalización por la raíz de la media cuadrática.

    Reescala cada vector para que sus valores tengan una magnitud estable, lo que
    hace que el entrenamiento no se descontrole.

    Ejemplo:
        norma = RMSNorm(256)
        salida = norma(torch.randn(2, 10, 256))  # misma forma que la entrada
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        """Crea el vector de escala aprendible, que empieza en unos.

        Ejemplo:
            RMSNorm(256, eps=1e-6)
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, estados):
        """Normaliza la última dimensión de estados y aplica la escala aprendida.

        Ejemplo:
            y = RMSNorm(4)(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        """
        normalizados = estados.float()
        normalizados = normalizados * torch.rsqrt(normalizados.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * normalizados).type_as(estados)


def precalcular_rope(dim: int, longitud: int, base: float = 1e6, factor_yarn: float = 1.0,
                     longitud_original: int = 512):
    """Calcula los cosenos y senos de RoPE (Rotary Position Embedding).

    La atención por sí sola no sabe en qué orden van los tokens. RoPE se lo indica
    "girando" los vectores un ángulo que depende de la posición.

    Ejemplo:
        cos, sin = precalcular_rope(dim=32, longitud=512)  # cada uno: (512, 32)
    """
    frecuencias = 1.0 / (base ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    if factor_yarn > 1.0:
        frecuencias = estirar_frecuencias(frecuencias, dim, base, factor_yarn, longitud_original)
    angulos = torch.outer(torch.arange(longitud), frecuencias).float()
    cos = torch.cat([angulos.cos(), angulos.cos()], dim=-1)
    sin = torch.cat([angulos.sin(), angulos.sin()], dim=-1)
    return cos, sin


def rotar_mitad(tensor):
    """Intercambia las dos mitades del último eje, cambiando el signo de una.

    Ejemplo:
        rotar_mitad(torch.tensor([1, 2, 3, 4]))  # tensor([-3, -4, 1, 2])
    """
    mitad = tensor.shape[-1] // 2
    return torch.cat((-tensor[..., mitad:], tensor[..., :mitad]), dim=-1)


def aplicar_rope(consultas, claves, cos, sin):
    """Aplica la rotación posicional a las consultas (Q) y las claves (K).

    consultas y claves tienen forma (lote, secuencia, cabezas, head_dim).

    Ejemplo:
        consultas, claves = aplicar_rope(consultas, claves, cos[:largo], sin[:largo])
    """
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    consultas_rotadas = (consultas * cos + rotar_mitad(consultas) * sin).to(consultas.dtype)
    claves_rotadas = (claves * cos + rotar_mitad(claves) * sin).to(claves.dtype)
    return consultas_rotadas, claves_rotadas


def repetir_kv(tensor, repeticiones: int):
    """Repite las cabezas de claves/valores para igualar el número de cabezas Q.

    Usar menos cabezas K y V que Q se llama "Grouped Query Attention" y ahorra
    parámetros y memoria.

    Ejemplo:
        repetir_kv(torch.randn(1, 5, 4, 32), 2).shape  # (1, 5, 8, 32)
    """
    if repeticiones == 1:
        return tensor
    lote, secuencia, cabezas, dim = tensor.shape
    tensor = tensor[:, :, :, None, :].expand(lote, secuencia, cabezas, repeticiones, dim)
    return tensor.reshape(lote, secuencia, cabezas * repeticiones, dim)


class Atencion(nn.Module):
    """Auto-atención causal: cada token mira a los anteriores y recoge información.

    Cada token genera una consulta Q ("qué busco"), una clave K ("qué ofrezco") y
    un valor V ("qué entrego"). "Causal" significa que no puede mirar al futuro.

    Ejemplo:
        atencion = Atencion(Configuracion())
    """

    def __init__(self, config: Configuracion):
        """Crea las proyecciones Q, K, V y la de salida.

        Ejemplo:
            Atencion(Configuracion(hidden_size=256, num_cabezas=8, num_cabezas_kv=4))
        """
        super().__init__()
        self.num_cabezas = config.num_cabezas
        self.num_cabezas_kv = config.num_cabezas_kv
        self.repeticiones = config.num_cabezas // config.num_cabezas_kv
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.atencion_rapida = config.atencion_rapida
        self.q_proj = nn.Linear(config.hidden_size, config.num_cabezas * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_cabezas_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_cabezas_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_cabezas * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, estados, cos, sin, cache=None, usar_cache=False):
        """Calcula la atención y devuelve (salida, nueva_cache).

        La "cache KV" guarda las claves y valores ya calculados para que, al
        generar texto, solo haya que procesar el token nuevo.

        Ejemplo:
            salida, cache = atencion(estados, cos, sin, usar_cache=True)
        """
        lote, secuencia, _ = estados.shape
        consultas = self.q_proj(estados).view(lote, secuencia, self.num_cabezas, self.head_dim)
        claves = self.k_proj(estados).view(lote, secuencia, self.num_cabezas_kv, self.head_dim)
        valores = self.v_proj(estados).view(lote, secuencia, self.num_cabezas_kv, self.head_dim)
        consultas, claves = self.q_norm(consultas), self.k_norm(claves)
        consultas, claves = aplicar_rope(consultas, claves, cos, sin)
        if cache is not None:
            claves = torch.cat([cache[0], claves], dim=1)
            valores = torch.cat([cache[1], valores], dim=1)
        nueva_cache = (claves, valores) if usar_cache else None

        # Pasamos a (lote, cabezas, secuencia, head_dim) para operar cabeza por cabeza.
        consultas = consultas.transpose(1, 2)
        claves = repetir_kv(claves, self.repeticiones).transpose(1, 2)
        valores = repetir_kv(valores, self.repeticiones).transpose(1, 2)

        # La versión rápida sirve en dos casos: leer un texto desde cero (con la
        # máscara que tapa el futuro) o añadir un solo token nuevo, que puede mirar
        # todo lo anterior y por eso no necesita máscara.
        if self.atencion_rapida and (cache is None or secuencia == 1):
            salida = F.scaled_dot_product_attention(
                consultas, claves, valores, dropout_p=self.dropout if self.training else 0.0,
                is_causal=secuencia > 1
            )
        else:
            # La misma operación escrita paso a paso: softmax(Q·K / raíz(d)) · V
            puntuaciones = (consultas @ claves.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            mascara = torch.full((secuencia, secuencia), float("-inf"), device=estados.device).triu(1)
            puntuaciones[:, :, :, -secuencia:] += mascara  # prohíbe mirar al futuro
            pesos = self.attn_dropout(F.softmax(puntuaciones, dim=-1).type_as(consultas))
            salida = pesos @ valores

        salida = salida.transpose(1, 2).reshape(lote, secuencia, -1)
        return self.resid_dropout(self.o_proj(salida)), nueva_cache


class FeedForward(nn.Module):
    """Red que transforma cada token por separado (variante SwiGLU).

    Ejemplo:
        red = FeedForward(Configuracion())
        salida = red(torch.randn(1, 10, 256))
    """

    def __init__(self, config: Configuracion):
        """Crea las tres capas lineales de la red.

        Ejemplo:
            FeedForward(Configuracion(hidden_size=256))
        """
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, estados):
        """Expande, filtra con una "compuerta" SiLU y vuelve al tamaño original.

        Ejemplo:
            y = red(estados)  # misma forma que estados
        """
        return self.down_proj(F.silu(self.gate_proj(estados)) * self.up_proj(estados))


class Bloque(nn.Module):
    """Un bloque Transformer: atención y feed-forward, cada uno con atajo residual.

    Ejemplo:
        bloque = Bloque(Configuracion())
    """

    def __init__(self, config: Configuracion):
        """Crea las dos subcapas y sus normalizaciones.

        Ejemplo:
            Bloque(Configuracion())
        """
        super().__init__()
        self.atencion = Atencion(config)
        self.norma_atencion = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norma_red = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.red = MezclaDeExpertos(config, FeedForward) if config.usar_moe else FeedForward(config)

    def forward(self, estados, cos, sin, cache=None, usar_cache=False):
        """Procesa estados y devuelve (salida, nueva_cache).

        Sumar la entrada a la salida (conexión residual) permite apilar muchas capas.

        Ejemplo:
            estados, cache = bloque(estados, cos, sin)
        """
        salida, nueva_cache = self.atencion(self.norma_atencion(estados), cos, sin, cache, usar_cache)
        estados = estados + salida
        estados = estados + self.red(self.norma_red(estados))
        return estados, nueva_cache


class Pandora(nn.Module):
    """El modelo de lenguaje completo.

    Ejemplo:
        modelo = Pandora(Configuracion())
        logits, perdida, _ = modelo(ids, etiquetas=ids)
    """

    def __init__(self, config: Configuracion = None):
        """Construye el embedding, los bloques y la capa de salida.

        Ejemplo:
            Pandora(Configuracion(num_capas=4))
        """
        super().__init__()
        self.config = config or Configuracion()
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.dropout = nn.Dropout(self.config.dropout)
        self.bloques = nn.ModuleList([Bloque(self.config) for _ in range(self.config.num_capas)])
        self.norma_final = RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.salida = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.apply(self._iniciar_pesos)
        # "Pesos compartidos": la capa de salida reutiliza la tabla del embedding.
        self.salida.weight = self.embedding.weight
        cos, sin = precalcular_rope(self.config.head_dim, self.config.max_posiciones, self.config.rope_theta,
                                    self.config.factor_yarn, self.config.longitud_original_yarn)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _iniciar_pesos(modulo):
        """Inicializa los pesos con valores aleatorios pequeños antes de entrenar.

        Ejemplo:
            modelo.apply(Pandora._iniciar_pesos)
        """
        if isinstance(modulo, (nn.Linear, nn.Embedding)):
            nn.init.normal_(modulo.weight, mean=0.0, std=0.02)

    def num_parametros(self) -> int:
        """Cuenta los parámetros del modelo (los compartidos una sola vez).

        Ejemplo:
            print(f"{Pandora().num_parametros() / 1e6:.1f}M")
        """
        return sum(parametro.numel() for parametro in self.parameters())

    def pensar(self, ids, caches=None, usar_cache=False):
        """Pasa los tokens por todos los bloques. Devuelve (estados, caches).

        Los "estados" son la descripción final de cada token, antes de puntuar.

        Ejemplo:
            estados, _ = modelo.pensar(ids)  # forma (lote, secuencia, hidden_size)
        """
        caches = caches or [None] * len(self.bloques)
        inicio = caches[0][0].shape[1] if caches[0] is not None else 0
        fin = inicio + ids.shape[1]
        if fin > self.config.max_posiciones:
            raise ValueError(f"La secuencia supera max_posiciones ({self.config.max_posiciones})")
        estados = self.dropout(self.embedding(ids))
        cos, sin = self.cos[inicio:fin], self.sin[inicio:fin]
        nuevas_caches = []
        for bloque, cache in zip(self.bloques, caches):
            estados, nueva = bloque(estados, cos, sin, cache, usar_cache)
            nuevas_caches.append(nueva)
        return self.norma_final(estados), nuevas_caches

    def forward(self, ids, etiquetas=None, caches=None, usar_cache=False, solo_ultimo=False):
        """Devuelve (logits, pérdida, caches).

        ids: enteros de forma (lote, secuencia).
        etiquetas: igual forma; las posiciones con -100 no cuentan para la pérdida.
        solo_ultimo: puntúa solo la última posición. Al escribir texto es lo único
        que se necesita, así que ahorra cuentas y memoria (ver guia/06-optimizaciones.md).

        Ejemplo:
            logits, perdida, _ = modelo(ids, etiquetas=ids)
            perdida.backward()
        """
        estados, nuevas_caches = self.pensar(ids, caches, usar_cache)
        if solo_ultimo and etiquetas is None:
            estados = estados[:, -1:]
        logits = self.salida(estados)

        perdida = None
        if etiquetas is not None:
            # La predicción en la posición i se compara con el token i+1.
            predicciones = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            objetivos = etiquetas[:, 1:].reshape(-1)
            perdida = F.cross_entropy(predicciones.float(), objetivos, ignore_index=-100)
            if self.config.usar_moe and self.training:
                perdida = perdida + sum(bloque.red.perdida_auxiliar for bloque in self.bloques)
        return logits, perdida, nuevas_caches

    def generar(self, ids, max_tokens=256, temperatura=0.8, top_p=0.9, top_k=50,
                penalizacion_repeticion=1.0, id_fin=None, al_generar=None):
        """Escribe texto token a token a partir de un inicio. Devuelve los ids nuevos.

        temperatura: 0 elige siempre el token más probable; más alta, más variedad.
        top_k / top_p: descartan los tokens poco probables antes del sorteo.
        penalizacion_repeticion: castiga los tokens que el modelo ya escribió en ESTA
        respuesta, para que no entre en bucles. Lo que hay en la entrada no se castiga:
        si el usuario dijo su nombre, el modelo debe poder repetirlo.
        al_generar: función opcional que recibe cada token nuevo (para mostrarlo).

        Ejemplo:
            nuevos = modelo.generar(ids, max_tokens=50, id_fin=tokenizador.id_fin)
        """
        return self.generar_varias(ids, 1, max_tokens, temperatura, top_p, top_k,
                                   penalizacion_repeticion, id_fin, al_generar)[0]

    @torch.no_grad()
    def generar_varias(self, ids, copias, max_tokens=256, temperatura=0.8, top_p=0.9, top_k=50,
                       penalizacion_repeticion=1.0, id_fin=None, al_generar=None):
        """Escribe varias continuaciones distintas del mismo inicio, a la vez.

        Lo usa el aprendizaje por refuerzo para comparar respuestas.

        Ejemplo:
            respuestas = modelo.generar_varias(ids, copias=4, id_fin=tokenizador.id_fin)  # 4 listas
        """
        entrenando = self.training
        self.eval()
        max_tokens = min(max_tokens, self.config.max_posiciones - ids.shape[1])
        entrada, caches = ids.repeat(copias, 1), None
        generadas = [[] for _ in range(copias)]  # también sirven para la penalización por repetición
        activas = [True] * copias
        for _ in range(max_tokens):
            logits, _, caches = self(entrada, caches=caches, usar_cache=True, solo_ultimo=True)
            siguientes = []
            for copia in range(copias):
                siguiente = id_fin
                if activas[copia]:
                    siguiente = elegir_token(logits[copia, -1].float(), generadas[copia], temperatura,
                                             top_p, top_k, penalizacion_repeticion)
                    activas[copia] = siguiente != id_fin
                    if activas[copia]:
                        generadas[copia].append(siguiente)
                        if al_generar:
                            al_generar(siguiente)
                siguientes.append(siguiente)
            if not any(activas):
                break
            entrada = torch.tensor(siguientes, device=ids.device).view(copias, 1)
        self.train(entrenando)
        return generadas

    def guardar(self, ruta):
        """Guarda la configuración y los pesos (en float16, para ocupar la mitad).

        Ejemplo:
            modelo.guardar("pesos/preentrenado.pth")
        """
        pesos = {nombre: tensor.detach().half().cpu() for nombre, tensor in self.state_dict().items()}
        pesos["salida.weight"] = pesos["embedding.weight"]  # es la misma tabla: se escribe una vez
        torch.save({"config": asdict(self.config), "modelo": pesos}, ruta)

    @classmethod
    def cargar(cls, ruta, dispositivo="cpu", **ajustes):
        """Reconstruye un modelo guardado. "ajustes" cambia opciones que no tocan pesos.

        Ejemplo:
            modelo = Pandora.cargar("pesos/chat.pth", "cuda", factor_yarn=4)
        """
        datos = torch.load(ruta, map_location="cpu")
        modelo = cls(Configuracion(**{**datos["config"], **ajustes}))
        modelo.load_state_dict(datos["modelo"])
        return modelo.to(dispositivo)


def elegir_token(logits, historial, temperatura=0.8, top_p=0.9, top_k=50, penalizacion_repeticion=1.0):
    """Elige el siguiente token a partir de los logits (técnicas de muestreo).

    Ejemplo:
        token = elegir_token(logits, historial=[1, 5, 9], temperatura=0.7)
    """
    logits = logits.clone()
    if penalizacion_repeticion != 1.0 and historial:  # al empezar la respuesta aún no hay nada que castigar
        vistos = torch.tensor(sorted(set(historial)), device=logits.device)
        valores = logits[vistos]
        logits[vistos] = torch.where(valores > 0, valores / penalizacion_repeticion,
                                     valores * penalizacion_repeticion)
    if temperatura <= 0:
        return int(logits.argmax())
    logits = logits / temperatura
    if top_k > 0:
        umbral = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < umbral] = float("-inf")
    if top_p < 1.0:
        ordenados, indices = torch.sort(logits, descending=True)
        sobran = torch.cumsum(F.softmax(ordenados, dim=-1), dim=-1) > top_p
        sobran = F.pad(sobran[:-1], (1, 0), value=False)  # el primero que cruza el umbral se queda
        logits[indices[sobran]] = float("-inf")
    return int(torch.multinomial(F.softmax(logits, dim=-1), num_samples=1))


def log_probabilidades(modelo, ids, etiquetas, precision):
    """Cuánta probabilidad daba el modelo a cada token que cuenta.

    Devuelve (log_probabilidades, mascara), ambas de forma (lote, secuencia-1).
    La máscara vale 1 donde las etiquetas no son -100. Lo usan DPO, PPO y GRPO.

    Ejemplo:
        valores, mascara = log_probabilidades(modelo, ids, etiquetas, nullcontext())
    """
    with precision:
        logits = modelo(ids)[0]
    objetivos = etiquetas[:, 1:]
    mascara = (objetivos != -100).float()
    todas = F.log_softmax(logits[:, :-1].float(), dim=-1)
    valores = todas.gather(-1, objetivos.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return valores * mascara, mascara


def media_por_ejemplo(valores, mascara):
    """Promedia cada fila teniendo en cuenta solo las posiciones de la máscara.

    Ejemplo:
        media_por_ejemplo(torch.tensor([[2.0, 4.0]]), torch.tensor([[1.0, 0.0]]))  # tensor([2.])
    """
    return (valores * mascara).sum(-1) / mascara.sum(-1).clamp(min=1)
