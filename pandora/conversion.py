"""Conversión de formato: sacar tu modelo de este proyecto.

Exporta Pandora al formato "Qwen3" de la librería transformers (Hugging Face),
porque su diseño es el mismo. Así otras herramientas pueden abrirlo.

Adaptado de scripts/convert_model.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/09-conversion.md
"""
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from pandora.tokenizador import (
    FIN,
    INICIO,
    PENSAR_FIN,
    PENSAR_INICIO,
    RELLENO,
    RESULTADO_FIN,
    RESULTADO_INICIO,
)

NOMBRES = {
    "atencion.q_proj": "self_attn.q_proj", "atencion.k_proj": "self_attn.k_proj",
    "atencion.v_proj": "self_attn.v_proj", "atencion.o_proj": "self_attn.o_proj",
    "atencion.q_norm": "self_attn.q_norm", "atencion.k_norm": "self_attn.k_norm",
    "norma_atencion": "input_layernorm", "norma_red": "post_attention_layernorm",
    "red.gate_proj": "mlp.gate_proj", "red.up_proj": "mlp.up_proj", "red.down_proj": "mlp.down_proj",
}


def traducir_nombre(nombre: str) -> str:
    """Cambia el nombre de una tabla de Pandora por el que usa Qwen3.

    Ejemplo:
        traducir_nombre("bloques.0.norma_red.weight")  # "model.layers.0.post_attention_layernorm.weight"
    """
    if nombre == "embedding.weight":
        return "model.embed_tokens.weight"
    if nombre == "norma_final.weight":
        return "model.norm.weight"
    _, numero, resto = nombre.split(".", 2)
    parte, hoja = resto.rsplit(".", 1)
    return f"model.layers.{numero}.{NOMBRES[parte]}.{hoja}"


def plantilla_jinja() -> str:
    """La misma forma de escribir conversaciones, en el lenguaje que usa transformers.

    Ejemplo:
        plantilla_jinja()
    """
    return ("{%- for message in messages %}"
            "{%- set quien = message.role %}{%- set texto = message.content | trim %}"
            "{%- if message.reasoning_content %}"
            f"{{%- set texto = '{PENSAR_INICIO}\\n' + (message.reasoning_content | trim) + "
            f"'\\n{PENSAR_FIN}\\n' + texto %}}"
            "{%- endif %}"
            "{%- if quien == 'tool' %}{%- set quien = 'user' %}"
            f"{{%- set texto = '{RESULTADO_INICIO}\\n' + texto + '\\n{RESULTADO_FIN}' %}}"
            "{%- endif %}"
            f"{{{{- '{INICIO}' + quien + '\\n' + texto + '{FIN}\\n' }}}}"
            "{%- endfor %}"
            f"{{%- if add_generation_prompt %}}{{{{- '{INICIO}assistant\\n' }}}}{{%- endif %}}")


def exportar(modelo, ruta_tokenizador, destino: Path):
    """Escribe en una carpeta el modelo, su configuración y el tokenizer.

    Ejemplo:
        exportar(Pandora.cargar("salidas/pesos/chat.pth"), RUTA_TOKENIZADOR, Path("salidas/exportados/chat"))
    """
    config = modelo.config
    if config.usar_moe:
        raise ValueError("La exportación no admite modelos MoE.")
    destino.mkdir(parents=True, exist_ok=True)
    pesos = {traducir_nombre(nombre): tensor.detach().half().cpu().contiguous()
             for nombre, tensor in modelo.state_dict().items() if nombre != "salida.weight"}
    save_file(pesos, destino / "model.safetensors", metadata={"format": "pt"})
    descripcion = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size, "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.num_capas, "num_attention_heads": config.num_cabezas,
        "num_key_value_heads": config.num_cabezas_kv, "head_dim": config.head_dim, "hidden_act": "silu",
        "max_position_embeddings": config.max_posiciones, "rms_norm_eps": config.rms_norm_eps,
        "rope_theta": config.rope_theta, "tie_word_embeddings": True, "attention_bias": False,
        "use_sliding_window": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "torch_dtype": "float16",
    }
    ajustes_tokenizador = {
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": INICIO, "eos_token": FIN,
        "pad_token": RELLENO, "chat_template": plantilla_jinja(), "clean_up_tokenization_spaces": False,
    }
    for nombre, contenido in [("config.json", descripcion), ("tokenizer_config.json", ajustes_tokenizador)]:
        (destino / nombre).write_text(json.dumps(contenido, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy(ruta_tokenizador, destino / "tokenizer.json")
