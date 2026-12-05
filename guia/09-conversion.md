# 9. Conversión de formatos: sacar tu modelo de casa

## Para qué sirve

Tu modelo se guarda a la manera de Pandora. Otros programas no la entienden. **Convertir** es escribir lo mismo en un formato que muchos conocen.

Es como guardar un documento en PDF para que cualquiera lo abra.

El formato elegido es el de **transformers**, la librería de **Hugging Face** (la web donde se comparten modelos). Dentro se usa el tipo **Qwen3**, porque su diseño coincide con el de Pandora.

## Qué le aporta al modelo

No cambia lo que sabe. Permite usarlo fuera de este proyecto.

## Cómo usarlo

```bash
uv run scripts/convertir_modelo.py
```

Crea la carpeta `salidas/exportados/pandora` con:

| Archivo | Contiene |
|---|---|
| `model.safetensors` | los pesos. *safetensors* es un formato que solo guarda números, no puede esconder programas |
| `config.json` | las medidas del modelo |
| `tokenizer.json` | el vocabulario |
| `tokenizer_config.json` | cómo se escribe una conversación |

Con un adaptador LoRA, se **funde** (se suma) dentro del modelo:

```bash
uv run scripts/convertir_modelo.py --lora salidas/pesos/lora.pth --destino salidas/exportados/pandora_pixel
```

## Comprobar que funciona

Este comando instala transformers solo para la prueba:

```bash
uv run --with transformers python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
carpeta = 'salidas/exportados/pandora'
tokenizador = AutoTokenizer.from_pretrained(carpeta)
modelo = AutoModelForCausalLM.from_pretrained(carpeta, dtype='float32')
entrada = tokenizador.apply_chat_template([{'role': 'user', 'content': 'Hola'}],
          add_generation_prompt=True, return_tensors='pt', return_dict=True)
salida = modelo.generate(**entrada, max_new_tokens=30, do_sample=False)
print(tokenizador.decode(salida[0][entrada['input_ids'].shape[1]:]))
"
```

## Qué esperar

Se comparó con transformers 5.26.0: los números de entrada eran idénticos y las puntuaciones también (diferencia 0).

Antes de publicar tu modelo, revisa las licencias de los datos (ver el [README](../README.md)).

Los modelos MoE ([capítulo 19](19-moe.md)) no se pueden exportar.

## En el código

[pandora/conversion.py](../pandora/conversion.py). Casi todo es cambiar los nombres de las tablas por los que espera Qwen3.

Para comparar con el original de MiniMind (comentado en chino): [convert_model.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/convert_model.py).

## Lo aprendiste cuando

Cargas tu modelo desde un programa que no es Pandora.

Siguiente: [10. Servidor API](10-servidor-api.md)
