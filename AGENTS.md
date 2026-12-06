# Pandora

Una iniciativa abierta para que cualquiera aprenda a construir su propia inteligencia artificial desde cero, partiendo de los conceptos del repo de MiniMind.

## Code Style
Cada funcion que es generada debe ser comentada, con una explicacion corta sobre lo que hace, asi como un ejemplo de su uso.

Debemos priorizar la optimizacion del codigo, por lo tanto no repitas funciones creadas anteriormente.

Los nombres de variables deben ser entendibles, precisos, que expresen su uso de forma simple.

## Público: personas sin conocimientos previos (prioridad)

Este proyecto es una guía para novatos en inteligencia artificial. Que se entienda es prioritario.

- Escribir como para alguien que nunca ha estudiado el tema. No dar ningún concepto por sabido.
- Explicar cada término técnico en palabras sencillas la primera vez que aparece, y añadirlo a `guia/glosario.md`.
- Ir de la idea al detalle: primero para qué sirve, después un ejemplo concreto y al final el código.
- Usar frases cortas, analogías cotidianas y ejemplos con datos reales. Evitar fórmulas y jerga; si son necesarias, explicarlas.
- Los comentarios del código explican el porqué en lenguaje llano.
- Si cambia el código, actualizar el capítulo correspondiente de `guia/`.
- Aplica también a las respuestas en el chat.

## Límites 

Nunca hagas commit de .env ni ningún archivo que contenga secretos. 

## Git

Formato de commits convencionales: feat:, fix:, chore:, docs:. 

Solo usar ramas si el cambio es enorme.

Formato de rama: tipo/descripción-corta (por ejemplo, feat/author-uth).

## Estructura del proyecto

```
pandora/            librería: piezas reutilizables, sin ejecución propia
  modelo.py         arquitectura Transformer y generación de texto
  tokenizador.py    carga del tokenizer y formato de conversación
  datos.py          datasets de preentrenamiento y chat
  entrenamiento.py  bucle de entrenamiento, learning rate y checkpoints
  conversacion.py   cargar un modelo y responder
  jsonl.py          lectura y escritura de archivos JSONL
  rutas.py          todas las rutas del proyecto
  registro.py       métricas y gráficas
  lora.py           adaptadores LoRA
  conversion.py     exportación a transformers
  servidor.py       API por HTTP
  web.py            página de chat
  problemas.py      generador de cuentas para los temas avanzados
  charlas.py        generador de charlas casuales con plantillas
  razonamiento.py   etiquetas <think> y evaluación
  destilacion.py    destilación
  dpo.py            DPO
  refuerzo.py       piezas comunes del refuerzo
  ppo.py, grpo.py   algoritmos de refuerzo
  herramientas.py   herramientas y agente
  yarn.py, moe.py   variantes de arquitectura
  distribuido.py    entrenamiento con varias GPU
scripts/            un script ejecutable por paso o tema
pruebas/            pruebas con pytest
datos/              JSONL; solo identidad.jsonl y tema_propio.jsonl se versionan
salidas/            generado: tokenizador/, pesos/, checkpoints/, registros/, exportados/ (no se versiona)
README.md           punto de entrada y comandos
guia/               capítulos para novatos y glosario
```

- Cada tema avanzado tiene su archivo en `pandora/` y su capítulo en `guia/`.

Reglas de organización:
- La lógica reutilizable va en `pandora/`; en `scripts/` solo opciones de consola y la llamada a la librería, salvo la lógica propia de ese paso.
- Las rutas nuevas se definen en `pandora/rutas.py`.
- Código, comentarios, mensajes y datos en español. Los términos estándar (token, embedding, logits) se mantienen.
- Si cambia la estructura, actualizar esta sección y la del `README.md`.
- Cada tema nuevo se añade como capítulo en `guia/` y en el índice por etapas de `guia/00-empieza-aqui.md`.

## Comandos

- Instalar: `uv sync`
- Pruebas: `uv run pytest`
- Ejecutar un paso: `uv run scripts/<nombre>.py --help`
