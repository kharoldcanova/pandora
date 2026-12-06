# Pandora

Una guía práctica para crear tu propia inteligencia artificial en español, **aunque no sepas nada del tema**.

Vas a construir un programa pequeño que aprende a escribir leyendo textos. Parte de lo esencial del proyecto [MiniMind](https://github.com/jingyaogong/minimind).

## 👉 Si eres nuevo, empieza en [guia/00-empieza-aqui.md](guia/00-empieza-aqui.md)

La guía explica todo paso a paso. El resto de esta página es una referencia rápida; las palabras raras están en el [glosario](guia/glosario.md).

**Qué esperar:** Pandora es muy pequeña (unos 8,3 millones de parámetros, los números que ajusta al aprender). Como mucho llegará a escribir español reconocible y seguir el formato de una conversación. Se equivocará a menudo en hechos y razonamiento. Sirve para aprender, no como asistente fiable. En [Conversar](guia/05-chat.md#qué-esperar) hay respuestas reales y la explicación de por qué se inventa cosas.

## Los pasos para crear tu modelo

Sigue el diagrama de arriba abajo. Cada paso usa lo que creó el anterior, así que el orden importa. Los comandos se escriben en la terminal, dentro de la carpeta del proyecto.

```text
 ┌────────────────────────────────────────────────────────┐
 │ PREPARACIÓN: instalar lo necesario (una sola vez)      │
 │   uv sync                                              │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ PASO 1 · REUNIR LOS TEXTOS para que aprenda            │
 │   uv run scripts/preparar_datos.py                     │
 │   Obtienes: datos/preentrenamiento.jsonl               │
 │             datos/chat.jsonl                           │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ PASO 2 · CREAR EL TOKENIZADOR (texto <-> números)      │
 │   uv run scripts/entrenar_tokenizador.py               │
 │   Obtienes: salidas/tokenizador/tokenizer.json         │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ PASO 3 · APRENDER EL IDIOMA (unas 2,5 horas)           │
 │   uv run scripts/preentrenar.py                        │
 │   Obtienes: salidas/pesos/preentrenado.pth             │
 │   Ya sabe continuar un texto, pero no responder.       │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ PASO 4 · APRENDER A CONVERSAR (unas 1,5 horas)         │
 │   uv run scripts/entrenar_chat.py                      │
 │   Obtienes: salidas/pesos/chat.pth                     │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ PASO 5 · HABLAR CON TU MODELO                          │
 │   uv run scripts/chatear.py                            │
 │   Escribe "salir" para terminar.                       │
 └────────────────────────────────────────────────────────┘
```

Las horas son estimaciones para una tarjeta gráfica RTX 3050 de 6 GB; en otro equipo pueden cambiar mucho.

**⚡ Para ir más rápido:** añade `--compilar` en los pasos 3 y 4. En las pruebas cortas fue más del doble de rápido una vez arrancado, así que calculamos que cada uno tardaría alrededor de una hora (con `--compilar` aún no se ha hecho un entrenamiento completo). Todas las mejoras de velocidad y memoria están explicadas en [Optimizaciones](guia/06-optimizaciones.md).

**¿Se cortó el paso 3 o el 4?** Repite su comando añadiendo `--reanudar` y seguirá desde la última partida guardada.

**¿Ya habías hecho una prueba corta?** Para empezar de nuevo, añade `--sobrescribir` en los pasos 2, 3 y 4. Esto reemplaza lo que creaste antes.

| Paso | Explicación sencilla |
|---|---|
| 1 | [Los datos](guia/01-datos.md) |
| 2 | [El tokenizador](guia/02-tokenizador.md) |
| 3 | [El modelo](guia/03-modelo.md) y [el entrenamiento](guia/04-entrenamiento.md) |
| 4 y 5 | [Conversar](guia/05-chat.md) |
| Todos | [Optimizaciones: más rápido y con menos memoria](guia/06-optimizaciones.md) |

## Temas avanzados: mejorar y usar tu modelo

Parten del modelo que ya creaste. Elige uno cada vez.

```text
                         tu modelo (salidas/pesos/chat.pth)
                                        │
      ┌──────────────────┬──────────────┴───────┬──────────────────────┐
      ▼                  ▼                      ▼                      ▼
   USARLO            ENSEÑARLE UN TEMA     PRACTICAR CUENTAS      MEDIR Y ESCALAR
   9  convertir      8  LoRA               12 razonar             7  gráficas
                     22 charlar*
   10 servidor API                          ├─ 14 DPO             18 textos largos (YaRN)
   11 página web                            ├─ 15 PPO / 16 GRPO   19 expertos (MoE)*
                                            └─ 17 herramientas    20 varias tarjetas
                                                                  21 ancho o profundo*
                                                                  13 destilación*

   * MoE, destilación, forma del modelo y charla no parten de chat.pth: entrenan desde un modelo anterior.
```

| Capítulo | Comando principal | Qué le aporta |
|---|---|---|
| [7. Registro](guia/07-registro.md) | `scripts/graficar.py` | comparar experimentos |
| [8. LoRA](guia/08-lora.md) | `scripts/entrenar_lora.py` | un tema propio en un adaptador pequeño |
| [9. Conversión](guia/09-conversion.md) | `scripts/convertir_modelo.py` | usarlo con transformers |
| [10. Servidor API](guia/10-servidor-api.md) | `scripts/servir_api.py` | que otros programas le pregunten |
| [11. Web demo](guia/11-web.md) | `scripts/web_demo.py` | chat en el navegador |
| [12. Razonamiento](guia/12-razonamiento.md) | `scripts/preparar_datos_avanzados.py` y `scripts/evaluar_razonamiento.py` | más aciertos escribiendo los pasos |
| [13. Destilación](guia/13-destilacion.md) | `scripts/destilar.py` | aprender de un maestro |
| [14. DPO](guia/14-dpo.md) | `scripts/entrenar_dpo.py` | preferir unas respuestas |
| [15. PPO](guia/15-ppo.md) | `scripts/entrenar_ppo.py` | aprender con premios |
| [16. GRPO](guia/16-grpo.md) | `scripts/entrenar_grpo.py` | premios sin crítico |
| [17. Agentes](guia/17-agentes.md) | `scripts/agente.py` y `scripts/entrenar_agente.py` | usar una calculadora |
| [18. YaRN](guia/18-yarn.md) | `scripts/comparar_yarn.py` | textos más largos |
| [19. MoE](guia/19-moe.md) | `scripts/preentrenar.py --moe` | más capacidad |
| [20. Varias tarjetas](guia/20-varias-gpu.md) | `torchrun ... scripts/preentrenar.py` | terminar antes |
| [21. Forma del modelo](guia/21-forma-del-modelo.md) | `scripts/comparar_modelos.py` | elegir entre ancho y profundo |
| [22. Charla](guia/22-charla.md) | `scripts/preparar_datos.py --solo chat` | charlar y recordar lo que le dices |

Los comandos completos, con sus requisitos, están en cada capítulo.

## Estructura del proyecto

```
.
├── pandora/                    la librería: aquí está lo que hay que entender
│   ├── modelo.py               el Transformer y la generación de texto
│   ├── tokenizador.py          texto <-> números y formato de conversación
│   ├── datos.py                cómo se convierten los ejemplos en tensores
│   ├── entrenamiento.py        el bucle de entrenamiento y los checkpoints
│   ├── conversacion.py         usar un modelo ya entrenado
│   ├── jsonl.py                leer y escribir los archivos de datos
│   ├── rutas.py                dónde se guarda cada cosa
│   ├── registro.py             7.  métricas y gráficas
│   ├── lora.py                 8.  adaptadores
│   ├── conversion.py           9.  exportar a transformers
│   ├── servidor.py             10. API por HTTP
│   ├── web.py                  11. página de chat
│   ├── problemas.py            12. fábrica de cuentas
│   ├── charlas.py              22. fábrica de charlas
│   ├── razonamiento.py         12. etiquetas <think> y examen
│   ├── destilacion.py          13. maestro y alumno
│   ├── dpo.py                  14. preferencias
│   ├── refuerzo.py             15-17. recompensa y piezas comunes
│   ├── ppo.py                  15. actor y crítico
│   ├── grpo.py                 16. comparación en grupo
│   ├── herramientas.py         17. calculadora y agente
│   ├── yarn.py                 18. textos largos
│   ├── moe.py                  19. mezcla de expertos
│   └── distribuido.py          20. varias tarjetas
├── scripts/                    programas que se ejecutan
│   ├── preparar_datos.py       1. descargar y limpiar datos en español
│   ├── entrenar_tokenizador.py 2. crear el vocabulario
│   ├── preentrenar.py          3. aprender el idioma
│   ├── entrenar_chat.py        4. aprender a conversar (SFT)
│   ├── chatear.py              5. hablar con tu modelo
│   └── ...                     los de los temas avanzados (tabla de arriba)
├── pruebas/                    comprobaciones automáticas
├── datos/
│   ├── identidad.jsonl         quién es Pandora y cómo charla (edítalo a tu gusto)
│   └── tema_propio.jsonl       tu tema para LoRA
├── salidas/                    se crea al entrenar: tokenizador/, pesos/, checkpoints/,
│                               registros/, exportados/
├── guia/                       explicaciones para novatos, capítulo a capítulo
└── AGENTS.md                   reglas para asistentes de código
```

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala Python 3.12 y las dependencias).
- Una GPU NVIDIA es muy recomendable. Los tiempos de esta guía se midieron en una RTX 3050 Laptop de 6 GB.
- Unos pocos GB libres en disco. Las descargas quedan en `~/.cache/huggingface`.

## Cómo usarlo

```bash
uv sync                                  # instalar
uv run pytest                            # comprobar que todo está bien

uv run scripts/preparar_datos.py         # 1. datos
uv run scripts/entrenar_tokenizador.py   # 2. tokenizer
uv run scripts/preentrenar.py            # 3. preentrenamiento
uv run scripts/chatear.py --pesos salidas/pesos/preentrenado.pth --base --pruebas
uv run scripts/entrenar_chat.py          # 4. ajuste conversacional
uv run scripts/chatear.py                # 5. conversar
```

Cada script muestra sus opciones con `--help`.

### Tiempos aproximados

Medidos en un entrenamiento completo sin `--compilar` (unos 40.000 tokens/s, contando el relleno).

| Paso | Configuración por defecto | Tiempo | Memoria de GPU observada |
|---|---|---|---|
| Preentrenamiento | 800 millones de caracteres, 1 época, lote 32 × 512 | unas 2,5 horas | ~4,5 GB |
| Chat (SFT) | ~69.000 diálogos, 4 épocas, lote 16 × 768 | unas 1,5 horas (con los ~85.000 actuales, algo menos de 2) | ~3,4 GB |

La preparación de datos y el tokenizer dependen sobre todo de tu conexión y tu CPU.

### Si algo va mal

- **`CUDA out of memory`:** cierra programas que usen la GPU o baja `--batch_size` (y sube `--acumulacion` en la misma proporción). Un lote de 64 × 512 no cabe en 6 GB.
- **Se interrumpió el entrenamiento:** repite el comando con `--reanudar`.
- **Quiero probar el ciclo en minutos:**

```bash
uv run scripts/preparar_datos.py --max_caracteres 20000000
uv run scripts/entrenar_tokenizador.py
uv run scripts/preentrenar.py --max_pasos 300
uv run scripts/entrenar_chat.py --max_pasos 200
uv run scripts/chatear.py --pruebas
```

  Las respuestas serán incoherentes: solo comprueba que todo encaja. Antes del entrenamiento de verdad, prepara los datos completos, repite el tokenizer con `--sobrescribir` y usa `--sobrescribir` en los dos entrenamientos.

## Ruta de aprendizaje

Lee en este orden y ejecuta cada paso a la vez:

| # | Archivo | Conceptos | Pregunta para comprobar que lo entendiste |
|---|---|---|---|
| 1 | `scripts/preparar_datos.py`, `pandora/datos.py` | formatos de datos, relleno, etiquetas `-100` | ¿Por qué en el chat no se aprende de las preguntas? |
| 2 | `pandora/tokenizador.py`, `scripts/entrenar_tokenizador.py` | tokens, BPE, tokens especiales | ¿Por qué "España" puede ser un solo token y otra palabra varios? |
| 3 | `pandora/modelo.py` | embedding, RoPE, atención causal, caché KV, feed-forward, residuales | ¿Qué pasaría sin la máscara causal? |
| 4 | `pandora/entrenamiento.py`, `scripts/preentrenar.py` | pérdida, gradientes, learning rate, acumulación, precisión mixta | ¿Por qué la pérdida inicial ronda ln(6400) ≈ 8,8? |
| 5 | `scripts/entrenar_chat.py` | ajuste fino (SFT) | ¿Por qué se usa un learning rate más bajo? |
| 6 | `pandora/modelo.py` (`elegir_token`), `scripts/chatear.py` | temperatura, top-k, top-p | ¿Qué cambia con `--temperatura 0`? |

Ideas de experimentos (cambia **una sola cosa** cada vez y usa `--nombre` para no pisar resultados): `--num_capas 4`, `--hidden_size 512`, otra temperatura, o más ejemplos en `datos/identidad.jsonl`.

## Datos y licencias

| Uso | Fuente | Licencia |
|---|---|---|
| Preentrenamiento y tokenizer | [Wikipedia en español](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA |
| Chat | [alpaca-spanish](https://huggingface.co/datasets/bertin-project/alpaca-spanish) (generado con GPT y traducido) | CC BY 4.0 |
| Chat | [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), solo español | Apache 2.0 |
| Chat | [Dolly multilingüe](https://huggingface.co/datasets/argilla/databricks-dolly-15k-curated-multilingual), español | CC BY-SA 3.0 |
| Chat (varios turnos) | [OpenAssistant en español](https://huggingface.co/datasets/bertin-project/oasst2_es_instruct_hf) | Apache 2.0 |
| Chat (charla casual) | [SmolTalk en español](https://huggingface.co/datasets/latam-gpt/es-smoltalk), solo *everyday-conversations* | traducción sin licencia declarada; el original es Apache 2.0 |

Si publicas tu modelo, revisa las condiciones de cada fuente. El filtro de idioma es sencillo y puede dejar pasar alguna fila en otro idioma.

## Qué sigue

Sigue el orden recomendado de los [temas avanzados](guia/00-empieza-aqui.md#temas-avanzados), una etapa cada vez.

## Créditos

Código adaptado de [MiniMind](https://github.com/jingyaogong/minimind) bajo licencia Apache 2.0. Ver [LICENSE](LICENSE) y [NOTICE](NOTICE).
