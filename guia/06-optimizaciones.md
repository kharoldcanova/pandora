# 6. Optimizaciones: ir más rápido y gastar menos memoria

## La idea

Entrenar un modelo es hacer muchísimas cuentas. Una **optimización** es un truco para hacerlas antes, o usando menos memoria. El resultado del modelo es prácticamente el mismo.

Dos cosas se pueden acabar:

- **Tiempo.** Lo medimos en **tokens por segundo** (tok/s): cuántos trozos de texto procesa cada segundo. Más es mejor.
- **Memoria de la tarjeta gráfica.** Es su mesa de trabajo. Si no cabe todo, aparece el error `CUDA out of memory`. Se mide en GB.

Casi todos estos trucos vienen de MiniMind. Donde Pandora añade algo propio, se indica.

## Cómo se midió

Los números son de una tarjeta RTX 3050 Laptop de 6 GB. En tu equipo cambiarán. Fíjate más en la comparación que en la cifra.

Para el entrenamiento se usaron lotes de 16 textos de 512 tokens inventados, solo para medir velocidad.

## Las dos opciones que tú decides

### 1. Compilar el modelo (`--compilar`)

**Qué es.** Normalmente la tarjeta recibe las órdenes una por una. Al compilar, el programa estudia primero todas las órdenes y las junta en un plan mejor. Es como mirar el mapa entero antes de salir, en vez de preguntar en cada esquina.

**Cómo se usa.**

```bash
uv run scripts/preentrenar.py --compilar
uv run scripts/entrenar_chat.py --compilar
```

**Medido:**

| | Velocidad | Memoria máxima |
|---|---|---|
| Sin compilar | 43.000 tok/s | 1,85 GB |
| Compilado | 101.000 tok/s | 1,09 GB |

En un entrenamiento con datos reales pasó de unos 39.000 a unos 90.000 tok/s.

**El precio.** El arranque es lento: el primer paso tardó 18 segundos. La velocidad que ves al principio es baja y va subiendo. Para pruebas muy cortas no compensa. Para el entrenamiento completo, sí.

La primera vez pueden salir avisos (*warnings*) largos sobre archivos `.h`. En nuestras pruebas no impidieron nada. Necesita un compilador de C en el sistema; si falla, quita `--compilar`.

Puedes combinarlo con `--reanudar`. Los archivos guardados son iguales con o sin compilar.

*En el código:* `modelo.compile()` en [pandora/entrenamiento.py](../pandora/entrenamiento.py).

### 2. Precisión al conversar (`--precision_completa` para desactivar)

**Qué es.** Cada número del modelo puede escribirse con más o menos decimales. Con la mitad de tamaño (**media precisión**, *float16*) ocupa la mitad.

`chatear.py` lo hace solo cuando usas la tarjeta gráfica.

**Medido:** el modelo pasa de 31,8 MB a 15,9 MB en memoria. La velocidad quedó parecida: aquí se gana memoria, no tiempo.

*En el código:* `modelo.half()` en [scripts/chatear.py](../scripts/chatear.py).

## Las que ya están activadas

No tienes que hacer nada.

### Precisión mixta

Al entrenar, la mayoría de cuentas se hacen con números cortos (*bfloat16*) y las delicadas con números largos. Es como redondear la lista de la compra, pero no las cuentas del banco.

| | Velocidad | Memoria máxima |
|---|---|---|
| Solo números largos | 27.000 tok/s | 2,33 GB |
| Precisión mixta | 43.000 tok/s | 1,85 GB |

Si tu tarjeta no sabe calcular con *bfloat16*, se usa *float16* y un ajuste extra (el **escalador**) que evita que los números muy pequeños se conviertan en cero.

*En el código:* `elegir_precision` en [pandora/entrenamiento.py](../pandora/entrenamiento.py).

### Atención rápida

La **atención** (mirar las palabras anteriores) es la parte más cara. PyTorch trae una versión muy afinada, llamada *Flash Attention* o `scaled_dot_product_attention`. En el código también está la versión paso a paso, para que puedas leerla.

| | Velocidad | Memoria máxima |
|---|---|---|
| Paso a paso | 14.000 tok/s | 3,35 GB |
| Rápida | 43.000 tok/s | 1,85 GB |

*En el código:* clase `Atencion` en [pandora/modelo.py](../pandora/modelo.py).

### Memoria de generación (caché KV)

Para escribir la palabra siguiente, el modelo necesita lo anterior. Sin caché, relee todo el texto cada vez. Con caché, guarda sus apuntes y solo procesa lo nuevo.

| Texto ya escrito | Sin caché | Con caché |
|---|---|---|
| 1.000 tokens, tarjeta gráfica | 150 tok/s | 309 tok/s |
| 3.000 tokens, tarjeta gráfica | 45 tok/s | unos 180 tok/s |
| 1.000 tokens, solo procesador | 10 tok/s | 138 tok/s |

Con textos muy cortos (32 tokens) en la tarjeta gráfica apenas se nota.

Pandora usa aquí también la atención rápida cuando añade un solo token. Es un añadido propio: antes de hacerlo, la caché resultaba más lenta de lo debido.

*En el código:* `usar_cache` y `caches` en [pandora/modelo.py](../pandora/modelo.py).

### Puntuar solo lo necesario

Al escribir, solo importa la predicción para el **último** token. No hace falta puntuar las 6400 opciones en cada posición anterior.

**Medido** al leer un texto de 2.048 tokens: la memoria extra bajó de 62 MB a 29 MB. El tiempo casi no cambió.

*En el código:* `solo_ultimo` en [pandora/modelo.py](../pandora/modelo.py).

### Acumulación de gradiente

Un lote grande enseña mejor, pero ocupa más. El truco: procesar varios lotes pequeños, sumar lo aprendido y corregir una sola vez. Como hacer la mudanza en dos viajes.

| | Memoria máxima |
|---|---|
| Lote de 32 | 3,61 GB |
| 2 lotes de 16 | 1,91 GB |

La velocidad es prácticamente igual. Se controla con `--batch_size` y `--acumulacion`.

### Un diseño que ahorra por sí mismo

| Truco | Qué hace | Ahorro |
|---|---|---|
| Pesos compartidos | la tabla que lee los tokens es la misma que los escribe | 1,6 millones de parámetros |
| Menos cabezas K y V (*Grouped Query Attention*) | varias "miradas" comparten apuntes | unos 0,5 millones de parámetros (6 %) |
| Posiciones calculadas una sola vez (RoPE) | se preparan al principio y se reutilizan | evita repetir cuentas |
| Guardar en media precisión | los pesos se escriben con números cortos | el archivo pasa de unos 32 MB a 16 MB |

### Otras que cuidan el entrenamiento

| Truco | Para qué sirve |
|---|---|
| Datos leídos desde el disco (*memory mapping*) | no llenar la memoria RAM con todos los textos |
| Varios ayudantes preparando datos (`--num_workers`) | que la tarjeta no espere |
| Memoria fija (*pin memory*) | pasar los datos a la tarjeta más deprisa |
| *Learning rate* en forma de coseno | correcciones grandes al principio y finas al final |
| Recorte de gradiente | evitar correcciones bruscas que estropeen lo aprendido |
| Guardado seguro y `--reanudar` | no perder horas de trabajo |
| Optimizador *fused* (añadido de Pandora) | aplica las correcciones agrupadas en la tarjeta |

En estas no se midió el efecto por separado.

## Las que son temas aparte

| Truco | Capítulo | Ojo |
|---|---|---|
| Entrenar con varias tarjetas gráficas | [20](20-varias-gpu.md) | no se ha probado con tarjetas reales |
| LoRA (aprender un tema entrenando muy pocos números) | [8](08-lora.md) | |
| YaRN (manejar textos más largos) | [18](18-yarn.md) | mejora pequeña |
| MoE (repartir el trabajo entre "expertos") | [19](19-moe.md) | no admite `--compilar` |

## Pruébalo tú

Ejecuta los dos comandos y compara los `tokens/s`:

```bash
uv run scripts/preentrenar.py --max_pasos 200 --mostrar_cada 50 --nombre prueba
uv run scripts/preentrenar.py --max_pasos 200 --mostrar_cada 50 --nombre prueba --compilar --sobrescribir
```

`--nombre prueba` guarda el resultado aparte, para no tocar tu modelo.
