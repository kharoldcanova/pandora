# 4. El entrenamiento: aprender de los errores

## La idea

Recién creado, el modelo tiene sus números puestos al azar. Escribe disparates. Entrenar es corregirlo muchas veces.

Cada **paso** hace esto:

1. **Adivinar:** el modelo lee fragmentos y predice el siguiente token.
2. **Medir el error:** se calcula un número llamado **pérdida** (*loss*). Cuanto más baja, mejor.
3. **Buscar culpables:** se calcula hacia dónde mover cada parámetro para fallar menos. Eso son los **gradientes**.
4. **Corregir:** se mueven los parámetros un poquito.

## Ejecuta una prueba corta

Necesitas haber hecho los capítulos 1 y 2.

```bash
uv run scripts/preentrenar.py --max_pasos 300
```

Verás líneas como esta:

```
época 1/1 paso 100/527 | pérdida 7.0399 | lr 4.67e-04 | 40,414 tokens/s | faltan 3 min de época
```

| Parte | Significa |
|---|---|
| época 1/1 | vuelta completa a todos los textos: la primera de una |
| paso 100/527 | va por el grupo de ejemplos número 100 de 527 |
| pérdida 7.0399 | cuánto se equivoca. **Lo importante es que baje** |
| lr 4.67e-04 | tamaño de cada corrección (0,000467) |
| 40,414 tokens/s | velocidad |
| faltan 3 min | tiempo que queda |

Al principio la pérdida ronda 8,8: es como elegir al azar entre los 6400 tokens. En nuestra prueba bajó a unos 6,4 en 300 pasos. Eso es progreso, pero todavía escribe sin sentido.

## Palabras que verás en las opciones

- **batch_size (lote):** cuántos ejemplos mira a la vez. Más lote, más memoria.
- **acumulacion:** junta varios lotes antes de corregir, para imitar un lote grande sin gastar más memoria.
- **lr (learning rate):** tamaño de la corrección. Muy grande, se descontrola; muy pequeño, aprende lentísimo.
- **checkpoint:** partida guardada, como en un videojuego.
- **GPU:** la tarjeta gráfica. Hace muchas cuentas a la vez y por eso entrena mucho más rápido.

## El entrenamiento de verdad

La prueba anterior solo sirve para ver que funciona. Para el entrenamiento real hay que rehacer datos y tokenizador con todo el texto:

```bash
uv run scripts/preparar_datos.py
uv run scripts/entrenar_tokenizador.py --sobrescribir
uv run scripts/preentrenar.py --sobrescribir
```

El último tardó algo menos de 2,5 horas en una RTX 3050. Al terminar, la pérdida rondaba 3,0. Si añades `--compilar` irá bastante más rápido (ver [capítulo 6](06-optimizaciones.md)). Deja el equipo enchufado.

Si se interrumpe, continúa desde la última partida guardada:

```bash
uv run scripts/preentrenar.py --reanudar
```

`--sobrescribir` significa "borra lo anterior y empieza de nuevo". Úsalo solo cuando de verdad quieras eso.

El código está en [pandora/entrenamiento.py](../pandora/entrenamiento.py).

Siguiente: [5. Conversar](05-chat.md)
