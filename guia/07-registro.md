# 7. Registro de métricas: anotar para comparar

## Para qué sirve

Mientras entrena, aparecen números en la pantalla y se van. Un **registro** los apunta en un archivo. Con él puedes dibujar una gráfica y comparar dos experimentos.

Es el cuaderno de un deportista: sin apuntar los tiempos, no sabes si mejoras.

Una **métrica** es cualquier número que mide algo. La principal es la **pérdida** (el error).

## Qué le aporta al modelo

No lo hace más listo. Te hace más listo **a ti**: sabes qué cambio ayudó y cuál estorbó.

## Cómo usarlo

El registro se crea solo en cada entrenamiento, en `salidas/registros/<nombre>.jsonl`.

Para comparar dos pruebas cortas:

```bash
uv run scripts/preentrenar.py --max_pasos 300 --mostrar_cada 20 --nombre pequena --num_capas 4
uv run scripts/preentrenar.py --max_pasos 300 --mostrar_cada 20 --nombre normal
uv run scripts/graficar.py pequena normal
```

Se crea `salidas/grafica.svg`. Un **SVG** es una imagen; ábrela en VS Code o en el navegador.

## Cómo leer la gráfica

- Hacia la derecha: pasos de entrenamiento.
- Hacia arriba: la métrica.
- En la pérdida, **la línea que queda más abajo va mejor**.
- Las líneas tiemblan: cada lote tiene textos distintos. Mira la tendencia.

Con `--metrica lr` ves el *learning rate*. En los entrenamientos con premios (capítulos 15 a 17) usa `--metrica recompensa`.

## Opcional: wandb

**Weights & Biases** (wandb) es una página web que dibuja las gráficas en directo. Necesita una cuenta.

Ojo: tus métricas y las opciones del entrenamiento (incluidas rutas de carpetas) **se envían a sus servidores**. Si no quieres, no lo uses: el registro local basta.

```bash
uv sync --extra wandb
uv run wandb login
uv run scripts/preentrenar.py --max_pasos 300 --nombre con_wandb --wandb
```

En este proyecto solo se probó sin conexión. MiniMind permite además *SwanLab*, que aquí no se incluyó.

## En el código

[pandora/registro.py](../pandora/registro.py) y [scripts/graficar.py](../scripts/graficar.py).

Para comparar con el original de MiniMind (comentado en chino): [train_pretrain.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_pretrain.py).

## Lo aprendiste cuando

Comparas dos entrenamientos en una gráfica y explicas cuál fue mejor.

Siguiente: [8. LoRA](08-lora.md)
