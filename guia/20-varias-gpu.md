# 20. Entrenar con varias tarjetas gráficas

## Para qué sirve

Para terminar antes. Varias tarjetas se reparten los textos. Tras cada corrección, ponen en común lo aprendido, así todas tienen el mismo modelo.

Como corregir exámenes entre dos profesores que comparten criterio.

## Qué le aporta al modelo

El mismo resultado en menos tiempo. No lo hace mejor.

Con 2 tarjetas no irá exactamente el doble de rápido: ponerse de acuerdo también cuesta.

## Cómo usarlo

`torchrun` es el programa que abre una copia por tarjeta:

```bash
uv run torchrun --standalone --nproc_per_node 2 scripts/preentrenar.py
```

`2` es el número de tarjetas. Sirve igual para `entrenar_chat.py` y los demás entrenamientos.

El lote es **por tarjeta**: con 2 tarjetas se procesan el doble de ejemplos a la vez y hay la mitad de pasos. Solo la primera copia escribe en pantalla y guarda.

Se puede `--reanudar` con otra cantidad de tarjetas.

## ¿No tienes varias?

No necesitas esto. Puedes ver cómo funciona usando dos copias en el procesador, con un modelo diminuto (es lento, solo para aprender):

```bash
uv run torchrun --standalone --nproc_per_node 2 scripts/preentrenar.py --dispositivo cpu \
  --nombre dos_copias --hidden_size 64 --num_capas 2 --batch_size 4 --max_len 128 --max_pasos 10 --mostrar_cada 1
```

## Qué se probó

Solo el caso de dos copias en el procesador, incluida la reanudación con una. **No se ha probado con varias tarjetas reales** ni se ha medido cuánto acelera.

Si alquilas un equipo con varias, mide los `tokens/s` con una y con dos.

## En el código

[pandora/distribuido.py](../pandora/distribuido.py). Sin `torchrun`, no cambia nada. La técnica de PyTorch se llama *DistributedDataParallel*.

Para comparar con el original de MiniMind (comentado en chino): [trainer_utils.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/trainer_utils.py).

## Lo aprendiste cuando

Entrenas con 2 tarjetas y mides cuánto se acelera.

Has llegado al final. Vuelve a [empezar aquí](00-empieza-aqui.md) o repasa el [glosario](glosario.md).
