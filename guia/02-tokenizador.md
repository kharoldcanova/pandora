# 2. El tokenizador: convertir letras en números

## El problema

El ordenador no entiende palabras. Solo hace cuentas con números. Antes de que el modelo lea nada, hay que convertir el texto en números.

## La idea

Se corta el texto en trozos y a cada trozo se le da un número fijo, como un código.

- Cada trozo se llama **token**.
- Su número se llama **id** (identificador).
- La lista de todos los trozos conocidos se llama **vocabulario**. El nuestro tiene 6400.
- El programa que hace la conversión se llama **tokenizador** (en inglés, *tokenizer*).

## Un ejemplo real

La frase `Hola, ¿cómo estás?` se convierte en esto:

| Trozo | `Hola` | `,` | ` ¿` | `c` | `ómo` | ` estás` | `?` |
|---|---|---|---|---|---|---|---|
| Número | 4261 | 20 | 845 | 75 | 1504 | 4584 | 39 |

Fíjate en que:

- Una palabra común como `Hola` es un solo trozo.
- `cómo` se partió en dos: `c` y `ómo`.
- El espacio forma parte del trozo: ` estás` lleva el espacio delante.

Tus números pueden ser distintos, porque dependen del texto con el que crees tu tokenizador.

## ¿Cómo decide dónde cortar?

Empieza con letras sueltas. Busca las dos que más veces aparecen juntas y las pega. Repite hasta llenar el vocabulario.

```
q  u  e      ->  qu  e      ->  que
```

Por eso lo muy frecuente acaba siendo un solo trozo, y lo raro queda en varios. Este método se llama **BPE**.

## Marcas especiales

Algunos tokens no son texto, sino señales:

| Marca | Significa |
|---|---|
| `<\|im_start\|>` | aquí empieza un mensaje |
| `<\|im_end\|>` | aquí termina |
| `<\|relleno\|>` | hueco vacío, para que todos los ejemplos midan lo mismo |

Una conversación se le muestra al modelo así:

```
<|im_start|>user
Hola<|im_end|>
<|im_start|>assistant
```

El modelo continúa escribiendo desde ahí. Cuando escribe `<|im_end|>`, ha terminado de responder.

Verás en el código otras marcas, como `<think>`. Aún no se usan; están guardadas para el futuro.

## Ejecútalo

```bash
uv run scripts/entrenar_tokenizador.py
```

Al final muestra una frase de ejemplo cortada en trozos. Si dice `Ida y vuelta correcta: True`, significa que al convertir a números y volver a texto se recupera la frase exacta.

**Importante:** el modelo aprende con los números de *tu* tokenizador. Si creas otro, los números cambian y hay que volver a entrenar el modelo. Sería como cambiarle el alfabeto.

## Pruébalo tú

Después de crear el tokenizador, ejecuta esto y cambia la frase:

```bash
uv run python -c "
from pandora.tokenizador import Tokenizador
t = Tokenizador()
for numero in t.codificar('Me gusta aprender'):
    print(numero, repr(t.decodificar([numero])))
"
```

El código está en [pandora/tokenizador.py](../pandora/tokenizador.py) y [scripts/entrenar_tokenizador.py](../scripts/entrenar_tokenizador.py).

Siguiente: [3. El modelo](03-modelo.md)
