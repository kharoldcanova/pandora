"""Pruebas rápidas de las piezas delicadas. No necesitan datos ni GPU.

Uso:
    uv run pytest
"""
import torch

from pandora.charlas import generar_charlas
from pandora.datos import informalizar, marcar_respuestas, rellenar, variar_escritura
from pandora.entrenamiento import ejemplos_no_vistos, orden_de_epoca, perdida_media, tasa_aprendizaje
from pandora.modelo import Configuracion, Pandora
from pandora.tokenizador import FIN, INICIO, formatear_chat


def modelo_diminuto(**cambios) -> Pandora:
    """Crea un modelo muy pequeño para que las pruebas sean instantáneas.

    Ejemplo:
        modelo = modelo_diminuto(atencion_rapida=False)
    """
    torch.manual_seed(0)
    config = Configuracion(vocab_size=100, hidden_size=64, num_capas=2, **cambios)
    return Pandora(config).eval()


def test_la_atencion_es_causal():
    """Cambiar un token no puede alterar las predicciones anteriores a él.

    Ejemplo:
        uv run pytest -k causal
    """
    modelo = modelo_diminuto()
    ids = torch.randint(0, 100, (1, 12))
    otro = ids.clone()
    otro[0, 8] = (otro[0, 8] + 1) % 100
    antes, despues = modelo(ids)[0], modelo(otro)[0]
    assert torch.allclose(antes[:, :8], despues[:, :8], atol=1e-5)
    assert not torch.allclose(antes[:, 8:], despues[:, 8:])


def test_cache_y_atencion_manual_dan_lo_mismo():
    """La caché KV y la atención escrita a mano deben coincidir con la rápida.

    Ejemplo:
        uv run pytest -k cache
    """
    rapido, manual = modelo_diminuto(), modelo_diminuto(atencion_rapida=False)
    ids = torch.randint(0, 100, (1, 10))
    completo = rapido(ids)[0]
    assert torch.allclose(completo, manual(ids)[0], atol=1e-5)

    _, _, caches = rapido(ids[:, :4], usar_cache=True)
    _, _, caches = rapido(ids[:, 4:7], caches=caches, usar_cache=True)  # varios tokens de golpe
    for posicion in range(7, 10):
        logits, _, caches = rapido(ids[:, posicion:posicion + 1], caches=caches, usar_cache=True)
        assert torch.allclose(logits[:, 0], completo[:, posicion], atol=1e-5)


def test_solo_ultimo_da_lo_mismo():
    """Puntuar solo la última posición no cambia el resultado.

    Ejemplo:
        uv run pytest -k ultimo
    """
    modelo = modelo_diminuto()
    ids = torch.randint(0, 100, (1, 9))
    completo = modelo(ids)[0]
    recortado = modelo(ids, solo_ultimo=True)[0]
    assert recortado.shape == (1, 1, 100)
    assert torch.allclose(recortado[:, 0], completo[:, -1], atol=1e-5)


def test_guardar_y_cargar(tmp_path):
    """Un modelo guardado se recupera igual (salvo el redondeo a float16).

    Ejemplo:
        uv run pytest -k guardar
    """
    modelo = modelo_diminuto()
    modelo.guardar(tmp_path / "m.pth")
    copia = Pandora.cargar(tmp_path / "m.pth").eval()
    ids = torch.randint(0, 100, (1, 6))
    assert torch.allclose(modelo(ids)[0], copia(ids)[0], atol=1e-2)
    assert copia.salida.weight is copia.embedding.weight


class TokenizadorDeLetras:
    """Tokenizer de juguete (una letra = un token) para probar el dataset de chat.

    Ejemplo:
        TokenizadorDeLetras().codificar("ab")  # [97, 98]
    """

    def codificar(self, texto: str) -> list:
        """Convierte cada letra en su número Unicode.

        Ejemplo:
            TokenizadorDeLetras().codificar("a")  # [97]
        """
        return [ord(letra) for letra in texto]


def test_solo_se_aprende_de_las_respuestas():
    """En el chat, la pérdida solo cubre lo que escribe el asistente.

    Ejemplo:
        uv run pytest -k respuestas
    """
    tokenizador = TokenizadorDeLetras()
    texto = formatear_chat([
        {"role": "user", "content": "uno"}, {"role": "assistant", "content": "dos"},
        {"role": "user", "content": "tres"}, {"role": "assistant", "content": "cuatro"},
    ])
    ids = rellenar(tokenizador.codificar(texto), len(texto) + 5, 0)
    etiquetas = marcar_respuestas(ids, tokenizador.codificar(f"{INICIO}assistant\n"), tokenizador.codificar(f"{FIN}\n"))
    visibles = "".join(chr(e) for e in etiquetas if e != -100)
    assert visibles == f"dos{FIN}\ncuatro{FIN}\n"


def test_learning_rate():
    """Sube durante el calentamiento y termina en el 10 % del máximo.

    Ejemplo:
        uv run pytest -k learning
    """
    assert tasa_aprendizaje(5, 100, 1.0, calentamiento=0.1) == 0.5
    assert abs(tasa_aprendizaje(100, 100, 1.0, calentamiento=0.1) - 0.1) < 1e-9


def test_cabezas_automaticas_segun_el_ancho():
    """Sin indicar cabezas, hay una por cada 32 de ancho y la mitad para K y V.

    Ejemplo:
        uv run pytest -k cabezas
    """
    assert (Configuracion().num_cabezas, Configuracion().num_cabezas_kv) == (8, 4)
    assert (Configuracion(hidden_size=192).num_cabezas, Configuracion(hidden_size=192).num_cabezas_kv) == (6, 3)
    assert Configuracion(hidden_size=160).num_cabezas_kv == 5  # 5 cabezas no se reparten en parejas


def test_el_examen_no_usa_lo_que_se_leyo_primero():
    """Los ejemplos del examen son los últimos del orden de la primera época.

    Ejemplo:
        uv run pytest -k examen
    """
    orden = orden_de_epoca(100, semilla=42, epoca=0).tolist()
    examen = ejemplos_no_vistos(100, cantidad=10, semilla=42)
    assert examen == orden[-10:]
    assert not set(examen) & set(orden[:90])


def test_perdida_media_de_un_modelo_sin_entrenar():
    """Un modelo recién creado acierta al azar: su pérdida ronda ln(vocabulario).

    Ejemplo:
        uv run pytest -k perdida_media
    """
    modelo = modelo_diminuto()
    dataset = [(ids, ids.clone()) for ids in torch.randint(0, 100, (6, 16))]
    perdida = perdida_media(modelo, dataset, list(range(6)), batch_size=4)
    assert abs(perdida - torch.log(torch.tensor(100.0)).item()) < 0.5


def test_escritura_informal():
    """Se quitan tildes, ¿¡ y mayúsculas al usuario; la ñ y el asistente no cambian.

    Ejemplo:
        uv run pytest -k informal
    """
    assert informalizar("¿Qué tal, Muñoz?") == "que tal, muñoz?"
    conversacion = [{"role": "user", "content": "¡Hola!"}, {"role": "assistant", "content": "¡Hola!"}]
    assert variar_escritura(conversacion, probabilidad=1.0) == [{"role": "user", "content": "hola!"},
                                                               {"role": "assistant", "content": "¡Hola!"}]


def test_charlas_alternan_y_recuerdan():
    """Las charlas alternan usuario y asistente, y la respuesta de memoria usa lo dicho antes.

    Ejemplo:
        uv run pytest -k charlas
    """
    for charla in generar_charlas(300, semilla=1):
        roles = [mensaje["role"] for mensaje in charla]
        assert roles == ["user", "assistant"] * (len(roles) // 2)
        for posicion, mensaje in enumerate(charla):
            if mensaje["content"].startswith("Te llamas "):
                nombre = mensaje["content"][len("Te llamas "):-1]
                assert any(nombre in anterior["content"] for anterior in charla[:posicion - 1])


def test_respuesta_del_maestro_se_convierte_o_se_descarta():
    """El JSON del maestro pasa al formato de Pandora; si se delata o está mal, se descarta.

    Ejemplo:
        uv run pytest -k maestro
    """
    from pandora.destilacion_datos import convertir_respuesta
    buena = '{"mensajes": [{"rol": "usuario", "texto": "hola"}, {"rol": "pandora", "texto": "¡Hola!"}]}'
    assert convertir_respuesta(buena) == [{"role": "user", "content": "hola"},
                                          {"role": "assistant", "content": "¡Hola!"}]
    assert convertir_respuesta(buena.replace("¡Hola!", "Soy Qwen")) is None
    assert convertir_respuesta("esto no es JSON") is None
