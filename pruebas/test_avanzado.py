"""Pruebas de los temas avanzados. Usan modelos diminutos y no necesitan GPU.

Uso:
    uv run pytest
"""
import json
import threading
import urllib.request
from contextlib import nullcontext
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import torch
from test_basico import modelo_diminuto

from pandora.destilacion import perdida_imitacion
from pandora.distribuido import repartir
from pandora.dpo import perdida_dpo
from pandora.grpo import crear_perdida_grpo, ventajas_de_grupo
from pandora.herramientas import buscar_llamada, calculadora, ejecutar
from pandora.lora import (
    aplicar_lora,
    capas_lora,
    cargar_lora,
    fusionar_lora,
    guardar_lora,
)
from pandora.modelo import Pandora, log_probabilidades, precalcular_rope
from pandora.ppo import ActorCritico, crear_perdida_ppo, perdida_recortada
from pandora.razonamiento import separar_razonamiento
from pandora.refuerzo import recompensa
from pandora.registro import Registro, dibujar_grafica
from pandora.servidor import leer_peticion
from pandora.tokenizador import formatear_chat
from pandora.web import crear_manejador_web


def test_registro_y_grafica(tmp_path):
    """Lo anotado aparece en la gráfica.

    Ejemplo:
        uv run pytest -k grafica
    """
    registro = Registro(tmp_path / "uno.jsonl")
    registro.anotar({"paso": 1, "perdida": 5.0})
    registro.anotar({"paso": 2, "perdida": 4.0})
    registro.cerrar()
    assert "polyline" in dibujar_grafica([tmp_path / "uno.jsonl"])


def test_lora_poner_quitar_y_fusionar(tmp_path):
    """LoRA nuevo no cambia nada; entrenado se guarda, se recupera y se fusiona.

    Ejemplo:
        uv run pytest -k lora
    """
    ids = torch.randint(0, 100, (1, 8))
    modelo = modelo_diminuto()
    original = modelo(ids)[0].clone()
    aplicar_lora(modelo, rango=4)
    assert torch.allclose(modelo(ids)[0], original, atol=1e-5)
    entrenables = [parametro for parametro in modelo.parameters() if parametro.requires_grad]
    assert len(entrenables) == 2 * len(capas_lora(modelo))
    with torch.no_grad():
        for parametro in entrenables:
            parametro += 0.05
    cambiado = modelo(ids)[0]
    guardar_lora(modelo, tmp_path / "lora.pth")
    recuperado = cargar_lora(modelo_diminuto(), tmp_path / "lora.pth")
    assert torch.allclose(recuperado(ids)[0], cambiado, atol=1e-5)
    assert torch.allclose(fusionar_lora(recuperado)(ids)[0], cambiado, atol=1e-4)
    assert not capas_lora(recuperado)


def test_moe_aprende_y_se_guarda(tmp_path):
    """El modelo con expertos calcula gradientes y se puede recargar.

    Ejemplo:
        uv run pytest -k moe
    """
    modelo = modelo_diminuto(usar_moe=True).train()
    ids = torch.randint(0, 100, (2, 8))
    modelo(ids, etiquetas=ids)[1].backward()
    assert modelo.bloques[0].red.enrutador.weight.grad is not None
    modelo.guardar(tmp_path / "moe.pth")
    assert Pandora.cargar(tmp_path / "moe.pth").config.usar_moe


def test_yarn_solo_frena_los_giros():
    """Con factor 1 no cambia nada; con factor 4 cambian las posiciones lejanas.

    Ejemplo:
        uv run pytest -k yarn
    """
    normal = precalcular_rope(32, 2048)
    assert torch.equal(precalcular_rope(32, 2048, factor_yarn=1.0)[0], normal[0])
    assert not torch.allclose(precalcular_rope(32, 2048, factor_yarn=4.0)[0], normal[0])


def test_varias_respuestas_a_la_vez():
    """Generar en grupo sin azar da lo mismo que generar de una en una.

    Ejemplo:
        uv run pytest -k varias
    """
    modelo = modelo_diminuto()
    ids = torch.randint(0, 100, (1, 5))
    una = modelo.generar(ids, max_tokens=6, temperatura=0)
    assert modelo.generar_varias(ids, 3, max_tokens=6, temperatura=0) == [una] * 3


def test_razonamiento_y_formato():
    """El razonamiento se escribe entre etiquetas y se puede separar.

    Ejemplo:
        uv run pytest -k razonamiento
    """
    texto = formatear_chat([{"role": "assistant", "content": "Es 4", "reasoning_content": "2+2=4"}])
    assert "<think>\n2+2=4\n</think>\nEs 4" in texto
    assert separar_razonamiento("<think>\n2+2=4\n</think>\nEs 4") == ("2+2=4", "Es 4")
    assert "<tool_response>" in formatear_chat([{"role": "tool", "content": "4"}])


def test_perdidas_de_alineamiento():
    """Casos conocidos de destilación, DPO, PPO y GRPO.

    Ejemplo:
        uv run pytest -k alineamiento
    """
    logits = torch.randn(1, 3, 10)
    assert perdida_imitacion(logits, logits, torch.ones(1, 3)).abs() < 1e-6
    cero = torch.zeros(1)
    assert torch.isclose(perdida_dpo(cero, cero, cero, cero), torch.log(torch.tensor(2.0)))
    assert perdida_dpo(cero + 5, cero, cero, cero) < perdida_dpo(cero, cero + 5, cero, cero)
    ventajas = ventajas_de_grupo(torch.tensor([1.0, 0.0]))
    assert ventajas[0] > 0 > ventajas[1]
    assert perdida_recortada(cero, cero, cero + 1) == -1
    assert recompensa("La respuesta es 7.", "7") == 1.0
    assert recompensa("no sé", "7") == -0.5


def test_probabilidades_y_critico():
    """Las posiciones sin etiqueta no cuentan; el crítico da un solo número.

    Ejemplo:
        uv run pytest -k critico
    """
    modelo = modelo_diminuto()
    ids = torch.randint(0, 100, (1, 6))
    etiquetas = ids.clone()
    etiquetas[0, :3] = -100
    valores, mascara = log_probabilidades(modelo, ids, etiquetas, nullcontext())
    assert mascara.sum() == 3 and (valores <= 0).all()
    assert ActorCritico(modelo).estimar_premio(ids).shape == ()


@pytest.mark.parametrize("algoritmo", ["grpo", "ppo"])
def test_el_refuerzo_aumenta_lo_premiado(algoritmo):
    """Si solo se premian los tokens menores que 50, deben volverse más probables.

    Ejemplo:
        uv run pytest -k premiado
    """
    modelo = modelo_diminuto()
    referencia = modelo_diminuto()
    pregunta = [1, 7, 3]
    opciones = SimpleNamespace(muestras=16, coef_referencia=0.0, recorte=0.2, reutilizar=2)

    def muestrear(actor, tokenizador, ejemplo, ajustes):
        """Intentos de un solo token, premiados si el token es menor que 50.

        Ejemplo:
            muestrear(modelo, None, {}, opciones)
        """
        elegidos = actor.generar_varias(torch.tensor([pregunta]), ajustes.muestras, max_tokens=1,
                                        top_k=0, top_p=1.0, temperatura=1.0)
        return [{"ids": pregunta + token, "etiquetas": [-100] * len(pregunta) + token,
                 "recompensa": float(token[0] < 50)} for token in elegidos]

    def masa_premiada(red):
        """Probabilidad total que el modelo da a los tokens premiados.

        Ejemplo:
            masa_premiada(modelo)
        """
        with torch.no_grad():
            return red(torch.tensor([pregunta]))[0][0, -1].softmax(-1)[:50].sum().item()

    entrenable = modelo if algoritmo == "grpo" else ActorCritico(modelo)
    crear = crear_perdida_grpo if algoritmo == "grpo" else crear_perdida_ppo
    calcular = crear(referencia, SimpleNamespace(id_relleno=0, id_fin=2), opciones, muestrear=muestrear)
    optimizador = torch.optim.Adam(entrenable.parameters(), lr=3e-3)
    antes = masa_premiada(modelo)
    for _ in range(30):
        optimizador.zero_grad()
        calcular(entrenable, [{}], nullcontext())[0].backward()
        optimizador.step()
    assert masa_premiada(modelo) > antes + 0.2


def test_herramientas_seguras():
    """La calculadora calcula y se niega a ejecutar otra cosa.

    Ejemplo:
        uv run pytest -k herramientas
    """
    assert calculadora("12 * (3 + 1)") == "48"
    with pytest.raises(ValueError):
        calculadora("__import__('os').system('ls')")
    llamada = buscar_llamada('<tool_call>\n{"name": "calculadora", "arguments": {"expresion": "2+2"}}\n</tool_call>')
    assert ejecutar(llamada) == "4"
    assert ejecutar({"name": "borrar"}).startswith("error")
    assert buscar_llamada("hola") is None


def test_servidor_y_web():
    """La API rechaza peticiones mal formadas y la web se entrega.

    Ejemplo:
        uv run pytest -k servidor
    """
    with pytest.raises(ValueError):
        leer_peticion(json.dumps({"messages": []}).encode())
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), crear_manejador_web(None, None))
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{servidor.server_address[1]}"
    try:
        assert b"<title>Pandora</title>" in urllib.request.urlopen(base).read()
        assert b"pandora" in urllib.request.urlopen(f"{base}/v1/models").read()
    finally:
        servidor.shutdown()
        servidor.server_close()


def test_reparto_entre_procesos():
    """Cada copia recibe lotes distintos y en igual cantidad.

    Ejemplo:
        uv run pytest -k reparto
    """
    assert repartir([1, 2, 3, 4, 5], 0, 2) == [1, 3]
    assert repartir([1, 2, 3, 4, 5], 1, 2) == [2, 4]
