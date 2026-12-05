"""Servidor API: ofrecer tu modelo a otros programas por HTTP.

"API" es una puerta con reglas: un programa envía una pregunta en un formato
acordado (aquí, el mismo que usa OpenAI) y recibe la respuesta.

Solo usa la librería estándar de Python. Está pensado para tu propio equipo, no
para publicarlo en internet.

Adaptado de scripts/serve_openai_api.py y chat_api.py de MiniMind (Apache 2.0).

¿Nuevo en el tema? Lee primero guia/10-servidor-api.md
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pandora.conversacion import responder

MAX_BYTES = 200_000
QUIENES = {"system", "user", "assistant", "tool"}


def leer_peticion(cuerpo: bytes) -> dict:
    """Comprueba que la petición esté bien formada y limpia sus valores.

    Ejemplo:
        leer_peticion(b'{"messages": [{"role": "user", "content": "Hola"}]}')
    """
    datos = json.loads(cuerpo)
    mensajes = datos.get("messages") if isinstance(datos, dict) else None
    if not isinstance(mensajes, list) or not mensajes:
        raise ValueError("falta la lista 'messages'")
    for mensaje in mensajes:
        if (not isinstance(mensaje, dict) or mensaje.get("role") not in QUIENES
                or not isinstance(mensaje.get("content"), str)):
            raise ValueError("cada mensaje necesita 'role' y 'content'")
    return {
        "mensajes": [{"role": m["role"], "content": m["content"]} for m in mensajes],
        "max_tokens": min(max(int(datos.get("max_tokens", 256)), 1), 1024),
        "temperatura": min(max(float(datos.get("temperature", 0.7)), 0.0), 2.0),
        "top_p": min(max(float(datos.get("top_p", 0.9)), 0.0), 1.0),
        "continuo": bool(datos.get("stream", False)),
    }


def crear_manejador(modelo, tokenizador):
    """Crea la clase que atiende las peticiones usando este modelo.

    Ejemplo:
        Manejador = crear_manejador(modelo, tokenizador)
    """
    turno = threading.Lock()  # el modelo atiende una petición cada vez

    class Manejador(BaseHTTPRequestHandler):
        """Atiende las peticiones HTTP.

        Ejemplo:
            ThreadingHTTPServer(("127.0.0.1", 8000), Manejador)
        """

        def enviar(self, codigo: int, contenido: bytes, tipo: str = "application/json"):
            """Envía una respuesta completa.

            Ejemplo:
                self.enviar(200, b"{}")
            """
            self.send_response(codigo)
            self.send_header("Content-Type", f"{tipo}; charset=utf-8")
            self.send_header("Content-Length", str(len(contenido)))
            self.end_headers()
            self.wfile.write(contenido)

        def enviar_json(self, codigo: int, objeto: dict):
            """Envía un objeto en formato JSON.

            Ejemplo:
                self.enviar_json(404, {"error": "no existe"})
            """
            self.enviar(codigo, json.dumps(objeto, ensure_ascii=False).encode())

        def anfitrion_permitido(self) -> bool:
            """Rechaza páginas web ajenas que intenten usar el servidor local.

            Ejemplo:
                if not self.anfitrion_permitido(): return
            """
            if self.server.server_address[0] != "127.0.0.1":
                return True
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def do_GET(self):
            """Responde a la consulta de modelos disponibles.

            Ejemplo:
                curl http://127.0.0.1:8000/v1/models
            """
            if self.anfitrion_permitido() and self.path == "/v1/models":
                self.enviar_json(200, {"object": "list", "data": [{"id": "pandora", "object": "model"}]})
            else:
                self.enviar_json(404, {"error": "no existe"})

        def do_POST(self):
            """Recibe una conversación y devuelve la respuesta del modelo.

            Ejemplo:
                curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \\
                     -d '{"messages": [{"role": "user", "content": "Hola"}]}'
            """
            if not self.anfitrion_permitido() or self.path != "/v1/chat/completions":
                return self.enviar_json(404, {"error": "no existe"})
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self.enviar_json(415, {"error": "se esperaba Content-Type: application/json"})
            try:
                largo = int(self.headers.get("Content-Length", 0))
                if not 0 < largo <= MAX_BYTES:
                    raise ValueError("tamaño de petición no admitido")
                peticion = leer_peticion(self.rfile.read(largo))
            except (ValueError, TypeError) as error:
                return self.enviar_json(400, {"error": str(error)})
            base = {"id": f"pandora-{time.time_ns()}", "model": "pandora", "created": int(time.time())}
            opciones = {"max_tokens": peticion["max_tokens"], "temperatura": peticion["temperatura"],
                        "top_p": peticion["top_p"], "penalizacion_repeticion": 1.1}
            with turno:
                if peticion["continuo"]:
                    return self.enviar_a_trozos(base, peticion["mensajes"], opciones)
                texto = responder(modelo, tokenizador, peticion["mensajes"], **opciones)
            self.enviar_json(200, {**base, "object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": texto}, "finish_reason": "stop"}]})

        def enviar_a_trozos(self, base: dict, mensajes: list, opciones: dict):
            """Envía la respuesta poco a poco, según se genera ("streaming").

            Ejemplo:
                self.enviar_a_trozos(base, mensajes, opciones)
            """
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()

            def enviar_trozo(texto: str):
                """Manda un fragmento de texto.

                Ejemplo:
                    enviar_trozo("Hola")
                """
                parte = {**base, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"content": texto}}]}
                self.wfile.write(f"data: {json.dumps(parte, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            try:
                responder(modelo, tokenizador, mensajes, al_escribir=enviar_trozo, **opciones)
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # quien preguntaba se desconectó
            self.close_connection = True

    return Manejador


def servir(manejador, direccion: str, puerto: int):
    """Arranca el servidor y lo deja escuchando hasta pulsar Ctrl+C.

    Ejemplo:
        servir(crear_manejador(modelo, tokenizador), "127.0.0.1", 8000)
    """
    with ThreadingHTTPServer((direccion, puerto), manejador) as servidor:
        print(f"Escuchando en http://{direccion}:{puerto}  (Ctrl+C para terminar)", flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            print("\nServidor detenido.")


def anadir_opciones_red(parser, puerto: int):
    """Opciones de consola sobre dónde escucha el servidor.

    Ejemplo:
        anadir_opciones_red(parser, 8000)
    """
    parser.add_argument("--direccion", default="127.0.0.1", help="127.0.0.1 = solo este equipo")
    parser.add_argument("--puerto", type=int, default=puerto)
