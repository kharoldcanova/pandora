"""Web demo: conversar con tu modelo desde el navegador.

Reutiliza el servidor API y le añade una página sencilla.

Adaptado en idea de scripts/web_demo.py de MiniMind (Apache 2.0), sin Streamlit.

¿Nuevo en el tema? Lee primero guia/11-web.md
"""
from pandora.servidor import crear_manejador

PAGINA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pandora</title>
<style>
 body { font-family: system-ui, sans-serif; max-width: 640px; margin: 0 auto; padding: 16px; }
 #charla div { padding: 10px 14px; border-radius: 10px; margin: 8px 0; white-space: pre-wrap; }
 .user { background: #dbeafe; margin-left: 60px !important; }
 .assistant { background: #f1f5f9; margin-right: 60px !important; }
 form { display: flex; gap: 8px; }
 input[type=text] { flex: 1; padding: 10px; }
 button { padding: 10px 16px; }
</style></head><body>
<h1>Pandora</h1>
<p>Un modelo muy pequeño: comprueba lo que diga.</p>
<div id="charla"></div>
<form id="formulario">
 <input type="text" id="texto" placeholder="Escribe tu mensaje" autocomplete="off">
 <button>Enviar</button>
</form>
<p><label>Temperatura <input type="range" id="temperatura" min="0" max="1.5" step="0.1" value="0.7"></label></p>
<script>
const mensajes = [];
function burbuja(quien, texto) {
  const caja = document.createElement("div");
  caja.className = quien;
  caja.textContent = texto;  // textContent: el texto nunca se interpreta como código
  document.getElementById("charla").appendChild(caja);
  return caja;
}
document.getElementById("formulario").addEventListener("submit", async (evento) => {
  evento.preventDefault();
  const campo = document.getElementById("texto"), boton = evento.target.querySelector("button");
  const texto = campo.value.trim();
  if (!texto || boton.disabled) return;
  campo.value = ""; boton.disabled = true;
  mensajes.push({role: "user", content: texto});
  burbuja("user", texto);
  const caja = burbuja("assistant", "...");
  try {
    const respuesta = await fetch("/v1/chat/completions", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({messages: mensajes.slice(-6), stream: true,
                            temperature: Number(document.getElementById("temperatura").value)})});
    if (!respuesta.ok) throw new Error((await respuesta.json()).error);
    const lector = respuesta.body.getReader(), traductor = new TextDecoder();
    let pendiente = "", escrito = "";
    while (true) {
      const {done, value} = await lector.read();
      if (done) break;
      pendiente += traductor.decode(value, {stream: true});
      const partes = pendiente.split("\\n\\n");
      pendiente = partes.pop();
      for (const parte of partes) {
        const dato = parte.replace(/^data: /, "");
        if (dato === "[DONE]") continue;
        escrito += JSON.parse(dato).choices[0].delta.content;
        caja.textContent = escrito;
      }
    }
    mensajes.push({role: "assistant", content: escrito});
  } catch (error) {
    caja.textContent = "Error: " + error.message;
    mensajes.pop();
  }
  boton.disabled = false; campo.focus();
});
</script></body></html>
"""


def crear_manejador_web(modelo, tokenizador):
    """El manejador del servidor API, que además entrega la página en "/".

    Ejemplo:
        servir(crear_manejador_web(modelo, tokenizador), "127.0.0.1", 8080)
    """
    class ManejadorWeb(crear_manejador(modelo, tokenizador)):
        """Añade la página web al servidor.

        Ejemplo:
            ThreadingHTTPServer(("127.0.0.1", 8080), ManejadorWeb)
        """

        def do_GET(self):
            """Entrega la página; el resto lo atiende el servidor API.

            Ejemplo:
                abrir http://127.0.0.1:8080/ en el navegador
            """
            if self.path == "/" and self.anfitrion_permitido():
                self.enviar(200, PAGINA.encode(), "text/html")
            else:
                super().do_GET()

    return ManejadorWeb
