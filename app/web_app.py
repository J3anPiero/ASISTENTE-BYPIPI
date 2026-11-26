"""Interfaz web del asistente RAG: subir PDFs y chatear con ellos.
Ejecutar:  python web_app.py   ->  http://127.0.0.1:7860
"""
import os
import httpx

import gradio as gr

from CRagEngine import CRagEngine
from historial import CHistorialMd, fnFormatearHistorial

goEngine = CRagEngine()
goHist = None


def _estado():
   laStats = {"document_count": goEngine.loCollec.count(),
              "sources": sorted({c["meta"].get("source", "?") for c in goEngine.paChunks})}
   if not laStats["document_count"]:
      return "**Sin documentos.** Sube uno o más PDFs para empezar."
   laDocs = "\n".join(f"- {s}" for s in laStats["sources"])
   return (f"**Modelo:** `{goEngine.loConfig.llm_model}`\n\n"
           f"**{laStats['document_count']} fragmentos indexados de:**\n{laDocs}")


async def fnSubir(p_aFiles):
   laMsg = []
   for f in p_aFiles or []:
      lcRuta = f if isinstance(f, str) else f.name
      lcNombre = os.path.basename(lcRuta)
      if await goEngine.omIndexPdf(lcRuta, {"Fuente": lcNombre}):
         laMsg.append(f"✅ {lcNombre}: {goEngine.paData['chunks']} fragmentos")
      else:
         laMsg.append(f"❌ {lcNombre}: {goEngine.pcError}")
   return "\n\n".join(laMsg), _estado(), None


async def fnReset():
   await goEngine.omReset()
   return "Base de documentos borrada.", _estado()


async def fnChat(p_cMsg, p_aChat, p_aMem):
   global goHist
   p_cMsg = (p_cMsg or "").strip()
   if not p_cMsg:
      return "", p_aChat, p_aMem
   p_aChat = p_aChat + [{"role": "user", "content": p_cMsg}]
   lnMem = goEngine.loConfig.max_turnos_memoria
   if await goEngine.omConsultar(p_cMsg, fnFormatearHistorial(p_aMem[-lnMem:])):
      lcResp = goEngine.paData["answer"]
      laSrc = goEngine.paData.get("sources", [])
      lcShow = lcResp + (f"\n\n<sub>📎 Fuentes: {', '.join(laSrc)}</sub>" if laSrc else "")
      p_aMem = p_aMem + [(p_cMsg, lcResp)]
      if goHist is None:
         goHist = CHistorialMd(goEngine.loConfig.llm_model, goEngine.loCollec.count(), lnMem)
      goHist.omTurno(p_cMsg, lcResp, laSrc)
   else:
      lcShow = f"⚠️ {goEngine.pcError}"
   return "", p_aChat + [{"role": "assistant", "content": lcShow}], p_aMem


def _chatbot():
   try:   # Gradio 4/5 necesita type="messages"; en Gradio 6 ya es el formato por defecto
      return gr.Chatbot(type="messages", height=520, label="Asistente")
   except TypeError:
      return gr.Chatbot(height=520, label="Asistente")


with gr.Blocks(title="Asistente RAG") as demo:
   gr.Markdown("# 📚 Asistente inteligente de documentos\n"
               "Pregunta lo que quieras sobre tus PDFs. Responde solo con lo que dicen los documentos y cita la fuente.")
   loMem = gr.State([])
   with gr.Row():
      with gr.Column(scale=1, min_width=280):
         loEstado = gr.Markdown(_estado())
         loFiles = gr.File(label="Subir PDFs", file_types=[".pdf"], file_count="multiple")
         loLog = gr.Markdown()
         loBtnReset = gr.Button("🗑️ Borrar todos los documentos", variant="stop", size="sm")
      with gr.Column(scale=3):
         loChat = _chatbot()
         with gr.Row():
            loTxt = gr.Textbox(placeholder="Ej.: ¿Cuánto dura la evaluación en TURNITIN?",
                               show_label=False, scale=5, autofocus=True)
            loBtn = gr.Button("Enviar", variant="primary", scale=1)
         gr.Examples(["¿Cuáles son los pasos para obtener el título?",
                      "¿Cuántos dictaminadores evalúan el borrador de tesis?",
                      "¿Cuánto dura la evaluación de originalidad?",
                      "¿Qué pasa si desapruebo la sustentación?"], inputs=loTxt)
         loBtnLimp = gr.Button("🧹 Nueva conversación", size="sm")

   loFiles.upload(fnSubir, loFiles, [loLog, loEstado, loFiles])
   loBtnReset.click(fnReset, None, [loLog, loEstado])
   loTxt.submit(fnChat, [loTxt, loChat, loMem], [loTxt, loChat, loMem])
   loBtn.click(fnChat, [loTxt, loChat, loMem], [loTxt, loChat, loMem])
   loBtnLimp.click(lambda: ([], []), None, [loChat, loMem])


if __name__ == "__main__":
   try:   # comprobación síncrona (el cliente async se reserva para el loop de Gradio)
      httpx.get(goEngine.loConfig.llm_base_url.rstrip("/") + "/models", timeout=5,
                headers={"Authorization": f"Bearer {goEngine.loConfig.llm_api_key}"}).raise_for_status()
   except Exception as e:
      print(f"AVISO: no se pudo conectar al LLM en {goEngine.loConfig.llm_base_url} ({e}). ¿Está corriendo Ollama?")
   demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7860")), inbrowser=True)
