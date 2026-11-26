import sys
import asyncio

from CRagEngine import CRagEngine
from historial import CHistorialMd, fnFormatearHistorial


async def main():
   print("=" * 60)
   print("RAG CHAT - Consultar documentos (con memoria)")
   print("=" * 60)
   print("Inicializando motor RAG...")
   loEngine = CRagEngine()
   print("Verificando modelo LLM...")
   if not await loEngine.omVerLlm():
      print(loEngine.pcError)
      sys.exit(1)
   lnMem = loEngine.loConfig.max_turnos_memoria
   print(f"Modelo LLM listo: {loEngine.loConfig.llm_model}")

   laStats = await loEngine.stats()
   if laStats["document_count"] == 0:
      print("No hay documentos indexados. Ejecuta primero: python main_index.py")
      sys.exit(0)
   print(f"Documentos: {', '.join(laStats['sources'])} ({laStats['document_count']} fragmentos)")

   loHist = CHistorialMd(loEngine.loConfig.llm_model, laStats["document_count"], lnMem)
   print(f"Historial: {loHist.pcRuta}")
   print("-" * 60)
   print("Escribe tu pregunta. Comandos: 'limpiar' (borra la memoria), 'salir'.")
   print("-" * 60)

   laHistorial = []
   while True:
      try:
         lcConsul = input("\nPregunta: ").strip()
      except (EOFError, KeyboardInterrupt):
         break
      if not lcConsul:
         continue
      if lcConsul.lower() in ("salir", "exit", "quit", "q", "bye"):
         break
      if lcConsul.lower() == "limpiar":
         laHistorial.clear()
         print("Memoria de conversación borrada.")
         continue

      print("Pensando...")
      lcHist = fnFormatearHistorial(laHistorial[-lnMem:])
      if not await loEngine.omConsultar(lcConsul, lcHist):
         print(loEngine.pcError)
         continue
      lcResp = loEngine.paData["answer"]
      laSources = loEngine.paData.get("sources", [])
      print(f"\nRespuesta:\n{lcResp}")
      if laSources:
         print("\nFuentes: " + ", ".join(laSources))
      laHistorial.append((lcConsul, lcResp))
      loHist.omTurno(lcConsul, lcResp, laSources)

   loHist.omCerrar()
   print(f"\nSesión finalizada. Historial guardado en:\n   {loHist.pcRuta}")


if __name__ == "__main__":
   asyncio.run(main())
