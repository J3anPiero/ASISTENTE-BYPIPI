import os
import sys
import asyncio

from CRagEngine import CRagEngine


async def main():
   print("=" * 60)
   print("RAG INDEXADOR - Cargar documentos")
   print("=" * 60)
   print("Inicializando motor RAG...")
   loEngine = CRagEngine()

   laStats = await loEngine.stats()
   lnDocs = laStats["document_count"]
   if lnDocs > 0:
      print(f"Hay {lnDocs} fragmentos guardados de: {', '.join(laStats['sources'])}")
      if input("   ¿Borrar todo antes de cargar nuevos PDFs? (s/n): ").strip().lower() == "s":
         await loEngine.omReset()
         print("Colección limpia")
      else:
         print("Se agregarán los nuevos PDFs a los existentes.")

   # Se pueden pasar rutas como argumentos: python main_index.py a.pdf b.pdf
   laPendientes = list(sys.argv[1:])
   lnTotal = 0
   while True:
      print("-" * 60)
      if laPendientes:
         lcFilPdf = laPendientes.pop(0)
      else:
         lcFilPdf = input("Ruta del PDF a cargar (Enter para terminar): ").strip().strip('"').strip("'")
         if not lcFilPdf:
            break
      if not os.path.isfile(lcFilPdf) or not lcFilPdf.lower().endswith(".pdf"):
         print(f"No es un PDF válido: {lcFilPdf}")
         continue
      print(f"Indexando '{os.path.basename(lcFilPdf)}'...")
      if await loEngine.omIndexPdf(lcFilPdf, {"Fuente": os.path.basename(lcFilPdf)}):
         lnTotal += 1
         print(f"PDF indexado: {loEngine.paData['chunks']} fragmentos.")
      else:
         print(loEngine.pcError)
      if not laPendientes and len(sys.argv) > 1:
         break

   laStats = await loEngine.stats()
   print("=" * 60)
   print(f"{lnTotal} PDF(s) cargado(s). Total de fragmentos: {laStats['document_count']}")
   print("=" * 60)
   print("Ahora ejecuta: python main_chat.py   (o python web_app.py)")


if __name__ == "__main__":
   asyncio.run(main())
