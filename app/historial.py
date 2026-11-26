import os
from datetime import datetime

from config import HISTORIAL_DIR


def fnFormatearHistorial(p_aHistorial):
   """Convierte la lista de turnos (pregunta, respuesta) en texto para el prompt."""
   return "\n\n".join(f"Usuario: {p}\nAsistente: {r}" for p, r in p_aHistorial)


class CHistorialMd:
   """Guarda cada sesión de chat como un archivo Markdown en app/historial/."""

   def __init__(self, p_cModelo, p_nDocs, p_nMemoria):
      os.makedirs(HISTORIAL_DIR, exist_ok=True)
      self.pcRuta = os.path.join(HISTORIAL_DIR, f"sesion_{datetime.now():%Y%m%d_%H%M%S}.md")
      self.pnTurno = 0
      with open(self.pcRuta, "w", encoding="utf-8") as f:
         f.write(f"# Sesión RAG - {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
         f.write(f"- **Modelo LLM:** {p_cModelo}\n")
         f.write(f"- **Fragmentos indexados:** {p_nDocs}\n")
         f.write(f"- **Memoria activa:** últimos {p_nMemoria} turnos\n\n---\n\n")

   def omTurno(self, p_cPregunta, p_cRespuesta, p_aSources):
      self.pnTurno += 1
      with open(self.pcRuta, "a", encoding="utf-8") as f:
         f.write(f"### Turno {self.pnTurno} - {datetime.now():%H:%M:%S}\n\n")
         f.write(f"**Pregunta:**\n\n{p_cPregunta}\n\n**Respuesta:**\n\n{p_cRespuesta}\n\n")
         if p_aSources:
            f.write("**Fuentes consultadas:**\n" + "".join(f"- {s}\n" for s in sorted(set(p_aSources))))
         f.write("\n---\n\n")

   def omCerrar(self):
      with open(self.pcRuta, "a", encoding="utf-8") as f:
         f.write(f"\n**Sesión finalizada.** Total de turnos: {self.pnTurno}\n")
