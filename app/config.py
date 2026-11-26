# Configuración del asistente RAG.
# Cualquier valor se puede cambiar con variables de entorno sin tocar el código, p. ej.:
#   set LLM_MODEL=gemma4:26b
#   set LLM_BASE_URL=http://localhost:3001/v1   (para usar FreeLLMAPI en vez de Ollama)
#   set LLM_API_KEY=tu_clave_unificada
# Para saber si Ollama está corriendo:  curl http://localhost:11434/api/tags
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDING_MODEL_PATH = os.path.join(MODELS_DIR, "all-MiniLM-L6-v2")
HISTORIAL_DIR = os.path.join(BASE_DIR, "historial")


class CConfig:
   embedding_model: str = EMBEDDING_MODEL_PATH
   llm_model: str = os.getenv("LLM_MODEL", "llama3.2:latest")
   llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
   llm_api_key: str = os.getenv("LLM_API_KEY", "ollama")
   chunk_size: int = 1000
   chunk_overlap: int = 150
   top_k: int = 4          # fragmentos enviados al LLM
   max_turnos_memoria: int = 5
   debug: bool = os.getenv("RAG_DEBUG", "0") == "1"   # muestra fragmentos recuperados
