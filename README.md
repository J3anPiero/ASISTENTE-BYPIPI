# 📚 Asistente BYPIPI — chatea con tus PDFs

Asistente inteligente que responde preguntas sobre tus documentos PDF (reglamentos,
procedimientos, manuales…) usando IA **local** con [Ollama](https://ollama.com).
Después de instalarlo funciona **sin Internet**.

- Búsqueda híbrida: semántica (embeddings) + palabras clave (BM25)
- Recuerda la conversación (preguntas de seguimiento como "¿y cuánto dura?")
- Cita la frase del documento y la fuente
- Interfaz web para subir PDFs y chatear, o chat por consola
- Guarda cada conversación en `app/historial/`

📄 **Guía completa en PDF:** [docs/Guia_Asistente_BYPIPI.pdf](docs/Guia_Asistente_BYPIPI.pdf) — qué es, cómo funciona, instalación y uso.

![Interfaz web](docs/captura_web.jpg)

---

## ✅ Requisitos

- Windows, Linux o macOS
- [Python 3.10 o superior](https://www.python.org/downloads/) (en Windows marca **"Add Python to PATH"**)
- [Ollama](https://ollama.com/download)
- ~3 GB libres (modelo LLM + dependencias)

## 🚀 Instalación

### 1. Descargar el proyecto

```bash
git clone https://github.com/J3anPiero/ASISTENTE-BYPIPI.git
cd ASISTENTE-BYPIPI
```

(O en GitHub: **Code → Download ZIP** y descomprímelo.)

### 2. Instalar Ollama y el modelo de lenguaje

Instala Ollama desde https://ollama.com/download y luego:

```bash
ollama pull llama3.2
```

### 3. Crear el entorno de Python e instalar dependencias

**Windows (PowerShell o CMD):**

```bash
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> La primera línea de `torch` instala la versión solo-CPU (más liviana). Si tienes GPU NVIDIA puedes omitirla.

### 4. Descargar el modelo de embeddings (una sola vez, con Internet)

```bash
cd app
python setup_models.py
```

Presiona **Enter** para aceptar el modelo por defecto. El modelo se guarda en `app/models/`.

---

## 💬 Uso

### Interfaz web (recomendado)

- **Windows:** doble clic en `iniciar_web.bat`
- **Cualquier sistema:** `cd app` y `python web_app.py`

Se abre http://127.0.0.1:7860 en el navegador:
1. Sube tus PDFs en el panel izquierdo.
2. Escribe tu pregunta en el chat.

### Consola

```bash
cd app
python main_index.py ../documentos/ProcesoTesis.pdf   # cargar uno o más PDFs
python main_chat.py                                  # chatear
```

En el chat: `limpiar` borra la memoria de la conversación, `salir` termina.
En Windows también puedes usar `iniciar_chat.bat`.

En `documentos/` hay un PDF de ejemplo (`ProcesoTesis.pdf`) para probar con preguntas como:
- ¿Cuánto dura la evaluación en TURNITIN?
- ¿Cuáles son los pasos para obtener el título?
- ¿Qué pasa si desapruebo la sustentación?

---

## ⚙️ Configuración

Se configura con variables de entorno o editando `app/config.py`:

| Variable       | Por defecto                 | Para qué sirve |
|----------------|-----------------------------|----------------|
| `LLM_MODEL`    | `llama3.2:latest`           | Modelo de Ollama (p. ej. `gemma3`, `qwen2.5`; los más grandes son más precisos pero más lentos) |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Cualquier API compatible con OpenAI (p. ej. FreeLLMAPI: `http://localhost:3001/v1`) |
| `LLM_API_KEY`  | `ollama`                    | Clave de la API, si la necesita |
| `RAG_DEBUG`    | `0`                         | `1` muestra en consola los fragmentos recuperados |
| `PORT`         | `7860`                      | Puerto de la interfaz web |

Ejemplo (Windows):

```bash
set LLM_MODEL=qwen2.5:7b
iniciar_web.bat
```

## 🗂️ Estructura

```
├── app/
│   ├── config.py          ← configuración
│   ├── CRagEngine.py      ← motor RAG (indexado, búsqueda híbrida, LLM)
│   ├── web_app.py         ← interfaz web (Gradio)
│   ├── main_index.py      ← cargar PDFs por consola
│   ├── main_chat.py       ← chat por consola
│   ├── historial.py       ← guarda las sesiones en Markdown
│   └── setup_models.py    ← descarga del modelo de embeddings
├── documentos/            ← PDF de ejemplo
├── iniciar_web.bat
├── iniciar_chat.bat
└── requirements.txt
```

Se generan al usarlo (no están en el repo): `venv/`, `app/models/`, `app/chroma_db/` (base de datos de documentos) y `app/historial/`.

## 🛠️ Problemas comunes

| Problema | Solución |
|----------|----------|
| `NO SE PUDO CONECTAR AL LLM` | Abre Ollama o ejecuta `ollama serve` |
| `EL MODELO ... NO ESTÁ DISPONIBLE` | `ollama pull llama3.2` o cambia `LLM_MODEL` |
| `No se encontró el modelo de embeddings` | Ejecuta `python setup_models.py` dentro de `app/` |
| `NO SE PUDO EXTRAER TEXTO DEL PDF` | El PDF es una imagen escaneada; necesita OCR primero |
| `python` no se reconoce | Reinstala Python marcando "Add Python to PATH" |

## 📦 Llevarlo a otra PC sin Internet

Copia la carpeta `app/` completa (incluye `models/` y `chroma_db/`). En la otra PC instala
Python, las dependencias y Ollama, y copia los modelos de Ollama (`~/.ollama/models`).
