import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import re
import logging
import unicodedata
import hashlib
import numpy as np
import httpx
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from openai import AsyncOpenAI

from config import CConfig, CHROMA_PATH, EMBEDDING_MODEL_PATH

logging.getLogger("chromadb").disabled = True


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _tokens(t: str):
    return re.findall(r"\w+", _norm(t))


def _stems(t: str):
    """Lematización ligera para español: se compara por prefijo de 6 letras,
    así 'desapruebo' ~ 'desaprobación' y 'evaluar' ~ 'evaluación'."""
    return [w[:6] for w in _tokens(t)]


# Preguntas de seguimiento que dependen de la anterior
_SEGUIM = re.compile(r"^(y|e|pero|entonces|tambien)\b|\b(eso|esto|ello|ese|esa|este|esta|dicho|dicha|mismo|misma)\b"
                     r"|\w+(ar|er|ir|ando|iendo)(lo|la|los|las|le|les)$")   # revisarlo, presentarla...

# Preguntas que piden una visión general necesitan más fragmentos
_GLOBAL = re.compile(r"\b(pasos|etapas|resumen|resume|resumir|todo el (proceso|procedimiento)|proceso completo|fases|requisitos)\b")


# Palabras que NO deben considerarse "raras" para el filtro prioritario
_STOP = set(_tokens("""
de la el los las un una unos unas y o u en a al del que qué cual cuales
como cómo cuando cuándo donde dónde por para con sin sobre entre
es son fue ser esta este esto estas estos ese esa eso esos esas
se su sus mi mis tu tus nos les lo le me te
tiempo toma tarda dura cuanto cuánto cuánta cuántos cuántas
puede pueden debe deben hace hacer tiene tienen
mas más menos muy poco mucho cuales quien quién quienes
documento proceso procedimiento explica explicame dime sobre pasos
"""))

_NO_INFO = "No encuentro información relevante en el documento proporcionado."


class CRagEngine:

    def __init__(self):
        self.paData = None
        self.pcError = None
        self.loConfig = CConfig()
        if not os.path.isfile(os.path.join(EMBEDDING_MODEL_PATH, "config.json")):
            raise RuntimeError(
                f"No se encontró el modelo de embeddings en {EMBEDDING_MODEL_PATH}. "
                "Ejecuta primero: python setup_models.py"
            )
        self.loEmbedd = SentenceTransformer(EMBEDDING_MODEL_PATH, local_files_only=True)
        self.loChroma = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.loCollec = self.loChroma.get_or_create_collection(name="documents")
        self.loCliLlm = AsyncOpenAI(
            api_key=self.loConfig.llm_api_key,
            base_url=self.loConfig.llm_base_url,
            http_client=httpx.AsyncClient(timeout=300.0),
        )
        self.paChunks, self.loBm25 = [], None
        self._rebuild_bm25()

    # ---------------------------------------------------------------- índice
    def _rebuild_bm25(self):
        try:
            todo = self.loCollec.get(include=["documents", "metadatas"])
            docs = todo.get("documents") or []
            metas = todo.get("metadatas") or []
            self.paChunks = [{"text": d, "meta": m} for d, m in zip(docs, metas)]
            self.loBm25 = BM25Okapi([_stems(c["text"]) for c in self.paChunks]) if self.paChunks else None
        except Exception:
            self.paChunks, self.loBm25 = [], None

    def mxExtraerTexto(self, p_cFilPdf):
        loReader = PdfReader(p_cFilPdf)
        return "\n".join((p.extract_text() or "") for p in loReader.pages)

    # Chunking por artículos/secciones numeradas
    def mxChunkTexto(self, p_cTexto):
        patron = re.compile(
            r"(?m)(?=^\s*(?:\d{1,2}\.\s+[A-ZÁÉÍÓÚÑa-záéíóúñ]"
            r"|[Aa]rt[íi]culo\s+\d+"
            r"|ART[ÍI]CULO\s+\d+"
            r"|[Cc]ap[íi]tulo\s+\d+"
            r"|CAP[ÍI]TULO\s+\d+))"
        )
        partes = [p.strip() for p in patron.split(p_cTexto) if p.strip()] or [p_cTexto]

        tam = max(self.loConfig.chunk_size, 600)
        solape = self.loConfig.chunk_overlap
        if tam <= solape:
            solape = tam // 5

        finales = []
        for p in partes:
            if len(p) <= tam:
                finales.append(p)
                continue
            i = 0
            while i < len(p):
                finales.append(p[i: i + tam])
                if i + tam >= len(p):
                    break
                i += tam - solape

        salida, vistos, idx = [], set(), 0
        for c in finales:
            if len(c) < 80 or c in vistos:
                continue
            vistos.add(c)
            salida.append({"text": c, "index": idx})
            idx += 1
        return salida

    async def omVerLlm(self):
        try:
            laModels = await self.loCliLlm.models.list()
            laModDis = [m.id for m in laModels.data]
            if self.loConfig.llm_model in laModDis or not laModDis:
                return True
            self.pcError = (f"EL MODELO [{self.loConfig.llm_model}] NO ESTÁ DISPONIBLE. "
                            f"Disponibles: {', '.join(laModDis[:10])}")
        except Exception as e:
            self.pcError = (f"NO SE PUDO CONECTAR AL LLM en {self.loConfig.llm_base_url} [{e}]. "
                            "¿Está corriendo Ollama? (ejecuta: ollama serve)")
        return False

    async def omIndexPdf(self, p_cFilPdf, p_cMetDat=None):
        try:
            lcTexto = self.mxExtraerTexto(p_cFilPdf)
        except Exception as e:
            self.pcError = f"NO SE PUDO LEER EL PDF [{e}]"
            return False
        if not lcTexto.strip():
            self.pcError = "NO SE PUDO EXTRAER TEXTO DEL PDF (¿es un PDF escaneado?)"
            return False
        laChunks = self.mxChunkTexto(lcTexto)
        if not laChunks:
            self.pcError = "NO SE PUDO GENERAR LOS FRAGMENTOS (CHUNKS)"
            return False
        lcSource = os.path.basename(p_cFilPdf)
        laIds = [hashlib.md5(f"{lcSource}|{c['text']}".encode()).hexdigest() for c in laChunks]
        laTexto = [c["text"] for c in laChunks]
        laMetada = [{"source": lcSource, "chunk_index": c["index"], **(p_cMetDat or {})} for c in laChunks]
        embs = self.loEmbedd.encode(laTexto, normalize_embeddings=True).tolist()
        # upsert: volver a indexar el mismo PDF no duplica fragmentos
        self.loCollec.upsert(ids=laIds, documents=laTexto, metadatas=laMetada, embeddings=embs)
        self._rebuild_bm25()
        self.paData = {"chunks": len(laChunks), "source": lcSource}
        return True

    # ------------------------------------------------- retrieval híbrido
    def _retrieval_hibrido(self, p_cConsul, n_cand=15):
        n_cand = max(1, min(n_cand, self.loCollec.count()))
        # 1) búsqueda vectorial
        q = self.loEmbedd.encode([p_cConsul], normalize_embeddings=True).tolist()
        res = self.loCollec.query(query_embeddings=q, n_results=n_cand,
                                  include=["documents", "metadatas"])
        docs_vec = res["documents"][0]
        metas_vec = res["metadatas"][0]

        # 2) búsqueda léxica BM25
        docs_bm, metas_bm = [], []
        if self.loBm25 and self.paChunks:
            scores = self.loBm25.get_scores(_stems(p_cConsul))
            for i in np.argsort(-scores)[:n_cand]:
                if scores[i] <= 0:
                    continue
                docs_bm.append(self.paChunks[i]["text"])
                metas_bm.append(self.paChunks[i]["meta"])

        # 3) Reciprocal Rank Fusion
        K = 60
        fus, doc2meta = {}, {}
        for r, d in enumerate(docs_vec):
            fus[d] = fus.get(d, 0) + 1 / (K + r + 1)
            doc2meta[d] = metas_vec[r]
        for r, d in enumerate(docs_bm):
            fus[d] = fus.get(d, 0) + 1 / (K + r + 1)
            doc2meta.setdefault(d, metas_bm[r])
        orden = [(d, doc2meta.get(d, {})) for d, _ in sorted(fus.items(), key=lambda x: -x[1])]

        # 4) Filtro por término poco frecuente (p. ej. "TURNITIN")
        palabras_raras = [w[:6] for w in _tokens(p_cConsul) if len(w) >= 5 and w not in _STOP]
        for w in palabras_raras:
            con_palabra = [c for c in self.paChunks if w in set(_stems(c["text"]))]
            if 0 < len(con_palabra) <= 3:
                if self.loConfig.debug:
                    print(f"[retrieval] '{w}' aparece en {len(con_palabra)} fragmento(s) -> prioritario")
                prior_textos = {c["text"] for c in con_palabra}
                prior = [(c["text"], c["meta"]) for c in con_palabra]
                return prior + [(d, m) for d, m in orden if d not in prior_textos], len(prior)

        return orden, 0

    async def omConsultar(self, p_cConsul, p_cHistorial=""):
        laFuentes = set()
        try:
            if self.loCollec.count() == 0:
                self.paData = {"answer": "Aún no hay documentos cargados.", "sources": [], "model": self.loConfig.llm_model}
                return True
            # Si es una pregunta de seguimiento ("¿y cuánto dura?", "¿quién lo revisa?"),
            # se añade la pregunta anterior para recuperar el mismo tema
            lcConsRet = p_cConsul
            if p_cHistorial and _SEGUIM.search(_norm(p_cConsul).strip(" ¿?¡!")):
                lcUltima = p_cHistorial.rsplit("Usuario:", 1)[-1].split("\nAsistente:")[0].strip()
                lcConsRet = f"{lcUltima} {p_cConsul}"

            cand, nPrior = self._retrieval_hibrido(lcConsRet, n_cand=max(self.loConfig.top_k * 4, 15))
            if not cand:
                self.paData = {"answer": _NO_INFO, "sources": [], "model": self.loConfig.llm_model}
                return True

            # Los fragmentos con el término prioritario van primero; preguntas globales reciben más contexto
            n_finales = self.loConfig.top_k
            if _GLOBAL.search(_norm(p_cConsul)):
                # visión general: más fragmentos y en el orden original del documento
                finales = sorted(cand[:max(n_finales, 16)],
                                 key=lambda x: (x[1].get("source", ""), x[1].get("chunk_index", 0)))
            else:
                finales = cand[:n_finales]

            if self.loConfig.debug:
                print("\n=== FRAGMENTOS RECUPERADOS ===")
                for i, (d, m) in enumerate(finales):
                    print(f"[{i+1}] ({m.get('source')}) {d[:300]}...")
                print("==============================\n")

            # Fallback extractivo: un único fragmento prioritario que contiene un plazo
            if nPrior == 1 and re.search(r"(dura|tarda|plazo|tiempo|cu[aá]nt)", _norm(p_cConsul)):
                d0, m0 = finales[0]
                m_num = re.search(
                    r'([^.]*?\b(?:un|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|\d+)'
                    r'\s*\(\d+\)\s*(?:días?|horas?|semanas?|meses?|años?)[^.]*\.)',
                    d0, re.IGNORECASE,
                )
                if m_num:
                    titulo = d0.split("\n", 1)[0].strip()
                    self.paData = {
                        "answer": f"Según «{titulo}»: \"{m_num.group(1).strip()}\"",
                        "sources": [m0.get("source", "Desconocido")],
                        "model": "extractivo",
                    }
                    return True

            laContext = []
            for i, (d, m) in enumerate(finales):
                laContext.append(f"[Fragmento {i+1} | {m.get('source', '?')}]\n{d}")
                laFuentes.add(m.get("source", "Desconocido"))
            lcContext = "\n\n".join(laContext)

            lcHist = ""
            if p_cHistorial:
                lcHist = ("Conversación previa (úsala solo para saber a qué se refiere la pregunta):\n"
                          f"{p_cHistorial}\n\n")
            lcPrompt = (
                f"FRAGMENTOS DEL DOCUMENTO (ordenados de más a menos relevante):\n\n{lcContext}\n\n"
                f"{lcHist}"
                "INSTRUCCIONES:\n"
                "- Responde usando la información de los fragmentos; el Fragmento 1 suele ser el más relevante.\n"
                "- Entiende sinónimos y otras formas de las palabras (desapruebo = desaprobación = desaprobado; "
                "cuánto demora = plazo = duración; compañero = otro bachiller).\n"
                "- Expresiones como 'este procedimiento' o 'dicho proceso' se refieren al título del artículo "
                "en que aparecen. No mezcles plazos ni cifras de artículos distintos.\n"
                "- Al dar un dato concreto (plazo, número, requisito), cita la frase textual entre comillas "
                "e indica el número de fragmento, por ejemplo [Fragmento 2].\n"
                "- Si piden pasos, etapas o un resumen, responde con una lista numerada breve en el orden del documento.\n"
                f"- Solo si ningún fragmento trata el tema de la pregunta, responde: \"{_NO_INFO}\"\n"
                "- Responde en español, claro y conciso.\n\n"
                f"PREGUNTA: {p_cConsul}\n\nRESPUESTA:"
            )
            laMensaj = [
                {"role": "system", "content": (
                    "Eres un asistente experto y preciso que responde preguntas sobre documentos "
                    "normativos. Nunca inventas datos: todo lo que afirmas está en los fragmentos."
                )},
                {"role": "user", "content": lcPrompt},
            ]
            loRespon = await self.loCliLlm.chat.completions.create(
                model=self.loConfig.llm_model,
                messages=laMensaj,
                temperature=0.0,
                max_tokens=700,
            )
        except Exception as e:
            self.pcError = f"NO SE PUDO PROCESAR LA PREGUNTA [{e}]"
            return False

        lcAnswer = (loRespon.choices[0].message.content or "").strip()
        self.paData = {
            "answer": lcAnswer,
            "sources": [] if _NO_INFO[:30] in lcAnswer else sorted(laFuentes),
            "model": self.loConfig.llm_model,
        }
        return True

    async def stats(self):
        laFuentes = sorted({c["meta"].get("source", "?") for c in self.paChunks})
        return {"collection_name": "documents", "document_count": self.loCollec.count(), "sources": laFuentes}

    async def omReset(self):
        self.loChroma.delete_collection("documents")
        self.loCollec = self.loChroma.get_or_create_collection(name="documents")
        self.paChunks, self.loBm25 = [], None
