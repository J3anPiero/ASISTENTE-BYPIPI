#!/usr/bin/env python3
"""
setup_models.py
Ejecutar UNA SOLA VEZ con Internet para descargar lo necesario.
El modelo de embeddings se guarda en app/models/ (portable).
"""
import os
import sys
import shutil
import subprocess

from config import MODELS_DIR, EMBEDDING_MODEL_PATH, CConfig

os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print(" SETUP RAG LOCAL - Descarga de modelos")
print("=" * 60)
print(f"Modelos se guardarán en: {MODELS_DIR}\n")

# 1. Ollama (opcional si usas FreeLLMAPI u otro endpoint)
if "11434" in CConfig.llm_base_url:
   print("1) Verificando Ollama...")
   if not shutil.which("ollama"):
      print("Ollama no está instalado. Descárgalo de https://ollama.com/download")
      sys.exit(1)
   lcModelo = input(f"\n¿Qué modelo LLM deseas usar? [{CConfig.llm_model}]: ").strip("﻿ \t\r\n") or CConfig.llm_model
   print(f"Descargando/verificando modelo LLM: {lcModelo} ...")
   if subprocess.run(["ollama", "pull", lcModelo]).returncode != 0:
      print(f"Error descargando {lcModelo}")
      sys.exit(1)
   print(f"Modelo LLM '{lcModelo}' listo.")
   if lcModelo != CConfig.llm_model:
      print(f"Recuerda: set LLM_MODEL={lcModelo}  (o edita config.py)")
else:
   print(f"1) LLM remoto configurado: {CConfig.llm_base_url} (se omite Ollama)")

# 2. Modelo de embeddings
if os.path.isfile(os.path.join(EMBEDDING_MODEL_PATH, "config.json")):
   print(f"\n2) Modelo de embeddings ya existe en: {EMBEDDING_MODEL_PATH}")
else:
   print("\n2) Descargando modelo de embeddings (all-MiniLM-L6-v2, ~90 MB)...")
   from sentence_transformers import SentenceTransformer
   loModel = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
   loModel.save(EMBEDDING_MODEL_PATH)
   print("Modelo de embeddings guardado localmente.")

lnSize = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(EMBEDDING_MODEL_PATH) for f in fs)
print(f"   Embeddings: {lnSize / 1024 / 1024:.1f} MB")
print("\n" + "=" * 60)
print(" SETUP COMPLETADO - ya puedes trabajar sin Internet (con Ollama)")
print("=" * 60)
