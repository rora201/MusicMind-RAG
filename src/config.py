# src/config.py
# Configuracion central del proyecto MusicMind RAG

import os

BASE_DIR = '/content/drive/MyDrive/MusicMind_RAG'

DATA_DIR = os.path.join(BASE_DIR, 'data')
SRC_DIR = os.path.join(BASE_DIR, 'src')
CHROMA_DIR = os.path.join(BASE_DIR, 'chroma_db')
PROFILES_DIR = os.path.join(BASE_DIR, 'profiles')

PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed_songs.json')

EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EMBEDDING_DIM = 384
MAX_TEXT_LENGTH = 512

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

TOP_K_RESULTS = 10
RESULTS_TO_SHOW = 5
MAX_SONGS_TO_PROCESS = None

MOOD_OPTIONS = [
    "Todos",
    "energetico_alegre",
    "feliz_alegre",
    "energetico_intenso",
    "triste_melancolico",
    "neutro"
]

SOURCE_OPTIONS = [
    "Todos",
    "Spotify General",
    "K-Pop Hit"
]

APP_TITLE = "MusicMind RAG - Asistente Musical"
APP_DESCRIPTION = "Encuentra canciones que realmente te gusten."

def get_project_paths():
    return {
        'base_dir': BASE_DIR,
        'data_dir': DATA_DIR,
        'src_dir': SRC_DIR,
        'chroma_dir': CHROMA_DIR,
        'profiles_dir': PROFILES_DIR,
        'processed_data': PROCESSED_DATA_PATH
    }

def ensure_directories():
    directories = [DATA_DIR, SRC_DIR, CHROMA_DIR, PROFILES_DIR]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Estructura de carpetas verificada.")
