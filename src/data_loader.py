# src/data_loader.py
# Modulo para cargar datos desde el archivo procesado JSON

import os
import json
import pandas as pd
from config import PROCESSED_DATA_PATH

def load_processed_data():
    """
    Carga el dataset procesado desde el archivo JSON.
    
    Returns:
        pd.DataFrame: DataFrame con las canciones procesadas.
        None: Si no se encuentra el archivo o hay error.
    """
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"Error: No se encuentra el archivo {PROCESSED_DATA_PATH}")
        print("Ejecuta primero el notebook de preprocesamiento.")
        return None
    
    try:
        with open(PROCESSED_DATA_PATH, 'r', encoding='utf-8') as f:
            records = json.load(f)
        
        df = pd.DataFrame(records)
        print(f"Dataset cargado correctamente: {len(df)} canciones")
        print(f"Columnas disponibles: {df.columns.tolist()}")
        
        return df
    except json.JSONDecodeError as e:
        print(f"Error al leer el archivo JSON: {e}")
        return None
    except Exception as e:
        print(f"Error inesperado: {e}")
        return None

def get_song_by_id(song_id, df):
    """
    Obtiene una cancion por su ID.
    
    Args:
        song_id (str): ID de la cancion (formato 'song_XXX')
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        dict: Diccionario con los datos de la cancion, o None si no existe
    """
    try:
        if 'id' not in df.columns:
            idx = int(song_id.split('_')[1]) if '_' in song_id else None
            if idx is not None and idx < len(df):
                return df.iloc[idx].to_dict()
            return None
        
        row = df[df['id'] == song_id]
        if not row.empty:
            return row.iloc[0].to_dict()
        return None
    except Exception as e:
        print(f"Error al buscar cancion por ID: {e}")
        return None

def get_songs_by_artist(artist_name, df):
    """
    Busca canciones por nombre de artista.
    
    Args:
        artist_name (str): Nombre del artista (puede ser parcial)
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        pd.DataFrame: DataFrame filtrado con las canciones del artista
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    mask = df['artists'].str.lower().str.contains(artist_name.lower(), na=False)
    return df[mask]

def get_songs_by_genre(genre, df):
    """
    Busca canciones por genero.
    
    Args:
        genre (str): Genero a buscar (puede ser parcial)
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        pd.DataFrame: DataFrame filtrado con las canciones del genero
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    mask = df['genre'].str.lower().str.contains(genre.lower(), na=False)
    return df[mask]

def get_songs_by_mood(mood, df):
    """
    Busca canciones por estado de animo.
    
    Args:
        mood (str): Estado de animo a filtrar
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        pd.DataFrame: DataFrame filtrado con las canciones del mood
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    if mood == "Todos":
        return df
    
    mask = df['mood'] == mood
    return df[mask]

def get_songs_by_source(source, df):
    """
    Busca canciones por fuente.
    
    Args:
        source (str): Fuente a filtrar ('Spotify General', 'K-Pop Hit', 'Todos')
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        pd.DataFrame: DataFrame filtrado con las canciones de la fuente
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    if source == "Todos":
        return df
    
    mask = df['source'] == source
    return df[mask]

def get_songs_by_era(era, df):
    """
    Busca canciones por era.
    
    Args:
        era (str): Era a filtrar ('90s', '00s', '10s', '20s', 'desconocida')
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        pd.DataFrame: DataFrame filtrado con las canciones de la era
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    if era == "Todos":
        return df
    
    mask = df['era'] == era
    return df[mask]

def get_available_genres(df):
    """
    Obtiene la lista de generos disponibles.
    
    Returns:
        list: Lista de generos unicos
    """
    if df is None or df.empty:
        return []
    
    return sorted(df['genre'].unique().tolist())

def get_available_moods(df):
    """
    Obtiene la lista de estados de animo disponibles.
    
    Returns:
        list: Lista de moods unicos
    """
    if df is None or df.empty:
        return []
    
    return sorted(df['mood'].unique().tolist())

def get_available_eras(df):
    """
    Obtiene la lista de eras disponibles.
    
    Returns:
        list: Lista de eras unicas
    """
    if df is None or df.empty:
        return []
    
    return sorted(df['era'].unique().tolist())
