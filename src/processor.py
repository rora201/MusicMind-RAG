# src/processor.py
# Modulo para procesar y preparar textos para la base vectorial

import pandas as pd
from config import CHUNK_SIZE, CHUNK_OVERLAP

def prepare_song_text(song):
    """
    Prepara el texto de una cancion para ser indexado.
    
    Args:
        song (dict): Diccionario con los datos de la cancion
        
    Returns:
        str: Texto estructurado para embedding
    """
    if song is None:
        return ""
    
    track = song.get('track_name', 'Desconocido')
    artist = song.get('artists', 'Desconocido')
    album = song.get('album_name', 'Desconocido')
    genre = song.get('genre', 'Desconocido')
    mood = song.get('mood', 'neutro')
    era = song.get('era', 'desconocida')
    topics = song.get('topics', [])
    
    topics_str = ', '.join(topics) if topics else 'sin temas especificos'
    
    text = f"""
    Cancion: {track}
    Artista: {artist}
    Album: {album}
    Genero: {genre}
    Estado de animo: {mood}
    Era: {era}
    Temas: {topics_str}
    """
    
    return text.strip()

def create_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Divide un texto en chunks con superposicion.
    
    Args:
        text (str): Texto a dividir
        chunk_size (int): Tamano maximo de cada chunk
        overlap (int): Superposicion entre chunks
        
    Returns:
        list: Lista de chunks de texto
    """
    if not text or len(text) <= chunk_size:
        return [text] if text else []
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + chunk_size, text_length)
        
        if end < text_length:
            last_space = text.rfind(' ', start, end)
            if last_space > start:
                end = last_space
        
        chunks.append(text[start:end].strip())
        start = end - overlap if end < text_length else end
        
        if start >= text_length:
            break
    
    return chunks

def process_songs_for_indexing(df):
    """
    Procesa todas las canciones del DataFrame para indexacion.
    
    Args:
        df (pd.DataFrame): DataFrame con las canciones
        
    Returns:
        list: Lista de diccionarios con id, texto y metadatos
    """
    if df is None or df.empty:
        print("No hay datos para procesar.")
        return []
    
    documents = []
    
    for idx, row in df.iterrows():
        song = row.to_dict()
        
        song_id = f"song_{idx}"
        song['id'] = song_id
        
        text = prepare_song_text(song)
        chunks = create_chunks(text)
        
        for chunk_idx, chunk in enumerate(chunks):
            doc = {
                'id': f"{song_id}_chunk_{chunk_idx}",
                'song_id': song_id,
                'text': chunk,
                'metadata': {
                    'track_name': song.get('track_name', 'Desconocido'),
                    'artists': song.get('artists', 'Desconocido'),
                    'album': song.get('album_name', 'Desconocido'),
                    'genre': song.get('genre', 'Desconocido'),
                    'mood': song.get('mood', 'neutro'),
                    'era': song.get('era', 'desconocida'),
                    'source': song.get('source', 'Desconocido'),
                    'popularity': song.get('popularity', 0)
                }
            }
            documents.append(doc)
    
    print(f"Procesados: {len(df)} canciones, {len(documents)} chunks generados.")
    return documents

def get_song_summary(song):
    """
    Obtiene un resumen de una cancion para mostrar.
    
    Args:
        song (dict): Diccionario con los datos de la cancion
        
    Returns:
        str: Resumen formateado
    """
    if song is None:
        return "Cancion no disponible"
    
    track = song.get('track_name', 'Desconocido')
    artist = song.get('artists', 'Desconocido')
    album = song.get('album_name', 'Desconocido')
    genre = song.get('genre', 'Desconocido')
    mood = song.get('mood', 'neutro')
    
    summary = f"{track} - {artist}"
    summary += f"\n  Album: {album}"
    summary += f"\n  Genero: {genre}"
    summary += f"\n  Estado de animo: {mood}"
    
    return summary
