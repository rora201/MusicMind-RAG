# src/rag_chain.py
# Modulo principal del RAG para generacion de recomendaciones

import json
from config import TOP_K_RESULTS, RESULTS_TO_SHOW
from vector_store import search_songs, format_search_results

def format_songs_for_prompt(songs):
    """
    Formatea las canciones para el prompt del LLM.
    
    Args:
        songs (list): Lista de canciones formateadas
        
    Returns:
        str: Texto formateado para el prompt
    """
    if not songs:
        return "No se encontraron canciones que coincidan con tu busqueda."
    
    formatted = []
    for i, song in enumerate(songs, 1):
        metadata = song.get('metadata', {})
        track = metadata.get('track_name', 'Desconocido')
        artist = metadata.get('artists', 'Desconocido')
        album = metadata.get('album', 'Desconocido')
        genre = metadata.get('genre', 'Desconocido')
        mood = metadata.get('mood', 'Desconocido')
        era = metadata.get('era', 'Desconocida')
        source = metadata.get('source', 'Desconocido')
        popularity = metadata.get('popularity', 'N/A')
        
        song_text = f"{i}. {track} - {artist}"
        song_text += f"\n   Album: {album}"
        song_text += f"\n   Genero: {genre}"
        song_text += f"\n   Estado de animo: {mood}"
        song_text += f"\n   Era: {era}"
        song_text += f"\n   Fuente: {source}"
        song_text += f"\n   Popularidad: {popularity}"
        formatted.append(song_text)
    
    return "\n\n".join(formatted)

def generate_recommendation(query, collection, model=None, top_k=TOP_K_RESULTS, filters=None):
    """
    Genera recomendaciones usando RAG.
    
    Args:
        query (str): Consulta del usuario
        collection: Coleccion de Chroma
        model: Modelo de lenguaje (opcional)
        top_k (int): Numero de resultados a recuperar
        filters (dict): Filtros para la busqueda
        
    Returns:
        str: Recomendacion generada
    """
    if not query or query.strip() == "":
        return "Por favor, escribe una consulta sobre musica."
    
    # Buscar canciones
    results = search_songs(query, collection, top_k=top_k, filters=filters)
    
    if not results or not results['ids'] or not results['ids'][0]:
        return "No encontre canciones que coincidan con tu busqueda. Intenta con otros terminos."
    
    songs = format_search_results(results)
    
    if not songs:
        return "No encontre canciones que coincidan con tu busqueda. Intenta con otros terminos."
    
    # Si hay modelo LLM, usarlo para generar recomendacion
    if model is not None:
        try:
            songs_text = format_songs_for_prompt(songs)
            
            prompt = f"""
            Eres un asistente musical experto. Recomienda canciones basandote en la siguiente consulta del usuario:
            
            CONSULTA: {query}
            
            CANCIONES ENCONTRADAS:
            {songs_text}
            
            Tarea:
            1. Selecciona las {RESULTS_TO_SHOW} mejores canciones que coincidan con la consulta
            2. Para cada cancion, proporciona:
               - Titulo y artista
               - Album y año
               - Por que es recomendada (basado en la consulta)
               - Estado de animo y genero
            3. Incluye una breve introduccion y conclusion
            4. Recomienda las canciones de manera atractiva y util
            
            RESPUESTA:
            """
            
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Error al generar recomendacion con LLM: {e}")
            # Fallback a recomendacion basica
    
    # Generar recomendacion basica (sin LLM)
    return generar_recomendacion_basica(query, songs)

def generar_recomendacion_basica(query, songs):
    """
    Genera una recomendacion basica sin LLM.
    
    Args:
        query (str): Consulta del usuario
        songs (list): Lista de canciones formateadas
        
    Returns:
        str: Recomendacion basica
    """
    if not songs:
        return "No se encontraron canciones para tu busqueda."
    
    result = f"RECOMENDACIONES PARA: {query}\n\n"
    result += "="*60 + "\n\n"
    
    for i, song in enumerate(songs[:RESULTS_TO_SHOW], 1):
        metadata = song.get('metadata', {})
        track = metadata.get('track_name', 'Desconocido')
        artist = metadata.get('artists', 'Desconocido')
        album = metadata.get('album', 'Desconocido')
        genre = metadata.get('genre', 'Desconocido')
        mood = metadata.get('mood', 'Desconocido')
        era = metadata.get('era', 'Desconocida')
        source = metadata.get('source', 'Desconocido')
        
        result += f"RECOMENDACION {i}: {track} - {artist}\n"
        result += f"  Album: {album}\n"
        result += f"  Genero: {genre}\n"
        result += f"  Estado de animo: {mood}\n"
        result += f"  Era: {era}\n"
        result += f"  Fuente: {source}\n"
        result += f"  Por que: Esta cancion coincide con tu busqueda por su genero y estado de animo.\n"
        result += "\n" + "-"*40 + "\n\n"
    
    result += "="*60 + "\n"
    result += "Espero que disfrutes estas recomendaciones."
    
    return result
