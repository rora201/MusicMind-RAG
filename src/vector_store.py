# src/vector_store.py
# Modulo para la base de datos vectorial con Chroma

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from config import (
    CHROMA_DIR, EMBEDDING_MODEL, EMBEDDING_DIM, 
    TOP_K_RESULTS, PROCESSED_DATA_PATH
)

class SongEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """
    Clase para generar embeddings usando Sentence Transformers.
    """
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        self.dimension = EMBEDDING_DIM
    
    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

def get_embedding_function():
    """Retorna la funcion de embedding configurada."""
    return SongEmbeddingFunction()

def create_vector_store(collection_name="songs", force_recreate=False):
    """
    Crea o conecta a una base de datos vectorial Chroma.
    
    Args:
        collection_name (str): Nombre de la coleccion
        force_recreate (bool): Si True, elimina y recrea la coleccion
        
    Returns:
        tuple: (collection, embedding_function)
    """
    os.makedirs(CHROMA_DIR, exist_ok=True)
    
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_fn = get_embedding_function()
    
    # Verificar si la coleccion ya existe
    existing_collections = client.list_collections()
    collection_names = [col.name for col in existing_collections]
    
    if collection_name in collection_names and not force_recreate:
        print(f"Conectando a coleccion existente: {collection_name}")
        collection = client.get_collection(name=collection_name)
        print(f"Coleccion existente con {collection.count()} documentos.")
        return collection, embedding_fn
    
    # Si no existe o force_recreate es True, crear nueva
    if force_recreate and collection_name in collection_names:
        try:
            client.delete_collection(collection_name)
            print(f"Coleccion {collection_name} eliminada.")
        except:
            pass
    
    print(f"Creando nueva coleccion: {collection_name}")
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    print(f"Coleccion creada. Dimension del embedding: {embedding_fn.dimension}")
    
    return collection, embedding_fn

def index_songs(df, collection, batch_size=100):
    """
    Indexa las canciones en la base de datos vectorial.
    
    Args:
        df (pd.DataFrame): DataFrame con las canciones
        collection: Coleccion de Chroma
        batch_size (int): Tamano del lote para indexacion
        
    Returns:
        int: Numero de documentos indexados
    """
    if df is None or df.empty:
        print("No hay datos para indexar.")
        return 0
    
    from processor import process_songs_for_indexing
    
    # Verificar si ya hay documentos indexados
    existing_count = collection.count()
    if existing_count > 0:
        print(f"La coleccion ya tiene {existing_count} documentos indexados.")
        print("Para reindexar, usa force_recreate=True en create_vector_store().")
        return existing_count
    
    documents = process_songs_for_indexing(df)
    
    if not documents:
        print("No se generaron documentos para indexar.")
        return 0
    
    total_indexed = 0
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        
        ids = [doc['id'] for doc in batch]
        texts = [doc['text'] for doc in batch]
        metadatas = [doc['metadata'] for doc in batch]
        
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
        
        total_indexed += len(batch)
        print(f"Indexados {total_indexed} de {len(documents)} documentos...")
    
    print(f"Indexacion completada. Total: {collection.count()} documentos.")
    return total_indexed

def search_songs(query, collection, top_k=TOP_K_RESULTS, filters=None):
    """
    Busca canciones por similitud semantica.
    
    Args:
        query (str): Consulta del usuario
        collection: Coleccion de Chroma
        top_k (int): Numero de resultados
        filters (dict): Filtros para la busqueda
        
    Returns:
        dict: Resultados de la busqueda
    """
    if not query or query.strip() == "":
        return {'ids': [[]], 'metadatas': [[]], 'documents': [[]], 'distances': [[]]}
    
    try:
        where_filter = {}
        if filters:
            for key, value in filters.items():
                if value and value != "Todos":
                    where_filter[key] = value
        
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter if where_filter else None
        )
        
        return results
    except Exception as e:
        print(f"Error en la busqueda: {e}")
        return {'ids': [[]], 'metadatas': [[]], 'documents': [[]], 'distances': [[]]}

def format_search_results(results):
    """
    Formatea los resultados de la busqueda para mostrar.
    
    Args:
        results (dict): Resultados de collection.query()
        
    Returns:
        list: Lista de diccionarios con los resultados formateados
    """
    if not results or not results['ids'] or not results['ids'][0]:
        return []
    
    formatted = []
    for i in range(len(results['ids'][0])):
        song = {
            'id': results['ids'][0][i],
            'text': results['documents'][0][i] if results['documents'] else "",
            'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
            'distance': results['distances'][0][i] if results['distances'] else 0
        }
        formatted.append(song)
    
    return formatted

def get_collection_stats(collection):
    """
    Obtiene estadisticas de la coleccion.
    
    Args:
        collection: Coleccion de Chroma
        
    Returns:
        dict: Estadisticas de la coleccion
    """
    try:
        count = collection.count()
        return {
            'name': collection.name,
            'count': count,
            'metadata': collection.metadata
        }
    except:
        return {'name': 'desconocido', 'count': 0, 'metadata': {}}
