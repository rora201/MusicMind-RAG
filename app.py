# app.py - Punto de entrada para Render
import os
import sys
import gradio as gr
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
import numpy as np

print("=" * 60)
print("MusicMind RAG - Asistente Musical")
print("=" * 60)

# === CARGA DEL DATASET ===
print("\n[1/3] Cargando dataset...")

# Buscar el archivo JSON
possible_paths = [
    'data/processed_songs.json',
    'src/../data/processed_songs.json',
    'processed_songs.json'
]

df = None
for path in possible_paths:
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            print(f"Dataset cargado desde: {path}")
            break
        except Exception as e:
            print(f"Error al cargar {path}: {e}")

if df is None or df.empty:
    print("No se pudo cargar el dataset.")
    print("Verifica que el archivo 'processed_songs.json' exista en la carpeta 'data/'")
    sys.exit(1)

print(f"Total canciones: {len(df)}")

# === MODELO DE EMBEDDINGS ===
print("\n[2/3] Cargando modelo de embeddings...")
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Modelo cargado correctamente")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    sys.exit(1)

# === FUNCION DE BUSQUEDA ===
def search_songs(query, df, model, mood_filter=None, source_filter=None, top_k=5):
    filtered_df = df.copy()
    
    if mood_filter and mood_filter != "Todos":
        filtered_df = filtered_df[filtered_df['mood'] == mood_filter]
    
    if source_filter and source_filter != "Todos":
        filtered_df = filtered_df[filtered_df['source'] == source_filter]
    
    if filtered_df.empty:
        return [], []
    
    if len(filtered_df) > 100:
        filtered_df = filtered_df.sample(100)
    
    texts = filtered_df.apply(
        lambda row: f"{row['track_name']} {row['artists']} {row['genre']} {row['mood']}",
        axis=1
    ).tolist()
    
    query_embedding = model.encode([query])[0]
    text_embeddings = model.encode(texts)
    
    similarities = np.dot(text_embeddings, query_embedding) / (
        np.linalg.norm(text_embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-8
    )
    
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    results = filtered_df.iloc[top_indices].to_dict('records')
    scores = similarities[top_indices].tolist()
    
    return results, scores

def format_recommendation(results, scores):
    if not results:
        return "No encontré canciones que coincidan con tu búsqueda. Prueba con otros términos."
    
    output = "Mis recomendaciones:\n\n"
    for i, (song, score) in enumerate(zip(results, scores), 1):
        output += f"{i}. {song['track_name']} - {song['artists']}\n"
        output += f"   Genero: {song.get('genre', 'Desconocido')}\n"
        output += f"   Estado de animo: {song.get('mood', 'Desconocido')}\n"
        output += f"   Fuente: {song.get('source', 'Desconocido')}\n"
        output += f"   Similitud: {score:.2%}\n\n"
    
    return output

def get_recommendations(query, mood_filter, source_filter):
    if not query or query.strip() == "":
        return "Por favor, escribe una consulta sobre musica."
    
    try:
        results, scores = search_songs(query, df, model, mood_filter, source_filter)
        return format_recommendation(results, scores)
    except Exception as e:
        return f"Error en la busqueda: {str(e)}"

# === INTERFAZ GRADIO ===
print("\n[3/3] Lanzando interfaz Gradio...")

MOOD_OPTIONS = ["Todos", "energetico_alegre", "feliz_alegre", "energetico_intenso", "triste_melancolico", "neutro"]
SOURCE_OPTIONS = ["Todos", "Spotify General", "K-Pop Hit"]

with gr.Blocks(title="MusicMind RAG") as demo:
    gr.Markdown("# MusicMind RAG - Asistente Musical")
    gr.Markdown("Encuentra canciones que realmente te gusten.")
    
    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Que musica buscas?",
                placeholder="Ej: canciones alegres de K-pop para entrenar",
                lines=2
            )
            
            with gr.Row():
                mood_dropdown = gr.Dropdown(
                    label="Estado de animo",
                    choices=MOOD_OPTIONS,
                    value="Todos"
                )
                
                source_dropdown = gr.Dropdown(
                    label="Fuente",
                    choices=SOURCE_OPTIONS,
                    value="Todos"
                )
            
            submit_btn = gr.Button("Recomendar canciones", variant="primary")
        
        with gr.Column(scale=3):
            output = gr.Markdown("**Tus recomendaciones apareceran aqui**")
    
    gr.Markdown("### Ejemplos de consultas")
    examples = [
        ("Canciones de K-pop para hacer ejercicio", "Todos", "Todos"),
        ("Musica alegre para estudiar", "Todos", "Todos"),
        ("Rock energetico para despertar", "Todos", "Todos"),
        ("Canciones para una fiesta con amigos", "Todos", "Todos"),
    ]
    
    with gr.Row():
        for example_text, mood, source in examples:
            gr.Button(example_text, size="sm").click(
                lambda x=example_text, m=mood, s=source: (x, m, s),
                outputs=[query_input, mood_dropdown, source_dropdown]
            )
    
    submit_btn.click(
        get_recommendations,
        inputs=[query_input, mood_dropdown, source_dropdown],
        outputs=output
    )

# === INICIO DEL SERVIDOR ===
port = int(os.environ.get("PORT", 10000))
print(f"Servidor iniciado en el puerto {port}")

demo.launch(
    server_name="0.0.0.0",
    server_port=port,
    theme=gr.themes.Soft()
)
