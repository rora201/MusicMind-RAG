# src/app_ui.py
# Interfaz de usuario con Gradio - Version simplificada

import gradio as gr
from config import APP_TITLE, APP_DESCRIPTION, MOOD_OPTIONS, SOURCE_OPTIONS

# CSS minimalista pero efectivo
CLEAN_CSS = """
/* Resetear estilos de cajas para todo el contenido Markdown */
.markdown-text, .prose, .gr-markdown, .md {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 0 0.5rem 0 !important;
}

/* Titulo principal */
h1 {
    background: transparent !important;
    border: none !important;
    color: #00f2fe !important;
    font-size: 2.2rem !important;
    font-weight: 700 !important;
    padding: 0 !important;
    margin: 0 0 0.3rem 0 !important;
    text-shadow: 0 0 20px rgba(0, 242, 254, 0.3) !important;
}

/* Descripcion */
p {
    background: transparent !important;
    border: none !important;
    color: #b0c4de !important;
    font-size: 1rem !important;
    padding: 0 !important;
    margin: 0 0 1rem 0 !important;
}

/* Subtitulos de secciones */
h3 {
    background: transparent !important;
    border: none !important;
    color: #8899bb !important;
    font-size: 0.85rem !important;
    font-weight: 400 !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
    padding: 0 !important;
    margin: 1.2rem 0 0.5rem 0 !important;
}

/* Remover bordes y fondos de los contenedores de texto */
.gradio-container .block,
.gradio-container .panel,
.gradio-container .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
}

/* Botones de ejemplo - mas discretos */
button.sm {
    background: rgba(0, 242, 254, 0.08) !important;
    color: #8899bb !important;
    border: 1px solid rgba(0, 242, 254, 0.15) !important;
    border-radius: 6px !important;
    padding: 0.3rem 0.8rem !important;
    font-size: 0.8rem !important;
}

button.sm:hover {
    background: rgba(0, 242, 254, 0.2) !important;
    color: #b0c4de !important;
}

/* Inputs */
textarea, input, select {
    background: rgba(10, 10, 20, 0.6) !important;
    border: 1px solid rgba(0, 242, 254, 0.15) !important;
    color: #e0e6ed !important;
    border-radius: 8px !important;
}

textarea:focus, input:focus {
    border-color: #00f2fe !important;
    outline: none !important;
}

/* Labels */
label {
    color: #8899bb !important;
    font-weight: 400 !important;
}

/* Fondo general oscuro */
body, .gradio-container {
    background: #0a0a16 !important;
}
"""

def create_ui(collection, model=None):
    """
    Crea la interfaz de Gradio simplificada.
    """
    
    def get_recommendations(query, mood_filter, source_filter):
        from rag_chain import generate_recommendation
        
        if not query or query.strip() == "":
            return "Por favor, escribe una consulta sobre música."
        
        filters = {}
        if mood_filter and mood_filter != "Todos":
            filters['mood'] = mood_filter
        if source_filter and source_filter != "Todos":
            filters['source'] = source_filter
        
        recommendation = generate_recommendation(
            query=query,
            collection=collection,
            model=model,
            filters=filters
        )
        
        return recommendation
    
    # Crear interfaz con tema oscuro por defecto
    with gr.Blocks(theme=gr.themes.Soft(), css=CLEAN_CSS) as demo:
        # Textos sin cajas
        gr.Markdown("# MusicMind RAG - Asistente Musical")
        gr.Markdown("Encuentra canciones que realmente te gusten.")
        
        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Qué música buscas?",
                    placeholder="Ej: canciones alegres de K-pop para entrenar",
                    lines=2
                )
                
                with gr.Row():
                    mood_dropdown = gr.Dropdown(
                        label="Estado de ánimo",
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
        
        # Ejemplos
        gr.Markdown("### Ejemplos de consultas")
        examples = [
            ("Canciones de K-pop para hacer ejercicio", "Todos", "Todos"),
            ("Música alegre para estudiar", "Todos", "Todos"),
            ("Rock energético para despertar", "Todos", "Todos"),
            ("Canciones para una fiesta con amigos", "Todos", "Todos"),
        ]
        
        with gr.Row():
            for example_text, mood, source in examples:
                gr.Button(example_text, size="sm").click(
                    lambda x=example_text: (x, "Todos", "Todos"),
                    outputs=[query_input, mood_dropdown, source_dropdown]
                )
        
        submit_btn.click(
            get_recommendations,
            inputs=[query_input, mood_dropdown, source_dropdown],
            outputs=output
        )
    
    return demo
