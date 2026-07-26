# MusicMind RAG - Asistente Musical

## Descripcion
Asistente musical basado en RAG que recomienda canciones usando busqueda semantica. Combina datasets de Spotify y K-pop Hits.

## Caracteristicas
- Busqueda semantica de canciones por texto libre
- Filtros por estado de animo y fuente (Spotify/K-pop)
- Recomendaciones personalizadas
- Interfaz interactiva con Gradio

## Tecnologias
- Python + Pandas
- Sentence Transformers (embeddings)
- Chroma DB (base vectorial)
- Gradio (interfaz)

## Estructura
- `src/`: Codigo fuente modular
- `data/`: Dataset procesado (ejemplo)

## Instalacion y uso
1. Clonar el repositorio
2. Instalar dependencias: `pip install -r requirements.txt`
3. Ejecutar en Colab o localmente

## Demo
[Demo en vivo](https://5f9d3a13d6a31c7d2c.gradio.live/)
