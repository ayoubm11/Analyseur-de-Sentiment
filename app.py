import gradio as gr
from transformers import pipeline
import json

# Charger le modèle d'analyse de sentiment multilingue
classifier = pipeline("sentiment-analysis", model="bert-base-multilingual-cased")

def analyze_sentiment(text):
    """
    Analysez le sentiment d'un texte en français
    
    Args:
        text: Texte à analyser
        
    Returns:
        Dictionnaire avec le sentiment et le score
    """
    if not text.strip():
        return {"Erreur": "Veuillez entrer un texte valide"}
    
    try:
        # Analyser le sentiment
        result = classifier(text[:512])  # Max 512 tokens pour BERT
        
        # Formater la réponse
        label = result[0]['label']
        score = round(result[0]['score'] * 100, 2)
        
        # Mapper les labels
        sentiment_map = {
            "POSITIVE": "✅ Positif",
            "NEGATIVE": "❌ Négatif", 
            "NEUTRAL": "⚪ Neutre"
        }
        
        output = f"""
        **Analyse du Sentiment**
        
        📝 Texte: {text}
        
        😊 Sentiment: {sentiment_map.get(label, label)}
        
        📊 Confiance: {score}%
        """
        
        return output
    except Exception as e:
        return f"Erreur: {str(e)}"

# Créer l'interface Gradio
demo = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(
        label="Entrez votre texte",
        placeholder="Ex: Cette application est excellente!"
    ),
    outputs=gr.Textbox(
        label="Résultat",
        lines=6
    ),
    title="🎯 Analyseur de Sentiment",
    description="Analysez le sentiment de vos textes en français avec BERT multilingue",
    theme=gr.themes.Soft(),
    examples=[
        ["Excellente application, très intuitive et facile à utiliser!"],
        ["Application horrible, pleine de bugs."],
        ["Ça fait le job, sans plus."]
    ]
)

if __name__ == "__main__":
    demo.launch()
