import gradio as gr
from transformers import pipeline
import json
import torch

# Charger le modèle d'analyse de sentiment multilingue spécialisé
# Ce modèle est entraîné spécifiquement pour l'analyse de sentiment en plusieurs langues
classifier = pipeline("sentiment-analysis", 
                     model="nlptown/bert-base-multilingual-uncased-sentiment",
                     device=0 if torch.cuda.is_available() else -1)

def analyze_sentiment(text):
    """
    Analysez le sentiment d'un texte en français
    
    Args:
        text: Texte à analyser
        
    Returns:
        Dictionnaire avec le sentiment et le score
    """
    if not text.strip():
        return "Veuillez entrer un texte valide"
    
    try:
        # Nettoyer et analyser le sentiment du texte
        text_clean = text.strip()
        
        # Analyser le sentiment (forcer une nouvelle analyse)
        result = classifier(text_clean[:512], top_k=1)  # Max 512 tokens pour BERT
        
        if result and len(result) > 0:
            result_item = result[0]
            label = result_item['label']
            score = round(result_item['score'] * 100, 2)
            
            # Mapper les labels du modèle nlptown
            # Ce modèle retourne: 1 star = Négatif, 3 stars = Neutre, 5 stars = Positif
            sentiment_map = {
                "1 star": "❌ NÉGATIF",
                "2 stars": "😞 NÉGATIF", 
                "3 stars": "⚪ NEUTRE",
                "4 stars": "😊 POSITIF",
                "5 stars": "✅ POSITIF"
            }
            
            # Obtenir le sentiment avec émoticône
            sentiment_text = sentiment_map.get(label, label)
            
            output = f"""
**Analyse du Sentiment**

📝 Texte analysé:
{text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

😊 **Résultat**: {sentiment_text}

📊 **Confiance**: {score}%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            """
            
            return output
        else:
            return "Erreur: Impossible d'analyser le texte"
            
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
