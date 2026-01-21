# 🎯 Analyseur de Sentiment en Français

Analyse automatique des sentiments (positif, négatif, neutre) pour les textes en français avec BERT multilingue.

## 🚀 Fonctionnalités

- ✅ Analyse de sentiment multilingue (français, anglais, etc.)
- ✅ Interface web avec Gradio
- ✅ Modèle BERT pré-entraîné (bert-base-multilingual-cased)
- ✅ Prédictions en temps réel
- ✅ Déploiement sur Hugging Face Spaces

## 📋 Installation

### Localement
```bash
# Cloner le projet
git clone <votre-repo>
cd <votre-dossier>

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### Sur Hugging Face Spaces
1. Créer un nouvel espace sur [Hugging Face](https://huggingface.co/spaces)
2. Choisir "Gradio" comme type d'espace
3. Uploader les fichiers du projet
4. Le déploiement se fera automatiquement

## ▶️ Utilisation

### Lancer l'application Gradio
```bash
python app.py
```
L'application sera accessible sur `http://localhost:7860`

### Utiliser dans le code
```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="bert-base-multilingual-cased")
result = classifier("Ce produit est excellent!")
print(result)
```

## 📊 Notebook Jupyter

Le notebook `Untitled1.ipynb` contient :
1. Configuration de l'environnement
2. Collecte et préparation des données
3. Analyse exploratoire (visualisations)
4. Entraînement du modèle BERT
5. Évaluation des performances
6. Déploiement

## 🔧 Structure du projet

```
.
├── app.py                    # Application Gradio
├── requirements.txt          # Dépendances Python
├── README.md                 # Ce fichier
├── Untitled1.ipynb          # Notebook Jupyter
└── .gitignore               # Fichiers à ignorer
```

## 📦 Dépendances

- **transformers**: Modèles NLP pré-entraînés
- **gradio**: Interface web interactive
- **torch**: Framework deep learning
- **pandas**: Manipulation de données
- **matplotlib & seaborn**: Visualisations
- **wordcloud**: Nuages de mots
- **scikit-learn**: Métriques d'évaluation

## 🎯 Modèle utilisé

- **bert-base-multilingual-cased**: Modèle BERT multilingue pour 104 langues
- Optimisé pour l'analyse de sentiment
- Contexte max: 512 tokens

## 💡 Exemples d'utilisation

```
Entrée: "Excellente application, très intuitive!"
Sortie: Sentiment: POSITIF (99.8%)

Entrée: "Application horrible, pleine de bugs."
Sortie: Sentiment: NÉGATIF (98.5%)

Entrée: "Ça fait le job, sans plus."
Sortie: Sentiment: NEUTRE (72.3%)
```

## 🌐 Déploiement sur Hugging Face

1. **Créer un repo Spaces**: [huggingface.co/spaces](https://huggingface.co/spaces)
2. **Sélectionner Gradio** comme SDK
3. **Uploader les fichiers**:
   - `app.py`
   - `requirements.txt`
4. **C'est prêt!** L'app sera déployée automatiquement

## 📝 Notes

- Le modèle BERT multilingual fonctionne mieux avec des textes de 50-500 caractères
- La première exécution téléchargera le modèle (~400MB)
- Les prédictions sont rapides (<1 seconde)

## 🤝 Contribuer

N'hésitez pas à améliorer le projet:
- Ajouter d'autres langues
- Affiner le modèle avec vos données
- Améliorer l'interface
- Ajouter des métriques supplémentaires

## 📄 Licence

MIT

---

**Créé avec ❤️ pour l'analyse de sentiment en français**
