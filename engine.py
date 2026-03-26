import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline
import torch

class QABotEngine:
    def __init__(self, data_path='medquad.csv'):
        print("Loading dataset...")
        self.df = pd.read_csv(data_path)
        self.df = self.df.dropna(subset=['Question', 'Answer']).reset_index(drop=True)
        
        print("Initializing SentenceTransformer...")
        # Use GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        
        print("Initializing FAISS Index...")
        questions = self.df['Question'].tolist()
        self.embeddings = self.encoder.encode(questions, show_progress_bar=False)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(self.embeddings).astype('float32'))
        
        print("Initializing NER Pipeline...")
        # Using d4data/biomedical-ner-all for medical entity recognition
        self.ner_pipeline = pipeline("ner", model="d4data/biomedical-ner-all", tokenizer="d4data/biomedical-ner-all", aggregation_strategy="simple", device=0 if device == "cuda" else -1)

    def extract_entities(self, query):
        entities = self.ner_pipeline(query)
        extracted = []
        for entity in entities:
             extracted.append({
                 'text': entity.get('word', ''),
                 'type': entity.get('entity_group', 'MedicalEntity'),
                 'score': float(entity.get('score', 0.0))
             })
        return extracted
        
    def get_answer(self, query, top_k=1):
        query_embedding = self.encoder.encode([query]).astype('float32')
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            row = self.df.iloc[idx]
            results.append({
                'question': row['Question'],
                'answer': row['Answer'],
                'distance': float(distances[0][i])
            })
            
        entities = self.extract_entities(query)
        return results, entities

# Singleton instance to be used by streamlit
_engine = None

def get_engine():
    global _engine
    if _engine is None:
        _engine = QABotEngine()
    return _engine
