import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from config import Config

class MoodAnalyzer:
    def __init__(self):
        self.setup_models()
        self.mood_embeddings = self.create_mood_embeddings()
    
    def setup_models(self):
        """Initialize Hugging Face models"""
        try:
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=Config.SENTIMENT_MODEL,
                device=0 if torch.cuda.is_available() else -1
            )
            self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
            print("✅ Models loaded successfully!")
        except Exception as e:
            print(f"⚠️ Error loading models: {e}")
            self.sentiment_pipeline = pipeline("sentiment-analysis")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def create_mood_embeddings(self):
        """Pre-compute embeddings for mood categories"""
        mood_descriptions = {
            "happy": "joyful cheerful upbeat positive energetic bright",
            "sad": "melancholy sorrowful depressed gloomy downcast",
            "calm": "peaceful tranquil serene relaxed meditative quiet",
            "energetic": "dynamic powerful intense vigorous exciting",
            "mysterious": "enigmatic dark atmospheric suspenseful eerie",
            "romantic": "loving tender passionate intimate gentle warm"
        }
        embeddings = {}
        for mood, desc in mood_descriptions.items():
            embeddings[mood] = self.embedding_model.encode(desc)
        return embeddings
    
    def analyze_mood(self, user_input):
        """Convert user input into mood + energy + sentiment"""
        sentiment_result = self.sentiment_pipeline(user_input)[0]
        
        sentiment_label = sentiment_result['label'].lower()
        sentiment_score = sentiment_result['score']
        
        mood_category = self.classify_mood(user_input)
        energy_level = self.extract_energy_level(user_input, sentiment_label, sentiment_score)
        
        return mood_category, energy_level, sentiment_label, sentiment_score
    
    def classify_mood(self, user_input):
        """Classify mood using embeddings"""
        input_embedding = self.embedding_model.encode([user_input])
        similarities = {
            mood: cosine_similarity(
                input_embedding.reshape(1, -1),
                mood_embedding.reshape(1, -1)
            )[0][0]
            for mood, mood_embedding in self.mood_embeddings.items()
        }
        return max(similarities, key=similarities.get)
    
    def extract_energy_level(self, text, sentiment_label, sentiment_score):
        """Calculate energy level from sentiment + keywords"""
        high_energy_words = ["energetic", "excited", "pump", "workout", "dance", "party", "fast"]
        low_energy_words = ["calm", "peaceful", "sleep", "meditate", "quiet", "soft", "slow"]
        
        text_lower = text.lower()
        high_score = sum(1 for w in high_energy_words if w in text_lower)
        low_score = sum(1 for w in low_energy_words if w in text_lower)
        
        if sentiment_label == "positive":
            base_energy = 6 + (sentiment_score * 2)
        elif sentiment_label == "negative":
            base_energy = 4 - (sentiment_score * 2)
        else:
            base_energy = 5
        
        energy_adjustment = (high_score - low_score) * 1.5
        final_energy = max(1, min(10, base_energy + energy_adjustment))
        
        return int(final_energy)
