import numpy as np

class MusicParameterProcessor:
    def __init__(self):
        self.mood_theory_mappings = self.create_music_theory_mappings()
    
    def create_music_theory_mappings(self):
        """Basic mood → music theory mappings"""
        return {
            "happy": {
                "tempo": 120,
                "instruments": ["piano", "guitar", "drums"]
            },
            "sad": {
                "tempo": 70,
                "instruments": ["piano", "strings", "cello"]
            },
            "calm": {
                "tempo": 80,
                "instruments": ["piano", "flute", "soft_strings"]
            },
            "energetic": {
                "tempo": 140,
                "instruments": ["electric_guitar", "drums", "bass"]
            },
            "mysterious": {
                "tempo": 90,
                "instruments": ["synth", "strings", "ambient_pad"]
            },
            "romantic": {
                "tempo": 85,
                "instruments": ["piano", "violin", "soft_guitar"]
            }
        }
    
    def enhance_parameters(self, mood_category, energy_level, sentiment_label, sentiment_score):
        """Enhance raw parameters with music theory mappings"""
        mapping = self.mood_theory_mappings.get(mood_category, self.mood_theory_mappings["calm"])
        
        # Key selection based on sentiment
        key = "major" if sentiment_label == "positive" else "minor"
        
        # Adjust tempo with energy level
        base_tempo = mapping["tempo"]
        adjusted_tempo = max(60, min(180, base_tempo + (energy_level - 5) * 5))
        
        return {
            "mood_category": mood_category,
            "energy_level": energy_level,
            "tempo": adjusted_tempo,
            "key": key,
            "instruments": mapping["instruments"],
            "sentiment_confidence": round(sentiment_score, 2)
        }
