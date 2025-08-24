import streamlit as st
from mood_analyzer import MoodAnalyzer
from music_parameters import MusicParameterProcessor

@st.cache_resource
def load_models():
    analyzer = MoodAnalyzer()
    processor = MusicParameterProcessor()
    return analyzer, processor

def main():
    st.title("🎵 Whispers of the Wires")
    st.subheader("AI-Powered Music Composition (Milestone 1)")
    
    analyzer, processor = load_models()
    
    user_input = st.text_area("Enter how you feel or what kind of music you want:")
    
    if st.button("Analyze Mood"):
        if user_input.strip():
            mood_category, energy_level, sentiment_label, sentiment_score = analyzer.analyze_mood(user_input)
            params = processor.enhance_parameters(mood_category, energy_level, sentiment_label, sentiment_score)
            
            st.success("🎶 Generated Musical Parameters:")
            st.json(params)
        else:
            st.warning("Please enter some text!")

if __name__ == "__main__":
    main()
