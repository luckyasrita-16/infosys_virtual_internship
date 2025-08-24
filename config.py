class Config:
    SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    MAX_LENGTH = 128
    DEVICE = "cpu"   # change to "cuda" if you have a GPU
