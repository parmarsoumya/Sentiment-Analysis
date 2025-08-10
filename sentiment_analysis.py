from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

texts = [
    "I love the new update! It's amazing.",      
    "This is the worst experience I have had.",  
    "The meeting is scheduled for tomorrow.",
    "The service was terrible and I am disappointed.",
    "It's okay, not great but not bad either.",
    "The product was delivered yesterday."     
]

results = sentiment_pipeline(texts)

for text, res in zip(texts, results):
    print(f"Text: {text}")
    print(f"Sentiment: {res['label']} (Confidence: {res['score']:.2f})")
    print("-" * 50)
