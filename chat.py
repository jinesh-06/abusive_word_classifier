import joblib
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel

saved_bundel = joblib.load("models/svm_classifier/deberta_svm.joblib")
svm_model = saved_bundel["model"]

MODEL_NAME = "microsoft/deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
bert_model =AutoModel.from_pretrained(MODEL_NAME)
bert_model.to("cpu")
bert_model.eval()

def convert_text_to_features(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    
    return embedding.reshape(1, -1)

def main():
    while True:
        text =input("Enter text to clssify (or type 'exit' to quit):  ")
        if text.lower()=="exit":
            break
        features =convert_text_to_features(text.strip())
        prediction = svm_model.predict(features)
        if prediction[0]==1:
            print("abusive")
        else:
            print("not abusive")

if __name__=="__main__":
    main()