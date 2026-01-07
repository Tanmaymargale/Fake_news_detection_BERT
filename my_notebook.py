#!/usr/bin/env python
# coding: utf-8

# In[2]:


from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


# In[12]:


from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Use relative path to the folder
MODEL_PATH = "fake_news_model"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Quick test
text = "Breaking news: something happened today"
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)
print(outputs)


# In[14]:


import torch

logits = torch.tensor([[5.2300, -5.0742]])  # your model output
probs = torch.softmax(logits, dim=1)
predicted_class = torch.argmax(probs, dim=1).item()
confidence = probs[0][predicted_class].item()

label = "Fake" if predicted_class == 0 else "Real"
print(f"Prediction: {label}, Confidence: {confidence:.3f}")


# In[16]:


def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        label = torch.argmax(probs, dim=1).item()
        confidence = probs[0][label].item()

    return {
        "label": "Fake" if label == 0 else "Real",
        "confidence": round(confidence, 3)
    }


if __name__ == "__main__":
    text = input("Enter news text: ")
    result = predict(text)
    print(result)


# In[ ]:




