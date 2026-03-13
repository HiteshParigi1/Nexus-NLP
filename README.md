# 🧠 Nexus-NLP: Advanced Hybrid Intent & NER Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Nexus-NLP** is a research-oriented framework for building robust conversational AI systems. It implements a hybrid architecture that combines the strengths of Transformer-based embeddings with custom CRF (Conditional Random Fields) layers for Named Entity Recognition (NER) and multi-task learning for Intent Classification.

## 🌟 Key Features
- **Multi-Task Learning:** Simultaneous optimization for Intent Classification and Entity Extraction.
- **Transformer Integration:** Built-in support for HuggingFace Transformers (BERT, RoBERTa, DistilBERT).
- **Custom CRF Layer:** High-precision sequence labeling for complex entities.
- **Context-Aware Processing:** Enhanced dialogue context management for multi-turn conversations.

## 🛠️ Installation
`ash
git clone https://github.com/HiteshParigi1/Nexus-NLP.git
cd Nexus-NLP
pip install -r requirements.txt
`

## 🚀 Quick Start
`python
from nexus_nlp import NexusPipeline

# Initialize the pipeline with a pre-trained Transformer backbone
pipeline = NexusPipeline(model_name="distilbert-base-uncased")

# Train on your dataset
pipeline.fit(train_data)

# Predict intent and entities
result = pipeline.predict("Book a flight from New York to London for tomorrow")
print(result)
# Output: { "intent": "book_flight", "entities": [{"text": "New York", "label": "origin"}, {"text": "London", "label": "destination"}] }
`

## 🔬 Architecture Details
The core of Nexus-NLP is a shared Transformer encoder that provides rich linguistic representations. We then branch into two heads:
1. **Classification Head:** A Softmax-over-Logits head for categorizing user intent.
2. **NER Head:** A Bi-LSTM + CRF head for precise token-level classification.

---
Developed by **Hitesh Parigi**
