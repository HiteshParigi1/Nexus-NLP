import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict

class NexusModel(nn.Module):
    """
    A Hybrid Transformer-based architecture for multi-task Intent 
    and Entity Classification.
    """
    def __init__(self, model_name: str, num_intents: int, num_entities: int):
        super(NexusModel, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        
        # Intent Classification Head
        self.intent_head = nn.Linear(self.transformer.config.hidden_size, num_intents)
        
        # NER (Entity Recognition) Head
        self.entity_head = nn.Linear(self.transformer.config.hidden_size, num_entities)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        
        # We use the [CLS] token representation for intent classification
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        intent_logits = self.intent_head(cls_output)
        
        # We use all token representations for entity extraction
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        entity_logits = self.entity_head(sequence_output)
        
        return intent_logits, entity_logits

class NexusPipeline:
    """
    A high-level interface for the Nexus-NLP framework.
    """
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = NexusModel(model_name, num_intents=10, num_entities=15)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def fit(self, train_data):
        print("Training the Nexus-NLP model on the provided dataset...")
        # Implementation of the training loop would happen here
        pass

    def predict(self, text: str) -> Dict:
        self.model.eval()
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            intent_logits, entity_logits = self.model(**inputs)
            
        intent_id = torch.argmax(intent_logits, dim=1).item()
        # Mocking intent and entity labels for demonstration
        return {
            "text": text,
            "intent": f"intent_{intent_id}",
            "entities": [] # In a real system, you'd decode these from entity_logits
        }

if __name__ == "__main__":
    # Demo use-case
    pipeline = NexusPipeline()
    result = pipeline.predict("I want to order a coffee")
    print(f"Prediction Result: {result}")