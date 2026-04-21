import torch
import pickle
import numpy as np
from transformers import AutoTokenizer
import sys
import os

# Đường dẫn tương đối đến model và label_names (có thể tùy chỉnh)
MODEL_PATH = "best_mental_health_multilabel.pth"
LABEL_PATH = "label_names.pkl"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128

# Load model và tokenizer một lần khi khởi động
def load_model():
    # Load label names
    with open(LABEL_PATH, "rb") as f:
        label_names = pickle.load(f)
    num_labels = len(label_names)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
    
    # Định nghĩa model (giống hệt trong train)
    from transformers import AutoModel
    import torch.nn as nn
    class MentalHealthMultiLabelClassifier(nn.Module):
        def __init__(self, num_labels, dropout=0.3):
            super().__init__()
            self.phobert = AutoModel.from_pretrained("vinai/phobert-base", use_safetensors=True)
            hidden_size = self.phobert.config.hidden_size
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, num_labels)
            )
        def forward(self, input_ids, attention_mask):
            outputs = self.phobert(input_ids=input_ids, attention_mask=attention_mask)
            mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            pooled = torch.sum(outputs.last_hidden_state * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
            return self.classifier(pooled)
    
    model = MentalHealthMultiLabelClassifier(num_labels=num_labels).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model, tokenizer, label_names

# Hàm dự đoán top-k cho một văn bản
def predict_top_k(text, model, tokenizer, label_names, k=5, threshold=0.0):
    """
    text: string, câu văn bản đầu vào.
    k: số lượng bệnh trả về nhiều nhất.
    threshold: ngưỡng xác suất tối thiểu (mặc định 0, tức lấy top k bất kể xác suất).
    Trả về: list of (label, probability) có độ dài <= k.
    """
    encoding = tokenizer(text, truncation=True, padding='max_length', max_length=MAX_LEN, return_tensors='pt')
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
    # Lấy top k chỉ số có xác suất cao nhất
    top_indices = np.argsort(-probs)[:k]
    results = [(label_names[i], float(probs[i])) for i in top_indices if probs[i] > threshold]
    # Nếu không có kết quả nào do ngưỡng quá cao, trả về kết quả cao nhất
    if not results and k > 0:
        best_idx = np.argmax(probs)
        results = [(label_names[best_idx], float(probs[best_idx]))]
    return results

# Ví dụ sử dụng khi chạy trực tiếp script
if __name__ == "__main__":
    print("Loading model...")
    model, tokenizer, label_names = load_model()
    print(f"Model loaded. Device: {DEVICE}")
    print(f"Number of labels: {len(label_names)}")
    
    # Test với một vài câu
    test_texts = [
        "Tôi cảm thấy buồn bã, mất ngủ, không muốn gặp ai, nghĩ đến cái chết.",
        "Tôi sợ đi thang máy, mỗi lần thấy nhện là hoảng hốt, tay run.",
        "Chồng tôi nghiện rượu, thường xuyên chửi bới, tưởng tượng có người hại."
    ]
    for text in test_texts:
        preds = predict_top_k(text, model, tokenizer, label_names, k=5)
        print(f"\nText: {text[:80]}...")
        print("Top 5 predictions:", preds)