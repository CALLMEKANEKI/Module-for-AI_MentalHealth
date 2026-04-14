import torch
import pandas as pd
from src.preprocess import TextCleaner
from src.model_arch import MultiTaskPhoBERT # Giả định tên class mô hình của bạn

class EmotionHatePredictor:
    def __init__(self, model_path, dict_path, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. Khởi tạo bộ làm sạch dữ liệu (Phải đồng bộ với lúc Train)
        self.cleaner = TextCleaner(dict_path)
        
        # 2. Load mô hình
        # Lưu ý: Vũ cần có file model_arch.py để khởi tạo cấu trúc trước khi load weights
        self.model = MultiTaskPhoBERT.from_pretrained('vinai/phobert-base') 
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.emotions = ['Anger', 'Disgust', 'Enjoyment', 'Fear', 'Other', 'Sadness', 'Surprise']
        self.hate_labels = ['Clean', 'Offensive', 'Hate']

    def predict(self, text):
        # Bước cực kỳ quan trọng: Clean dữ liệu theo chuẩn 2.0
        cleaned_text = self.cleaner.clean(text)
        
        # Encode và dự đoán (Giả định bạn dùng tokenizer của PhoBERT)
        # Vũ cần bổ sung logic tokenizer ở đây tùy theo cách bạn triển khai trong src
        
        with torch.no_grad():
            # Dự đoán output từ model
            # emotion_logits, hate_logits = self.model(inputs)
            pass
        
        return {
            "original_text": text,
            "cleaned_text": cleaned_text,
            "emotion": "Dự đoán nhãn ở đây",
            "hate_speech": "Dự đoán nhãn ở đây"
        }

if __name__ == "__main__":
    # Demo nhanh cho Vũ
    predictor = EmotionHatePredictor(
        model_path='models/best_model.pt',
        dict_path='data/Xử lý teencode.xlsx'
    )
    
    test_sentence = "Dmm làm ăn như thế à :)))"
    result = predictor.predict(test_sentence)
    print(f"Kết quả: {result}")