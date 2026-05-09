import torch
import torch.nn as nn
from transformers import AutoModel

PHOBERT_MODEL = "vinai/phobert-base-v2"

class PhoBERTMultiTask(nn.Module):
    def __init__(self, num_hate_labels=3, num_emotion_labels=28):
        super(PhoBERTMultiTask, self).__init__()
        self.phobert = AutoModel.from_pretrained(PHOBERT_MODEL, use_safetensors=True)
        hidden_size = 768

        # --- TẠO MỘT CONTAINER CHO EMOTION HEAD ---
        self.emotion_head = nn.Module() 
        
        # Đưa các lớp vào trong container này
        self.emotion_head.pre = nn.Sequential(
            nn.Linear(hidden_size, 384),
            nn.GELU(),
            nn.LayerNorm(384)
        )
        self.emotion_head.dropouts = nn.ModuleList([nn.Dropout(0.4) for _ in range(5)])
        self.emotion_head.final = nn.Linear(384, num_emotion_labels)

        # --- Hate Head giữ nguyên ---
        self.hate_head = nn.Sequential(...)

    def forward(self, input_ids, attention_mask):
        outputs = self.phobert(input_ids=input_ids, attention_mask=attention_mask)

        # Mean pooling
        last_hidden = outputs.last_hidden_state
        mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        pooled = torch.sum(last_hidden * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)

        # Emotion Multi-Sample Dropout logic
        features = self.emotion_head.pre(pooled)
        # Lấy trung bình logits từ 5 đường dropout
        emo_logits = sum([self.emotion_head.final(d(features)) for d in self.emotion_head.dropouts]) / 5

        hate_logits = self.hate_head(pooled)

        return emo_logits, hate_logits
    