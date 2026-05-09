# =============================================================================
# Module 1 - Inference (Ver 2.6)
# =============================================================================
# Input:  1 câu text hoặc list nhiều câu
# Output: JSON dict chứa:
#   - emotions:   list nhãn emotion được predict (score > threshold)
#   - hate:       nhãn hate speech (Clean / Offensive / Hate)
#   - hate_score: confidence score của hate prediction
# =============================================================================

import os
import sys
import json
import torch
import numpy as np
from transformers import AutoTokenizer

# ── Path setup ────────────────────────────────────────────────────────────────
current_dir  = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir  # inference.py đặt ở project root
src_path     = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

from module1.model     import PhoBERTMultiTask
from module1.dataset   import NUM_VIGO_LABELS
from module1.preprocess import TextCleaner

# ── Nhãn ─────────────────────────────────────────────────────────────────────
EMOTION_LABELS = [
    'amusement', 'excitement', 'joy', 'love', 'desire', 'optimism',
    'caring', 'pride', 'admiration', 'gratitude', 'relief', 'approval',
    'realization', 'surprise', 'curiosity', 'confusion', 'fear',
    'nervousness', 'remorse', 'embarrassment', 'disappointment',
    'sadness', 'grief', 'disgust', 'anger', 'annoyance',
    'disapproval', 'neutral'
]

HATE_LABELS = ['Clean', 'Offensive', 'Hate']


# =============================================================================
class Module1Inference:
    """
    Wrapper cho Module 1 inference.
    Dùng được cho cả single text và batch.

    Ví dụ:
        infer = Module1Inference()
        result = infer.predict("Tôi rất vui hôm nay!")
        results = infer.predict(["câu 1", "câu 2", "câu 3"])
    """

    def __init__(
        self,
        checkpoint_path: str = None,
        threshold_path:  str = None,
        dict_path:       str = None,
        device:          str = None,
        default_threshold: float = 0.5,
    ):
        """
        Args:
            checkpoint_path:   đường dẫn đến file .pth của Module 1 ver 2.6
            threshold_path:    đường dẫn đến emotion_thresholds.json (optional)
            dict_path:         đường dẫn đến Xử lý teencode.xlsx
            device:            'cuda' / 'cpu' / None (tự detect)
            default_threshold: threshold mặc định nếu không có file threshold
        """
        # ── Device ────────────────────────────────────────────────────────
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # ── Default paths ─────────────────────────────────────────────────
        if checkpoint_path is None:
            checkpoint_path = os.path.join(
                project_root, 'checkpoints',
                'Module#1 ver 2.6', 'best_multitask_model.pth'
            )
        if threshold_path is None:
            threshold_path = os.path.join(
                project_root, 'checkpoints',
                'Module#1 ver 2.6', 'emotion_thresholds.json'
            )
        if dict_path is None:
            dict_path = os.path.join(
                project_root, 'data', 'external', 'Xử lý teencode.xlsx'
            )

        # ── Preprocess ────────────────────────────────────────────────────
        self.cleaner = TextCleaner(dict_path)

        # ── Tokenizer ─────────────────────────────────────────────────────
        print(f"🔤 Loading tokenizer: vinai/phobert-base-v2")
        self.tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
        self.max_len   = 192

        # ── Model ─────────────────────────────────────────────────────────
        print(f"🤖 Loading model: {checkpoint_path}")
        self.model = PhoBERTMultiTask(
            num_hate_labels=3,
            num_emotion_labels=NUM_VIGO_LABELS
        )
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ Model loaded on {self.device}")

        # ── Threshold per-label ───────────────────────────────────────────
        self.thresholds = np.full(NUM_VIGO_LABELS, default_threshold)
        if os.path.exists(threshold_path):
            with open(threshold_path, 'r', encoding='utf-8') as f:
                thresh_data = json.load(f)
            # Format: {"amusement": 0.6, "joy": 0.5, ...} hoặc list [0.6, 0.5, ...]
            if isinstance(thresh_data, dict):
                for i, label in enumerate(EMOTION_LABELS):
                    if label in thresh_data:
                        self.thresholds[i] = thresh_data[label]
            elif isinstance(thresh_data, list):
                self.thresholds = np.array(thresh_data[:NUM_VIGO_LABELS])
            print(f"✅ Loaded thresholds: {threshold_path}")
        else:
            print(f"⚠️  Threshold file not found, using default={default_threshold}")

    # ─────────────────────────────────────────────────────────────────────────
    def _tokenize(self, texts: list[str]) -> dict:
        """Tokenize batch of texts."""
        cleaned = [self.cleaner.clean(t) for t in texts]
        encoding = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {k: v.to(self.device) for k, v in encoding.items()}

    def _predict_batch(self, texts: list[str]) -> list[dict]:
        """Chạy inference cho một batch texts."""
        encoding = self._tokenize(texts)

        with torch.no_grad():
            emo_logits, hate_logits = self.model(
                encoding['input_ids'],
                encoding['attention_mask']
            )

        # ── Emotion ───────────────────────────────────────────────────────
        emo_probs = torch.sigmoid(emo_logits).cpu().numpy()  # [batch, 28]

        # ── Hate ──────────────────────────────────────────────────────────
        hate_probs  = torch.softmax(hate_logits, dim=1).cpu().numpy()  # [batch, 3]
        hate_preds  = np.argmax(hate_probs, axis=1)  # [batch]

        results = []
        for i in range(len(texts)):
            # Emotion: chỉ lấy nhãn có prob > threshold tương ứng
            predicted_emotions = [
                EMOTION_LABELS[j]
                for j in range(NUM_VIGO_LABELS)
                if emo_probs[i][j] > self.thresholds[j]
            ]
            # Fallback: nếu không có nhãn nào → lấy nhãn cao nhất
            if not predicted_emotions:
                top_idx = int(np.argmax(emo_probs[i]))
                predicted_emotions = [EMOTION_LABELS[top_idx]]

            hate_idx   = int(hate_preds[i])
            hate_label = HATE_LABELS[hate_idx]
            hate_score = round(float(hate_probs[i][hate_idx]), 4)

            results.append({
                "text":       texts[i],
                "emotions":   predicted_emotions,
                "hate":       hate_label,
                "hate_score": hate_score,
            })

        return results

    # ─────────────────────────────────────────────────────────────────────────
    def predict(self, text_input, batch_size: int = 32) -> dict | list[dict]:
        """
        Predict emotion + hate speech cho text đầu vào.

        Args:
            text_input: str (single) hoặc list[str] (batch)
            batch_size: số câu xử lý mỗi lần (default 32)

        Returns:
            dict nếu input là str
            list[dict] nếu input là list

        Output format:
            {
                "text":       "câu gốc",
                "emotions":   ["joy", "gratitude"],   # nhãn emotion (threshold > X)
                "hate":       "Clean",                # Clean / Offensive / Hate
                "hate_score": 0.9123,                 # confidence của hate pred
            }
        """
        is_single = isinstance(text_input, str)
        texts     = [text_input] if is_single else text_input

        if not texts:
            return [] if not is_single else {}

        # Chia batch để tránh OOM với input lớn
        all_results = []
        for start in range(0, len(texts), batch_size):
            batch  = texts[start: start + batch_size]
            result = self._predict_batch(batch)
            all_results.extend(result)

        return all_results[0] if is_single else all_results


# =============================================================================
# Demo / Test khi chạy trực tiếp
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Module 1 Inference — Demo")
    print("=" * 60)

    infer = Module1Inference()

    # ── Test single ───────────────────────────────────────────────────────
    print("\n[Single input]")
    result = infer.predict("Hôm nay tôi rất vui, cảm ơn mọi người nhiều lắm!")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    # ── Test batch ────────────────────────────────────────────────────────
    print("\n[Batch input]")
    samples = [
        "Tao ghét mày, đừng bao giờ liên lạc với tao nữa.",
        "Buồn quá, không biết phải làm sao nữa huhu",
        "Chúc mừng sinh nhật bạn ơi, mong bạn luôn vui vẻ!",
        "Con này thật sự ngu vcl, không hiểu nổi.",
        "Tôi lo lắng không biết kết quả thi thế nào.",
    ]
    results = infer.predict(samples)
    for r in results:
        print(f"\n📝 {r['text']}")
        print(f"   😊 Emotions:   {r['emotions']}")
        print(f"   🚨 Hate:       {r['hate']} (score={r['hate_score']})")