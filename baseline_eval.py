import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
from transformers import BertModel, BertTokenizer
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

# === 配置 ===
MODEL_PATH = "baseline_strong_model.pt"
TEST_FILE = "dataset/test.csv"
OUT_DIR = "outcome"
MAX_LEN = 128
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)

# === 提取模型前缀 ===
model_name = os.path.splitext(os.path.basename(MODEL_PATH))[0]
prefix = model_name.replace("_model", "")

# === 模型结构 ===
class BertMultiTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-chinese")
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.05)
        self.classifier = nn.Linear(hidden_size, 2)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
#        pooled = self.dropout(pooled)
        logits_cls = self.classifier(pooled)
        logits_reg = self.regressor(pooled).squeeze(1)
        return logits_cls, logits_reg

# === 数据集结构 ===
class SentimentDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df["raw_text"].tolist()
        self.labels_cls = df["sentiment"].tolist()
        self.labels_reg = df["intensity"].tolist()
        self.tokenizer = tokenizer

    def __getitem__(self, idx):
        encodings = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        return {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "label_cls": torch.tensor(self.labels_cls[idx], dtype=torch.long),
            "label_reg": torch.tensor(self.labels_reg[idx], dtype=torch.float),
            "raw_text": self.texts[idx]
        }

    def __len__(self):
        return len(self.texts)

def evaluate():
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    test_df = pd.read_csv(TEST_FILE)[["raw_text", "sentiment", "intensity"]].dropna()
    dataset = SentimentDataset(test_df, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = BertMultiTask().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_preds_cls, all_trues_cls = [], []
    all_preds_reg, all_trues_reg = [], []
    all_texts = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            label_cls = batch["label_cls"].to(DEVICE)
            label_reg = batch["label_reg"].to(DEVICE)

            logits_cls, logits_reg = model(input_ids, attention_mask)
            preds_cls = torch.argmax(logits_cls, dim=1).cpu().tolist()
            preds_reg = logits_reg.cpu().tolist()

            all_preds_cls += preds_cls
            all_trues_cls += label_cls.cpu().tolist()
            all_preds_reg += preds_reg
            all_trues_reg += label_reg.cpu().tolist()
            all_texts += batch["raw_text"]

    df_out = pd.DataFrame({
        "raw_text": all_texts,
        "true_sentiment": all_trues_cls,
        "pred_sentiment": all_preds_cls,
        "true_intensity": all_trues_reg,
        "pred_intensity": all_preds_reg
    })
    csv_path = os.path.join(OUT_DIR, f"{prefix}_test_results.csv")
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"📄 测试结果已保存: {csv_path}")

    print("=== Sentiment Classification Report ===")
    print(classification_report(all_trues_cls, all_preds_cls, digits=4))
    print("Sentiment Accuracy:", np.mean(np.array(all_preds_cls) == np.array(all_trues_cls)))

    print("=== Intensity Regression Report ===")
    mse = mean_squared_error(all_trues_reg, all_preds_reg)
    mae = mean_absolute_error(all_trues_reg, all_preds_reg)
    r2 = r2_score(all_trues_reg, all_preds_reg)
    pearson = pearsonr(all_trues_reg, all_preds_reg)[0]
    within_05 = np.mean(np.abs(np.array(all_preds_reg) - np.array(all_trues_reg)) <= 0.5)
    print(f"MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, Pearson: {pearson:.4f}, ±0.5 Accuracy: {within_05:.4f}")

    # 可视化图像保存
    plt.figure()
    sns.histplot([p - t for p, t in zip(all_preds_reg, all_trues_reg)], kde=True, bins=40, color="skyblue")
    plt.axvline(0, color="gray", linestyle="--")
    plt.title("Prediction Error Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{prefix}_error_distribution.png"))
    plt.close()

    plt.figure()
    sns.scatterplot(x=all_trues_reg, y=all_preds_reg, alpha=0.5)
    plt.plot([0, 5], [0, 5], linestyle="--", color="gray")
    plt.xlabel("True Intensity")
    plt.ylabel("Predicted Intensity")
    plt.title(f"{prefix}: True vs Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{prefix}_intensity_scatter.png"))
    plt.close()

if __name__ == "__main__":
    evaluate()
