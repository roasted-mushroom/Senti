import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
from transformers import BertTokenizer
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import pysenti
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

# === 配置 ===
MODEL_PATH = "multi_strong_mse_model.pt"
TEST_FILE = "dataset/valid.csv"
OUT_DIR = "outcome"
MAX_LEN = 128
BATCH_SIZE = 16
TFIDF_DIM = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)

# === 模型名称处理 ===
model_name = os.path.splitext(os.path.basename(MODEL_PATH))[0]
prefix = model_name.replace("_model", "")

# === 特征提取函数 ===
def extract_lexicon_score(texts):
    return [pysenti.classify(text).get("score", 0.0) for text in texts]

def extract_tfidf(train_texts, test_texts):
    vectorizer = TfidfVectorizer(max_features=TFIDF_DIM)
    all_texts = train_texts + test_texts
    vectorizer.fit(all_texts)
    tfidf_test = vectorizer.transform(test_texts).toarray()
    scaler = MinMaxScaler()
    tfidf_test = scaler.fit_transform(tfidf_test)
    return tfidf_test

# === 模型结构 ===
class SharedEncoder(nn.Module):
    def __init__(self, bert_model_name='bert-base-chinese', lstm_hidden=256, cnn_out=128, attn_heads=4):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.lstm = nn.LSTM(self.bert.config.hidden_size, lstm_hidden, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([
            nn.Conv1d(self.bert.config.hidden_size, cnn_out, k) for k in [2, 3, 4]
        ])
        self.attn = nn.MultiheadAttention(embed_dim=2 * lstm_hidden, num_heads=attn_heads, batch_first=True)
        self.dropout = nn.Dropout(0.3)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = outputs.last_hidden_state
        x_cnn = seq_output.transpose(1, 2)
        cnn_outs = [torch.relu(conv(x_cnn)).max(dim=2)[0] for conv in self.convs]
        cnn_feat = torch.cat(cnn_outs, dim=1)
        lstm_out, _ = self.lstm(seq_output)
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out, key_padding_mask=~attention_mask.bool())
        attn_feat = attn_out.mean(dim=1)
        final_feat = self.dropout(torch.cat([cnn_feat, attn_feat], dim=1))
        return final_feat

class MultiTaskModel(nn.Module):
    def __init__(self, extra_feat_dim):
        super().__init__()
        self.encoder = SharedEncoder()
        base_feat_dim = 128 * 3 + 256 * 2
        self.total_feat_dim = base_feat_dim + extra_feat_dim
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(self.total_feat_dim, 2)
        self.regressor = nn.Linear(self.total_feat_dim, 1)

    def forward(self, input_ids, attention_mask, extra_feat):
        feat = self.encoder(input_ids, attention_mask)
        combined = torch.cat([feat, extra_feat], dim=1)
        combined = self.dropout(combined)
        logits_cls = self.classifier(combined)
        logits_reg = self.regressor(combined).squeeze(1)
        logits_reg = torch.clamp(logits_reg, 0.0, 5.0)
        return logits_cls, logits_reg

class SentimentDataset(Dataset):
    def __init__(self, df, tfidf_feats, lexicon_scores, tokenizer):
        self.texts = df["raw_text"].tolist()
        self.labels_cls = df["sentiment"].tolist()
        self.labels_reg = df["intensity"].tolist()
        self.tfidf_feats = tfidf_feats
        self.lexicon_scores = lexicon_scores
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
            "tfidf": torch.tensor(self.tfidf_feats[idx], dtype=torch.float),
            "lexicon": torch.tensor([self.lexicon_scores[idx]], dtype=torch.float),
            "label_cls": torch.tensor(self.labels_cls[idx], dtype=torch.long),
            "label_reg": torch.tensor(self.labels_reg[idx], dtype=torch.float),
            "raw_text": self.texts[idx]
        }

    def __len__(self):
        return len(self.texts)

def evaluate():
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    test_df = pd.read_csv(TEST_FILE)[["raw_text", "sentiment", "intensity"]].dropna()
    lexicon_scores = extract_lexicon_score(test_df["raw_text"].tolist())
    tfidf_feats = extract_tfidf([], test_df["raw_text"].tolist())
    dataset = SentimentDataset(test_df, tfidf_feats, lexicon_scores, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = MultiTaskModel(extra_feat_dim=TFIDF_DIM + 1).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_preds_cls, all_trues_cls = [], []
    all_preds_reg, all_trues_reg = [], []
    all_texts = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            extra_feat = torch.cat([batch["tfidf"], batch["lexicon"]], dim=1).to(DEVICE)
            label_cls = batch["label_cls"].to(DEVICE)
            label_reg = batch["label_reg"].to(DEVICE)

            logits_cls, logits_reg = model(input_ids, attention_mask, extra_feat)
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
