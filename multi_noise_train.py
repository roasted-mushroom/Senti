import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, AdamW
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error
from tqdm import tqdm
import matplotlib.pyplot as plt
import pysenti

# ========== 配置 ==========
MODEL_NAME = 'bert-base-chinese'
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TFIDF_DIM = 100
LOSS_DIR = "loss"
VALID_FILE = "dataset/valid.csv"

TRAIN_FILES = {
    "weak": "dataset/train_weak.csv",
    "medium": "dataset/train_medium.csv",
    "strong": "dataset/train_strong.csv"
}

REG_LOSS_MAP = {
    "l1loss": nn.L1Loss(),
    "smoothl1loss": nn.SmoothL1Loss(),
    "mse": nn.MSELoss()
}

os.makedirs(LOSS_DIR, exist_ok=True)

# ========== 特征提取 ==========
def extract_lexicon_score(texts):
    return [pysenti.classify(text).get("score", 0.0) for text in texts]

def extract_tfidf(train_texts, valid_texts):
    vectorizer = TfidfVectorizer(max_features=TFIDF_DIM)
    tfidf_train = vectorizer.fit_transform(train_texts).toarray()
    tfidf_valid = vectorizer.transform(valid_texts).toarray()
    scaler = MinMaxScaler()
    return scaler.fit_transform(tfidf_train), scaler.transform(tfidf_valid)

# ========== 数据集 ==========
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
            "label_reg": torch.tensor(self.labels_reg[idx], dtype=torch.float)
        }

    def __len__(self):
        return len(self.texts)

# ========== 模型 ==========
class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        self.lstm = nn.LSTM(self.bert.config.hidden_size, 256, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([
            nn.Conv1d(self.bert.config.hidden_size, 128, k) for k in [2, 3, 4]
        ])
        self.attn = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True)
        self.dropout = nn.Dropout(0.3)

    def forward(self, input_ids, attention_mask):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x_cnn = bert_out.transpose(1, 2)
        cnn_outs = [torch.relu(conv(x_cnn)).max(dim=2)[0] for conv in self.convs]
        cnn_feat = torch.cat(cnn_outs, dim=1)

        lstm_out, _ = self.lstm(bert_out)
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out, key_padding_mask=~attention_mask.bool())
        attn_feat = attn_out.mean(dim=1)

        final_feat = self.dropout(torch.cat([cnn_feat, attn_feat], dim=1))
        return final_feat

class MultiTaskModel(nn.Module):
    def __init__(self, extra_feat_dim):
        super().__init__()
        self.encoder = SharedEncoder()
        base_feat_dim = 128 * 3 + 256 * 2
        total_feat_dim = base_feat_dim + extra_feat_dim
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(total_feat_dim, 2)
        self.regressor = nn.Linear(total_feat_dim, 1)

    def forward(self, input_ids, attention_mask, extra_feat):
        features = self.encoder(input_ids, attention_mask)
        combined = torch.cat([features, extra_feat], dim=1)
        combined = self.dropout(combined)

        logits_cls = self.classifier(combined)
        logits_reg = self.regressor(combined).squeeze(1)
        logits_reg = torch.clamp(logits_reg, 0.0, 5.0)

        return logits_cls, logits_reg

# ========== 评估 ==========
def compute_metrics(y_true_cls, y_pred_cls, y_true_reg, y_pred_reg):
    report = classification_report(y_true_cls, y_pred_cls, digits=4)
    mse = mean_squared_error(y_true_reg, y_pred_reg)
    mae = mean_absolute_error(y_true_reg, y_pred_reg)
    return report, mse, mae

# ========== 训练主函数 ==========
def train_model(noise_level, loss_name):
    print(f"\n🚀 开始训练：{noise_level} + {loss_name}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_df = pd.read_csv(TRAIN_FILES[noise_level])[["raw_text", "sentiment", "intensity"]].dropna()
    valid_df = pd.read_csv(VALID_FILE)[["raw_text", "sentiment", "intensity"]].dropna()

    tfidf_train, tfidf_valid = extract_tfidf(train_df["raw_text"], valid_df["raw_text"])
    lex_train = extract_lexicon_score(train_df["raw_text"])
    lex_valid = extract_lexicon_score(valid_df["raw_text"])

    train_ds = SentimentDataset(train_df, tfidf_train, lex_train, tokenizer)
    valid_ds = SentimentDataset(valid_df, tfidf_valid, lex_valid, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE)

    model = MultiTaskModel(extra_feat_dim=TFIDF_DIM + 1).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_cls_fn = nn.CrossEntropyLoss()
    loss_reg_fn = REG_LOSS_MAP[loss_name]

    best_mae = float("inf")
    loss_record = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            label_cls = batch["label_cls"].to(DEVICE)
            label_reg = batch["label_reg"].to(DEVICE)
            extra_feat = torch.cat([batch["tfidf"], batch["lexicon"]], dim=1).to(DEVICE)

            logits_cls, logits_reg = model(input_ids, attention_mask, extra_feat)
            loss_cls = loss_cls_fn(logits_cls, label_cls)
            loss_reg = loss_reg_fn(logits_reg, label_reg)
            loss = loss_cls + loss_reg

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        loss_record.append(avg_loss)
        print(f"✅ Epoch {epoch+1} Avg Loss: {avg_loss:.4f}")

        # 验证阶段
        model.eval()
        all_preds_cls, all_trues_cls = [], []
        all_preds_reg, all_trues_reg = [], []

        with torch.no_grad():
            for batch in valid_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                label_cls = batch["label_cls"].to(DEVICE)
                label_reg = batch["label_reg"].to(DEVICE)
                extra_feat = torch.cat([batch["tfidf"], batch["lexicon"]], dim=1).to(DEVICE)

                logits_cls, logits_reg = model(input_ids, attention_mask, extra_feat)
                preds_cls = torch.argmax(logits_cls, dim=1).cpu().tolist()
                preds_reg = logits_reg.cpu().tolist()

                all_preds_cls += preds_cls
                all_preds_reg += preds_reg
                all_trues_cls += label_cls.cpu().tolist()
                all_trues_reg += label_reg.cpu().tolist()

        report, mse, mae = compute_metrics(all_trues_cls, all_preds_cls, all_trues_reg, all_preds_reg)
        print("🎯 分类报告：\n", report)
        print(f"🎯 回归指标: MSE={mse:.4f}, MAE={mae:.4f}")

        # 保存最佳模型
        if mae < best_mae:
            best_mae = mae
            model_name = f"multi_{noise_level}_{loss_name}_model.pt"
            torch.save(model.state_dict(), model_name)
            print(f"💾 最佳模型保存至：{model_name}")

    # 保存损失图像
    plt.figure()
    plt.plot(loss_record, label="Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss - {noise_level} + {loss_name}")
    plt.legend()
    plt.savefig(os.path.join(LOSS_DIR, f"multi_{noise_level}_{loss_name}_loss.png"))
    plt.close()

# ========== 多任务训练入口 ==========
if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for noise_level in ["weak", "medium", "strong"]:
        for loss_name in ["l1loss", "smoothl1loss", "mse"]:
            train_model(noise_level, loss_name)
