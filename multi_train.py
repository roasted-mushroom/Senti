import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, AdamW
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import pysenti

# ========== 配置 ==========
MODEL_NAME = 'bert-base-chinese'
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_FILE = "dataset/train.csv"
VALID_FILE = "dataset/valid.csv"
SAVE_PATH = "multi_model.pt"
LOSS_DIR = "loss"
TFIDF_DIM = 100

os.makedirs(LOSS_DIR, exist_ok=True)
# ==========================

# ========== 特征提取 ==========

def extract_lexicon_score(texts):
    scores = [pysenti.classify(text).get('score', 0.0) for text in texts]
    return scores

def extract_tfidf(train_texts, valid_texts):
    vectorizer = TfidfVectorizer(max_features=TFIDF_DIM)
    tfidf_train = vectorizer.fit_transform(train_texts).toarray()
    tfidf_valid = vectorizer.transform(valid_texts).toarray()
    scaler = MinMaxScaler()
    tfidf_train = scaler.fit_transform(tfidf_train)
    tfidf_valid = scaler.transform(tfidf_valid)
    return tfidf_train, tfidf_valid
# ==============================

class SentimentDataset(Dataset):
    def __init__(self, df, tfidf_feats, lexicon_scores, tokenizer, max_len=MAX_LEN):
        self.texts = df["raw_text"].tolist()
        self.labels_cls = df["sentiment"].tolist()
        self.labels_reg = df["intensity"].tolist()
        self.tfidf_feats = tfidf_feats
        self.lexicon_scores = lexicon_scores
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, idx):
        encodings = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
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

class SharedEncoder(nn.Module):
    def __init__(self, bert_model_name='bert-base-chinese', lstm_hidden=256, cnn_out=128, attn_heads=4):
        super().__init__()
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


def compute_metrics(y_true_cls, y_pred_cls, y_true_reg, y_pred_reg):
    report = classification_report(y_true_cls, y_pred_cls, digits=4)
    mse = mean_squared_error(y_true_reg, y_pred_reg)
    mae = mean_absolute_error(y_true_reg, y_pred_reg)
    return report, mse, mae


def train_and_eval():
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    train_df = pd.read_csv(TRAIN_FILE)[["raw_text", "sentiment", "intensity"]].dropna()
    valid_df = pd.read_csv(VALID_FILE)[["raw_text", "sentiment", "intensity"]].dropna()

    tfidf_train, tfidf_valid = extract_tfidf(train_df["raw_text"].tolist(), valid_df["raw_text"].tolist())
    lexicon_train = extract_lexicon_score(train_df["raw_text"].tolist())
    lexicon_valid = extract_lexicon_score(valid_df["raw_text"].tolist())

    train_ds = SentimentDataset(train_df, tfidf_train, lexicon_train, tokenizer)
    valid_ds = SentimentDataset(valid_df, tfidf_valid, lexicon_valid, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE)

    extra_feat_dim = TFIDF_DIM + 1  # tfidf + lexicon
    model = MultiTaskModel(extra_feat_dim).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_cls_fn = nn.CrossEntropyLoss()
    loss_reg_fn = nn.MSELoss()

    best_mae = float('inf')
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

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"💾 最佳模型已保存至: {SAVE_PATH}，当前 MAE: {mae:.4f}")

        plt.figure()
        plt.plot(loss_record, label="Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss - Multitask")
        plt.legend()
        plt.savefig(os.path.join(LOSS_DIR, "multi_loss.png"))
        plt.close()

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    train_and_eval()
