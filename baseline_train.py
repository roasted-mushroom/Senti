import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, AdamW
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error
from tqdm import tqdm
import os
import matplotlib.pyplot as plt

# ========== 配置 ==========
MODEL_NAME = 'bert-base-chinese'
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_FILE = "dataset/train.csv"
VALID_FILE = "dataset/valid.csv"
SAVE_PATH = "baseline_model.pt"
LOSS_DIR = "loss"

os.makedirs(LOSS_DIR, exist_ok=True)
# ==========================

class SentimentDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=MAX_LEN):
        self.texts = df["raw_text"].tolist()
        self.labels_cls = df["sentiment"].tolist()
        self.labels_reg = df["intensity"].tolist()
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
            "label_cls": torch.tensor(self.labels_cls[idx], dtype=torch.long),
            "label_reg": torch.tensor(self.labels_reg[idx], dtype=torch.float)
        }

    def __len__(self):
        return len(self.texts)

class BertMultiTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.05)
        self.classifier = nn.Linear(hidden_size, 2)  # 二分类
        self.regressor = nn.Linear(hidden_size, 1)   # 回归

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
#        pooled = self.dropout(pooled)
        logits_cls = self.classifier(pooled)
        logits_reg = self.regressor(pooled).squeeze(1)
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

    train_ds = SentimentDataset(train_df, tokenizer)
    valid_ds = SentimentDataset(valid_df, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE)

    model = BertMultiTask().to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_cls_fn = nn.CrossEntropyLoss()
    loss_reg_fn = nn.L1Loss()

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

            logits_cls, logits_reg = model(input_ids, attention_mask)
            loss_cls = loss_cls_fn(logits_cls, label_cls)
            loss_reg = loss_reg_fn(logits_reg, label_reg)
            loss = loss_cls + loss_reg

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        loss_record.append(avg_loss)
        print(f"✅ Epoch {epoch+1} Avg Loss: {total_loss / len(train_loader):.4f}")

        # === 验证 ===
        model.eval()
        all_preds_cls, all_trues_cls = [], []
        all_preds_reg, all_trues_reg = [], []
        with torch.no_grad():
            for batch in valid_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                label_cls = batch["label_cls"].to(DEVICE)
                label_reg = batch["label_reg"].to(DEVICE)

                logits_cls, logits_reg = model(input_ids, attention_mask)
                preds_cls = torch.argmax(logits_cls, dim=1).cpu().tolist()
                preds_reg = logits_reg.cpu().tolist()

                all_preds_cls += preds_cls
                all_preds_reg += preds_reg
                all_trues_cls += label_cls.cpu().tolist()
                all_trues_reg += label_reg.cpu().tolist()

        report, mse, mae = compute_metrics(all_trues_cls, all_preds_cls, all_trues_reg, all_preds_reg)
        print("🎯 分类报告：\n", report)
        print(f"🎯 回归指标: MSE={mse:.4f}, MAE={mae:.4f}")

        # === 保存最佳模型 ===
        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"💾 最佳模型已保存至: {SAVE_PATH}，当前 MAE: {mae:.4f}")

        # 保存损失图像
        plt.figure()
        plt.plot(loss_record, label="Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training Loss - baseline")
        plt.legend()
        plt.savefig(os.path.join(LOSS_DIR, f"baseline_loss.png"))
        plt.close()


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    train_and_eval()
