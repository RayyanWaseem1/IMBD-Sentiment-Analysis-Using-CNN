import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

# Parameters
max_vocab = 5000
max_len = 500
batch_size = 64
embedded_dim = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
stop_words = set(stopwords.words('english'))

# Load and preprocess data
def load_data(data_dir, remove_stopwords=False, flatten=False):
    reviews, labels = [], []
    for label in ['pos', 'neg']:
        path = os.path.join(data_dir, label)
        for file in os.listdir(path):
            with open(os.path.join(path, file), encoding='utf-8') as f:
                text = f.read().lower()
                text = re.sub(r'<.*?>', '', text)
                tokens = word_tokenize(text)
                tokens = [w for w in tokens if w.isalpha()]
                if remove_stopwords:
                    tokens = [w for w in tokens if w not in stop_words]
                if flatten:
                    reviews.append(" ".join(tokens))
                else:
                    reviews.append(tokens)
                labels.append(1 if label == 'pos' else 0)
    return reviews, labels

# Encode and pad
def build_vocab(reviews):
    all_tokens = [token for review in reviews for token in review]
    freq = nltk.FreqDist(all_tokens)
    vocab = {word: i+2 for i, (word, _) in enumerate(freq.most_common(max_vocab))}
    vocab['<PAD>'] = 0
    vocab['<UNK>'] = 1
    return vocab

def encode(review, vocab):
    return [vocab.get(word, 1) for word in review]

def pad(seq, max_len):
    return seq[:max_len] + [0]*(max_len - len(seq))

# Dataset
class IMDBDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Models
class LogisticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(max_vocab + 2, embedded_dim, padding_idx=0)
        self.fc = nn.Linear(embedded_dim, 1)
    def forward(self, x):
        x = self.embedding(x).mean(1)
        return torch.sigmoid(self.fc(x)).squeeze()

class FeedforwardNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(max_vocab + 2, embedded_dim, padding_idx=0)
        self.fc1 = nn.Linear(embedded_dim, 64)
        self.fc2 = nn.Linear(64, 1)
    def forward(self, x):
        x = self.embedding(x).mean(1)
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x)).squeeze()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(max_vocab + 2, embedded_dim, padding_idx=0)
        self.conv = nn.Conv1d(embedded_dim, 100, kernel_size=5)
        self.pool = nn.MaxPool1d(kernel_size=2)
        dummy_input = torch.zeros(1, max_len, dtype=torch.long)
        x = self.embedding(dummy_input).permute(0, 2, 1)
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        flat_size = x.view(1, -1).shape[1]
        self.fc = nn.Linear(flat_size, 1)
    def forward(self, x):
        x = self.embedding(x).permute(0, 2, 1)
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.fc(x)).squeeze()

# Training and Evaluation
def train(model, train_loader, epochs=5):
    model.to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.BCELoss()
    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()

def evaluate(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            output = model(inputs)
            preds = (output >= 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return 100 * correct / total

def run_deep_models(train_reviews, train_labels, test_reviews, test_labels):
    vocab = build_vocab(train_reviews)
    X_train = [pad(encode(r, vocab), max_len) for r in train_reviews]
    X_test = [pad(encode(r, vocab), max_len) for r in test_reviews]
    X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
    y_train = torch.tensor(train_labels, dtype=torch.float32)
    y_test = torch.tensor(test_labels, dtype=torch.float32)
    train_loader = DataLoader(IMDBDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(IMDBDataset(X_test, y_test), batch_size=batch_size)

    results = {}
    for name, model in [("Logistic", LogisticModel()), ("Feedforward", FeedforwardNN()), ("CNN", CNN())]:
        train(model, train_loader)
        acc = evaluate(model, test_loader)
        results[name] = acc
    return results

def run_bow_model(train_texts, train_labels, test_texts, test_labels):
    vec = CountVectorizer(max_features=max_vocab)
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, train_labels)
    preds = model.predict(X_test)
    return accuracy_score(test_labels, preds) * 100

# Main execution
for stopword_flag in [False, True]:
    sw_str = "Without Stopwords" if not stopword_flag else "With Stopwords"
    print(f"\n--- Evaluating Models {sw_str} ---")
    tr, tl = load_data('./aclImdb/train', remove_stopwords=stopword_flag)
    te, tel = load_data('./aclImdb/test', remove_stopwords=stopword_flag)
    bow_tr, _ = load_data('./aclImdb/train', remove_stopwords=stopword_flag, flatten=True)
    bow_te, _ = load_data('./aclImdb/test', remove_stopwords=stopword_flag, flatten=True)
    
    # Deep learning models
    deep_results = run_deep_models(tr, tl, te, tel)
    
    # BoW baseline
    bow_acc = run_bow_model(bow_tr, tl, bow_te, tel)
    print(f"BoW + Logistic Regression Accuracy: {bow_acc:.2f}%")
    
    for model_name, acc in deep_results.items():
        print(f"{model_name} Accuracy: {acc:.2f}%")
