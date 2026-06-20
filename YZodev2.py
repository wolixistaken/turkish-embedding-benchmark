# Gerekli kütüphaneler import ediliyor
import pandas as pd
import numpy as np
import random
import os
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

# ===============================================
# 1. VERİYİ YÜKLE
# ===============================================

data_path = "ogrenci_sorular_2025.xlsx"  # Excel formatındaki veri dosyası
df = pd.read_excel(data_path)
df.columns = ["soru", "gpt4o", "deepseek", "hangisi_iyi"]  # Sütun adları standart hale getiriliyor

# ===============================================
# 2. MODEL LİSTESİ
# ===============================================

# Kullanılacak embedding modelleri belirleniyor
models = {
    "cosmosE5": 'ytu-ce-cosmos/turkish-e5-large',
    "e5": "intfloat/multilingual-e5-large-instruct",
    "jina": "jinaai/jina-embeddings-v2-base-en"
}

# ===============================================
# 3. SABİT 1000 SORU SEÇİMİ (A Şıkkı için)
# ===============================================

selected_questions_path = "selected_questions.csv"

# Daha önce seçilen 1000 soru varsa yükleniyor, yoksa rastgele seçiliyor ve kaydediliyor
if os.path.exists(selected_questions_path):
    selected_df = pd.read_csv(selected_questions_path)
else:
    selected_df = df.sample(1000, random_state=42).reset_index(drop=True)
    selected_df.to_csv(selected_questions_path, index=False)

# ===============================================
# 4. ENCODING FONKSİYONU (Batch kodlu)
# ===============================================

# Metinleri toplu şekilde modele vererek vektöre dönüştüren fonksiyon
def batch_encode(texts, model, batch_size=4):
    all_embeddings = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda': print("CUDA kullanılıyor")
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
        batch = texts[i:i+batch_size]  # Belirli büyüklükteki gruplar
        embeddings = model.encode(batch, convert_to_tensor=True, device=device)  # Embed al
        all_embeddings.append(embeddings)
    
    return torch.cat(all_embeddings, dim=0)  # Hepsini birleştir

# ===============================================
# 5. PYTORCH COSINE SIMILARITY
# ===============================================

# Vektörler arasında kosinüs benzerliği hesaplayan fonksiyon
def compute_cosine_similarity(a, b):
    a_norm = F.normalize(a, p=2, dim=1)
    b_norm = F.normalize(b, p=2, dim=1)
    return torch.matmul(a_norm, b_norm.transpose(0, 1))  # NxN benzerlik matrisi döner

# ===============================================
# 6. ANA DÖNGÜ: HER MODEL İÇİN
# ===============================================

for model_name, model_path in models.items():
    print(f"\n============================\nMODEL: {model_name}\n============================")

    model = SentenceTransformer(model_path)
    if torch.cuda.is_available():
        model = model.cuda()  # Model GPU'ya taşınır

    # 1000 soru için kullanılacak embed dosyaları
    soru_embed_path = f"soru_{model_name}_1000.pt"
    gpt4o_embed_path = f"gpt4o_{model_name}_1000.pt"
    deepseek_embed_path = f"deepseek_{model_name}_1000.pt"

    # ===============================================
    # A ŞIKKI: 1000 SORU İÇİN BENZERLİK ANALİZİ
    # ===============================================

    # Embed dosyaları varsa yükleniyor, yoksa oluşturuluyor
    if os.path.exists(soru_embed_path) and os.path.exists(gpt4o_embed_path) and os.path.exists(deepseek_embed_path):
        print("Hazır vektörler bulundu, yükleniyor...")
        soru_embeddings = torch.load(soru_embed_path).cuda()
        gpt4o_embeddings = torch.load(gpt4o_embed_path).cuda()
        deepseek_embeddings = torch.load(deepseek_embed_path).cuda()
    else:
        print("Vektörler bulunamadı, oluşturuluyor...")
        soru_embeddings = batch_encode(selected_df["soru"].tolist(), model)
        gpt4o_embeddings = batch_encode(selected_df["gpt4o"].tolist(), model)
        deepseek_embeddings = batch_encode(selected_df["deepseek"].tolist(), model)

        torch.save(soru_embeddings.cpu(), soru_embed_path)
        torch.save(gpt4o_embeddings.cpu(), gpt4o_embed_path)
        torch.save(deepseek_embeddings.cpu(), deepseek_embed_path)

    # Soru-gpt4o ve soru-deepseek benzerlikleri hesaplanıyor
    similarities_gpt4o = compute_cosine_similarity(soru_embeddings, gpt4o_embeddings)
    similarities_deepseek = compute_cosine_similarity(soru_embeddings, deepseek_embeddings)

    # Her bir sorunun en çok benzeyen 5 cevabı (top-5) belirleniyor
    top5_indices_gpt4o = torch.topk(similarities_gpt4o, k=5, dim=1).indices.cpu().numpy()
    top5_indices_deepseek = torch.topk(similarities_deepseek, k=5, dim=1).indices.cpu().numpy()

    ground_truth_idx = np.arange(len(selected_df))  # Gerçek indeksler (sırasıyla)

    # Top-1 ve Top-5 doğruluk hesaplayan fonksiyon
    def compute_topk_accuracy(topk_indices, ground_truth_idx):
        top1_correct = (ground_truth_idx == topk_indices[:,0]).sum()
        top5_correct = np.array([gt in row for gt, row in zip(ground_truth_idx, topk_indices)]).sum()
        top1_acc = top1_correct / len(ground_truth_idx)
        top5_acc = top5_correct / len(ground_truth_idx)
        return top1_acc, top5_acc

    # Doğruluklar hesaplanıyor
    top1_gpt4o, top5_gpt4o = compute_topk_accuracy(top5_indices_gpt4o, ground_truth_idx)
    top1_deepseek, top5_deepseek = compute_topk_accuracy(top5_indices_deepseek, ground_truth_idx)

    # Grafik 1: Top-1 ve Top-5 başarılarının görselleştirilmesi
    plt.figure(figsize=(10, 6))
    categories = ['GPT4O Top-1', 'GPT4O Top-5', 'DeepSeek Top-1', 'DeepSeek Top-5']
    values = [top1_gpt4o, top5_gpt4o, top1_deepseek, top5_deepseek]
    sns.barplot(x=categories, y=values, palette="viridis")
    plt.title(f'{model_name} Modeli - Benzerlik Başarıları')
    plt.ylabel('Doğruluk Oranı')
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()

    # Korelasyon analizi için veri çerçevesi oluşturuluyor
    le = LabelEncoder()
    labels_1000 = le.fit_transform(selected_df["hangisi_iyi"])

    df_results = pd.DataFrame({
        "top1_gpt4o": (ground_truth_idx == top5_indices_gpt4o[:,0]).astype(int),
        "top5_gpt4o": np.array([ground_truth_idx[i] in top5_indices_gpt4o[i] for i in range(len(ground_truth_idx))]).astype(int),
        "top1_deepseek": (ground_truth_idx == top5_indices_deepseek[:,0]).astype(int),
        "top5_deepseek": np.array([ground_truth_idx[i] in top5_indices_deepseek[i] for i in range(len(ground_truth_idx))]).astype(int),
        "hangisi_iyi": labels_1000
    })

    # Grafik 2: Korelasyon matrisi
    correlation_matrix = df_results.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", center=0)
    plt.title(f'{model_name} Modeli - Korelasyon Matrisi')
    plt.tight_layout()
    plt.show()

    # ===============================================
    # B ŞIKKI: TÜM VERİ (13K) ÜZERİNDE SINIFLANDIRMA
    # ===============================================

    # Embed dosya adları (Tüm veri için)
    full_soru_embed_path = f"soru_{model_name}_full.pt"
    full_gpt4o_embed_path = f"gpt4o_{model_name}_full.pt"
    full_deepseek_embed_path = f"deepseek_{model_name}_full.pt"

    # Vektörler hazırsa yükleniyor, değilse oluşturuluyor
    if os.path.exists(full_soru_embed_path) and os.path.exists(full_gpt4o_embed_path) and os.path.exists(full_deepseek_embed_path):
        print("Tüm veri vektörleri bulundu, yükleniyor...")
        s = torch.load(full_soru_embed_path).cpu().numpy()
        g = torch.load(full_gpt4o_embed_path).cpu().numpy()
        d = torch.load(full_deepseek_embed_path).cpu().numpy()
    else:
        print("Tüm veri vektörleri oluşturuluyor...")
        s = batch_encode(df["soru"].tolist(), model).cpu().numpy()
        g = batch_encode(df["gpt4o"].tolist(), model).cpu().numpy()
        d = batch_encode(df["deepseek"].tolist(), model).cpu().numpy()

        torch.save(torch.tensor(s), full_soru_embed_path)
        torch.save(torch.tensor(g), full_gpt4o_embed_path)
        torch.save(torch.tensor(d), full_deepseek_embed_path)

    # Etiketler encode ediliyor
    labels_full = LabelEncoder().fit_transform(df["hangisi_iyi"])

    # Farklı vektör kombinasyonları oluşturuluyor (farklar, mutlak farklar vb.)
    features = {
        "s": s,
        "g": g,
        "d": d,
        "s-g": s - g,
        "s-d": s - d,
        "g-d": g - d,
        "|s-g|": np.abs(s - g),
        "|s-g|-|s-d|": np.abs(s - g) - np.abs(s - d)
    }

    # Her kombinasyon için doğruluk hesaplanıyor
    accuracies = []
    names = []
    print("\n=== Tüm Veri - Vektör Kombinasyon Sonuçları ===")

    for name, feature in features.items():
        X_train, X_test, y_train, y_test = train_test_split(feature, labels_full, test_size=0.2, random_state=42)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)
        names.append(name)
        print(f"{name.ljust(10)} --> Test Doğruluğu: {acc:.4f}")

    # Grafik 3: Kombinasyonlara göre doğruluk oranları
    plt.figure(figsize=(12, 6))
    sns.barplot(x=names, y=accuracies, palette="rocket")
    plt.title(f'{model_name} Modeli - Vektör Kombinasyon Performansları (Tüm Veri)')
    plt.xlabel('Kombinasyon Türü')
    plt.ylabel('Test Doğruluğu')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
