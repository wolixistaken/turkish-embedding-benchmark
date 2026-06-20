# Embedding Modelleriyle LLM Cevap Karşılaştırması

Türkçe/çok dilli **embedding modellerini**, bir soru–cevap veri kümesi üzerinde
karşılaştıran bir çalışma. Veri kümesi; öğrenci sorularını ve bu sorulara
**GPT-4o** ile **DeepSeek** tarafından üretilen cevapları, ayrıca hangi cevabın
daha iyi olduğuna dair etiketi içerir.

Amaç iki yönlüdür:

1. **Retrieval / benzerlik analizi (A):** Her embedding modeli için soru–cevap
   kosinüs benzerliği hesaplanır; doğru cevabın **Top-1** ve **Top-5** isabet
   oranları ölçülür. GPT-4o ve DeepSeek cevapları bu metrikte karşılaştırılır.
2. **Sınıflandırma (B):** Embedding vektörleri özellik olarak kullanılıp lojistik
   regresyon ile "hangi cevap daha iyi" tahmini yapılır ve modeller doğruluk
   üzerinden kıyaslanır.

## Karşılaştırılan Embedding Modelleri

| Etiket | Model |
|--------|-------|
| `cosmosE5` | `ytu-ce-cosmos/turkish-e5-large` |
| `e5` | `intfloat/multilingual-e5-large-instruct` |
| `jina` | `jinaai/jina-embeddings-v2-base-en` |

## Yöntem

- Metinler `sentence-transformers` ile batch halinde vektörleştirilir; üretilen
  embedding'ler `.pt` dosyalarına önbelleklenir (tekrar çalıştırmada yeniden
  hesaplanmaz).
- Kosinüs benzerlik matrisi üzerinden Top-1 / Top-5 isabet oranları hesaplanır.
- Sonuçlar bar grafikleri ve korelasyon matrisleri ile görselleştirilir.
- Tüm veri üzerinde embedding + lojistik regresyon ile sınıflandırma yapılır.

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python YZodev2.py
```

> **Not:** Kod, çalışma dizininde `ogrenci_sorular_2025.xlsx` veri dosyasını bekler
> (sütunlar: `soru`, `gpt4o`, `deepseek`, `hangisi_iyi`). İlk çalıştırmada embedding
> `.pt` dosyaları ve seçilmiş soru CSV'si üretilir.

## Veri Hakkında

Kullanılan öğrenci soru-cevap veri kümesi ve üretilen embedding tensörleri
(`*.xlsx`, `*.csv`, `*.pt`) **gizlilik ve boyut** nedeniyle bu depoya dahil
**edilmemiştir**. Depoda yalnızca yöntemi tam olarak yeniden üretmeye yetecek kod
bulunur. Kendi `soru / gpt4o / deepseek / hangisi_iyi` formatındaki verinizle
çalıştırabilirsiniz.
