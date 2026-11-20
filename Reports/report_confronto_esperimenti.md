# Risultati di Test nei 3 Esperimenti (RGBT vs Solo RGB vs Solo Termica)

Immagine salvata in: [`Results/risultati_test.png`](file:///home/giacomo/Code/FireDet/Results/risultati_test.png)

![Risultati dei Test nei 3 Esperimenti](images/risultati_test.png)

---

### 1. Esperimento 1: Dataset Misto (`First_test` — Test Set Misto: 820 immagini)

| Modalità di Input | Accuracy | Balanced Acc | F1-Score | Precision | Recall | Falsi Negativi (FN) | Falsi Positivi (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGBT (4 Canali)** | **95.12%** | **96.92%** | **96.82%** | **100.00%** | **93.84%** | **40 (Incendi mancati)** | **0** |
| **Solo RGB** (Termico=0.5) | 89.15% | 76.13% | 93.49% | 89.00% | 98.46% | 10 | 79 |
| **Solo Termica** (RGB=ImageNet) | 74.02% | 49.56% | 84.80% | 78.99% | 91.53% | 55 | 158 |

---

### 2. Esperimento 2: Cross Dataset (`Flame3Cross` — Test Set FLAME3 100% Unseen: 738 immagini)

| Modalità di Input | Accuracy | Balanced Acc | F1-Score | Precision | Recall | Falsi Negativi (FN) | Falsi Positivi (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGBT (4 Canali)** | **92.01%** | **91.75%** | **95.10%** | **98.28%** | **92.12%** | **49 (Incendi mancati)** | **10** |
| **Solo RGB** (Termico=0.5) | 91.46% | 87.92% | 94.84% | 96.66% | 93.09% | 43 | 20 |
| **Solo Termica** (RGB=ImageNet) | 84.82% | 51.72% | 91.74% | 84.74% | **100.00%** | **0 (Nessun incendio perso)** | 112 |

---

### 3. Esperimento 3: Cross Dataset con CART (`Flame3Cross_CART` — Test Set FLAME3 100% Unseen: 738 immagini)

| Modalità di Input | Accuracy | Balanced Acc | F1-Score | Precision | Recall | Falsi Negativi (FN) | Falsi Positivi (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGBT (4 Canali)** | **89.57%** | **92.76%** | **93.44%** | **99.46%** | **88.10%** | **74 (Incendi mancati)** | **3** |
| **Solo RGB** (Termico=0.5) | 88.21% | 92.31% | 92.51% | 99.63% | 86.33% | 85 | 2 |
| **Solo Termica** (RGB=ImageNet) | 85.64% | 54.31% | 92.15% | 85.44% | **100.00%** | **0 (Nessun incendio perso)** | 106 |

---

### 4. Confronto Diretto RGBT tra i 3 Esperimenti (Focus su Falsi Negativi)

| Esperimento (Modalità RGBT) | Test Set Valutato | Accuracy | Balanced Acc | F1-Score | Precision | Recall | Falsi Negativi (FN) | Falsi Positivi (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Dataset Misto (`First_test`)** | 820 img (Misto) | 95.12% | 96.92% | 96.82% | 100.00% | 93.84% | 40 | 0 |
| **2. Cross Dataset (`Flame3Cross`)** | 738 img (FLAME3) | 92.01% | 91.75% | 95.10% | 98.28% | **92.12%** | **49** | 10 |
| **3. Cross Dataset + CART** | 738 img (FLAME3) | 89.57% | 92.76% | 93.44% | 99.46% | **88.10%** | **74 (+25 incendi persi)** | 3 |
