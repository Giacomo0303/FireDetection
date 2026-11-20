# Benchmark Tecniche di Fusione su ResNet-18 (SingleClassifier, MIN_LR=2.5e-6)

![Confronto Fusioni ResNet-18](images/confronto_fusioni_resnet18.png)

Questo benchmark valuta in modo rigoroso e standardizzato 4 differenti tecniche di feature fusion applicate all'architettura **[`SingleClassifierModel`](file:///home/giacomo/Code/FireDet/src/models.py)** con backbone **`resnet18`** sul dataset FLAME, con salvaguardia anti-overfitting `MIN_LR = 2.5e-6` e test set zero-shot FLAME3 (738 frame: 622 positivi, 116 negativi).

---

## 1. Risultati Globali Fused RGBT (Test FLAME3, Soglia 0.50)

| Tecnica di Fusione | Test Loss | Accuracy | Balanced Acc | F1-Score | Precision | Recall | FN (su 622) | FP (su 116) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`max_norm`** *(Migliore Assoluto)* | **0.1030** | **97.97%** | 95.99% | **98.80%** | 98.72% | **98.87%** | **7** | 8 | 99.44% | 99.89% |
| **`gated_norm`** *(Massima Precisione)* | 0.1256 | 97.02% | **97.18%** | 98.21% | **99.50%** | 96.95% | **19** | **3** | **99.62%** | **99.93%** |
| **`sum_norm`** *(Riferimento Precedente)* | 0.1377 | 96.48% | 96.16% | 97.88% | 99.17% | 96.62% | 21 | 5 | 99.35% | 99.88% |
| **`prod_norm`** *(Hadamard)* | 0.3762 | 84.01% | 87.01% | 89.70% | 98.09% | 82.64% | 108 | 10 | 93.83% | 98.32% |

---

## 2. Comportamento dei Singoli Rami Unimodali (RGB vs Termico)

| Tecnica | RGB Loss | RGB Acc | RGB FN / FP | TH Loss | TH Acc | TH FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`max_norm`** | **0.2358** | **90.24%** | **64 / 8** | 0.2686 | 91.73% | 51 / 10 |
| **`gated_norm`** | 0.2857 | 89.16% | 75 / 5 | 0.3258 | 87.13% | 89 / 6 |
| **`sum_norm`** | 0.2838 | 87.94% | 86 / 3 | **0.2212** | **96.48%** | **17 / 9** |
| **`prod_norm`** | 0.5176 | 79.81% | 145 / 4 | 0.4316 | 77.91% | 154 / 9 |

---

## 3. Analisi Tecnica Dettagliata

### 1. Il trionfo di `max_norm`: perché funziona così bene?
Nel vecchio test, `max_norm` era stato penalizzato da un learning rate che scendeva fino a $6 \times 10^{-7}$, inducendo memorizzazione e 46 FN.
Con la salvaguardia `MIN_LR = 2.5e-6`:
- L'Early Stopping si arresta all'**Epoca 28** (miglior checkpoint a epoca 18).
- **I falsi negativi crollano a soli 7 FN** su 622 incendi (Recall **98.87%**) con appena 8 falsi allarmi, raggiungendo la **Loss più bassa di tutti i test (0.1030)** e un'accuratezza del **97.97%**.
- **Motivazione fisica/matematica**: Nelle scene reali di incendio da drone, fumo e fuoco non si manifestano con la stessa identica intensità su entrambi i canali. Il fumo denso attiva forte l'RGB e debolmente il termico; le braci calde coperte da vegetazione attivano forte il termico e debolmente l'RGB. 
  Il **Max-Pooling agisce come una porta logica OR a livello di feature**: cattura l'attivazione più decisa senza diluirla (cosa che la somma fa dimezzando l'ampiezza vettoriale).

### 2. Il riscatto di `gated_norm`: massima purezza sui negativi
- `gated_norm` passa da 100 FN del vecchio test non regolarizzato a **19 FN** con appena **3 falsi positivi su tutto il test set** (Precisione **99.50%**).
- Registra inoltre il valore record di **ROC-AUC (99.62%)** e **PR-AUC (99.93%)**.
- Il parametro $\alpha \in (0, 1)$ bilancia i canali in modo conservativo ed evita quasi totalmente i falsi allarmi.

### 3. Perché `prod_norm` (Prodotto di Hadamard) fallisce?
- Con **108 FN**, il prodotto elemento per elemento dimostra di essere inadatto alla fusione multimodale complementare.
- **Motivazione matematica**: La moltiplicazione $\mathbf{f}_{rgb} \odot \mathbf{f}_{th}$ si comporta come una porta logica **AND**. Se uno dei due sensori ha un'attivazione vicina a zero (ad esempio fumo freddo invisibile al termico, o fuoco nascosto invisibile all'RGB), il prodotto azzera la feature, cancellando l'evidenza dell'incendio.

---

## 4. Riepilogo Cartelle Aggiornate

| Modello | Directory Risultati | File Checkpoint |
| :--- | :--- | :--- |
| **`max_norm`** *(Vincitore)* | [Results/SingleClf_MaxNorm_ResNet18_CART/](file:///home/giacomo/Code/FireDet/Results/SingleClf_MaxNorm_ResNet18_CART/) | `best_model.pth` |
| **`gated_norm`** | [Results/SingleClf_Gated_ResNet18_CART/](file:///home/giacomo/Code/FireDet/Results/SingleClf_Gated_ResNet18_CART/) | `best_model.pth` |
| **`sum_norm`** | [Results/SingleClf_SumNorm_ResNet18_CART/](file:///home/giacomo/Code/FireDet/Results/SingleClf_SumNorm_ResNet18_CART/) | `best_model.pth` |
| **`prod_norm`** | [Results/SingleClf_ProdNorm_ResNet18_CART/](file:///home/giacomo/Code/FireDet/Results/SingleClf_ProdNorm_ResNet18_CART/) | `best_model.pth` |
