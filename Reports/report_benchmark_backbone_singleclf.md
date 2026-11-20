# Benchmark Comparativo Backbone RGBT — SingleClassifierModel (Somma Normalizzata + Min LR)

![Confronto Backbone](images/confronto_backbone.png)

Questo benchmark riesegue in modo standardizzato e comparativo l'addestramento e il test delle 6 architetture backbone candidate sul dataset FLAME, adottando la migliore configurazione individuata per la fusione multimodale:
1. **Architettura**: `SingleClassifierModel` con feature fusion tramite somma vettoriale normalizzata $\mathbf{f}_{fused} = \frac{\mathbf{f}_{rgb} + \mathbf{f}_{th}}{2}$ e singolo classificatore lineare condiviso.
2. **Scheduler & Regolarizzazione**: `ReduceLROnPlateau` con salvaguardia anti-overfitting `MIN_LR = 2.5e-6` e `patience=10`.
3. **Risoluzione & Batch**: $256 \times 256$, batch size 32.
4. **Valutazione Zero-Shot**: Test set indipendente FLAME3 (738 frame: 622 incendi, 116 non incendi).

---

## 1. Risultati Globali Fused RGBT (Test FLAME3)

| Backbone | Parametri (FP16) | GFLOPs | Test Loss | Accuracy | Bal. Acc | F1-Score | Precision | Recall | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** *(Migliore Assoluto)* | 22.4M (~45 MB) | 3.62 | 0.1377 | **96.48%** | **96.16%** | **97.88%** | 99.17% | **96.62%** | **21** | 5 |
| **RegNetY-008** *(Runner-up Efficienza)* | 11.0M (~22 MB) | 1.66 | **0.1156** | 94.72% | **96.51%** | 96.77% | **99.83%** | 93.89% | **38** | **1** |
| **RegNetY-004** *(Ottimale Edge/Pi)* | **7.8M (~16 MB)** | 0.80 | 0.1470 | 93.22% | 95.28% | 95.83% | 99.65% | 92.28% | **48** | 2 |
| **EfficientNet-B0** | 8.0M (~16 MB) | **0.78** | 0.1789 | 91.73% | 92.64% | 94.90% | 98.78% | 91.32% | 54 | 7 |
| **ResNet-50** | 47.0M (~94 MB) | 8.18 | 0.1943 | 92.14% | 94.99% | 95.12% | 99.82% | 90.84% | 57 | **1** |
| **MobileNetV3-Large-100** | 8.4M (~17 MB) | **0.44** | 0.2324 | 89.02% | 93.14% | 93.05% | 99.82% | 87.14% | 80 | **1** |

---

## 2. Analisi Dettagliata per Ramo Unimodale (RGB vs Termico)

La valutazione valuta anche il comportamento in isolamento dei singoli rami sul test FLAME3, passando il vettore azzerato sul ramo opposto:

| Backbone | RGB Loss | RGB Acc | RGB FN / FP | TH Loss | TH Acc | TH FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | **0.2838** | **87.94%** | **86 / 3** | 0.2212 | **96.48%** | **17 / 9** |
| **RegNetY-008** | 0.4739 | 87.67% | 91 / 0 | **0.1841** | 93.77% | 21 / 25 |
| **RegNetY-004** | 0.3445 | 90.65% | 69 / 0 | 0.2485 | 90.51% | 50 / 20 |
| **EfficientNet-B0** | 0.4760 | 86.99% | 93 / 3 | 0.2052 | 94.04% | 24 / 20 |
| **ResNet-50** | 0.5132 | 83.33% | 122 / 1 | 0.2040 | 95.53% | 27 / 6 |
| **MobileNetV3-Large** | 0.5777 | 81.57% | 136 / 0 | 0.1675 | 93.36% | 32 / 17 |

---

## 3. Evidenze Chiave e Confronto col Vecchio Setup a Due Classificatori

### 1. ResNet-18 si conferma il miglior modello in assoluto
- Con soli **21 Falsi Negativi** e **5 Falsi Positivi** (Acc 96.48%, F1 97.88%), ResNet-18 distanzia tutte le altre architetture.
- La combinazione tra convoluzioni residue semplici e la somma normalizzata permette ad entrambi i rami (RGB e TH) di generalizzare efficacemente senza che uno soffochi l'altro.

### 2. RegNetY-004: netto miglioramento rispetto al vecchio setup
- Con il vecchio modello a doppio classificatore (`DualBranchRGBTModel`), `regnety_004` produceva **59 FN**.
- Con `SingleClassifierModel` e `MIN_LR`, i falsi negativi calano a **48 FN** (-11 errori) con soli 2 FP.
- Con soli **0.80 GFLOPs** e **7.8M parametri**, è **4.5 volte più leggero di ResNet-18** pur mantenendo un'accuratezza del 93.22%.

### 3. RegNetY-008: il miglior compromesso qualità/velocità
- Raggiunge **38 FN** e **1 solo FP** (Acc 94.72%, Precision 99.83%).
- A **1.66 GFLOPs**, è più del doppio più veloce di ResNet-18 e richiede solo 22 MB di memoria in FP16.

### 4. EfficientNet-B0 e MobileNetV3-Large soffrono sul ramo RGB
- MobileNetV3 ottiene ottime prestazioni sul termico (32 FN), ma fatica considerevolmente sull'RGB (136 FN), trascinando il modello fuso a 80 FN.
- Le convoluzioni depthwise non lineari di MobileNetV3 sembrano avere difficoltà a catturare le texture del fumo/fuoco ad alta varianza di FLAME3 rispetto alle strutture residuali pure di ResNet e RegNet.

### 5. ResNet-50: overfitting strutturale e sovraccapacità
- Con 47M parametri e 8.18 GFLOPs, ResNet-50 mostra ancora una volta rendimenti decrescenti su dataset di questa dimensione, fermandosi a 57 FN (peggio sia di ResNet-18 sia delle due RegNet).

---

## 4. Analisi delle Cartelle Aggiornate

Tutti i risultati, modelli, pesi ottimali e grafici sono stati sincronizzati nelle rispettive cartelle in `Results/`:

| Modello | Directory Risultati | File Checkpoint |
| :--- | :--- | :--- |
| **ResNet-18** | [Results/SingleClf_SumNorm_ResNet18_CART/](file:///home/giacomo/Code/FireDet/Results/SingleClf_SumNorm_ResNet18_CART/) | `best_model.pth` (Epoch 13) |
| **RegNetY-008** | [Results/DualBranch_RegNetY008_CART/](file:///home/giacomo/Code/FireDet/Results/DualBranch_RegNetY008_CART/) | `best_model.pth` (Epoch 15) |
| **RegNetY-004** | [Results/DualBranch_RegNetY004_CART/](file:///home/giacomo/Code/FireDet/Results/DualBranch_RegNetY004_CART/) | `best_model.pth` (Epoch 15) |
| **EfficientNet-B0** | [Results/DualBranch_EfficientNetB0_CART/](file:///home/giacomo/Code/FireDet/Results/DualBranch_EfficientNetB0_CART/) | `best_model.pth` (Epoch 14) |
| **ResNet-50** | [Results/DualBranch_ResNet50_CART/](file:///home/giacomo/Code/FireDet/Results/DualBranch_ResNet50_CART/) | `best_model.pth` (Epoch 19) |
| **MobileNetV3-Large** | [Results/DualBranch_MobileNetV3L_CART/](file:///home/giacomo/Code/FireDet/Results/DualBranch_MobileNetV3L_CART/) | `best_model.pth` (Epoch 15) |

---

## 5. Raccomandazioni per il Deploy su Raspberry Pi 3B+

In ottica di target embedded (Raspberry Pi 3B+):
1. **Se l'obiettivo prioritario è la massima accuratezza e minimizzazione dei falsi allarmi**:
   - **`ResNet-18`** resta la scelta consigliata (21 FN, 5 FP).
2. **Se l'obiettivo è massimizzare gli FPS e ridurre l'impegno termico/CPU su Raspberry Pi**:
   - **`RegNetY-004`** (0.80 GFLOPs, 48 FN, 2 FP) o **`RegNetY-008`** (1.66 GFLOPs, 38 FN, 1 FP) offrono il trade-off ideale tra latenza e robustezza di rilevamento.
