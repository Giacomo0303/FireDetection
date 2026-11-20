# Audit Completo delle Immagini Termiche su Tutti i Dataset in Uso

> [!CAUTION]
> **Esito principale dell'audit (`15.546` immagini termiche uniche analizzate):** il preprocessing attuale ha risolto **solo `FLAME2 Fire` (dal frame ~17380 in poi)**, ma ha **introdotto una corruzione grave su tutto `FLAME2 No Fire` (`1.027` frame)** e ha lasciato scoperti **due difetti strutturali su `RGBT-3M` (`35.2%` dei frame)** e **due difetti su `FireMan-UAV-RGBT`** (Red-Tint + OSD fisso). Complessivamente oggi **oltre il `32%` dei frame termici di training/valutazione** arriva alla rete con polarità invertita, nuclei di fiamma bucati o maschere corrotte.

---

## 1. Quadro Riassuntivo Globale

| Dataset | Frame unici in uso | Palette originale su disco | Stato attuale in input al modello | Quota compromessa | Gravità |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`FLAME2`** | `2.073` (`1.027` NoFire, `1.046` Fire) | **Mista**: Ironbow (`1..17360`) + Rainbow (`17380..53451`) | `rainbow_thermal_to_whitehot_uint8` applicato a **tutti** i frame | **`1.113 / 2.073` (`53.7%`)** — tutti i `1.027` NoFire + `~86` Fire corrotti in maschera binaria bruciata | 🔴 **Critica** |
| **`RGBT-3M`** | `11.220` (`8` video) | Già grayscale (`R==G==B`) salvata dagli autori | Nessun preprocessing (`Image.open().convert("L")`) | **`2.116` (`18.9%`) Black-Hot** + **`1.836` (`16.4%`) Dark-Core** = **`35.2%`** | 🔴 **Critica** |
| **`FireMan-UAV-RGBT`** | `1.011` (`14` video) | Mista: `58%` Ironbow, `~13%` Gray+Red-Tint, `~29%` WhiteHot | Nessun preprocessing (`.convert("L")`) | **`131` (`13.0%`) Red-Tint** (fiamme rosse → grigio scuro) + **OSD bianco fisso** su `7/14` video | 🟠 **Alta** |
| **`FLAME3`** *(Test Zero-Shot)* | `738` (`622` Fire, `116` NoFire) | `99.7%` Ironbow (`Raw JPG`) + `Celsius TIFF` | `.convert("L")` su `Raw JPG` | **0% inversioni** (`corr = 0.994` con °C), ma **Auto-Gain (AGC)** fa apparire `No Fire` `2.3×` più luminoso di `Fire` | 🟡 **Strutturale (AGC)** |
| **`CART`** (`labeled_rgbt_pairs`) | `504` (tutti NoFire) | Grayscale `thermal8` White-Hot | `.convert("L")` | **`0 / 504` (`0.0%`)** — 100% pulito | 🟢 **Pulito** |

---

## 2. Evidenze Visive

![Audit Termico 1/2: FLAME2, FLAME3, FireMan, CART](images/thermal_audit_datasets.png)

![Audit Termico 2/2: Anomalie dentro RGBT-3M](images/thermal_audit_rgbt3m.png)

---

## 3. Analisi Dettagliata Dataset per Dataset

### 3.1 `FLAME2` — Bug critico nel nostro preprocessing attuale (`53.7%` corrotto)

Analizzando tutti i `2.073` frame originali di `FLAME2` ([prepare_datasets_cart.py](file:///home/giacomo/Code/FireDet/src/prepare_datasets_cart.py#L12-L92)), è emerso che **FLAME2 cambia palette a metà video**:

* **Frame `1..17360`** (**tutti i `1.027 / 1.027` frame `No Fire`** + i primi **`~86` frame `Fire`**): la palette originale è **Ironbow** (nero/viola → arancione → giallo), con `0` pixel verde/ciano e `0` sfondo rosso-scuro.
* **Frame `17380..53451`** (`~960 / 1.046` frame `Fire`): la palette commuta su **Rainbow** (sfondo rosso-scuro → viola → blu → ciano → verde → giallo → arancio).

Quando `rainbow_thermal_to_whitehot_uint8` viene applicato ciecamente ai frame **Ironbow** (`No Fire`, vedi **Riga 2** della Figura 1):
1. I pixel arancio/giallo del terreno caldo a temperatura ambiente finiscono mappati a **`255` bianco puro** (`sat_high > 250 = 12.53%` su `No Fire`, contro appena **`1.10%`** su `Fire`!).
2. I pixel rossi con `h < 0.045, G < 0.18` vengono srotolati sul lato freddo e **collassano a `0` nero puro**, creando buchi neri binari in mezzo a chiazze bianche bruciate.
3. Intanto il semplice `.convert("L")` su `FLAME2 No Fire` (Colonna 3, Riga 2) era **già perfettamente liscio e monotono**!

| Subset `FLAME2` | Media Orig `.convert("L")` | **Media Attuale `WhiteHot`** | **Pixel saturati `>250` (`WhiteHot`)** |
| :--- | :---: | :---: | :---: |
| **`No Fire` (`N=1.027`)** | `94.3` (`p50=93.0`) | **`125.1`** *(corrotto!)* | **`12.53%`** *(vs `0.00%` orig!)* |
| **`Fire` (`N=1.046`)** | `60.8` (`p50=53.5`) | **`37.6`** *(corretto dopo ~17380)* | `1.10%` |

> [!WARNING]
> **Effetto sul training:** la rete ha visto immagini `No Fire` di `FLAME2` pieni di enormi macchie bianco puro `255` (`mean = 125.1`) e immagini `Fire` molto più scure (`mean = 37.6`), destabilizzando proprio il ramo termico e contribuendo all'aumento dei Falsi Positivi su `FLAME3` (`FP` passati da `23` a `41–51`).

---

### 3.2 `RGBT-3M` — Due difetti distinti su `3.952 / 11.220` frame (`35.2%`)

Su `RGBT-3M` non era stato applicato alcun preprocessing perché i file in `Data/RGBT-3M/thermal/` sono **già in scala di grigi su disco** (`max_rgb_diff = 0.0`). L'audit su tutti gli `11.220` frame rivela una divisione netta tra **4 video puliti** e **4 video corrotti**:

| Video | Frame totali (`Fire`) | `p50` range | **Black-Hot** (`p50 > 135`) | **Dark-Core** (`p50 <= 135`, `box < ring - 5`) | `box < ring` sui Fire | OSD fisso in alto a sx |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `video1` | `1.623` (`1.623`) | `44..82` | `0` (`0.0%`) | `0` (`0.0%`) | `0.0%` | ⚠️ `1.513 px` |
| `video8` | `387` (`387`) | `11..41` | `0` (`0.0%`) | `0` (`0.0%`) | `0.0%` | `0 px` |
| `video9` | `760` (`760`) | `12..122` | `0` (`0.0%`) | `0` (`0.0%`) | `0.0%` | `0 px` |
| `video10` | `802` (`802`) | `47..81` | `0` (`0.0%`) | `0` (`0.0%`) | `0.0%` | ⚠️ `1.576 px` |
| **`video2`** | `908` (`759`) | `95..218` | **`92` (`10.1%`)** | **`610` (`67.2%`)** | **`90.1%`** | `0 px` |
| **`video3`** | `2.752` (`1.555`) | `42..224` | **`1.171` (`42.6%`)** | **`1.065` (`38.7%`)** | **`83.8%`** | `0 px` |
| **`video4`** | `2.334` (`1.579`) | `27..222` | **`715` (`30.6%`)** | **`154` (`6.6%`)** | **`25.5%`** | `0 px`* |
| **`video5`** | `1.654` (`1.226`) | `35..226` | **`138` (`8.3%`)** | **`7` (`0.4%`)** | **`7.6%`** | `0 px` |

*\*I pixel bianchi in alto a sinistra di `video4` erano solo lo sfondo bianco dei primi frame Black-Hot, non testo OSD.*

#### I due fenomeni visibili nella Figura 2:
1. **Fenomeno A — Segmenti Black-Hot (`2.116` frame = `18.9%`):**
   * Intervalli principali: `video2` `[198..251]`; `video3` `[151..252]`, `[342..1211]`, `[2524..3350]`, `[3460..3484]`; `video4` `[0..1402]`, `[1880..1946]`; `video5` `[1481..1593]`.
   * Lo sfondo (foresta/cielo) è chiarissimo (`p50 = 150..224`) e il fuoco è scuro (`53..130`).
   * **Come si vede in Colonna 4 della Figura 2** (`video3_frame_01011`, `video4_frame_01052`), applicare **`255 - img`** ripristina **istantaneamente e perfettamente** la modalità White-Hot!
2. **Fenomeno B — Artefatto "Dark-Core / Anello Bianco" (`1.836` frame = `16.4%`, dominante in `video2` e `video3`):**
   * Visibile nello **Zoom (Colonna 3)** delle Righe 1, 2 e 4 della Figura 2 (`video2_frame_00240`, `video2_frame_00473`, `video3_frame_01560`).
   * Anche quando lo sfondo è già White-Hot (`video3_frame_01560`, `p50 = 47`), **il nucleo interno del fuoco è una macchia grigio-scura/marmorizzata (`min = 51..65`, `mean = 93..148`) circondata da un anello bianco luminoso (`220..234`)**.
   * **Causa fisica:** la termocamera DJI Zenmuse H20T registrava con una palette ad alta temperatura / isoterma (dove il nucleo oltre soglia vira al rosso/viola saturo) e **gli autori di `RGBT-3M` hanno convertito il video in scala di grigi a monte** prima del rilascio: nella formula di luminanza `0.299 R + 0.587 G + 0.114 B`, il rosso/viola saturo crolla a `54–76` creando un "cratere scuro" esattamente al centro della fiamma!
   * **Attenzione:** su questi frame (`p50 <= 135`), fare `255 - img` **peggiorerebbe** l'immagine rendendo bianco tutto il bosco (vedi Riga 4 Colonna 4 della Figura 2).

> [!IMPORTANT]
> Questo spiega anche i risultati dello split a video appena finito: i due video **100% White-Hot puliti mai visti** (`video10` e `video9`) hanno fatto **`97.9% AP@0.50`** e **`84.2% AP@0.25`**, mentre **`video2`** (che ha **`90.1%` di frame Fire con Dark-Core** e `10.1%` Black-Hot) è crollato al `23.9%`, e **`video4`** (`30.6%` Black-Hot + GT incompleta) all'`1.9%`.

---

### 3.3 `FireMan-UAV-RGBT` — Red-Tint su Grayscale + OSD DJI fisso

Su `1.011` frame multimodali utilizzati (`14` video), `FireMan` mescola **3 palette diverse**:

| Gruppo video `FireMan` | Video | N frame | Problema riscontrato |
| :--- | :--- | :---: | :--- |
| **Grayscale + Red-Tint (DJI Isotherm)** | `dji_video_008` (train Fire), `dji_video_002` (test→train Fire) | `283` (`131` con red-tint attivo) | **Riga 4 Col. 3–4 (Fig. 1):** sfondo grigio White-Hot, ma le fiamme sono colorate di **rosso/arancio saturo**. Con `.convert("L")` il rosso `[255,0,0]` cade a grigio scuro `~76`, **bucando il fronte di fiamma**. Qui abbiamo ancora i file RGB originali su disco, quindi è **recuperabile al 100%**! |
| **Ironbow / Inferno** | `dji_video_001, 005, 007, 010, 011, 012, 013, 014` | `585` | `.convert("L")` è sostanzialmente monotono (Riga 4 Col. 1–2 e Riga 5 Fig. 1). Nota: `dji_video_014` (`No Fire`) ha chiome scaldate dal sole a `p99 = 228` (ottimo hard negative reale). |
| **White-Hot puro** | `dji_video_003, 004, 006, 009` | `138` | Già pulito in scala di grigi. |
| **OSD DJI bianco fisso (`>220`)** | `dji_video_002, 003, 005, 006, 007, 008, 009` (`7/14` video!) | `~550` | Scritta `DJI Matrice 300 RTK + timestamp + GPS` (`1.094–1.312 px` bianchi fissi nell'angolo in alto a sinistra `[:90, :260]`). Con `global_pool="max"` può introdurre picchi spuri. |

---

### 3.4 `FLAME3` (Test Zero-Shot) — Palette monotona, ma Auto-Gain (AGC) estremo

Su tutti i `738` frame (`622 Fire` + `116 No Fire`), abbiamo confrontato `.convert("L")` di `Raw JPG` con le temperature fisiche reali in `Celsius TIFF`:
* **Zero inversioni e zero errori di palette:** la correlazione Pearson tra `.convert("L")` e `Celsius TIFF` è **`0.985–0.998` (mediana `0.994`)** su `Fire` e **`0.980–0.998` (mediana `0.995`)** su `No Fire`.
* **Il vero ostacolo fisico è l'AGC (Automatic Gain Control)** — visibile in **Riga 3 della Figura 1**:
  * **`Fire` (`C_max` mediana `514°C`, range `108–609°C`)**: la presenza del picco a `500°C` comprime tutta la dinamica verso il nero → **`lum_p50 = 10.0`**, **`lum_p99 = 58.0`**, **`lum@hot1% = 80.5`**.
  * **`No Fire` (`C_max` mediana `24.5°C`, range `7.4–47.2°C`)**: senza fuoco la camera allarga `15..35°C` su tutto il range 8-bit → **`lum_p50 = 131.5`**, **`lum_p99 = 180.0`**, **`lum@hot1% = 186.3`**.
* **Implicazione:** su un test set Zero-Shot reale (senza usare i TIFF radiometrici, che farebbero data leakage rispetto a camere termiche standard 8-bit), il modello **non deve giudicare il fuoco dalla luminosità media alta**, ma dal **contrasto locale / picchi compatti rispetto allo sfondo**. È per questo che corrompere `FLAME2 No Fire` (rendendolo pieno di bianco) e usare `global_pool="max"` aveva mandato in crisi il ramo termico su `FLAME3`.

---

### 3.5 `CART` (`labeled_rgbt_pairs/thermal8`) — Pulito al 100%

Tutti i `504` frame (`180` canyon, `165` forest, `159` lake/water) sono in scala di grigi White-Hot coerente (`0` canali colorati, `0` OSD, acqua fredda scura, rocce/sponde calde più chiare, `std` naturale `27–46`). **Nessun intervento necessario.**

---

## 4. Piano di Risoluzione Proposto (in ordine di impatto)

Ogni intervento è **offline, deterministico, salvabile in cache su disco** (senza rallentare il training) e rispetta la correttezza scientifica sul test set Zero-Shot (`FLAME3` resta intatto).

### Intervento 1 — Riparare `FLAME2` (`53.7%` del dataset recuperato subito) 🔴
In [prepare_datasets_cart.py](file:///home/giacomo/Code/FireDet/src/prepare_datasets_cart.py#L12-L65), distinguere automaticamente per singolo frame **Rainbow vs Ironbow** prima della conversione:
* Regola oggettiva verificata su tutti i `2.073` frame (`100%` di separazione): un frame di `FLAME2` è **Rainbow** se e solo se ha pixel verde/ciano (`(G > R + 15) & (G > 80)` > `0.1%`) **oppure** sfondo rosso-scuro (`(70 < R < 170) & (G < 25) & (B < 25)` > `15%`), corrispondente ai frame `>= 17380`.
* **Se Ironbow (`1.027` No Fire + `~86` Fire):** salvare direttamente `.convert("L")` (liscio, monotono, zero saturazioni binarie).
* **Se Rainbow (`~960` Fire):** applicare `rainbow_thermal_to_whitehot_uint8`.
* *Richiede di rigenerare la cache `Data/FLAME2/254p Thermal Images WhiteHot/`.*

### Intervento 2 — Correggere i `2.116` frame Black-Hot di `RGBT-3M` (`18.9%` del dataset) 🔴
Creare una cache offline `Data/RGBT-3M/thermal_whitehot/` (lasciando intatti gli originali!) che inverte (`255 - img`) i segmenti Black-Hot:
* **Regola pulita senza guardare le label (zero leakage sul test!):** la polarità Black-Hot in `RGBT-3M` è riconoscibile direttamente dalla **mediana dello sfondo valido** (`valid = lum[lum > 2]` per escludere i bordi neri di warping): tutti i `3.572` frame dei 4 video White-Hot puri (`video1, 8, 9, 10`) hanno **`p50 <= 122`** (massimo assoluto `122`, tipico `25–80`), mentre i segmenti Black-Hot hanno **`p50 > 135`** (tipico `155–224`).
* Applicando `255 - img` quando `p50(valid) > 135` (o con isteresi/smoothing temporale lungo il video per evitare salti sui frame di transizione):
  * Recupera al **100%** `video3` (`1.171` frame), `video4` (`715` frame), `video5` (`138` frame) e `video2` (`92` frame), usando una regola **100% unsupervised** applicabile identicamente a train, val e test.

### Intervento 3 — Recuperare il Red-Tint di `FireMan` + Mascherare gli OSD fissi 🟠
1. **Red-Tint (`dji_video_002` e `dji_video_008`, `131` frame):** creare cache `thermal_whitehot` dove per ogni pixel fortemente rosso/caldo su sfondo grigio (`(R - G > 35) & (R - B > 35)` oppure `R > 160` e saturazione rossa/arancio), invece del `.convert("L")` che lo scurisce a `~76`, si usa `max(L, R)` (oppure rimappatura diretta a `[220..255]` proporzionale a `R`). Così il fronte di fiamma torna bianco caldo pieno senza alterare i frame Ironbow o White-Hot.
2. **Mascheratura OSD DJI (opzionale ma molto pulita):** nei video noti con testo OSD bianco fisso (`FireMan` `dji_video_002, 003, 005, 006, 007, 008, 009` e `RGBT-3M` `video1, video10`), sostituire il rettangolo del testo in alto a sinistra (`y < 75, x < 240`, verificando prima che non contenga mai bbox GT in `RGBT-3M`) con la mediana locale dello sfondo, eliminando i `~1.200–1.500` pixel a `255` fissi.

### Intervento 4 — Come gestire il "Dark-Core / Anello Bianco" di `RGBT-3M` (`video2` e `video3`, `1.836` frame) 🟠
Poiché in questi frame gli autori di `RGBT-3M` hanno già distrutto i canali RGB prima di pubblicare il dataset, l'informazione cromatica del nucleo non esiste più su disco. Ci sono **2 opzioni complementari**:
1. **Riempimento morfologico (Hole-Filling su regioni racchiuse da anello caldo):** testare offline su un campione di `video2`/`video3` un filtro morfologico (`binary_fill_holes` sulle componenti connesse di pixel sopra `p95` / soglia adattiva locale, sostituendo i pixel interni più scuri del bordo con il massimo locale del bordo). Se i plot visivi confermano che riempie il cratere scuro dentro la fiamma senza creare falsi positivi sui boschi, lo includiamo nella cache `thermal_whitehot` di `RGBT-3M`.
2. **Consapevolezza nella valutazione:** comunque sia, `video2` (`90.1%` dark-core) e `video4` (GT incompleta) vanno sempre riportati **separatamente** dai video annotati e ripresi in modo pulito (`video10`, `video9`) quando si valuta la vera capacità del modello.

### Intervento 5 — Normalizzazione / Pooling contro l'AGC (per `FLAME3` e generalizzazione) 🟡
* Ripristinare **`global_pool="avg"`** sul ramo di classificazione (lasciando la `FPN 80×80` per la detection), oppure aggiungere un canale/normalizzazione robusta al contrasto locale, perché con `FLAME2 No Fire` finalmente pulito + `avg` pool si evitano i falsi allarmi scatenati dall'AGC di `FLAME3 No Fire` (`p50 = 131.5`).

---

---

## 5. Verifica Post-Intervento (Re-Audit Completo su `15.546` Immagini Uniche)

Gli **Interventi 1, 2, 3 e 4** sono stati implementati nel modulo [src/thermal_preprocess.py](file:///home/giacomo/Code/FireDet/src/thermal_preprocess.py) e integrati in [src/prepare_datasets_cart.py](file:///home/giacomo/Code/FireDet/src/prepare_datasets_cart.py) e [src/prepare_datasets_det.py](file:///home/giacomo/Code/FireDet/src/prepare_datasets_det.py). Tutte le cache WhiteHot (`FLAME2`, `FireMan`, `RGBT-3M`) e tutti i 7 CSV in `Data/` sono stati rigenerati (`0` file mancanti su tutti i CSV, smoke test su `FireMultiTaskDataset` superato su tutti e 4 gli split).

### 5.1 Confronto Prima vs Dopo sul Re-Audit Completo

| Dataset / Metrica | **Prima del Fix** | **Dopo il Fix (`src/thermal_preprocess.py`)** | Esito |
| :--- | :---: | :---: | :---: |
| **`FLAME2 No Fire`** (`N=1.027`) — pixel saturati `>250` | `12.53%` (`mean = 125.1`, binaria) | **`0.00%`** (`mean = 94.4`, Ironbow `L` pulito) | ✅ Risolto al 100% |
| **`FLAME2 Fire`** (`N=1.046`) — Rainbow + Early Ironbow | `~86` frame Ironbow corrotti | **`0` frame corrotti** (`mean = 36.9`, `p99 = 247.0`) | ✅ Risolto al 100% |
| **`FireMan`** (`N=1.011`, 14 video) — `colored(>5)` / OSD bianco | `586` colorati, **`1.062–1.263 px` OSD** su `7/14` video | **`0` colorati, `0 px` OSD su tutti i `14/14` video**, Red-Tint `v008` recuperato (`p99: 194 -> 206.5`), `v003` NoFire intatto | ✅ Risolto al 100% |
| **`RGBT-3M video1, 8, 9, 10`** (`N=3.572`) — polarità / OSD / bordi | `0%` Black-Hot, **`1.511–1.607 px` OSD** (`v1, v10`) | **`0%` Black-Hot, `0 px` OSD, `0` bordi bianchi, `0.0%` `box<ring`** | ✅ Pulito al 100% |
| **`RGBT-3M video3`** (`N=2.752`) — Black-Hot / `box<ring` / `box_mean` | `42.6%` (`p50>135`) / `83.8%` / `147.8` | **`1.1%` (`29`) / `24.4%` (`379`) / `181.4`** | ✅ Abbattuto drasticamente |
| **`RGBT-3M video4`** (`N=2.334`) — Black-Hot / `box<bg` / `box<ring` | `30.6%` (`715`) / `10.7%` / `25.5%` | **`0.0%` (`0`) / `8.2%` / `16.9%`** (`white_border=0`) | ✅ Black-Hot azzerato |
| **`RGBT-3M video5`** (`N=1.654`) — Black-Hot / `box<bg` / `box<ring` | `8.3%` (`138`) / `6.9%` / `7.6%` | **`0.4%` (`7`) / `0.7%` (`8`) / `0.7%` (`9`)** (`box_mean: 147.6 -> 160.2`) | ✅ Quasi azzerato |
| **`RGBT-3M video2`** (`N=908`) — `box<bg` / `box<ring` / `box_mean` | `52.7%` (`400`) / `90.1%` (`684`) / `114.7` | **`11.3%` (`86`) / `42.2%` (`320`) / `141.2`** | ✅ Fortemente migliorato* |
| **`CART`** (`N=504`) & **`FLAME3`** (`N=738`, Test Zero-Shot) | Già coerenti (`CART` WhiteHot, `FLAME3` `r=0.994`) | **Intatti** (`0` modifiche al test set Zero-Shot) | ✅ Confermato |

*\*Nota su `video2` e sul residuo `box<ring` (`24.4%` in `video3`, `42.2%` in `video2`, `16.9%` in `video4`): sono i casi in cui l'anello caldo attorno al cratere scuro (generato a monte dagli autori di `RGBT-3M` convertendo in grigio una palette isoterma) è parzialmente aperto o supera `1.800 px`, oppure micro-focolai coperti dal fumo denso di `video4`. Il filtro stretto evita di creare falsi spot bianchi su bosco e nuvole nei frame `smoke-only`.*

### 5.2 Verifiche Visive Post-Fix (Prima vs Dopo)

![Verifica Visiva Post-Fix 1/2: FLAME2 & FireMan](images/thermal_fix_verify_datasets.png)

![Verifica Visiva Post-Fix 2/2: RGBT-3M](images/thermal_fix_verify_rgbt3m.png)

