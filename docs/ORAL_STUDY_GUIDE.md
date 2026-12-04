# Guida Completa allo Studio per l'Esame Orale — Team `TheRegressors` (`AN2DL [2026-2027]`)

> **Documento Interno di Studio (DA NON INCLUDERE nello `.zip` della consegna finale!)**
>
> Questa guida spiega **in linguaggio semplice, chiaro e completo** tutto il lavoro svolto dalla prima ispezione dei dati fino al record storico di **`0.8865` Public LB (`#2 / 167` team, a soli `-0.0035` dal `#1`!)**: il quadro generale, il collegamento con le lezioni di teoria, come funzionano i modelli pre-trained, la struttura e il confronto tra le architetture testate, come leggere i grafici all'orale, e **51 domande tipiche con risposta pronta**.
> - **Regola d'oro del Logbook (`25/11`)**: *"At the exam they ask 'why?', and the machine isn't in the room... If we can't say why every line is there, it isn't our treasure."*

---

## 1. Vista dall'Alto: La Storia del Progetto in 5 Minuti

Se all'orale vi chiedono *"Raccontatemi cosa avete fatto dall'inizio alla fine"*, la nostra storia segue **4 fasi logiche** dove **ogni decisione nasce da una misura sui dati**, mai a caso:

1. **Capire i dati prima di addestrare (`01` + `02`, Analisi Forense)**:
   - Abbiamo `4.328` immagini di training (`256×256` RGB) e `14.736` immagini di test (**3,4× più grandi!**) divise in **10 classi morfologiche di galassie**.
   - Scoperta chiave: il training set è sporco e diverso dal test! Contiene **`332` immagini "aliene"** con etichette casuali (assenti nel test), **`1` immagine vuota**, **`190` gruppi di quasi-duplicati** (`3` coppie con etichette opposte), una trappola sul rumore (`99.7%` delle immagini molto rumorose sta solo nelle classi `{2,3,5,6}`), e nel test **`~25.6%–40.6%` di immagini con colori virati / canali scambiati** e **`48×` più immagini sfocate**.
2. **Costruire una bussola onesta (`03_E01` + `04_E02`, Validazione + Pulizia)**:
   - Congeliamo `splits/folds.csv` con **`StratifiedGroupKFold` a 5 fold**: nessun duplicato condiviso tra train e validation (zero *data leakage*) e tutte e 10 le classi bilanciate, compresa la rara Classe 4 (`56` esempi puliti).
   - Rimuoviamo gli alieni e i conflitti (`3.989` righe pulite). Verifichiamo che sottopesare i duplicati peggiora la metrica (`E02b`), quindi teniamo pesi uniformi (`E02a`: `0.8301` LB).
3. **Battere lo shift colore/sfocatura + Combinare architetture `Base` (`E03` → `E10`)**:
   - Introduciamo `domain_shift_v2/v3/v4` (rotazioni continue con bordo riflesso `BORDER_REFLECT_101` per non creare angoli neri finti, inversioni di canali RGB/GRB/BRG, sfocatura fisica downscale-upscale, rumore uniforme su tutte le classi) + **`ModelEMA`** + **Test-Time Augmentation $D_4$ (TTA)**. La Public LB fa un balzo enorme: da `0.8301` a **`0.8619` (`+0.0318`)**!
   - Con **`E04`** (Grad-CAM) dimostriamo *visivamente* che la rete non guarda più il colore o lo sfondo (*effetto Clever Hans*), ma i nuclei e le barre delle galassie.
   - Addestriamo **4 famiglie `Base` diverse** (`ConvNeXtV2`, `CAFormer`, `SwinV2`, `EVA-02`) che insieme arrivano a **`0.8713`**, poi **`0.8720`** con *Sharpness Gating + Bayes Prior Shift* (`E09b`), fino a **`0.8721`** con la TTA Multi-Scala (`E10`, full frame + crop centrati `224/200`).
4. **Il Salto di Qualità: Student `Large` Semi-Supervised a 4 Famiglie (`E11a` → `E11d`)**:
   - Portiamo l'apprendimento su **4 architetture `Large` completamente diverse** (`200M–304M` parametri), distillando con **Soft Pseudo-Labeling (Noisy Student)** su tutte le `14.731` immagini valide del test + `2-Stage Fine-Tuning & LLRD`:
     - **`E11a` (`ConvNeXt-Large CLIP @256`)** → **`0.8757` LB** (`#5/142`)
     - **`E11b` (`EVA-02-Large MIM-38M @280`)** → **`0.8769` LB** (`#4/149`)
     - **`E11c` (`DINOv2-Large reg4 @252`)** → **`0.8785` LB** (`#3 / 154` su Kaggle, `Oracle = 93.04%`!)
     - **`E11d` (`SwinV2-Large @256`)** → `0.8689` solo / **`0.8775` LB** (`E11d_s7`, `+0.0006` su `E11b_s6` grazie all'ortogonalità sui canali `GRB`!)
     - **`E12a` (`Super-Ensemble 4-Large GRB+PerClass`)** → **`0.8789` LB** (nuovo record team, `#3 / 154`! Anche il blend statico puro tocca **`0.8787`** battendo l'8-modelli `0.8786`!).
     - **`E12b` (`ConvNeXtV2-Large FCMAE @288` Gen-4)** → **`0.8730` LB** solo (`#3` singolo assoluto, girato su **A100 40 GB** `bs=32×2`) e `0.8785` in 5-Large, confermando la legge `NormNLL` e l'importanza di corpus web-scale diversi.
     - **`E12c` (`SigLIP 2 SO400M @256`, `WebLI-10B`)** → 6ª famiglia & 5º corpus completamente disgiunto (`MAP` Attention Pooling), eseguita con **`Auto-GPU Engine v5`** adattivo su T4/L4/A100/H100!

---

## 2. Analisi Dati e Forensics (`01` + `02`): Le 5 Scoperte Chiave

Prima di scrivere una sola riga di training, abbiamo ispezionato **tutte le `19.064` immagini**: `0` file corrotti, tutte `256×256×3` RGB PNG.

| Scoperta Forense | Che cosa succede nei dati? | Perché è pericolosa? | Come l'abbiamo risolta |
| :--- | :--- | :--- | :--- |
| **1. `332` Alieni nel Train** | Immagini visivamente estranee al test (`sim_to_test <= 0.577` contro `>= 0.814` delle vere galassie). Distribuiti su tutte le classi (colpiscono il **32.5%** della rara Classe 4!). | Hanno etichette **100% casuali** (`~9.3–9.9%` accuracy = tiro a indovinare!). Sporcano i gradienti in train e falsano la validazione. | Esclusi dal training (`E02+`) e da `Clean-Val` (`3.995` immagini buone). **0 alieni presenti nel test.** |
| **2. `1` Blank + `190` Gruppi Duplicati** | `train_03848` (e `2` test) sono riquadri grigio uniforme. Inoltre esistono `433` immagini in `190` cluster quasi identici (`cos >= 0.990`), di cui `3` coppie con etichetta contraddittoria (`6` righe). | Un normale split casuale dividerebbe le stesse galassie tra train e val (**data leakage** = CV finta troppo alta!). | Rimossi blank e `6` righe in conflitto (`3.989` righe pulite). Usato **`StratifiedGroupKFold`** su `dup_group_id`. |
| **3. Trappola Rumore `{2,3,5,6}`** | `734` immagini train (`17%`) hanno forte rumore *speckle* (`hotpixel_mean > 12`): **il `99.7%` (732/734) sta SOLO nelle classi `{2,3,5,6}`!** Nel test invece sono appena lo `0.13%`. | **Effetto Clever Hans (Lez. 9)**: la rete impara la scorciatoia *"tanto rumore = classe 2/3/5/6"* invece di guardare la forma della galassia! | Iniettiamo `RandomRGBNoise` in modo uniforme su **tutte e 10 le classi** + validiamo su **`Normal-Noise`** (`n=3.261`, il `99.87%` del test!). |
| **4. Shift Colore & Canali (`25.6% / 40.6%`)** | Nel test il magenta è **9× più frequente**, il verde/ciano cresce al `27.4%`, e gli ordini canali non-RGB (`RBG`, `BRG`, `GRB`, `GBR`, `BGR`) arrivano al **`40.6%`** (`8×` più rari in train!). | Senza augmentation colore, la rete crolla sui colori strani: la Classe 6 sparisce e finisce tutta classificata come Classe 0 (`Disturbed`). | `ColorJitter(hue=0.50)` + `RandomChannelPermutation` (con peso maggiore su `GRB/GBR/BGR`) + `RandomChannelGain`. |
| **5. Shift Sfocatura (`48×`) & Cielo Scuro** | Il `25%` del test ha nitidezza `laplacian_var < 398` contro lo `0.5%` del train normale (**48× più frequente!**), il `9.4%` è ultra-sfocato (`lap < 200`, risoluzione effettiva `~92.7 px` via 2D FFT) e l'`11.8%` ha cielo nerissimo (`bg_r < 28`, `0%` in train). | Le reti ad alta risoluzione (`CAFormer @384`) cercano dettagli fini che nelle immagini sfocate non esistono. | `RandomDownscaleBlur` fisico (`0.35–0.88× -> 256 px`), `RandomSkyPedestalGamma` (pedestal cielo scuro/chiaro) + validazione realistica **`ShiftedVal_v2`**. |

*(Nota ufficiale `AIRLab 762918`: gli organizzatori hanno confermato esplicitamente che l'etichetta si riferisce **sempre alla galassia al centro dell'immagine**, anche se ci sono compagne negli angoli → in `domain_shift_v5b` abbiamo ristretto le traslazioni a `translate=0.03` e centrato i crop `224/200`!)*

---

## 3. Validation, Test Set, Metriche e Difesa dallo Shake-Up

### Perché misuriamo 4 metriche insieme invece di 1 sola?
1. **Weighted F1 (`Clean OOF`, `3.995` campioni)**: è la metrica ufficiale della competizione $\sum_c \frac{n_c}{N} \text{F1}_c$. Essendo **pesata per classe**, errori sulle classi grandi (`2: Gnocchi`, `3: Ravioli`, `5/6: Fusilli`) pesano molto, ma anche le classi rare contano se sbagliate sistematicamente.
2. **Normal-Noise Clean (`n = 3.261`)**: esclude i `734` outlier con rumore estremo del train (che in test sono lo `0.13%`), replicando fedelmente la distribuzione reale del test (`99.87%`).
3. **ShiftedVal `v2` (`DeterministicShiftedTransform`)**: applica alla validation in modo deterministico (uguale per tutti i modelli!) `50%` sfocatura, `13%` permutazioni di canali, `13%` shift hue e `5%` rumore — è il nostro **"specchio del test difficile"** (`ADVICE 27/11`).
4. **NLL / Log-Loss su Normal-Noise (`NormNLL`)**: misura la **qualità delle probabilità** (non solo il vincitore `argmax`), penalizzando fortemente gli errori sicuri al `99%`. **Più bassa è la `NormNLL`, più l'ensemble sale su Kaggle** (`0.4425 -> 0.4187 -> 0.4026 -> 0.3721 -> 0.3586 -> 0.3557`!).

### Come evitiamo l'overfitting nella combinazione dei modelli (`Nested 5-Fold CV`)?
Se ottimizzassimo i pesi dell'ensemble e le temperature `T` su tutta la validazione OOF insieme, potremmo sovra-adattarci. Per questo usiamo la **Nested 5-Fold Cross-Validation (Lez. 3)**:
- Per ognuno dei 5 fold esterni `k`, prendiamo i **soli 4 fold interni (`!= k`)**, lì ottimizziamo la temperatura `T_m` di ogni modello e i pesi continui del blend (`BFGS` sulla NLL pesata per la distribuzione stimata del test), poi valutiamo le predizioni sul fold esterno `k` **mai visto** dall'ottimizzatore!
- **Difesa finale da Public (`40%`) vs Private (`60%`) LB**: su Kaggle selezioneremo 2 submission finali:
  1. Il nostro **miglior Super-Ensemble `E12`** (massima performance OOF + LB).
  2. Una **submission "assicurazione" puramente supervisionata (`E10` o blend conservativo)** o a regolarizzazione morbida, per garantire tenuta in caso di leggero *shake-up* tra Public e Private.

---

## 4. Modelli Pre-trained: Che Cosa Usiamo, Regole e Come Li Gestiamo

### Cosa sono e perché funzionano?
Una rete addestrata da zero su sole `3.989` immagini galattiche farebbe overfitting dopo poche epoche. Carichiamo invece reti già addestrate su milioni/miliardi di immagini generali (`ImageNet-22k/1k`, `LAION-2B`, `MIM-38M`, `LVD-142M`) tramite la libreria **`timm`** (`1.0.31`):
- I **primi strati** sanno già estrarre bordi, curvature, tessiture, simmetrie radiali e contrasti.
- Noi **sostituiamo solo la "testa" finale lineare (`1000 → 10` classi)** e poi adattiamo tutta la rete al dominio astronomico.

### Conformità 100% alle Regole Ufficiali (`AIRLab Official`, 29–30 Nov)
- **Permesso (`discussion/763281`)**: *qualsiasi architettura e peso pre-trained general-purpose* (`timm`, ImageNet, CLIP, DINOv2, EVA-02, SwinV2, ConvNeXt) **è esplicitamente autorizzato**, anche se non visto a lezione.
- **Vietato**: modelli pre-addestrati specificamente su telescopi/immagini spaziali (es. *AstroCLIP*, *GalaxyZoo weights*) e qualunque dataset esterno o etichettatura manuale → **ne usiamo zero (`0`)**.
- **Permesso (`discussion/762930`)**: **Pseudo-labeling sul test set** e utilizzo delle immagini di test non etichettate durante il training/TTA sono **ufficialmente consentiti** (*vanno spiegati chiaramente nel report finale!).

### Come li gestiamo tecnicamente in 5 passi precisi:
1. **Statistiche di normalizzazione esatte (`resolve_model_data_config`)**: ogni famiglia vuole i suoi `(mean, std)` (es. ImageNet `(0.485, 0.456, 0.406)` per ConvNeXt/SwinV2/DINOv2 vs CLIP `(0.481, 0.458, 0.408)` per `EVA-02` e `ConvNeXt CLIP`). Sbagliare questi numeri degrada subito il segnale d'ingresso!
2. **Risoluzione vicina ai `256 px` nativi (`ADVICE 29/11`)**: usiamo `@252` (`DINOv2`, multiplo di `14`: `18×18` patch), `@256` (`ConvNeXt-L`, `SwinV2-L`), `@280` (`EVA-02-L`, `20×20` patch) — evitando di "gonfiare" immagini sfocate a `384/518 px` dove i dettagli verrebbero inventati.
3. **Fine-Tuning a 2 Stadi (`ADVICE 30/11`)**:
   - **Stage 1 (1 epoca)**: congeliamo tutto il backbone e addestriamo **solo la testa nuova + LayerNorm finale** (`LR = 8e-4`). Così la testa casuale all'inizio non manda gradienti violenti dentro il backbone!
   - **Stage 2 (`13–14` epoche)**: sblocchiamo tutto e applichiamo **LLRD (`Layer-Wise Learning Rate Decay`, `0.88–0.90`)**: gli strati profondi iniziali imparano con un "sussurro" (`~5e-6`), gli strati alti al rate base (`5e-5 – 6e-5`), e la testa `2.5–3.0×` più veloce, con `weight_decay = 0` su bias, LayerNorm, `cls/reg_token`, `pos_embed`, `cpb_mlp`, `logit_scale`.
4. **Regolarizzazione calibrata (`ADVICE 01/12 — Regularisation`)**: il Logbook di oggi avverte: *"Why chain the beast that never ran wild? You've only tied up a sleeping child."* Poiché `domain_shift_v5b` + le **Soft Pseudo-Label** già regolarizzano molto i modelli grandi, in `E11b/E11c/E11d` abbiamo alleggerito le "catene" (`drop_path=0.25`, `wd=0.03`, `ls=0.03`, `RandomErasing=0.10`, zero MixUp!).
5. **Archiviazione pesi**: i `.pt` pesanti (`0.6–1.2 GB` in `bfloat16`) restano solo su Google Drive (`05_experiments/.../checkpoints/`), mai su GitHub.

---

## 5. Le 5 Famiglie di Architetture Testate: Strutture, Livelli, Parametri & Confronto

Perché non abbiamo fatto 4 copie dello stesso modello? Perché **fare ensemble funziona davvero solo quando le reti "sbagliano in modo diverso"**, cioè guardano l'immagine con geometrie matematiche e pretraining differenti!

| Architettura (`Exp`) | Famiglia & Come "vede" la galassia | Livelli / Blocchi / Parametri | Pretraining | Punto di Forza & Punto Debole Osservato |
| :--- | :--- | :--- | :--- | :--- |
| **`ConvNeXt-Small` / `ConvNeXtV2-B` / `ConvNeXt-L`** (`E01–E03`, `E06`, `E11a`) | **CNN Pura moderna**: stem `4×4`, blocchi inverted bottleneck con **convoluzioni depthwise `7×7`** (ampio campo recettivo locale), attivazione `GELU` e `LayerNorm`. `V2` aggiunge **GRN** (*Global Response Normalization*, impedisce ai canali di collassare). | `4` stadi `[3, 3, 27, 3]` = **`36` blocchi**. `50M` (`Small`) / `89M` (`V2-B`) / **`200.1M` (`Large`)**. Risoluzione `@256–288`. | `E03`: Sup. IN22k; `E06`: Self-sup `FCMAE` (mascheramento); `E11a`: **CLIP LAION-2B** (2 miliardi di coppie immagine-testo!). | **Re della stabilità su sfocatura e rumore**: grazie ai filtri convoluzionali iniziali domina sulle galassie lisce (`[398, 712)`) e `E11a` da solo ha toccato **`0.8752` LB** (`NormNLL 0.3761`). |
| **`CAFormer-S36`** (`E07`) | **Architettura Ibrida MetaFormer**: **Stadi 1–2** a Convoluzioni Depthwise Separabili (come ConvNeXt) + **Stadi 3–4** a *Multi-Head Self-Attention* globale! | `4` stadi `[3, 3, 18, 12]` = **`36` blocchi**, **`39.2M` param.**, nativo `@384×384`. | Supervised MetaFormer (`IN22k → IN1k`). | Eccelle sulle galassie **nitide ad alto dettaglio** (barre sottili **Classe `5 ↔ 6`**: `+0.0277 / +0.0159`); soffre sulle test molto sfocate (`0.8574` LB) perché a `@384` cerca bordi che il telescopio sfocato non ha. |
| **`SwinV2-Base` / `SwinV2-Large`** (`E08`, `E11d`) | **Transformer Gerarchico a Finestre Traslate**: calcola la *Self-Attention* dentro finestre `16×16` che si spostano tra un layer e il successivo (`torch.roll`). Usa **Scaled Cosine Attention** + **`cpb_mlp`** (bias posizionale continuo) per non esplodere su risoluzioni diverse. | `4` stadi `[2, 2, 18, 2]` = **`24` blocchi** (**`18` nello Stadio 3**!). `87.9M` (`Base`) / **`196.7M` (`Large`)**, nativo `@256`. | Microsoft `IN22k → IN1k` (Masked Image Modeling + FT). | L'**UNICO** modello `Base` (`E08`) ad aver tenuto il **`5.8%` di peso** nell'ensemble `0.8769`! Da `Large` (`E11d`) porta **`15.8%` di peso**, brilla su **Classe 6 (`0.7952`)** e sulle galassie nitide (`>=2255`: `0.8770`). *Nota: niente `torch.compile`, `cpb_mlp` in `FP32`.* |
| **`EVA-02-Base` / `EVA-02-Large`** (`E05`, `E09`, `E11b`) | **ViT Globale Avanzato**: divide l'immagine in patch `14×14` che dialogano tutte con tutte da subito, con **2D RoPE** (*Rotary Position Embedding*, codifica le distanze relative tra i due lati della galassia!), **`SwiGLU`** e `Sub-LN`. | **Isotropo**: `12` (`Base`, `85.8M`, `@336`) o **`24` blocchi (`Large`, `304.2M`, `@280`)**, `20×20` token + `1` `[CLS]`. | **`MIM-38M` + CLIP distillation**: ricostruisce feature semantiche di CLIP da immagini mascherate su 38M immagini! | **`#1` assoluto in Clean OOF (`0.8746` singolo!)**, **Non-GRB (`0.8936`)**, **Classe 0 (`0.5619`)**, **Classe 9 (`0.9604`)** e **`NormNLL 0.3707`**. Corregge **`133` errori di `E11a`**, formando con esso la spina dorsale del punteggio. |
| **`DINOv2-Large reg4`** (`E11c`) | **ViT Auto-Supervisionato con Register**: stessa griglia globale `14×14` ma con **`4` register tokens aggiuntivi** che catturano gli artefatti di sfondo vuoto tenendo puliti i token della galassia. | **Isotropo**: **`24` blocchi**, `304.4M` param., `@252×252` (`18×18` patch + `1 CLS` + **`4 reg`**). | **Meta `LVD-142M` puro SSL**: impara **zero etichette** umane/testuali, solo confrontando viste locali e globali! | **Sorpresa enorme**: **`#1` assoluto sul quartile test più sfocato `lap [0,398)` (`0.9020`!!)** e **`Class 4 = 0.8496`**, con **`std` bassissima (`0.0039`)**! Prende il **`24.8%` di peso** nell'ensemble `Static7` lanciando il team al **`#3` (`0.8785` Public LB)**! |
| **`SigLIP 2 SO400M`** (`E12c`) | **ViT Contrastivo Sigmoide con `MAP` Attention Pool**: `16×16` patch senza `[CLS]` fisso, riassume i token con `AttentionPoolLatent` multi-head (ideale per bloccarsi sulla galassia centrale). | **Isotropo**: **`27` blocchi**, `412.9M` param., `dim=1152`, nativo `@256×256` (`16×16` token). | **Google `WebLI-10B`** (sigmoid loss + self-distillation + captioning, zero dataset spaziali). | Aggiunge un **5º corpus web-scale disgiunto** rispetto a LAION-2B/MIM-38M/LVD-142M/IN22k a risoluzione nativa `256 px`. |

---

## 6. Training, Noisy Student, Multi-Scale TTA, Ensembling & Motore L4

- **Soft Pseudo-Labeling (Noisy Student Gen-1 / Gen-2 / Gen-3)**:
  - Perché **Soft** (vettori di probabilità completi su 10 classi) invece di **Hard** (solo la classe più alta sopra `0.90`)? Perché tenere solo `conf >= 0.90` tagliava fuori le galassie difficili di Classe `0` (`12.6%`) e Classe `7` (`34.6%`), facendo crollare il modello proprio dove serve di più!
  - La nostra **Soft Cross-Entropy pesata** allena lo Student su `~50%` verità pulita del proprio fold di train + `~50%` probabilità del Teacher (con temperatura morbida `T = 1.05` in Gen-3 per evitare eccessiva sicurezza), rigorosamente **fuori dal fold di validation** (zero leakage!).
- **Calibrazione NLL + `log-prob blend` (`ensembling.py`)**:
  - Invece di fare una semplice media aritmetica delle probabilità, facciamo una **media geometrica nello spazio dei log-logit** ($\text{softmax}(\sum_m w_m \frac{\log p_m}{T_m})$). Perché? Se 6 modelli danno `0.001` a una classe sbagliata e 1 solo modello dà `0.80` per sbaglio, la media aritmetica si lascia ingannare; la media logaritmica invece punisce severamente l'errore isolato!
  - I parametri `T_m` e i pesi `w_m` vengono trovati ottimizzando la **Log-Loss continua (convessa e liscia)** dentro la **Nested 5-Fold CV**, invece della F1 a gradini.
- **Motore `Auto-GPU Engine v5` (`L4 Fast Engine v4`, `docs/L4_GPU_OPTIMIZATION_GUIDE.md`)**:
  - Su NVIDIA L4 (`22.5 GB` VRAM, `300 GB/s` banda memoria, TDP `72W`), tenere attivo `grad_ckpt=True` ovunque con soli `7 GB` di VRAM occupata sprecava il `~30%` del tempo a ricalcolare tutto. Disattivandolo (dentro un tetto sicuro verificato dal probe) + **`torch.compile`** (solo su CNN/EVA-02/DINOv2/SigLIP2, **mai su SwinV2**!) + **`AdamW(fused=True)`** + **`FastModelEMA` (`_foreach_`)** + campionatore **a multiplo esatto di `64` (`CyclicSemiSupervisedSampler`, 0 esempi scartati)** + **TTA super-batched `.contiguous()` in `BF16`**, i tempi per epoca su modelli `304M` si sono quasi **dimezzati (`391s -> 198s`)** con parità matematica al `100%`!
  - Con **`detect_gpu_profile()` (`v5` in `src/config.py`)**, se Colab assegna una **A100 (40/80 GB)** o **H100** al posto di una **L4** o **T4**, il Pre-Flight Probe sceglie automaticamente il `batch_size` più alto (`64` o `32` vs `16`/`8`) che mantiene `ckpt_blocks = 0` + `torch.compile=True` dentro il budget VRAM della scheda, lasciando invariato `eff_bs = batch_size × grad_accum = 64`!

---

## 7. Studio dei Risultati, Guida ai Grafici e Lezioni dagli Esperimenti Negativi

### Tabella Riassuntiva dell'Evoluzione (`E01 → E12c`)

| Exp | Idea Principale | Clean OOF | OOF / NormNLL | Public LB | Risultato & Lezione |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`E01`** | Baseline raw `4.328` | `0.8377` | `—` | `0.8289` | Partenza: gli alieni sporcano la rete. |
| **`E02a`** | Rimossi alieni/blank/conflitti (`3.989`) | `0.8441` | `—` | `0.8301` | Pulire i dati migliora CV e LB. |
| **`E02b`** | *Negativo*: pesi `1/dup_group_size` | `0.8395` | `—` | `0.8274` | **Smentito**: distorce i prior della W-F1! |
| **`E03`** | `domain_shift_v2` + EMA + TTA-8 | `0.8549` | `0.4187` | **`0.8619`** | **`+0.0318` LB**: rotti shift colore & blur! |
| **`E04`** | Grad-CAM + Nested Calibration | `—` | `0.4187` | `—` | Scartati i moltiplicatori per proteggere `Shifted`. |
| **`E05` / `E05_ens`** | `EVA-02-B` (con MixUp) + `E03` | `0.8432` / `0.8616` | `0.4085` | `0.8533` / **`0.8635`** | MixUp sotto-converge su `3.989` righe, ma CNN+ViT vince! |
| **`E06`** | `ConvNeXtV2-B` + `domain_shift_v3` | `0.8536` | `0.4425` | **`0.8672`** | `ChannelPerm + Blur` centrano il test (`#2/68`). |
| **`E07` / `E07_ens4`** | `CAFormer-S36 @384` + 4-Arch | `0.8557` / `0.8630` | `0.3962 (E07b)` | `0.8574` / **`0.8690`** | `E07b` svela shift `48×` su `lap<398`. |
| **`E08` / `E08_ens3`** | `SwinV2-B` + `domain_shift_v4` + Triad | `0.8556` / `0.8646` | `0.4016` | `0.8622` / **`0.8709`** | Triad moderno vince sul 5-modelli diluito da `v2`! |
| **`E09` / `E09_ens4`** | `EVA-02-B v4` No-MixUp + Quartet | `0.8527` / `0.8659` | `0.3999` | `0.8619` / **`0.8713`** | Togliere MixUp fa `+0.0086` LB; `#1` su `lap<398`! |
| **`E09b_g2p`** | 2-Regime Gating + Bayes Prior `0.25` | `0.8675` | `0.4057` | **`0.8720`** | Corregge distorsione `1.225×` dei `734` outlier speckle. |
| **`E10_g2`** | Multi-Scale `12v` TTA (`E06–E09`) | `0.8634` | `0.4026` | **`0.8721`** | Con modello calibrato `0.4026`, `Prior Shift` non serve più (`0.8713`). |
| **`E11a` / `E11a_g25`** | `ConvNeXt-L CLIP @256` Student | `0.8621` / `0.8690` | `0.3721` | `0.8752` / **`0.8757`** | Singolo batte l'intero vecchio ensemble! |
| **`E11b` / `E11b_s6`** | `EVA-02-L MIM-38M @280` + 6M | **`0.8746`** / `0.8751` | `0.3586` | `0.8748` / **`0.8769`** | `44% E11a + 49% E11b + 6% E08`: salto `NormNLL -0.0132`! |
| **`E11c` / `E11c_s7`** | `DINOv2-L reg4 @252` + 7M Static | `0.8663` / **`0.8758`** | **`0.3557`** | `0.8720` / **`0.8785`** | **`#3 / 154`!** DINOv2 prende `24.8%` peso, `Oracle 93.04%`! |
| **`E11d` / `E11d_s7`** | `SwinV2-L @256` + 7M Static | `0.8621` / `0.8732` | `0.3583` | `0.8689` / **`0.8775`** | `+0.0006` sopra `E11b_s6` nonostante OOF minore: dimostra il valore su `GRB` + `NormNLL`! |
| **`E12a`** | Super-Ensemble 4-Large (`GRB` Gating + `PerClass W`, Anchor `0.8787`) | `0.8757` | **`0.3535`** | **`0.8789`** | **`#3 / 154`!** `ConvNeXt-L+SwinV2-L = 62%` su `GRB`; `EVA02-L+DINOv2-L = 75%` su `Non-GRB`! |
| **`E12b` / `E12b_5l`** | `ConvNeXtV2-L FCMAE @288` Gen-4 (`A100`) | `0.8648` / `0.8762` | `0.3855` / `0.3541` | `0.8730` / `0.8785` | `#3` singolo assoluto! Con `NormNLL=0.3541 > 0.3535` conferma ancora il ranking LB! |
| **`E12c`** | `SigLIP 2 SO400M @256` (`WebLI-10B`, `Auto-GPU v5`) | *TBD* | *TBD* | *Ready* | 6ª famiglia & 5º corpus web disgiunto (`MAP` pooling + gate su `NormNLL`)! |

### Come leggere e spiegare i grafici salvati all'esame orale
1. **`learning_curves.png`**: curva *Train Loss* (scende liscia grazie a `LLRD` e `Cosine Warmup`) + curva *Clean/NormNoise W-F1* dei 5 fold (mostrano stabilità con `std = 0.0037–0.0039` su `EVA-02-L` e `DINOv2-L`, nessuna divergenza).
2. **`confusion_matrix_*.png`**: matrice `10×10` sulle predizioni OOF pulite: mostra che `{1, 2, 3, 4, 8, 9}` hanno diagonali `> 90–96%`, mentre il blocco morphologico continuo resta `{0 ↔ 7}` (galassie irregolari/faint) e `{5 ↔ 6}` (barre deboli vs spirali strette).
3. **`03_gradcam_e02a_vs_e03_color_shift.png` (`E04`)**: prova causale dell'eliminazione dell'effetto *Clever Hans*: su immagini ciano/magenta `E02a` attivava la mappa su bordi/sfondo predicendo `Class 0`, mentre `E03` accende la mappa rossa **esattamente sui due nuclei (`Class 1`) o sulla barra centrale (`Class 5`)**.
4. **`05_e03_latent_tsne.png` (`E04`)**: proiezione 2D dello spazio latente `768-D` OOF (`5-NN = 0.8356`): cluster nitidi per `{1,2,3,4,8,9}` e ponte morfologico continuo tra `{0, 5, 6, 7}`.
5. **`05_fft_radial_spectrum_and_energy.png` (`E09b`)**: spettro 2D radiale di Fourier che dimostra matematicamente che le immagini `lap < 200` non contengono frequenza spaziale oltre `~92.7 px` equivalenti!

---

## 8. Mappa del Codice (`src/`) e dei 21 Notebook Rinominati

### Moduli Condivisi (`src/`)
- `src/config.py`: costanti, seeding deterministico, selezione automatica `bfloat16` (`CC >= 8.0`) o `float16 + GradScaler`, **`detect_gpu_profile()` (`Auto-GPU Engine v5`)**, decompressione locale `/content/an2dl_data/`, `log_runtime_versions()`.
- `src/build_frozen_folds.py`: genera `splits/folds.csv` con `StratifiedGroupKFold` su `dup_group_id` (`cos >= 0.990`).
- `src/dataset.py`: `preload_images_to_ram()`, `GalaxyDataset`, `load_frozen_folds()` (3 assert anti-leakage) e `load_test_df()`.
- `src/augmentations.py`: tutte le augmentation `d4_baseline` e `domain_shift_v1..v5b`, `RandomReflectAffine` (`BORDER_REFLECT_101`), `RandomMultiScaleCrop`, `RandomDownscaleBlur`, `RandomChannelPermutation`, `RandomSkyPedestalGamma`, `DeterministicShiftedTransform`, `get_d4_tta_views()`.
- `src/explainability.py`: `GradCAM`, `augmented_grad_cam_d4()` (media sulle 8 trasformazioni $D_4$ riallineate) e `fit_nested_cv_calibration()`.
- `src/ensembling.py`: `apply_temperature()`, `fit_temperature_nll()`, `blend_probs()`, `compute_test_aligned_sample_weights()`, `compute_consensus_stats()`.
- `src/metrics.py`: `compute_weighted_f1()`, `compute_full_oof_report()`, `plot_confusion_matrix()`, `plot_training_curves()`, `save_and_verify_submission()` (assert rigorosi su `14.736` righe).

### Sequenza dei 21 Notebook (`notebooks/` su GitHub e `03_notebooks/` su Drive)
- `01_exploratory_data_analysis.ipynb` → `02_data_forensics_outliers_and_duplicates.ipynb` (Analisi dati & embedding DINOv2)
- `03_E01_cross_validation_and_baseline_convnext.ipynb` → `04_E02_data_cleaning_ablation.ipynb` → `05_E03_domain_shift_augmentations_and_tta.ipynb` → `06_E04_gradcam_explainability_and_error_analysis.ipynb`
- `07_E05_vision_transformer_eva02_base.ipynb` → `08_E06_convnextv2_base_domain_v3.ipynb` → `09_E07_hybrid_caformer_s36_high_res.ipynb` → `09b_E07_tta_calibration_and_ensemble_audit.ipynb` → `10_E08_swinv2_base_optical_blur_v4.ipynb` → `11_E09_eva02_base_clean_no_mixup.ipynb` → `11b_E09b_error_forensics_fft_and_gating_lab.ipynb` → `12_E10_multiscale_tta_and_pseudo_label_teacher.ipynb`
- `13_E11a_convnext_large_clip_noisy_student.ipynb` → `14_E11b_eva02_large_noisy_student.ipynb` → `15_E11c_dinov2_large_noisy_student.ipynb` → `16_E11d_swinv2_large_noisy_student.ipynb` → `17_E12a_super_ensemble_gating_and_calibration.ipynb` → `18_E12b_convnextv2_large_fcmae_noisy_student.ipynb` (`0.8730` solo) → `19_E12c_siglip2_so400m_noisy_student.ipynb` (`0.8734` solo) → `20_E12d_convnext_large_clip_384_noisy_student.ipynb` (**`0.8772` `#1` solo / `0.8793` `Swap_4L_static`**) → `21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb` (**`0.8811` `#3` PODIUM!**) → `22_E13b` & `23_E13c` (paralleli `@336 v6.1`)

---

## 9. Top 38 Domande & Risposte Tipiche da Esame Orale

1. **Perché avete usato `StratifiedGroupKFold` su gruppi coseno (`>= 0.990`) di DINOv2 invece di un normale `StratifiedKFold`?**
   - *Risposta*: In `01`–`02` abbiamo trovato **190 gruppi di quasi-duplicati** (`cos >= 0.990`) con `0` duplicati esatti byte/MD5. Con `StratifiedKFold` (Lez. 3), copie quasi identiche finirebbero metà in train e metà in val (**data leakage**). `StratifiedGroupKFold` mantiene sia la distribuzione stratificata delle 10 classi sia l'intero `dup_group_id` in un solo fold.
2. **Perché avete tolto i `332` alieni dal training ma valutate la CV su `is_clean_val == 1` (`3.995` campioni)?**
   - *Risposta*: Hanno accuracy da tiro a indovinare (`~9.3–9.9%` su 10 classi) e `0` presenze nel test. Tenerli in train inquina i gradienti; valutarci sopra abbasserebbe fittiziamente la W-F1. La metrica `Clean OOF` resta fissa tra tutti gli esperimenti per confronti equi.
3. **Perché in `E02a` i pesi uniformi (`0.8441` / `0.8301`) hanno battuto `1/dup_group_size` (`E02b`: `0.8395` / `0.8274`)?**
   - *Risposta*: I 190 gruppi duplicati stanno quasi tutti in `{2, 3, 5, 6}`. Sottopesarli ha distorto i class prior abbassando le F1 sulle classi più pesanti nella Weighted F1 ($\sum_c \frac{n_c}{N}\text{F1}_c$).
4. **Perché `E02a` guadagnò `+0.0064` in CV ma solo `+0.0012` su LB?**
   - *Risposta*: Togliendo i `332` alieni (che facevano regolarizzazione rumorosa involontaria) senza ancora color/blur augmentation, `E02a` si è specializzato sui colori standard di train diventando più fragile sul `25.6%` test color-shifted (`entropia 0.3567 -> 0.3739`).
5. **Perché `RandomReflectAffine` (`cv2.BORDER_REFLECT_101`) invece di `fill=0`?**
   - *Risposta (Lez. 7, "Hidden Traces")*: Con `fill=0` ogni rotazione mette triangoli neri `(0,0,0)` sugli angoli di un cielo stellato reale (`RGB ~30–40`), creando tracce artificiali assenti al test time. `BORDER_REFLECT_101` riflette la texture naturale del cielo.
6. **Perché `ColorJitter(hue=0.50)` al `40%` e non al `100%`?**
   - *Risposta*: Il `~74%` del test ha colori astronomici naturali e il `~25.6%` ha forti viraggi fino a `±180°`. Con `p=0.40` copriamo tutto lo spettro cromatico lasciando però al modello il segnale cromatico naturale sulla maggioranza delle immagini.
7. **Perché iniettate `RandomRGBNoise` in modo uniforme su tutte e 10 le classi?**
   - *Risposta (Lez. 9, "Clever Hans")*: Nel train il `99.7%` delle `734` immagini con rumore estremo sta solo in `{2, 3, 5, 6}`. Il rumore uniforme su tutte le classi spezza la scorciatoia spuria *"rumore alto ⇒ {2,3,5,6}"*.
8. **Che cos'ha di speciale `ConvNeXt` rispetto a ResNet o MobileNet (Lez. 8–9)?**
   - *Risposta*: Stem `4×4` a patch, **depthwise convolution `7×7`** (ampio campo recettivo locale a basso costo come MobileNet), inverted bottleneck, `GELU`, **`LayerNorm` invece di `BatchNorm`** (stabile sotto augmentation estreme senza dipendere da statistiche running di batch) e *Stochastic Depth*.
9. **Perché `ModelEMA` con `decay=0.990` e non `0.9999`?**
   - *Risposta*: Con `~3.200–6.400` campioni e `batch_size=64` abbiamo `50–100` step/epoca (`~1.200–1.500` step totali). Con `0.9999`, i pesi iniziali avrebbero ancora l'`86%` di peso a fine training! Con `0.990`, l'EMA segue i primi gradienti e poi stabilizza gli ultimi passi.
10. **Cos'è `label_smoothing` (`0.05` -> `0.03`) e come cambia l'entropia?**
    - *Risposta*: Sostituisce il target one-hot `[0,1]` con `[(ε/10), 1-ε + (ε/10)]`. Frena i logit verso `±∞`, alza leggermente l'entropia delle probabilità predette ma evita *overconfidence* sui casi morfologici ambigui.
11. **Come funziona la `8-view D4 TTA` e perché selezionate su `0.5*Clean + 0.5*Shifted`?**
    - *Risposta (Lez. 7)*: Passa le 8 simmetrie esatte senza interpolazione (4 rotazioni `90° × 2` flip) e media le probabilità (`+0.004..+0.007`). La selezione mista impedisce di salvare un'epoca overfittata sui soli colori puliti di train.
12. **Perché dopo `E03` la Public LB supera spesso la Clean OOF?**
    - *Risposta*: Ogni punto OOF è predetto da **1 solo modello** (1 fold), mentre ogni immagine di test usa l'**ensemble di 5 fold × 12 viste TTA = 60 predizioni mediate**. Rimosso lo shift colore/blur, emerge tutto il guadagno di varianza dell'ensemble.
13. **Come funziona **Augmented Grad-CAM** (`E04`) e cosa ha dimostrato?** *(Lez. 9)*
    - *Risposta*: Calcola i gradienti rispetto alle mappe dell'ultimo layer su tutte le 8 viste $D_4$, le ruota indietro alle coordinate originali e ne fa la media. Confrontando `E02a` vs `E03`, mostra visivamente che `E03` fissa nuclei e barre anziché colore o bordi.
14. **Perché in `E04` avete scartato i moltiplicatori di classe post-hoc?**
    - *Risposta*: In Nested 5-Fold CV il guadagno su `Clean` era rumore (`+0.0008`) mentre **`Shifted OOF` peggiorava**: segnale chiaro di overfitting sulle soglie di validation.
15. **Perché estraete gli embedding `768-D` OOF per `t-SNE` e `5-NN` (`E04`)?** *(Lez. 6–7)*
    - *Risposta*: Per misurare la separabilità nello spazio latente fuori fold (`5-NN = 0.8356`) e individuare le classi contigue (`{0,5,6,7}`) su cui investire architetture più potenti.
16. **Perché `EVA-02` (`E05/E09/E11b`) usa **2D RoPE + SwiGLU** e statistiche **CLIP**?**
    - *Risposta*: La 2D RoPE codifica posizioni rotazionali relative tra patch opposte (ottima per braccia spirali `0↔7` e barre `5↔6`). E siccome è pre-addestrata con distillazione CLIP, richiede la normalizzazione RGB CLIP (`0.481, 0.458, 0.408`).
17. **Cos'è **LLRD** (*Layer-Wise LR Decay*, `ADVICE 30/11`)?**
    - *Risposta*: I layer iniziali hanno filtri generali già buoni e ricevono un LR molto piccolo (`base_lr × 0.90^25`); salendo verso gli ultimi blocchi e la testa lineare il LR cresce gradualmente fino a `2.5–3.0× base_lr`.
18. **Come funzionava **`MixUp`** (`E05`) e perché poi lo avete tolto da `E09` in avanti?** *(Lez. 7)*
    - *Risposta*: `MixUp` mescola linearmente immagini ed etichette ($\lambda x_1 + (1-\lambda)x_2$). Su sole `3.989` righe già sottoposte a `domain_shift` pesante + `LS=0.05`, ha causato sotto-convergenza (`train_loss=0.73`). Rimuoverlo in `E09` ha dato `+0.0086` su LB (`#1` su `lap<398`!).
19. **Perché l'ensemble `E03+E05` ha battuto entrambi su tutte e 10 le classi pur avendo `E05` un punteggio inferiore?**
    - *Risposta*: Per decorrelazione degli errori CNN vs ViT (`E05` correggeva `133` sviste di `E03`, portando l'Oracle a `89.24%`), valorizzata dalla media log-probabilistica.
20. **Qual è la debolezza dei ViT puri (`14×14` patch) emersa su `734` immagini train rumorose?**
    - *Risposta*: Senza i primi stadi convoluzionali di denoising, il taglio diretto in patch `14×14` soffre sullo speckle estremo (`-0.0415`), ma sul `99.87%` di immagini a rumore normale (`Normal-noise`) eccelle.
21. **Perché `dHash` falliva sui duplicati mentre `DINOv2 cos >= 0.990` no?**
    - *Risposta*: `dHash 8×8` produce `36` falsi positivi su galassie tonde *diverse* (`Gnocchi/Ravioli`), mentre gli embedding semantici DINOv2 a soglia `>= 0.990` isolano esattamente `190` cluster veri (`3` coppie contraddittorie a `0.999`).
22. **Perché in `E06` e `E08` l'ensemble con tutti i 5 modelli perdeva su Kaggle contro il singolo / la triade moderna?**
    - *Risposta*: Ottimizzare sulla CV globale dava `50–70%` di peso ai modelli vecchi `v2` (`E03/E05`) forti sulle `734` immagini speckle di train (`0.13%` del test), diluendo i modelli `v3/v4` allineati al test.
23. **Che cos'è la "scomposizione vettoriale" vista a lezione (`05–09`) e cosa usiamo vs scartiamo?**
    - *Risposta*: Usiamo sia gli **embedding latenti `FEN(I)`** (retrieval, duplicati, k-NN, clustering) sia la **scomposizione dei filtri depthwise separable** (`ConvNeXt`, `CAFormer`). Scartiamo invece *PCA whitening* sui pixel (slide 09 p.6 sconsiglia sui CNN pre-trained) e l'unfolding lineare puro.
24. **Perché `CAFormer-S36 @384` (`E07`) ha vinto su Classe `5/6` ma ha perso sul globale test (`0.8574`)?**
    - *Risposta*: È ibrido (`SepConv + Attention`) a `384×384`: fantastico sulle galassie nitide per vedere barre sottili, ma il `50%` del test ha `lap < 712` (`48×` più liscio su `<398`), dove `1.5×` di upscaling cerca texture inesistenti.
25. **Perché in `E07b` l'uso di `E07_tta` migliorava la CV (`0.8647`) ma abbassava la LB (`0.8674`)?**
    - *Risposta (`ADVICE 27/11`)*: Il vecchio `ShiftedVal` (`v2`) non aveva permutazioni canali e poco blur, così l'ottimizzatore premiava `E03/E07` e dimezzava `E06` (`40% -> 20%`). Aggiornando a `ShiftedVal_v2 + Test-Aligned weights`, CV e LB si sono riallineati.
26. **Che cos'è `RandomDownscaleBlur` e perché sostituisce bene il solo `GaussianBlur`?**
    - *Risposta*: Ridurre a `35%–88%` in bilineare e riportare a `256` in bicubica riproduce esattamente il taglio di frequenza da *seeing*/defocus telescopico (`~92.7 px` misurati con FFT radiale 2D in `E09b`).
27. **Come funziona `SwinV2` (`E08/E11d`) e perché gira senza `torch.compile` e con `cpb_mlp` in `FP32`?**
    - *Risposta*: Combina attenzione locale a finestre traslate con *Scaled Cosine Attention* e bias posizionale continuo (`cpb_mlp`). Le operazioni `torch.roll` causano blocchi nel compilatore Inductor su L4, e la MLP posizionale `cpb_mlp` perde accuratezza se castata in `BF16` durante la TTA.
28. **Perché in `E09b` il *De-Biased Bayes Prior Shift (`alpha=0.25`)* migliorava la LB (`0.8720`), ma in `E10` (`alpha=0.25/0.50`) la peggiorava (`0.8713/0.8711`)?**
    - *Risposta*: Rimuovendo i `734` outlier speckle di `{2,3,5,6}`, il train normale sovra-pesava le altre classi di `1.225×`. Su `E09b` (`NormNLL 0.4060`) correggere `0.25×` abbassava `NormNLL` a `0.4057` (`+0.0007` LB). In `E10` (già calibrato con Multi-Scale TTA a `0.4026`) il prior shift peggiorava `NormNLL` (`0.4028/0.4045`), confermando la regola: **accettiamo post-processing solo se abbatte la `NormNLL`!**
29. **Perché `12v Multi-Scale D4 TTA` (`full + crop_224 + crop_200`) migliora quasi tutti i modelli?**
    - *Risposta (`ADVICE 29/11` + `AIRLab 762918`)*: Poiché l'etichetta appartiene sempre alla galassia centrale, i crop `224` e `200` eliminano galassie vicine ai margini e pixel di sfondo vuoto, e la fusione Nested-CV ne bilancia automaticamente i pesi per ogni architettura (`E11b` `0.8651 -> 0.8746`!).
30. **Perché le Soft Pseudo-Label su `14.731` immagini battono le Hard Pseudo-Label `conf >= 0.90`?**
    - *Risposta*: `14.731` soft target conservano la distribuzione completa delle classi ambigue (*dark knowledge*) senza far morire di fame le classi difficili (`Class 0` al `12.6%` e `Class 7` al `34.6%`), pesate con `0.5 + 0.5*max_conf` ed escludendo le `5` immagini estreme OOD/blank del test.
31. **Perché `E11a` (`ConvNeXt-L CLIP`) ed `E11b` (`EVA-02-L MIM-38M`) insieme sono esplose a `0.8769`?**
    - *Risposta*: Due architetture `Large` (`200M` CNN vs `304M` ViT) e due pretraining ortogonali (`CLIP LAION-2B` vs `MIM-38M`). `E11a` domina sullo smooth `[398,712)`, `E11b` su sharp/Non-GRB (`0.8936`) e corregge `133` errori di `E11a`, portando il peso dell'ensemble al bilanciamento `44.2% / 48.9%` e crollando `NormNLL` a `0.3586`.
32. **Perché in `E11b/c/d` abbiamo alleggerito la regolarizzazione (`ADVICE 01/12`: `drop_path=0.25, wd=0.03, ls=0.03, Erasing=0.10`)?**
    - *Risposta*: Le soft pseudo-label e `domain_shift_v5b` forniscono già una regolarizzazione fortissima; accumulare troppe "catene" frenava i modelli `Large` (`4/5` fold di `E11a` stavano ancora salendo a fine epoca 12).
33. **Come fa `DINOv2-Large reg4 @252` (`E11c`) a far salire la squadra a `#3 / 154` (`0.8785` Public LB, `NormNLL 0.3557`)?**
    - *Risposta*: È un ViT con **4 register tokens** addestrato in modo puramente self-supervised su `Meta LVD-142M` (zero bias umano/testuale). Ha conquistato **`0.9020` sul quartile test più sfocato `lap [0,398)`** e **`0.8496` sulla rara Classe 4**, correggendo **`69` errori dell'intero ensemble precedente** e guadagnandosi subito il **`24.8%`** di peso nel blend `Static7` (`Oracle = 93.04%`!).
34. **Come gestisce la velocità su Colab `L4 Fast Engine v4` senza cambiare i risultati matematici?**
    - *Risposta*: Probe automatico della VRAM (`grad_ckpt_blocks=0` se `<18 GB`, altrimenti checkpointing selettivo a zero cambio chiavi), `torch.compile(raw_model)`, `AdamW(fused=True)`, `FastModelEMA` (`torch._foreach_`), loss accumulata su GPU senza `.item()` a ogni batch, `CyclicSemiSupervisedSampler` nel processo principale paddato al multiplo esatto di `64` (0 esempi persi!), e TTA super-batched in `BF16` con `.contiguous()` prima dei passaggi compilati (risolvendo le ricompilazioni Dynamo di `torch.rot90`).
35. **Perché in `E12a` il solo `4-Large` (`0.8789` / `0.8787`) ha battuto il blend completo ad `8` modelli (`0.8786`)?**
    - *Risposta*: I `4` modelli `Base` (`E06–E09`, `~0.435` `NormNLL`) sono più deboli e peggio calibrati dei `4` Student `Large` (`~0.371–0.389` `NormNLL`). Escluderli abbatte la `NormNLL` dell'ensemble (`0.3546 -> 0.3535`) evitando diluizioni sul test.
36. **Si possono modificare "a mano" o tramite LLM i pesi interni di una rete neurale saltando il training (*Weight-Space Programming*) per guadagnare accuracy?**
    - *Risposta*: La ricerca recente (**MIT CSAIL**, *Sparks of Weight-Space Programming*) mostra che un LLM può ispezionare e ritoccare chirurgicamente pochi pesi di piccole reti giocattolo (*MinAtar*) o di piccoli modelli linguistici (es. disattivando loop simbolici in `Qwen3.5-0.8B`), ma su backbone vision da `200–412M` parametri continui non può inventare nuovi filtri visivi né sostituire il fine-tuning su immagini astronomiche — rischierebbe solo di distruggere la calibrazione (`NormNLL`). In Vision le vere operazioni *weight-space* efficaci e matematicamente sicure sono invece **`ModelEMA`** (attiva in tutti i nostri run) e **Model Soups / SWA** nello stesso bacino di perdita, oltre alla calibrazione regolarizzata (`BFGS`/`L-BFGS-B`) dei pochi pesi esterni dell'ensemble in **Nested 5-Fold CV**.
37. **Cosa ci ha insegnato `E12b` (`0.8730` solo, ma `0.8785` in 5-Large vs `0.8789` di `E12a`)?**
    - *Risposta*: Che un modello molto forte da solo non migliora automaticamente l'ensemble se è molto correlato a un compagno già presente (`E11a`, altra CNN ConvNeXt) e usa un pretraining meno ricco (`IN-22k FCMAE` vs `LAION-2B` / `MIM-38M` / `LVD-142M`). E soprattutto conferma per l'8ª e 9ª volta consecutiva la legge della **`NormNLL`** (`0.3535 < 0.3541 < 0.3552`), perciò in `E12c` adottiamo un **gate automatico sulla `NormNLL`** tra `5-Large Core` e `6-Large All`.
38. **Perché `E12c` usa **`SigLIP 2 SO400M @256`** (`AttentionPoolLatent` `MAP` pooling) e **`Auto-GPU Engine v5`**?**
    - *Risposta*: Porta un **5º corpus web completamente disgiunto (`Google WebLI-10B`)**, allena con perdita sigmoide + auto-distillazione a risoluzione nativa `256 px` e usa `AttentionPoolLatent` (`MAP`) per concentrarsi sulle patch della galassia centrale (mantenuto in `FP32` durante TTA e congelato in Stage 1). Inoltre `Auto-GPU Engine v5` (`detect_gpu_profile`) regola `batch_size`, `vram_budget_gb` ed `eval_chunk` da T4 fino ad A100/H100 lasciando sempre invariato `eff_bs = 64` e scegliendo in Pre-Flight il `batch_size` massimo con `ckpt_blocks = 0`.
39. **Perché sia `E12b` (`0.8730` solo / `0.8785` blend) sia `E12c` (`0.8734` solo / `0.8785` blend) non hanno superato `E12a` (`0.8789`)?**
    - *Risposta (Autopsia in 5 Punti, `Dec 2`)*: (1) **Doppia corruzione sulle Pseudo-Label test (`v5b`)**: applicavamo `RandomDownscaleBlur (0.35x)` e `RandomSkyPedestalGamma` su immagini *reali del test* che erano **già** sfocate (`93 px`) o a cielo nero, trasformando le galassie in macchie `~32 px`; (2) **Teacher-cloning collapse**: distillare con `T=1.05` e peso `0.61` anche sugli esempi ambigui (`conf < 0.50`, accuracy solo `43%`) da `E12a` spinge il nuovo studente dentro lo stesso spazio lineare dei 4 genitori (peso statico `3.3%` per `E12b`, `0.8–1.0%` per `E12c`); (3) **Sotto-convergenza + risoluzione `16×16` token**: `E12c` si fermava a `train_loss 0.487`, mentre il nostro miglior OOF (`E11b @280 = 0.8746`) aveva `400` token (`20×20`); (4) **`c200` TTA troppo grezza (`2` sole viste)** nonostante pesi `31–45%`; (5) Il gap `RGB (0.8974)` vs `GRB/GBR/BGR (0.831–0.846)` è spiegato dal fatto che il `53–59%` delle spirali blu/verdi `{0, 5, 6, 7}` ha canale dominante non-rosso (`42.8%` di tutti gli errori residui di `E12a`).
40. **Come risolve `E12d` (`ConvNeXt-Large CLIP @ 384×384 v6`) tutti e 5 i limiti — e cosa ha ottenuto?**
    - *Risposta*: Aggiorna direttamente **`E11a`** portandolo a **risoluzione nativa `384×384`** (`2.25×` area token), separando **`domain_shift_v6`** (train pulito) da **`domain_shift_pl_v6`** (PL reali del test senza doppia sfocatura/pedestal), usando il **Teacher `E12a` puro (`T=1.00`, `0.3534` NLL, pesi `gamma=1.5`, `pl_ratio=1.6`)**, **`16` epoche + Top-3 EMA Model Soup (`4/5` fold adottati!)**, **`16v` MS-D4 TTA**, e un **Torneo Cell 5**. Risultato: **nuovo #1 singolo modello di sempre (`0.8772` LB, `NormNLL 0.3573`, `GRB 0.8541`)** e nuovo record di squadra **`E12d_Swap_4L_static = 0.8793` LB (`#4/160`, `NormNLL 0.3486`, `ShV2 0.8728`)**.
41. **Perché in `E12d` la fusione semplice `Swap_4L_static` (`0.8793`) ha battuto `Core_5L_grb_perclass` (`0.8784`)?**
    - *Risposta*: Da solo `E12d @384` è già fortissimo anche sulle immagini `GRB` (`0.8541`, più dell'intero ensemble `E12a`), quindi i `50` parametri di `Per-Class W` su `Core_5L` guadagnavano leggermente su `Clean OOF` (`0.8779` vs `0.8770`) ma perdevano su `Shifted_v2` (`0.8717` vs **`0.8728`** di `Swap_4L_static`)! Inoltre `3/5` fold di `E12d` hanno raggiunto il miglior punteggio all'**ultima epoca `16/16`**, dimostrando che salire a `18–20` epoche e aggiornare anche `E11b/c/d` con la ricetta `v6` ha ancora margine.
42. **Che cos'è la regola *Bayes-Optimal Weighted-F1* a zero parametri?**
    - *Risposta*: L'`argmax` massimizza la sola *accuracy* (0/1 loss), ma la gara valuta la *Weighted F1*, che penalizza quando classi difficili e piccole (come **Classe 0**, `183` vere ma solo `107` predette da `argmax`) hanno troppo pochi positivi. Usando un algoritmo iterativo a punto fisso sulle **sole probabilità calibrate** (zero parametri allenati sulle etichette → zero overfitting), stimiamo per ogni classe il guadagno marginale di *Weighted F1*: su `Swap_4L_static` migliora **5/5 fold** (`Clean 0.8770 -> 0.8801`, `Norm 0.8797 -> 0.8831`, cambiando solo `88/14.736` immagini test).
43. **Perché apriamo la serie `E13` (`E13a` micro-lab -> `E13b`/`E13c` in parallelo) invece di aggiungere un altro `E12`?**
    - *Risposta*: Con `E12d` (`v6` @384) abbiamo dimostrato un salto netto di qualità (`0.8772` solo / `0.8793` record) passando all'alta risoluzione e alla distillazione pulita. La serie **`E13`** separa nettamente la nuova era **Alta Risoluzione `v6.1` + Decision Theory (`0.880+`)**: **`E13a`** verifica in `20` secondi su Kaggle con esperimento A/B/C sia **`Swap_4L_grb`** sia **Bayes-Optimal W-F1**, dopodiché **`E13b`** (`EVA-02-L @336`) ed **`E13c`** (`DINOv2-L @336`) riaddestrano in parallelo gli altri pilastri con `v6.1` (`18` epoche, Greedy Top-4 Soup, Teacher Gen-5 pulito `Swap_4L_static`).
44. **Cosa ha dimostrato `E13a` (`0.8793 -> 0.8811` Public LB `#3` sul podio!) e cosa abbiamo scoperto poi con `E13b` + `E13c` (`0.8826` Nuovo Record!)?**
    - *Risposta*: `E13a` ha dimostrato in 20 secondi senza riaddestramento che `Bayes-Optimal W-F1` a zero parametri batte `argmax` (`0.8793 -> 0.8811`) e che `Swap_4L_static` batte `GRB` (`0.8793 > 0.8787`, `NormNLL 0.3486 < 0.3495`). Lanciando in parallelo su **`A100 80GB`** `E13b` (`EVA-02-L @336`) ed `E13c` (`DINOv2-L @336`) dal Teacher Gen-5 pulito, entrambi hanno **stracciato ogni record singolo precedente**: **`E13b = 0.8815` LB (#1 singolo di sempre!)** e **`E13c = 0.8811` LB (#2 singolo di sempre, `+0.0091` su `E11c @252`)**, mentre **`E13b_Add5_static + Bayes-Optimal` ha portato il team al nuovo record storico `0.8826` Public LB** (`0.8804` anche con argmax!). Fatto straordinario: `Add5_E13b` raggiunge `0.8826` *senza nemmeno usare `E13c` (`0.8811`)*, perché tutti i `5/5` fold di `E13c` erano ancora in miglioramento all'epoca finale `18/18` (`NormNLL 0.3668`).
45. **Come applichiamo il principio DenseNet in `E13d` (`MultiLayerDenseViT` su `SigLIP 2 SO400M @384`) senza distruggere i pesi pre-addestrati né rompere `torch.compile`?**
    - *Risposta*: Inserire *skip-connection* DenseNet **dentro** i `27` blocchi di un ViT pre-addestrato romperebbe le feature attese dai pesi pre-allenati o esploderebbe la memoria di concatenazione. Invece applichiamo il principio **nella testa (`MultiLayerDenseHead`)**: estraiamo tramite `forward_intermediates` (100% compatibile con `torch.compile`, zero hook Python mutabili) gli stati normalizzati degli ultimi `4` blocchi distanziati `[20, 22, 24, 26]`, li riduciamo con *Global Average Pooling* + un `LayerNorm(1152)` dedicato per ciascun blocco, e li concateniamo con il flusso nativo `AttentionPoolLatent` (`5 × 1152 = 5760` feature) prima del classificatore lineare in **FP32**. In **Stage 1** si allena solo questa testa densa (`~57.6K` parametri, Zero `BatchNorm`), preservando integralmente i pesi pre-trained.
46. **Perché in `E13d` usiamo Epoche Dinamiche WSD (*Warmup → Stable/Patience Early Stopping → 3-Epoch Cosine Cooldown*) invece di una Cosine fissa a `18` o di una Early Stopping classica?**
    - *Risposta*: In `E13c` tutti i `5/5` fold stavano ancora migliorando a `18/18` (epoche fisse troppo corte), ma una *Cosine* lunga `T_max=30` con Early Stopping ingenuo sarebbe un errore: se il modello converge all'epoca `16`, la *Cosine* sta ancora scendendo a LR alto (`~0.5 * base_lr`), quindi fermarsi bruscamente fa perdere la fase fine a LR basso (e rende inutile il *Model Soup*). Con lo schema **WSD + Cooldown**: partiamo con warmup `1.5` ep + decadimento dolce (`1.0 -> 0.25 * base_lr` fino a max ep `23`), monitoriamo `val_joint_nll` dopo `min_epochs=14` con `patience=5`, e **appena scatta lo stop (o a ep 23)** attiviamo **3 epoche di Cosine Cooldown fino a `0.01 * base_lr`** raccogliendo tutti i checkpoint EMA migliori per il **Greedy Top-4 NLL Soup**.
47. **Come traduciamo il nuovo consiglio del Prof. Lomurno (`ADVICE 02/12 — Learning with Noisy Labels`: *"a crumb of doubt on every plate"*) in `E13d`?**
    - *Risposta*: Le reti allenate con pseudo-label o etichette rumorose imparano prima il segnale pulito e poi, se allenate troppo a lungo con target `0/1` certi, memorizzano anche gli errori del teacher. Difendiamo `E13d` su **4 livelli**: (1) **`label_smoothing=0.04`** sul train pulito + **`pl_uniform_eps=0.03`** ("briciola di dubbio" su tutte le pseudo-label del Gen-6 Super-Teacher); (2) **Disagreement Gating a 3 famiglie (`ConvNeXt-L E12d`, `EVA-02-L E13b`, `DINOv2-L E13c`)**: usiamo la divergenza Jensen-Shannon `D_JS` sul test per attenuare fino al `50%` il peso delle galassie su cui i 3 giganti discordano (*"when the two of us disagrees, it's worth asking why"*); (3) **Early stopping sulla `val_joint_nll`** con cooldown prima della memorizzazione tardiva; (4) `static_reg` nel Torneo Cell 5 (`L2=0.015` verso pesi bilanciati) per non escludere modelli fortissimi ma leggermente più *confident* come `E13c`.
48. **Cosa ha dimostrato empiricamente `E13d` (`0.8818` `#1` singolo e `0.8840` `#2/167` con `Quartet_v6_Pure_static_reg + BO`) e quali due colli di bottiglia ha svelato per l'attacco a `0.890+`?**
    - *Risposta*: (1) **`MultiLayerDenseHead` + `@384` + `ADVICE 02/12`** hanno funzionato alla grande: `E13d` balza da `0.8734` (`E12c @256`) a **`0.8818` Public LB (`+0.0084`, nuovo #1 singolo!)** e sale dallo `0.79%` al **`27.9%`** di peso nell'ensemble, portando **`Quartet_v6_Pure_static_reg + BO`** al **`#2 / 167` con `0.8840`** (`NormNLL 0.3440`, `ShV2 0.8809` — mentre `static_reg argmax` tocca `0.8812`); (2) Le **Epoche Dinamiche WSD** hanno centrato l'obiettivo: Fold `0–1` si fermano in anticipo (`23` e `25`), **4/5 fold** migliorano dopo epoca `21`, **3/5 fold** trovano il best *proprio durante il Cooldown* (`23, 24, 25`) e **4/5** adottano la Greedy Soup! (3) **Due colli di bottiglia svelati dall'autopsia**: sui modelli `@384` **`Full-8v` batte `Opt-MS16`** (`0.8810` vs `0.8790` su `E13d`, `0.8730` vs `0.8716` su `E12d`) perché il crop `c200` taglia le code mareali di **Classe 0**; inoltre **`79.9%` degli errori residui** è concentrato su `{0,5,6,7}` (`C6↔C5`, `C0↔C7`) dove `E12d` (`v6` vecchio 16ep) pesa ancora `33.5%`, aprendo la strada ai nuovi pilastri **`DINOv3 LVD-1689M`** e **`448×448`**.
49. **Perché in `E14a` il blend lineare `Prob-BMA_NoSW` (`0.8845` BO / `0.8826` Argmax) batte `LogProb` (`0.8840` / `0.8812`)?**
    - *Risposta*: Due motivi misurati: (1) La media lineare calibrata ($\sum_m w_m P_m^{(T_m)}$ con *Post-Blend Temperature* `0.9635`) evita che un singolo modello troppo *confident* ponga un veto estremo su una classe difficile, abbassando `NormNLL` da `0.34396` a **`0.34179`**; (2) Togliere il sovrappeso artificiale `smooth_weight = 2.5` evita di penalizzare `E13c` (`0.8811` solo), che recupera dal `11.5%` al **`18.5%`** di peso!
50. **Come ha fatto `E14a_Stacker_C002_bayes_opt` a saltare a `0.8865` (`+0.0025`, senza riaddestrare nessuna rete neurale)?**
    - *Risposta*: Combina `70% ProbBMA_NoSW` + `30% LogisticRegression(C=0.02)` addestrata in Nested 5-Fold CV su **`Full-8v` (preserva le code mareali della Classe 0) + `TidalSafe [full, c224]` + entropie + `D_JS` + contesto forense (`log1p(lap)`, `bg_r`, `grb_flag`)**: impara dinamicamente quale famiglia fidarsi di più caso per caso e calibra la matrice di confusione $10\times 10$ su `{0,5,6,7}` senza overfitting (`NormNLL 0.34055`, record assoluto, `C0_BO = 0.5806`), mentre **Saerens EM** è stato scartato dal gate perché peggiorava la `NormNLL`.
51. **Perché `E14b` (`ConvNeXt-Large DINOv3 @384`) ed `E14c` (`ViT-Large DINOv3 @384`) partono insieme in parallelo con la ricetta `v7.1`?**
    - *Risposta*: Portano **Meta DINOv3** (pre-allenato su **`1.689 miliardi` di immagini** — `12×` LVD-142M — e per ConvNeXt distillato da **`DINOv3 ViT-7B`**), sostituendo sia il nostro vecchio CNN (`E12d`) sia `DINOv2` (`E13c`) in parallelo senza mai clonarsi a vicenda, distillando entrambi dal **Teacher Gen-7 pulito di `E14a` (`0.3418` NLL)** con i pesi `Confident Learning v2` (`train_sample_weights_v2.csv`), `DenseHead`, `WSD Cooldown`, `3-stream 16v MS-TTA` (utile allo Stacker `Full-8v + c200`!), e Torneo Cell 5 `ProbBMA_NoSW + Stacker C=0.02`.
52. **Cosa ha ottenuto **`E14b`** (`ConvNeXt-Large DINOv3 @384`) e perché ha battuto da solo il vecchio ensemble?**
    - *Risposta*: È diventato il nostro **#1 modello singolo assoluto (`0.8843` Public LB, `+0.0071` su `E12d` e `+0.0025` su `E13d`)**, superando *da solo* l'intero ensemble `E13d_q4_bo` (`0.8840`)! Merito della combinazione tra **pretraining self-supervised su 1.689B immagini** (distillato da ViT-7B), **DenseHead multi-stadio `2688-d`**, e **WSD Cooldown + Greedy Top-4 NLL Soup (`4/5` fold)**: ha raggiunto **`96.08%`** sul quartile più sfocato `[0,398)`, **`0.9044`** su Classe `4` (primo modello sopra `0.90`!), `0.8098`/`0.8044` su `{6,7}`, e corregge `66` errori di `E14a_Stack`, spingendo il blend puro **`ProbBMA_NoSW + BO`** al record **`0.8853` (`NormNLL 0.34135`, `Oracle 91.97%`)**.
53. **Perché `E14b_Stacker_C002` (`0.8859`) ed `E14c_Stacker_C002` (`0.8857`) sono rimasti vicinissimi ma sotto `E14a_Stacker` (`0.8865`), e come lo risolviamo in `E14d`?**
    - *Risposta (Audit Forense Reale su 8 Modelli)*: Tre fattori misurati: (1) **`E14a_stack` ha avuto un residuo fortunato `+0.0035` (`CV 0.8830 -> LB 0.8865`)** sul 40% pubblico, mentre tutte le altre submission oscillano tra `-0.0001` e `+0.0012` dalla CV (`92` righe di differenza su `14.736` = ~3–4 immagini sul Public LB!); (2) **Estrapolazione lineare OOD delle covariate**: abbiamo misurato che `log1p(lap)` estrapola fino a **`-3.58σ`** sul test sfocato (`train p1=6.08` vs `test p1=4.48`) e `bg_r_med` fino a `-1.93σ`; (3) **`E14c` sotto-convergente + selezione su `NormNLL` pura**. **Fix in `E14d`**: togliere `bg_r_med` grezzo, *winsorizzare* `log1p(lap)` a `[p5, p95]` del train, aggiungere **Margin `p1-p2`**, selezionare per `0.5*NormNLL + 0.5*ShNLL`, e testare un **`HistGradientBoostingClassifier(max_depth=2)`** molto regolarizzato con gate rigoroso!
54. **Cosa insegnano **`ADVICE 03/12` (*Random Seeds*)** e il teaser **`ADVICE 04/12` (*The Report*)**?**
    - *Risposta*: **`ADVICE 03/12`** avverte di non scambiare un singolo lancio fortunato del *random seed* per superiorità assoluta di un trucco: ripetere il modello migliore con un secondo seed misura la varianza reale ("come cambia rispetto a se stesso") e offre diversità utile in ensemble. **`ADVICE 04/12`** (*"Three white rooms, and not one more: show me who died on the way to the door"*) ricorda i **3 pagine massime** del report e chiede esplicitamente di mostrare **anche le ablazioni scartate** che hanno guidato il progetto (`E02b`, `MixUp`, `Saerens EM`, `raw bg_r_med`, `E12b/E11d` scartati da BMA).
55. **Con quanti modelli conviene fare l'ensemble, e perché `E14d` aggiorna `EVA-02-Large` a risoluzione nativa `448×448`?**
    - *Risposta*: Testando pool da `4` a `8` modelli in Nested CV, i vecchi modelli `@256–@288` (`E12b 0.8730` e `E11d 0.8689`) prendono **`0.04%–0.05%` di peso (guadagno zero)**. Conviene invece espandere e potenziare solo il nucleo **elite `@336–@448`**: in tutti gli ensemble il modello con il peso più alto (`28.8%–34.8%`) è ancora `E13b` (`EVA-02-L @336`), unico vecchio `v6.1` senza `DenseHead` né `WSD`. Portarlo in **`E14d`** alla sua **risoluzione nativa `448×448` (`1.024` patch)** sblocca i dettagli sottili tra `{0, 5, 6, 7}` e porta l'ensemble elite a **7 modelli forti** (`Grand7`), con Audit automatico della **fusione inter-fold** (Cross-Fit + Allineamento Entropia Test $T_0..T_4$, `Prob-Mean` vs `Power-Mean` vs `LogProb-Mean`).

---

## 10. Mini-Checklist Rapida Pre-Orale (Per Ogni Membro del Team)

Prima dell'orale, assicurati di saper spiegare **senza appunti**:
- [ ] Perché `folds.csv` raggruppa per `dup_group_id` e cosa sono i `332` alieni + il shortcut `{2,3,5,6}`.
- [ ] I `3` domain shift reali verso il test (`25.6% / 40.6%` colore/canali, `48×` sfocatura `lap < 398`, `bg_r_med < 28`) e come `domain_shift_v6` / `domain_shift_pl_v6` + `ShiftedVal_v2` li affrontano (e perché **`log1p(lap)` `-3.58σ`** / **`bg_r_med` `-1.93σ`** vanno *winsorizzati* ai quantili train `[p5, p95]` nello Stacker).
- [ ] Cosa dimostra `Augmented Grad-CAM` (`E04`) e cosa significa effetto *Clever Hans*.
- [ ] Che modelli pre-trained usiamo (`timm` general-purpose: `ConvNeXt`, `ConvNeXtV2`, `CAFormer`, `SwinV2`, `EVA-02`, `DINOv2`, `DINOv3`, `SigLIP 2`), perché `0` space-trained, e come li adattiamo (*2-Stage + LLRD*, *DenseHead*, *WSD Cooldown*, *ADVICE 01/12, 02/12 & 03/12*).
- [ ] Come funzionano in parole semplici *Soft Noisy Student* (`v6`/`v7.1` + *crumb of doubt* + JS disagreement gating), *16v MS-D4 TTA*, *Greedy Top-4 NLL EMA Soup*, *Bayes-Optimal Weighted-F1*, *Linear Prob-BMA*, *Forensic Stacker (`C=0.02`)* in Nested-CV e `Auto-GPU Engine v5`.
- [ ] I numeri record chiave: **`E01 (0.8289)` → `E03 (0.8619)` → `E09_ens4 (0.8713)` → `E10 (0.8721)` → `E11a (0.8757)` → `E11b (0.8769)` → `E11c_s7 (0.8785)` → `E12a (0.8789)` → `E12d_s4 (0.8793)` → `E13a_s4_bo (0.8811)` → `E13b_a5_bo (0.8826)` → `E13d_q4_bo (0.8840)` → `E14b solo (0.8843 #1!)` → `E14b_bma_bo (0.8853 pure!)` → `E14a_stack_bo (0.8865, #2/167, -0.0035 dal #1!)`**.
