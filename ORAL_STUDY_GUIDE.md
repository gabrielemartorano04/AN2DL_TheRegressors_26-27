# Guida allo Studio per l'Esame Orale — Team `TheRegressors` (`AN2DL [2026-2027]`)

> **Documento Vivo Interno per il Team (DA NON INCLUDERE nello `.zip` della consegna finale!)**
>
> - **Obiettivo**: avere sempre una spiegazione chiara, sintetica ed efficace di **ogni scelta architetturale, riga di codice in `src/` ed esperimento (`EDA` → `E01` → `E02` → `E03` → `E04+`)**, collegata direttamente alle slide di teoria ed esercitazioni dei proff. Boracchi, Matteucci e Lomurno.
> - **Regola del `Logbook` (`25/11`)**: *"at the exam they asks 'why?', and the machine isn't in the room... If we can't say why every line is there, it isn't our treasure."*
> - **Protocollo di aggiornamento**: va aggiornato automaticamente su GitHub (`origin/main`) e Google Drive dopo ogni nuovo esperimento o modifica a `src/`.

---

## 0. Il "filo logico" del progetto in 30 secondi (da sapere a memoria)

Se all'orale vi chiedono *"Raccontatemi la vostra strategia"*, la risposta segue questa sequenza precisa:
1. **Analisi Forense (EDA `01` + `02`)**: invece di addestrare alla cieca, abbiamo scoperto **3 problemi reali nei dati**:
   - **`332` immagini "aliene"** nel train (`~7.7%`, etichette casuali al `~9.3%`, **0 nel test**);
   - **`190` gruppi di quasi-duplicati** nel train (soglia coseno `>= 0.990` su embedding DINOv2) che avrebbero causato data leakage con uno split normale;
   - **Domain shift nel test (`14.736` immagini, `3.4×` il train)**: **~25.6%** delle immagini test hanno forti viraggi colore (`magenta/verde/ciano` fino a `±180°` di hue), **~7.4%–10.1%** sono molto sfocate/smooth, e nel train il `99.7%` delle immagini rumorose sta solo nelle classi `{2, 3, 5, 6}` (*noise shortcut*).
2. **Validazione Blindata (`build_frozen_folds.py`)**: abbiamo congelato uno split `StratifiedGroupKFold` a 5 fold (`02_splits/folds.csv`) con **zero duplicati condivisi tra train e val** e metrica **Clean OOF Weighted F1** valutata sui `3.995` campioni non avvelenati.
3. **Progressione sperimentale controllata (una variazione alla volta)**:
   - **`E01` (Baseline raw)**: `ConvNeXt-Small @256` + sole simmetrie $D_4$ su tutti i `4.328` train → `0.8377` Clean OOF / **`0.8289` Public LB**.
   - **`E02a` vs `E02b` (Data Cleaning)**: tolto alieni + `1` blank + `6` duplicati in conflitto = `3.989` righe. Pesi uniformi (`E02a`) battono la riponderazione `1/dup_group_size` (`E02b`) su entrambi i fronti → **`0.8441` Clean OOF / `0.8301` LB** (vs `0.8395` / `0.8274`).
   - **`E03` (Domain-Shift Robustness + Recipe + 8-view TTA)**: aggiunte augmentations mirate sui shift trovati in EDA (`domain_shift_v2`), `EMA`, `label_smoothing=0.05`, `25` epoche e `8-view D4 TTA` → **`0.8549` Clean OOF / `0.8491` Shifted OOF / `0.8619` Public LB** (**`+0.0318`** su LB!).
   - **`E04` (Explainability & Audit)**: **8-view $D_4$ Augmented Grad-CAM** ha dimostrato visivamente la rimozione dell'effetto "Clever Hans" tra `E02a` e `E03`, e `Nested-CV` ha scartato i moltiplicatori sul modello singolo (`Shifted OOF` scendeva).
   - **`E05` & Ensemble `E03+E05` (Cross-Architecture ViT + CNN)**: **`EVA-02-Base @336`** (`0.8432` Clean OOF / `0.8533` LB) combinato in log-prob con `E03` (`0.69*E03 + 0.31*E05`) migliora **tutte e 10 le classi** e raggiunge **`0.8616` Nested Clean OOF / `0.8635` Public LB**!
   - **`E06` (`ConvNeXtV2-Base @288` + `domain_shift_v3`)**: pretraining `FCMAE+GRN` e `domain_shift_v3` (permutazioni canali `8×` + smoothing `2.3×` del test) portano **`0.8536` Clean OOF / `0.8672` Public LB (#2 su 68 team)**!

---

## 1. Mappa rapida dei file `src/` (Cosa fa ciascun file e perché esiste)

### `src/config.py`
- **Cosa contiene**: costanti globali (`NUM_CLASSES=10`, `IMAGENET_MEAN/STD`, `CLASS_NAMES`), `seed_everything()`, `get_device_and_amp()`, `ensure_local_dataset()`, `sync_github_repo()`, `log_runtime_versions()`.
- **Perché è fatto così**:
  - `ensure_local_dataset()` copia `an2dl2627.zip` una sola volta da Google Drive sull'**SSD locale di Colab** (`/content/an2dl_data/`) invece di leggere `19.064` PNG da Drive FUSE (che sarebbe lentissimo per latenza di rete).
  - `get_device_and_amp()` seleziona automaticamente **`torch.bfloat16` senza `GradScaler`** su GPU Ampere/Ada (L4, A100) — più stabile di `float16` perché ha lo stesso range dinamico di `float32` — e ricade su `float16 + GradScaler` su GPU più vecchie (T4).
  - `sync_github_repo()` clona/aggiorna il repo privato con `GITHUB_TOKEN` letto dai Colab Secrets e **rimuove subito il token** dall'URL `.git/config` dopo il pull.
  - `log_runtime_versions()` registra le versioni esatte delle librerie per la tracciabilità (**Appendix B**).

### `src/build_frozen_folds.py`
- **Cosa contiene**: script riproducibile per generare `splits/folds.csv`.
- **Come funziona**: carica gli embedding DINOv2 (`cos >= 0.990`), unisce le coppie quasi-duplicate in componenti connesse (`dup_group_id`), marca gli alieni (`is_alien`), l'immagine nera (`train_03848`, `is_blank`), i duplicati con label contraddittoria (`is_dup_conflict`), e usa **`StratifiedGroupKFold(n_splits=5)`** raggruppando per `dup_group_id` così nessuna coppia di galassie quasi identiche finisce metà in train e metà in validation.

### `src/dataset.py`
- **Cosa contiene**: `preload_images_to_ram()` *(aggiunto in `E06`)*, `GalaxyDataset` (PyTorch `Dataset`), `load_frozen_folds()`, `load_test_df()`.
- **Perché è fatto così**: `preload_images_to_ram()` carica tutti i `4.328` PNG di train in RAM (`~850 MB` uint8 su `53 GB` disponibili su L4) eliminando la lettura/decodifica da disco a ogni epoca; `load_frozen_folds()` esegue **3 assert di integrità** prima di ogni training (`4.328` righe esatte, `3.995` righe `is_clean_val`, `0` gruppi duplicati divisi su più fold).

### `src/augmentations.py`
- **Cosa contiene**: `RandomRot90`, `RandomReflectAffine`, `RandomChannelPermutation` *(aggiunto in `E06`)*, `RandomChannelGain`, `RandomRGBNoise`, `DeterministicShiftedTransform`, `build_transforms(preset)` (`d4_baseline`, `domain_shift_v2`, `domain_shift_v3`), `get_d4_tta_views()`.
- **Perché ogni pezzo è lì**:
  - **Simmetrie $D_4$ + `RandomReflectAffine`**: una galassia non ha "sopra/sotto" né un angolo privilegiato. Usiamo `cv2.warpAffine(..., borderMode=cv2.BORDER_REFLECT_101)` invece del default `fill=0` perché riempire gli angoli col nero su uno sfondo stellato (`RGB ~30–40`) crea **triangoli neri artificiali** sui bordi (*"hidden traces"*, Lez. 7).
  - **`ColorJitter(hue=0.50, p=0.40)` + `RandomChannelGain(0.70..1.30)`**: simula il 25.6% di immagini test con forti viraggi colore mantenendo però al `60%` i colori naturali.
  - **`GaussianBlur(p=0.25)`**: simula il ~7.4%–10.1% di immagini test lisce/sfocate (`laplacian_var ~ 94` vs `1.618` del train).
  - **`RandomRGBNoise(p=0.35)` uniforme su tutte le 10 classi**: rompe lo shortcut per cui il 99.7% delle immagini rumorose del train stavano solo in `{2, 3, 5, 6}`.
  - **`RandomErasing(p=0.20)`**: regolarizza contro occlusioni locali (come in `L7_aug.ipynb`).
  - **`DeterministicShiftedTransform`**: genera una copia di validation *riproducibile* (stesso RNG per `idx`) con gli stessi shift del test (`26%` hue+gain, `10%` blur, `15%` noise) per stress-testare i modelli offline (`Shifted Val`).
  - **`get_d4_tta_views()`**: genera tutte le **8 viste lossless del gruppo diedrale $D_4$** (4 rotazioni da `90° × 2` flip) e ne fa la media delle probabilità softmax.

### `src/metrics.py`
- **Cosa contiene**: `compute_weighted_f1()`, `compute_full_oof_report()`, `plot_confusion_matrix()`, `plot_training_curves()`, `save_and_verify_submission()`, `append_auto_runs_log()`.
- **Perché è fatto così**: calcola sia la W-F1 su `Clean Val` (`3.995`) sia su `Clean Unique` (1 rappresentante per gruppo di duplicati, per verificare che i duplicati non gonfino il punteggio) sia per classe, e applica assert rigorosi sul CSV Kaggle (`14.736` righe, colonne `id,label`, ordine identico a `sample_submission.csv`, zero NaN, interi `0..9`).

### `src/explainability.py` *(aggiunto in `E04`)*
- **Cosa contiene**: `GradCAM` (classe PyTorch con context manager e `.remove()`), `apply_d4_view()`, `invert_d4_view()`, `augmented_grad_cam_d4()`, `overlay_heatmap()`, `fit_nested_cv_calibration()`.
- **Perché è fatto così**: implementiamo **Augmented Grad-CAM** (Lez. 9 del prof. Boracchi) calcolando la mappa Grad-CAM su tutte le `8` viste diedrali $D_4$, invertendo ogni mappa alle coordinate originali prima della media per eliminare il rumore di singola orientazione; inoltre `fit_nested_cv_calibration()` usa la **nested 5-fold CV** (Lez. 3) su `Clean + Shifted OOF` per verificare che eventuali moltiplicatori di classe non overfittino.

---

## 2. Top 12 Domande & Risposte da Esame Orale (collegate alle slide)

1. **Perché avete usato `StratifiedGroupKFold` su gruppi coseno (`>= 0.990`) di DINOv2 invece di un normale `StratifiedKFold`?**
   - *Risposta*: In `01`–`02` abbiamo trovato **190 gruppi di quasi-duplicati** (`cos >= 0.990`) con `0` duplicati esatti a livello byte/MD5. Con un normale `StratifiedKFold` (o `train_test_split`, Lez. 3), immagini quasi identiche finirebbero sia in train che in val causando **data leakage** e sovrastima falsa della CV. `StratifiedGroupKFold` mantiene sia le proporzioni tra le 10 classi sia l'intero `dup_group_id` dentro un solo fold.
2. **Perché avete tolto i `332` alieni dal training ma valutate la CV su `is_clean_val == 1` (`3.995` campioni)?**
   - *Risposta*: Gli embedding DINOv2 e le ispezioni visive dimostrano che quei 332 campioni hanno un'accuratezza da modello praticamente casuale (`~9.3%–10.5%` su 10 classi, cioè puro rumore di etichetta) e **non compaiono affatto nel test set** (`0` match nel test). Tenerli nel train inquina i gradienti; valutarci sopra abbasserebbe artificialmente la W-F1. La nostra metrica **Clean OOF** esclude i `332` alieni e il `1` blank, restando però identica tra `E01`, `E02`, `E03+` per avere un confronto onesto.
3. **Perché in `E02a` i pesi uniformi (`0.8441` OOF / `0.8301` LB) hanno battuto la pesatura `1/dup_group_size` (`E02b`: `0.8395` / `0.8274`)?**
   - *Risposta*: I 190 gruppi duplicati non sono uniformi tra le classi, ma concentrati fortemente nelle classi `{2, 3, 5, 6}`. Sottopesare quei gruppi ha distorto i **prior delle classi** e ridotto l'apprendimento effettivo sulle classi più frequenti che pesano molto nella **Weighted F1** ($\sum_c \frac{n_c}{N}\text{F1}_c$).
4. **Perché `E02a` aveva guadagnato `+0.0064` in CV ma solo `+0.0012` su Public LB (con gap `-0.0140`)?**
   - *Risposta*: Rimuovendo i `332` alieni (che agivano involontariamente da regolarizzazione rumorosa) senza ancora avere data augmentation sul colore o `label_smoothing`, il modello `E02a` è diventato più preciso sui colori standard del train (`+0.0064` Clean CV), ma **più fragile sul 25.6% di immagini test color-shifted**: sul test color-shifted l'entropia media è salita (`0.3567 → 0.3739`) con molti falsi positivi su `Class 0` e crollo di `Class 6`.
5. **Perché usate `RandomReflectAffine` (`cv2.BORDER_REFLECT_101`) invece di `torchvision.RandomAffine` di default?**
   - *Risposta (Lez. 7, slide 80 — "Hidden Traces")*: Il default `fill=0` introduce triangoli nero-assoluto `(0,0,0)` agli angoli dopo ogni rotazione, mentre lo sfondo reale delle galassie ha valore `RGB ~30–40`. La CNN può usare quei bordi sintetici come traccia artificiale assente al test time. Con `BORDER_REFLECT_101` riflettiamo in modo continuo la texture del cielo mantenendo le statistiche naturali dei bordi.
6. **Perché `ColorJitter(hue=0.50)` è applicato con `p=0.40` e non al `100%`?**
   - *Risposta*: Nel test set circa il `74%` delle immagini ha colori astronomici naturali e circa il `25.6%` ha viraggi forti fino a `±180°`. Mettere `hue=0.50` (`±180°` completi sulla ruota HSV) col `40%` di probabilità espone la rete a tutto lo spettro cromatico lasciando però al `60%` l'informazione cromatica naturale nel caso aiuti a separare sotto-tipi morfologici ambigui.
7. **Perché avete aggiunto `RandomRGBNoise` in modo uniforme su tutte e 10 le classi?**
   - *Risposta (Lez. 9, slide 41–43 — Effetto "Clever Hans")*: In EDA abbiamo scoperto che il `99.7%` delle `734` immagini rumorose (`hotpixel_mean > 12`) nel train sta nelle sole 4 classi `{2, 3, 5, 6}`. Senza intervento, la rete impara la scorciatoia spuria *"rumore alto ⇒ classe {2,3,5,6}"*. Iniettando rumore gaussiano RGB con la stessa probabilità su **tutte e 10 le classi**, annulliamo la correlazione spuria tra livello di rumore ed etichetta.
8. **Che differenze ha `ConvNeXt-Small` rispetto a una ResNet o EfficientNet viste a lezione (Lez. 8–9)?**
   - *Risposta*: `ConvNeXt` modernizza ResNet usando scelte ispirate ai Vision Transformer: stem *patchify* `4×4` stride 4, **depthwise convolution `7×7`** (ampio receptive field locale a basso costo, come MobileNet Lez. 8), blocco **inverted bottleneck** (`C → 4C → C`), attivazione `GELU` invece di `ReLU`, e **`LayerNorm` invece di `BatchNorm`** (molto vantaggioso con batch medi e forti domain-shift augmentation perché non dipende da statistiche running mean/var del minibatch!), più *Stochastic Depth* (`drop_path_rate=0.25`).
9. **Perché avete usato `ModelEMA` con `decay=0.990` e warmup `(1+step)/(10+step)` invece del classico `0.9999`?**
   - *Risposta*: Con `3.190` immagini train per fold e `batch_size=64` ci sono ~`49–62` step/epoca (`~1.225–1.550` step in `25` epoche). Con `decay=0.9999`, dopo `1.500` step i pesi iniziali avrebbero ancora `0.9999^1500 ≈ 86%` di peso! Con `decay=0.990` e warmup iniziale `(1+step)/(10+step)`, la media esponenziale segue rapidamente i primi gradienti e poi stabilizza gli ultimi step del cosine schedule in un minimo più piatto.
10. **Cos'è `label_smoothing=0.05` e perché in Cella 6 l'entropia di `E03` (`~0.41–0.50`) è più alta di `E02a` (`~0.29–0.35`)?**
    - *Risposta*: Con cross-entropy standard il target è one-hot (`1` sulla classe vera, `0` altrove), spingendo i logit verso `±∞` e causando overconfidence (specialmente in presenza del `~6%` di etichette ambigue trovato nei disaccordi OOF). Con `label_smoothing = ε = 0.05`, il target diventa `(1−ε)=0.95` sulla classe vera e `ε/9 ≈ 0.0056` sulle altre 9. Questo frena logit estremi — alzando quindi la Shannon entropy media delle probabilità predette — ma regolarizza i confini decisionali migliorando accuratezza e F1 sul test. *(Nota pratica: se useremo pseudo-labeling in `E09+`, dovremo ricalibrare la temperatura rispetto a questa entropia!)*
11. **Come funziona la `8-view D4 TTA` e perché selezioniamo i checkpoint su `0.5 * Clean + 0.5 * Shifted`?**
    - *Risposta (Lez. 7, slide 82–84 — Self-ensembling)*: Anche con data augmentation geometriche in training, una singola passata non è perfettamente invariante alle trasformazioni discrete. La TTA $D_4$ passa al modello le `8` trasformazioni esatte senza interpolazione (`4` rotazioni di `90° × 2` flip) e media le probabilità (`+0.0047` Clean OOF, `+0.0055` Shifted OOF in `E03`). Selezionare i checkpoint sulla media `0.5 * Clean + 0.5 * Shifted` garantisce di non salvare un'epoca che ha memorizzato i colori puliti peggiorando sul regime shifted.
12. **Perché in `E03` la Public LB (`0.8619`) è più alta della Clean OOF (`0.8549`)?**
    - *Risposta*: In validation ogni fold è predetto da **1 solo modello** (i 4/5 di training rimanenti), mentre su test facciamo l'**ensemble dei 5 fold × 8 viste TTA = 40 predizioni mediate** per immagine, che riduce drasticamente la varianza; inoltre su `E01`/`E02` questo bonus dell'ensemble era mangiato dallo shift colore/blur del test, mentre ora che `E03` ha neutralizzato lo shift (`Shifted OOF 0.8105 → 0.8491`), l'effetto dell'ensemble a 5 fold emerge pienamente su Kaggle.
13. **Cos'è **Augmented Grad-CAM** (`E04`) e come dimostra la rimozione dello shortcut "Clever Hans"?** *(Lez. 9, slide 41–60)*
    - *Risposta*: La **Grad-CAM** standard calcola la media spaziale dei gradienti dell'ultima mappa convoluzionale (`stages[-1]`) rispetto al logit della classe target, pesando positivamente (`ReLU`) le activation map più rilevanti. In **Augmented Grad-CAM** (`augmented_grad_cam_d4()`), proposta dal prof. Boracchi, applichiamo le `8` trasformazioni esatte del gruppo $D_4$, invertiamo ciascuna heatmap alle coordinate originali (`invert_d4_view`) e ne facciamo la media: così otteniamo mappe più nitide e prive di bias d'orientamento. Confrontando `E02a` vs `E03` sui test color-shifted vediamo se `E03` si concentra davvero sulla struttura morfologica della galassia anziché su colore o sfondo.
14. **Perché in `E04` avete deciso di NON applicare moltiplicatori post-hoc sulle classi di `E03`?** *(Lez. 3 — Nested CV)*
    - *Risposta*: I moltiplicatori per classe rischiano di sovra-adattarsi alle distribuzioni di validation. Con una **Nested 5-Fold CV** (`fit_nested_cv_calibration()`) abbiamo ottimizzato i moltiplicatori sui fold interni (`Clean + Shifted`) e valutato su quelli esterni: `E03` è già ben calibrato (`Temperature ≈ 0.976`), il guadagno su `Clean OOF` era appena `+0.0008` (rumore) mentre lo **`Shifted OOF` peggiorava** (`0.8491 → 0.845–0.847`). Quindi li abbiamo scartati per proteggere la Private LB, tenendoli solo per un futuro ensemble multi-modello.
15. **Perché estraete le feature pre-logit (`768-D`) strict out-of-fold per `t-SNE` e `5-NN` (`E04`)?** *(Lez. 6–7 — Latent Space)*
    - *Risposta*: Per misurare quanto bene lo spazio latente *appreso* da `E03` separa le classi senza mai far vedere un'immagine di validation al modello del suo stesso fold. Confrontare il `5-NN` sul coseno con la linear head (`~0.8549`, risultato reale in `E04`: `5-NN = 0.8356`) e proiettare con `t-SNE` ha confermato che `{1,2,3,4,8,9}` sono cluster ben separati mentre `{0, 5, 6, 7}` formano un continuum morfologico (`6↔5 = 106` errori su barre sottili, `0↔7 = 78` errori su galassie piccole/deboli).
16. **Perché in `E05` avete scelto `EVA-02-Base @ 336×336` invece di un altro `ConvNeXt`?**
    - *Risposta*: `E01`–`E03` usavano tutti una CNN (`ConvNeXt-Small @256`). Per salire oltre `0.8619` servono **risoluzione maggiore (`336×336`, `+72%` pixel)** e **diversità architetturale reale**: `EVA-02-Base` è un **Vision Transformer** pretrained con Masked Image Modeling + distillazione **CLIP** e **2D RoPE** (*Rotary Position Embeddings*, che aiuta la self-attention globale a confrontare i due lati del nucleo galattico — perfetto per distinguere le barre `6↔5` e le braccia deboli `0↔7`). Quando si fa ensemble tra una CNN (`E03`) e un ViT (`E05`), gli errori non correlati si cancellano a vicenda.
17. **Cos'è il **Layer-Wise Learning Rate Decay (`LLRD = 0.75`)** usato in `E05` e perché usate la normalizzazione CLIP (`resolve_model_data_config`)?**
    - *Risposta*: Nei ViT grandi i primi strati (`patch_embed` e primi blocchi Transformer) codificano geometrie universali che non vanno distrutte con LR alti: con `LLRD=0.75` ogni blocco più profondo riceve `0.75×` meno LR di quello successivo (`patch_embed` parte a ~`2.5e-6`, l'ultimo blocco `8e-5`, e la nuova classification head `3× = 2.4e-4`), estendendo con finezza il **Fine-Tuning graduale** visto in `L7_tl.ipynb`. Inoltre `EVA-02` usa statistiche **CLIP** (`(0.4815, 0.4578, 0.4082)`), **diverse da ImageNet**: usare le statistiche sbagliate degraderebbe il segnale d'ingresso (Lez. 9 slide 7).
18. **Come funziona **`MixUp`** (`E05`, `mixup_batch()`) e come si combina con `label_smoothing=0.05`?** *(Lez. 7, slide 70–72)*
    - *Risposta*: Come spiegato nelle slide sulla scarsità dati, **`MixUp`** crea combinazioni convesse di coppie immagine-etichetta: $\tilde{x} = \lambda x_i + (1-\lambda) x_j$ e $\tilde{y} = \lambda y_i + (1-\lambda) y_j$ con $\lambda \sim \text{Beta}(\alpha,\alpha)$ ($\alpha=0.20, p=0.35$). Applicandolo sopra target già smussati (`label_smoothing=0.05`), otteniamo una loss cross-entropy su **soft target**, che forza transizioni lineari più dolci tra classi ambigue (`0/5/6/7`) riducendo l'overfitting dei ViT sui `3.989` campioni.
19. **Perché l'ensemble `E03 + E05` (`0.8616` Nested OOF / `0.8635` LB) batte entrambi i modelli su tutte e 10 le classi, pur avendo `E05` un punteggio singolo più basso (`0.8432` / `0.8533`)?**
    - *Risposta*: In un ensemble non conta solo la forza assoluta del secondo modello, ma la **decorrelazione degli errori** tra architetture diverse (CNN locale `ConvNeXt @256` vs ViT globale `EVA-02 @336`). Su OOF concordano al `90.94%`, ma sui `362` disaccordi `E05` corregge **`133` errori di `E03`** (Oracle a 2 modelli = **`89.24%`**) abbassando la NLL da `0.4187` a `0.4085` tramite media geometrica (`logprob` blend `0.69*E03 + 0.31*E05`), che premia l'accordo di entrambi e penalizza le singole sviste confidenti.
20. **Cosa ci ha insegnato la diagnosi post-`E05` sulla sensibilità al rumore dei ViT e sui nuovi shift verso `E06`?**
    - *Risposta*: Tre fatti quantitativi: (1) `MixUp(0.20) + LS=0.05 + domain_shift_v2 + LLRD(0.75)` in soli 20 epoche (`~990` step) ha sovra-regolarizzato `E05` (`train_loss=0.73` vs `0.56` di `E03`, entropia alta `0.6006`, `T_opt=0.87`); (2) sui `3.261` campioni clean a **rumore normale (`99.87%` del test)** `E05` arriva a `0.8464` (e il blend a **`0.8616`, `+0.0103`!**), mentre perde `-0.0415` solo sulle `734` immagini train con speckle estremo perché la patchification `14×14` di un ViT puro non ha i primi filtri convoluzionali di denoising; (3) il test è globalmente **`2.3×` più liscio (`laplacian_var` mediano `712` vs `1.663`)** e ha permutazioni di canali **`RBG/BRG` `8×` più frequenti**, guidando `domain_shift_v3` per `E06`.
21. **Come avete gestito i duplicati con label contraddittorie e perché `E06` usa `ConvNeXtV2-Base @288` + `domain_shift_v3`?**
    - *Risposta*: Un semplice `dHash 8×8` produce `36` false collisioni tra galassie tonde *diverse* (`2↔3` *Gnocchi/Ravioli*, con similarità DINOv2 mediana `0.959`), mentre negli embedding DINOv2 a soglia `cos >= 0.990` (`298` coppie in `190` gruppi) il `99.0%` è coerente ed esistono **esattamente `3` coppie (`6` immagini) realmente contraddittorie** (`cos >= 0.9987`), tutte marcate `is_dup_conflict=1` ed escluse dal training fin da `E02a`. In `E06` usiamo `ConvNeXtV2-Base @288` perché unisce pretraining self-supervised **FCMAE** e **GRN (Global Response Normalization)** — immune allo speckle grazie alle convoluzioni iniziali, senza MixUp per evitare sotto-convergenza — abbinato a `domain_shift_v3` (`RandomChannelPermutation p=0.15` + `GaussianBlur p=0.40` + `RGBNoise p=0.25`) e **temperature calibration Nested-CV** (`minimize_scalar`) nell'ensemble a 3 modelli `E03 + E05_cal + E06`.
22. **Perché in `E06` il modello singolo (`0.8672` LB) ha battuto il suo ensemble a 3 modelli `E03+E05+E06` (`0.8659` LB), pur avendo l'ensemble una CV globale più alta (`0.8628` vs `0.8536`)?**
    - *Risposta*: È una lezione classica di **distribution mismatch tra CV globale e Test reale**: `E06` è stato addestrato con `domain_shift_v3` (`ChannelPerm` + test-matched `2.3×` smoothness) ottenendo `+0.0136` di guadagno LB-OOF e battendo `E03` sul sottoinsieme **`Normal-noise` (`0.8533` vs `0.8512`)** che costituisce il **`99.87%`** del test; `E03` invece primeggia solo sulle **`734` immagini train ad altissimo rumore speckle (`0.8711` vs `0.8552`)**, quasi assenti nel test (`0.13%`). Ottimizzando i pesi su tutta la CV globale, `E06_ens3` ha dato il **`70%` di peso ai modelli vecchi `domain_shift_v2` (`32% E03 + 38% E05`)** diluendo i benefici di `domain_shift_v3` di `E06` — motivo per cui `E07` userà anch'esso `domain_shift_v3` e l'ensemble sarà tarato su `Normal-noise + Shifted`.

---

## 3. Mini-Checklist pre-orale per ogni membro del team

Prima dell'esame, ognuno dei 4 componenti (`Gabriele`, `Ludovico`, `Luca`, `Daria`) deve saper rispondere senza appunti a:
- Perché `folds.csv` raggruppa per `dup_group_id` e perché la W-F1 è pesata per classe (`E02a > E02b`).
- Le 3 scoperte forensi di EDA (332 alieni, noise `{2,3,5,6}`, 25.6% color-shift + 7.4% blur + `2.3×` smoothness globale), la dimostrazione **Augmented Grad-CAM** di `E04` (`E02a` vs `E03`), e perché `Nested-CV` ci ha fatto scartare i moltiplicatori sul modello singolo.
- Come funzionano `domain_shift_v2`/`v3`, `BORDER_REFLECT_101`, `8-view D4 TTA`, `ModelEMA`, `label_smoothing`, `ConvNeXtV2 @288` (`FCMAE+GRN`) e il ruolo della temperatura nella calibrazione ensemble.
- I numeri chiave dei propri esperimenti e del risultato migliore corrente (**`E06 = 0.8536 OOF / 0.8672 Public LB (#2 / 68)`**, **`E06_ens3 = 0.8628 Nested OOF / 0.8659 LB`**).
