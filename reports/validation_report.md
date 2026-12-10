# Rapporto di validazione — Modello PD Lending Club (36 mesi)

| Voce | Valore |
|---|---|
| Versione modello | _da compilare_ |
| Data | _da compilare_ |
| Commit | _da compilare_ |
| Pre-registrazione | [PREREGISTRATION.md](../PREREGISTRATION.md) |

> **Abstract (EN).** This report validates a Probability of Default model for 36-month Lending Club
> loans issued 2007–2015, following the structure of a bank's internal model-validation report:
> purpose, data, development choices, performance (discrimination, calibration, stability),
> sensitivity analysis, limitations and recommendations. The main model is compared with the
> lender's `sub_grade` on an out-of-time test set (2015 vintages) used only once.
> Main result: _to be completed at milestone 5_.

---

## 1. Scopo del modello

- **Uso previsto:** stima della probabilità di default a 36 mesi, all'erogazione, per prestiti
  personali P2P non garantiti.
- **Definizione di default:** `loan_status` ∈ {Charged Off, Default} sull'intera vita del prestito.
- **Popolazione:** prestiti approvati da Lending Club, durata 36 mesi, emessi 2007-06 – 2015-12.
- **Fuori ambito:** prestiti a 60 mesi, richiedenti rifiutati, stime di LGD ed EAD, PD point-in-time
  condizionata al ciclo.

## 2. Dati

### 2.1 Fonte
Kaggle `wordsforthewise/lending-club`, file `accepted_2007_to_2018Q4.csv.gz` (snapshot 2018Q4).

### 2.2 Costruzione del campione

| Passo | Righe escluse | Righe residue | Motivo |
|---|---:|---:|---|
| Prestiti letti (esclusi 33 righe di riepilogo del file) | — | 2.260.668 | |
| Term ≠ 36 mesi | 650.914 | 1.609.754 | perimetro |
| Vintage fuori 2007-06 – 2015-12 | 988.585 | 621.169 | bias di censura |
| "Does not meet the credit policy" | 2.438 | 618.731 | fuori politica di erogazione |
| Stati non finali | 147 | 618.584 | target non osservato (tutti emessi nel 2015, max 0,32% per mese) |

### 2.3 Split out-of-time

| Set | Vintage | Righe | Default | Tasso di default |
|---|---|---|---|---|
| Train | 2007–2013 | 172.988 | 21.508 | 12,43% |
| Validation | 2014 | 162.570 | 22.315 | 13,73% |
| Test | 2015 | 283.026 | 42.132 | 14,89% |

Il tasso di default cresce da train a test. La calibrazione è stimata sulla validation 2014 e non
verrà corretta dopo aver visto il test (PREREGISTRATION.md, §3).

### 2.4 Qualità dei dati

Sintesi dell'EDA (`reports/eda_summary.md`; target usato solo sul train):

- **Variabili introdotte nel tempo.** 37 variabili del credit bureau esistono solo dal 2012, quindi
  mancano per il 20–30% del train e quasi mai in validation e test. Il loro PSI train→test (fino a
  3,9) è dovuto a questo blocco di missing: dal mese di disponibilità in poi scende sotto 0,10 per 36
  di 37. 14 variabili esistono solo da dicembre 2015 e sono escluse.
- **Missing strutturali.** I campi `mths_since_*` e `mo_sin_*`, e gli indicatori sulle carte
  (`bc_util`, `bc_open_to_buy`, `percent_bc_gt_75`), mancano quando l'evento non è mai avvenuto o il
  conto non esiste. Non vengono imputati: si usano un flag e un bin dedicato.
- **Trattamenti** (approvati prima del training, PREREGISTRATION.md §6.1):
  - `home_ownership` OTHER/NONE/ANY → OTHER;
  - `purpose` rari → `other`;
  - `dti` = 999 (valore sentinella) → mancante;
  - rapporti sul reddito mancanti se il reddito è ≤ 0.
- **Cambi di policy.** Nel train il DTI non supera mai 35; nel test il 3,4% dei prestiti è sopra
  (vedi §6). Le domande cointestate esistono solo dal 2015-10.

## 3. Scelte di sviluppo

- **Leakage:** rimosse le variabili post-erogazione e gli identificativi (elenco in
  PREREGISTRATION.md, §4), con un test automatico a garanzia.
- **Variabili del lender:** `grade`, `sub_grade` e `int_rate` sono escluse dal modello principale;
  `sub_grade` è usato come benchmark.
- **Esclusioni approvate dopo l'EDA** (PREREGISTRATION.md §6.1, E1–E9). Le colonne restano nei
  dati, ma non entrano nei modelli:
  - colonne costanti o vuote;
  - campi delle richieste cointestate;
  - variabili disponibili solo dal dicembre 2015;
  - `installment` e `installment_to_income` (deviazione D1: proxy del tasso del lender,
    ρ = 0,997 con `int_rate`);
  - `funded_amnt` e `funded_amnt_inv`;
  - `initial_list_status` (canale di funding, PSI 0,77);
  - `num_tl_120dpd_2m`;
  - `addr_state` (IV 0,015). La colonna resta nei dati per il futuro join con i dati macro per
    stato.
- **`verification_status` e la regola sulle variabili del lender.** È esclusa perché è una
  decisione del lender che riflette la sua valutazione del rischio: è il lender a scegliere quali
  redditi verificare, e verifica i casi che giudica dubbi. Per questo nel train i prestiti
  verificati risultano più rischiosi (13,0% contro 12,0%). Usarla porterebbe nel modello una
  parte della valutazione di Lending Club, come `grade`, `sub_grade` e `int_rate`, contro il
  requisito di uno score indipendente.
- **Feature derivate:**
  - `fico_mid`;
  - `credit_history_months`;
  - `loan_to_income`;
  - `revol_util` numerica;
  - `emp_length_years` con il flag `emp_length_missing`;
  - flag `<col>_missing` per i missing strutturali;
  - flag `not_collected_<mese>` per le variabili non ancora raccolte (vedi sotto).
- **Variabili del bureau introdotte nel 2012 (B1).** Il modello principale usa l'intero train
  2007–2013. Un valore mancante su un prestito emesso prima del mese di disponibilità della variabile
  è codificato come "non raccolto" (bin speciale nella scorecard, flag nel LightGBM), distinto dal
  missing strutturale. L'alternativa B2 (train dal 2012-09) è solo un'analisi di sensitività (§5).
- **Scorecard:** binning ottimale (`optbinning`, trend monotono, bin minimo 5%) sul train. Su 60
  candidate:
  - 36 escluse per IV ≤ 0,02;
  - 5 per correlazione |ρ| ≥ 0,7 con una variabile di IV più alto;
  - 2 rimosse dalla regressione per coefficiente di segno sbagliato: `total_rev_hi_lim` (+0,212) e
    `mo_sin_rcnt_rev_tl_op` (+0,101), entrambe correlate con variabili già nel modello;
  - nessuna per trend contrario al significato economico.

  Restano 17 variabili, tutte con coefficiente negativo sul WoE (segno atteso) e trend coerente con
  la direzione economica attesa:

  | Variabile | IV | Coefficiente | p-value | Direzione attesa | Direzione osservata |
  |---|---:|---:|---:|---|---|
  | `fico_mid` | 0,143 | −0,595 | < 0,001 | rischio ↓ | rischio ↓ |
  | `annual_inc` | 0,092 | −0,527 | < 0,001 | rischio ↓ | rischio ↓ |
  | `bc_open_to_buy` | 0,070 | −0,431 | < 0,001 | rischio ↓ | rischio ↓ |
  | `tot_hi_cred_lim` | 0,057 | −0,311 | < 0,001 | rischio ↓ | rischio ↓ |
  | `loan_to_income` | 0,046 | −0,820 | < 0,001 | rischio ↑ | rischio ↑ |
  | `acc_open_past_24mths` | 0,040 | −0,619 | < 0,001 | rischio ↑ | rischio ↑ |
  | `dti` | 0,040 | −0,341 | < 0,001 | rischio ↑ | rischio ↑ |
  | `revol_util` | 0,040 | −0,346 | < 0,001 | rischio ↑ | rischio ↑ |
  | `mort_acc` | 0,037 | −0,080 | 0,154 | rischio ↓ | rischio ↓ |
  | `percent_bc_gt_75` | 0,035 | −0,114 | 0,046 | rischio ↑ | rischio ↑ |
  | `num_tl_op_past_12m` | 0,032 | −0,360 | < 0,001 | rischio ↑ | rischio ↑ |
  | `inq_last_6mths` | 0,031 | −0,841 | < 0,001 | rischio ↑ | rischio ↑ |
  | `mths_since_recent_bc` | 0,031 | −0,536 | < 0,001 | rischio ↓ | rischio ↓ |
  | `mths_since_recent_inq` | 0,030 | −0,159 | 0,031 | rischio ↓ | rischio ↓ |
  | `home_ownership` | 0,029 | −0,248 | < 0,001 | categorica | MORTGAGE il meno rischioso |
  | `purpose` | 0,025 | −1,032 | < 0,001 | categorica | small_business il più rischioso |
  | `mo_sin_old_rev_tl_op` | 0,023 | −0,164 | 0,002 | rischio ↓ | rischio ↓ |

  Con la convenzione di `optbinning` (WoE = ln(%good / %bad)) il segno atteso di ogni coefficiente
  è negativo. La "direzione" riguarda il tasso di default lungo i bin ordinati. Scala a punti: 600
  punti a odds 50:1, PDO 20 (`reports/tables/m4_scorecard_points.md`).
- **LightGBM:** 80 feature, compresi i flag B1 `not_collected_*` e i flag di missing strutturale.
  - Vincoli di monotonia: `fico_mid` (−), `dti` (+), `loan_to_income` (+), `revol_util` (+),
    `inq_last_6mths` (+).
  - Griglia pre-registrata di 6 punti, valutata sull'AUC di validation
    (`reports/tables/m4_gbm_tuning.md`): scelti `num_leaves` 15 e `min_child_samples` 1000, con 801
    iterazioni (early stopping a 100 round, `learning_rate` 0,03).
  - L'AUC di validation varia poco sulla griglia (0,6831–0,6850): il risultato non dipende dal
    tuning.
  - Variabili più importanti (gain): `fico_mid` 15%, `annual_inc` 10%, `purpose` 6%,
    `loan_to_income` 6%, `acc_open_past_24mths` 4%.
- **Calibrazione:** entrambi i modelli sono calibrati sulla validation 2014. Il metodo è scelto per
  Brier medio in una cross-validation a 5 fold sulla validation: Platt per la scorecard, isotonic
  per il LightGBM. Il guadagno è minimo (LightGBM: Brier 0,11242 → 0,11233 in CV), perché la PD
  non calibrata è già vicina al tasso osservato. La calibrazione serve soprattutto a riportare la PD
  media al livello del 2014: 13,7% contro il 12,4% del train.
- **Modello principale:** LightGBM calibrato, dichiarato con la regola pre-registrata (Gini di
  validation 0,370 contro 0,326 della scorecard, differenza > 0,01) prima di aprire il test.

## 4. Performance

### 4.1 Discriminazione

| Modello | Set | AUC | Gini | KS |
|---|---|---:|---:|---:|
| Benchmark `sub_grade` | train | 0,638 | 0,277 | 0,204 |
| | validation | 0,659 | 0,318 | 0,237 |
| | test | | | |
| Scorecard WoE (calibrata) | train | 0,666 | 0,332 | 0,237 |
| | validation | 0,663 | 0,326 | 0,235 |
| | test | | | |
| LightGBM non calibrato | train | 0,731 | 0,461 | 0,334 |
| | validation | 0,685 | 0,370 | 0,270 |
| | test | | | |
| LightGBM calibrato (principale) | train | 0,731 | 0,461 | 0,332 |
| | validation | 0,686 | 0,371 | 0,270 |
| | test | | | |

Note sulla validation:
- Il LightGBM supera il benchmark di 0,052 punti di Gini, la scorecard di 0,008.
- Il benchmark discrimina meglio sulla validation (0,318) che sul train (0,277): il `sub_grade` del
  2014 è più informativo di quello dei vintage precedenti.
- Il LightGBM perde 0,09 di Gini tra train e validation; la scorecard solo 0,006.
- La validation è stata usata per early stopping, tuning e calibrazione: le sue metriche sono
  ottimistiche. La stima fuori campione è affidata al test 2015.

Intervalli bootstrap al 95% (1.000 ricampionamenti) sul test: _da compilare_.

**Criterio di successo pre-registrato** (Gini test del modello principale > Gini `sub_grade`, IC
della differenza che non include 0): _superato / non superato_.

### 4.2 Calibrazione

- **Brier score (validation):** benchmark 0,1143; scorecard 0,1137; LightGBM 0,1124 non calibrato,
  0,1122 calibrato. Su train: 0,1061, 0,1047, 0,1001 e 0,1004.
- **PD media vs tasso osservato.** Validation, tasso osservato 13,73%:
  - PD non calibrate: 13,37% scorecard, 13,05% LightGBM, 12,96% benchmark;
  - dopo la calibrazione la PD media coincide con il 13,73% per costruzione (in-sample).
- **Curve per decili** prima e dopo la calibrazione: `reports/figures/calibration_scorecard_validation.png`
  e `reports/figures/calibration_gbm_validation.png`.
- **PD per grade (validation), solo descrittiva**
  (`reports/tables/pd_by_grade_validation.md`; vedi §6: non è un test di calibrazione). I due
  modelli, che non usano il grade, comprimono la PD verso la media: per il LightGBM calibrato +1,4 punti sul
  grade A (6,8% contro 5,4%) e −8,3 sul grade G (28,1% contro 36,3%). Il benchmark, costruito sul
  sub_grade, è per costruzione più vicino ai tassi per grade.

### 4.3 Stabilità

| Oggetto | PSI train → test | Giudizio |
|---|---|---|
| Score del modello principale | | |
| Variabili principali | | |

Soglie: < 0,10 stabile; 0,10–0,25 da monitorare; > 0,25 instabile.

## 5. Analisi di sensitività

### 5.1 B2: train ristretto ai prestiti emessi dal 2012-09 (deviazione D2)

Analisi pre-registrata come sola sensitività: valutata solo sulla validation, con PD non calibrate,
riusando gli iperparametri di B1. **Non può sostituire B1**, qualunque sia il risultato.

| Modello | Variante | Righe train | Gini train | Gini validation | KS validation | Brier validation |
|---|---|---:|---:|---:|---:|---:|
| Scorecard | B1 (2007–2013, "non raccolto") | 172.988 | 0,332 | 0,326 | 0,235 | 0,1137 |
| Scorecard | B2 (dal 2012-09) | 120.683 | 0,337 | 0,328 | 0,236 | 0,1137 |
| LightGBM | B1 (2007–2013, "non raccolto") | 172.988 | 0,461 | 0,370 | 0,270 | 0,1124 |
| LightGBM | B2 (dal 2012-09) | 120.683 | 0,470 | 0,369 | 0,268 | 0,1124 |

Le differenze sono minime e di segno opposto: +0,002 di Gini per la scorecard B2, −0,001 per il
LightGBM B2. La codifica "non raccolto" di B1 non costa discriminazione rispetto a un campione con
variabili complete, e B1 usa 52 mila prestiti in più.

La scorecard B2 seleziona 17 variabili, quasi le stesse di B1: entrano `mo_sin_old_il_acct` e
`num_rev_tl_bal_gt_0`, escono `mort_acc` e `inq_last_6mths`. Il LightGBM B2 si ferma a 590
iterazioni invece di 801.

_Da compilare al milestone 6: performance per vintage e per grade sul test, contributi SHAP globali
e 3 casi individuali._

## 6. Limiti

- Dati USA di una piattaforma P2P: popolazione e processo di erogazione diversi da quelli bancari.
- Solo prestiti approvati: reject inference non trattata.
- Nessuna variabile macroeconomica.
- I vintage di training comprendono la crisi 2007–2009.
- **DTI > 35 presente solo nel test: il modello estrapola.** Nel train il DTI non supera mai 34,99
  (il limite di policy del lender all'epoca); nella validation 2.240 prestiti e nel test 9.715
  (3,4%) lo superano. Per questi prestiti il modello estrapola: la scorecard assegna l'ultimo bin
  aperto del DTI, il LightGBM (vincolo di monotonia crescente) mantiene costante il contributo del
  DTI oltre il massimo visto nel train. Il rischio aggiuntivo dei DTI più alti non è quindi
  catturato.
- **239 richieste cointestate presenti solo nel test, tenute nel perimetro.** Le `Joint App`
  compaiono dal 2015-10 e sono tutte nel test. Restano nel perimetro (il criterio di inclusione
  pre-registrato non le esclude) e vengono valutate con i soli campi del richiedente principale: i
  campi congiunti (`annual_inc_joint`, `dti_joint`, `verification_status_joint`) non esistono nel
  train e non sono usati. Per queste richieste reddito e DTI individuali possono descrivere male la
  capacità di rimborso della coppia.
- **Overfitting del LightGBM.** Il Gini passa da 0,461 sul train a 0,370 sulla validation: un gap
  di 0,09. Non è spiegato dal drift tra i vintage, perché nello stesso passaggio da train a
  validation il benchmark `sub_grade` *migliora* (da 0,277 a 0,318) e la scorecard perde solo
  0,006. Il gap riflette quindi la capacità del modello di adattarsi al campione di stima. Il
  tuning ha scelto la configurazione più regolarizzata (`min_child_samples` 1000), ma ha
  ottimizzato solo l'AUC di validation, non il gap. Le metriche sul train del LightGBM non vanno
  usate come stima della performance.
- **La tabella delle PD per grade non è un test di calibrazione del modello.** Il modello non usa
  il grade, quindi è normale che le PD medie per grade siano compresse verso la media rispetto ai
  tassi osservati: il grade è un'informazione che il modello non ha. La calibrazione del modello va
  misurata sui decili della PD prevista (curve di calibrazione e tabelle per decili). Il confronto
  per grade resta solo descrittivo.
- **Codifica "non raccolto" (B1).** Il bin o flag "non raccolto" esiste solo nel train: il modello lo
  stima, ma non lo userà mai in validation e test.

## 7. Raccomandazioni

_Da compilare: condizioni d'uso, monitoraggio (PSI, backtesting della PD), sviluppi futuri._
