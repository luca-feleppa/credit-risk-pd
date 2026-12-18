# Rapporto di validazione — Modello PD Lending Club (36 mesi)

| Voce | Valore |
|---|---|
| Versione modello | LightGBM B1, calibrato isotonic sulla validation 2014 (`gbm.joblib`, SHA-256 `f3653c16…`) |
| Data | 2026-12-10 |
| Commit | modelli congelati in `8d5a3f0` (tag `prereg-freeze`); valutazione sul test in `1666c6a` |
| Pre-registrazione | [PREREGISTRATION.md](../PREREGISTRATION.md) |
| Indipendenza | Rapporto redatto dallo sviluppatore: riprende la struttura di una convalida interna, ma non è una convalida indipendente |
| Errata | Correzioni dopo la revisione del 2026-12-18 elencate in [fondo al rapporto](#errata-dopo-la-revisione-del-2026-12-18) |

> **Abstract (EN).** This report validates a Probability of Default model for 36-month Lending Club
> loans issued 2007–2015, following the structure of a bank's internal model-validation report:
> purpose, data, development choices, performance (discrimination, calibration, stability),
> sensitivity analysis, limitations and recommendations. The main model is compared with the
> lender's `sub_grade` on an out-of-time test set (2015 vintages), evaluated once for Part 1
> (and re-used in Part 2, labelled as already observed). The report is written by the
> developer, so it follows the structure of a validation without being an independent one.
> **Main result:** on 283,026 test loans the LightGBM model, which does not use the lender's
> grade, sub-grade or interest rate, reaches a Gini of 0.375 against 0.357 for `sub_grade`. The
> paired bootstrap gap is +0.019 on unrounded values (95% CI +0.014 to +0.023), so the
> pre-registered success criterion is met. The interval excludes zero, but the gain is modest
> in practical terms. The WoE scorecard is
> significantly worse than `sub_grade` (−0.017), a negative result. All models under-predict the
> 2015 default rate (LightGBM 13.7% vs 14.9% observed); the calibration was not corrected after
> seeing the test.
>
> **Part 2** (sections 8–10) follows a second pre-registration (`PREREGISTRATION_v2.md`, tag
> `prereg-v2-freeze`), frozen before any macro data were downloaded or models trained. The
> 2015 test had already been observed in Part 1, and every result on it is labelled so.
> - **Stage A (discrimination):** paired bootstrap, Bonferroni-adjusted 98.75% CIs for the four
>   primary comparisons.
>   - TabM beats the Part 1 LightGBM by +0.0071 Gini (CI +0.0047 to +0.0096). The criterion is
>     met, but the gain is below the 0.01 relevance threshold and had the opposite sign on the
>     2014 validation.
>   - FT-Transformer (+0.0014) and real-time state macro data (+0.00004) are not significant.
>   - TabPFN-3.5, run on CPU with a 10,000-loan context, is significantly worse (−0.0245).
> - **Stage B (level):** a logistic offset model with national real-time macro data (expected
>   unemployment, BAA spread, payroll growth). In the 2011–2014 backtest it is worse than no
>   adjustment and than a constant adjustment, a negative result, and the payroll coefficient
>   has the wrong sign. On 2015 it gets closer to the observed rate, but through that same
>   coefficient, so this is not evidence for the macro data.

| Parte 2 | Valore |
|---|---|
| Pre-registrazione | [PREREGISTRATION_v2.md](../PREREGISTRATION_v2.md), tag `prereg-v2-freeze` (`feaf758`), addendum A–G |
| Congelamento prima del test | `reports/prereg_v2_freeze.json`, commit `0ca2bd6` |
| Valutazione sul test 2015 (già osservato) | commit `ef40695`, §10 |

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
| Prestiti letti (escluse 33 righe di riepilogo del file) | — | 2.260.668 | |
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
  missing strutturale. Nella scorecard, però, il bin speciale e quello dei mancanti ricevono WoE 0
  in trasformazione, non il loro WoE empirico: difetto trovato dopo il freeze, vedi l'errata. L'alternativa B2 (train dal 2012-09) è solo un'analisi di sensitività (§5).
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
  | `purpose` | 0,025 | −1,032 | < 0,001 | categorica | bin other/medical/small_business il più rischioso |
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
| | validation | 0,659 | 0,318 | 0,236 |
| | test | 0,678 | 0,357 | 0,262 |
| Scorecard WoE (calibrata) | train | 0,666 | 0,332 | 0,237 |
| | validation | 0,663 | 0,326 | 0,235 |
| | test | 0,670 | 0,340 | 0,247 |
| LightGBM non calibrato | train | 0,731 | 0,461 | 0,334 |
| | validation | 0,685 | 0,370 | 0,270 |
| | test | 0,688 | 0,376 | 0,272 |
| LightGBM calibrato (principale) | train | 0,730 | 0,461 | 0,332 |
| | validation | 0,686 | 0,371 | 0,270 |
| | **test** | **0,688** | **0,375** | **0,272** |

Note sulla validation:
- Il LightGBM calibrato supera il benchmark di 0,053 di Gini (0,052 non calibrato), la scorecard
  di 0,008.
- Il benchmark discrimina meglio sulla validation (0,318) che sul train (0,277): il `sub_grade` del
  2014 è più informativo di quello dei vintage precedenti.
- Il LightGBM perde 0,09 di Gini tra train e validation; la scorecard solo 0,006.
- La validation è stata usata per early stopping, tuning e calibrazione: le sue metriche sono
  ottimistiche. La stima fuori campione è affidata al test 2015.

Il test 2015 è stato valutato una sola volta, dopo il freeze dei modelli (commit `8d5a3f0`, hash
verificati). Dopo questa valutazione è stato usato solo per analisi descrittive (SHAP, §5.2) e
nella Parte 2, dichiarato «già osservato» (§10). Note sul test:
- Il LightGBM tiene la performance della validation (0,375 contro 0,371).
- La scorecard scende sotto il benchmark.
- Il benchmark sale ancora, da 0,318 a 0,357 (vedi sotto).

**Intervalli bootstrap al 95%** (1.000 ricampionamenti dei prestiti del test, seed 42,
percentili; `reports/tables/m5_bootstrap_gini_test.md`):

| Modello | Gini test | IC 95% | AUC test | IC 95% |
|---|---:|---:|---:|---:|
| Benchmark `sub_grade` | 0,357 | 0,351 – 0,362 | 0,678 | 0,676 – 0,681 |
| Scorecard (calibrata) | 0,340 | 0,334 – 0,345 | 0,670 | 0,667 – 0,673 |
| LightGBM (calibrato) | 0,375 | 0,370 – 0,381 | 0,688 | 0,685 – 0,690 |

**Criterio di successo pre-registrato** (Gini test del modello principale > Gini `sub_grade`, IC
della differenza accoppiata che non include 0): **superato.**

| Confronto (bootstrap accoppiato) | Differenza di Gini | IC 95% | Esito |
|---|---:|---:|---|
| LightGBM − `sub_grade` (modello principale) | +0,019 | +0,014 – +0,023 | superato |
| Scorecard − `sub_grade` (secondario) | −0,017 | −0,022 – −0,012 | non superato |

![Gini sul test con intervalli bootstrap](figures/m5_gini_bootstrap_test.png)

**Perché il benchmark migliora nel tempo.** Il Gini del `sub_grade` sale da 0,277 (train) a
0,318 (validation) e 0,357 (test), mentre la tabella PD per sub_grade resta quella stimata sul
train. Il guadagno quindi non viene dal benchmark, ma da come si comporta la classificazione del
lender nei vintage più recenti:
- **Il gradiente di rischio tra i grade si è fatto più ripido.** Il grade A resta intorno al
  5,5% di default (5,7% nel train, 5,4% nel test), mentre D, E e F salgono: dal 20%, 23% e 26%
  del train al 26%, 33% e 42% del test.
- **Il mix è cambiato:** nel test c'è più grade A (25% contro 22%) e meno grade B.
- **Ipotesi non verificabile con questi dati:** il lender potrebbe aver rivisto nel tempo il
  proprio modello di pricing, con più dati e più variabili.

Per il nostro modello ne seguono due conseguenze:
- il confronto con il `sub_grade` diventa più severo proprio sul test;
- il vantaggio di 0,05 osservato sulla validation si riduce a 0,019.

Un benchmark che migliora nel tempo è anche un avvertimento: lo score del lender incorpora
informazioni che il nostro dataset non ha.

**Risultato negativo: la scorecard.** La scorecard WoE con 17 variabili non batte il
`sub_grade` sul test (−0,017, IC interamente sotto zero), mentre sulla validation era sopra di
0,008. La sua performance è stabile (0,332 → 0,326 → 0,340): è il benchmark a migliorare più di
lei. Una regressione logistica additiva sui WoE, senza interazioni e con le sole variabili di
domanda e di bureau, non basta a replicare la classificazione del lender. Il LightGBM ci riesce
di poco, grazie a non linearità e interazioni.

**Discriminazione dentro il grade** (`reports/tables/m6_gini_by_grade_test.md`). Tra prestiti
dello stesso grade, il LightGBM ha un Gini da 0,15 a 0,30, contro valori tra −0,01 e 0,20 del
benchmark, che dentro un grade distingue solo per sub_grade:

| Grade | Prestiti | Default | Gini benchmark | Gini scorecard | Gini LightGBM |
|---|---:|---:|---:|---:|---:|
| A | 70.118 | 5,4% | 0,196 | 0,264 | 0,301 |
| B | 91.725 | 11,9% | 0,110 | 0,176 | 0,217 |
| C | 77.423 | 19,4% | 0,067 | 0,156 | 0,196 |
| D | 32.711 | 26,2% | 0,058 | 0,134 | 0,179 |
| E | 9.443 | 32,8% | 0,019 | 0,123 | 0,167 |
| F | 1.361 | 42,4% | 0,086 | 0,115 | 0,151 |
| G | 245 | 46,1% | −0,008 | 0,159 | 0,267 |

Il modello porta informazione che il grade non contiene. Il Gini complessivo è di poco superiore
a quello del benchmark perché la gran parte della separazione tra classi di rischio è già nel
grade.

### 4.1.1 Significatività statistica e rilevanza economica

Con 283.026 prestiti e un bootstrap accoppiato, l'errore standard della differenza di Gini è di
circa 0,0024: anche differenze piccole risultano statisticamente nette. L'intervallo dice che la
differenza sul 2015 non è attribuibile alla sola variabilità campionaria dei prestiti, non che sia
grande né che valga per altri anni. In AUC +0,019 di Gini corrisponde a +0,009: tra le coppie
default/non-default il modello ordina correttamente 0,9 punti percentuali di coppie in più (AUC
0,678 → 0,688).

Per dare una misura economica, ipotizziamo di rifiutare il 10% dei prestiti più rischiosi
secondo ciascuno score (`reports/tables/m6_rejection_test.md`; esercizio illustrativo, non una
politica di credito):

| Rifiutati | Score | Default rifiutati | Quota dei default | Default del portafoglio accettato |
|---:|---|---:|---:|---:|
| 10% | `sub_grade` | 8.593 | 20,4% | 13,17% |
| 10% | LightGBM | 9.080 | 21,6% | 12,98% |
| 20% | `sub_grade` | 15.148 | 36,0% | 11,92% |
| 20% | LightGBM | 15.876 | 37,7% | 11,60% |

- **Effetto sul portafoglio:** a parità di prestiti rifiutati, il LightGBM evita 487 default in
  più al 10% e 728 al 20%: 0,2–0,3 punti di default in meno.
- **Questa tabella non misura il valore economico.** Conta i default, non i soldi: per
  tradurla in perdite evitate e ricavi persi servono due grandezze che il progetto non stima.
  - La **LGD** dei prestiti rifiutati: quanto si sarebbe perso sui default evitati.
  - Gli **interessi persi** sui prestiti buoni rifiutati: a parità di quota rifiutata, ogni
    score rifiuta anche migliaia di prestiti che sarebbero stati rimborsati.

  Una valutazione economica richiede LGD ed EAD e una curva di profitto (§7, Lavori futuri).
- **Costi del modello:** l'eventuale guadagno va confrontato con il costo di sviluppo,
  monitoraggio e spiegazione di un modello più complesso.
- **Uso potenzialmente più promettente:** la selezione **dentro** il grade per un investitore
  che compra prestiti già prezzati. Il Gini intra-grade (0,15–0,30) lo suggerisce, ma il valore
  economico non è misurato e il tasso varia tra i sub_grade dello stesso grade.

**Conclusione:** il guadagno è reale ma modesto. Non giustificherebbe da solo la sostituzione di
un sistema di rating consolidato; giustifica il suo uso come score indipendente di challenger.

### 4.2 Calibrazione

- **Brier score (validation):** benchmark 0,1143; scorecard 0,1137; LightGBM 0,1124 non calibrato,
  0,1122 calibrato. Su train: 0,1061, 0,1047, 0,1001 e 0,1004.
- **PD media vs tasso osservato.** Validation, tasso osservato 13,73%:
  - PD non calibrate: 13,37% scorecard, 13,05% LightGBM, 12,96% benchmark;
  - dopo la calibrazione la PD media coincide con il 13,73% per costruzione (in-sample).
- **Curve per decili** prima e dopo la calibrazione: `reports/figures/calibration_scorecard_validation.png`
  e `reports/figures/calibration_gbm_validation.png`.

**Test 2015** (`reports/tables/m5_mean_pd_vs_observed_test.md`, `m5_calibration_deciles_test.md`):

| Modello | Brier test | PD media | Tasso osservato | Differenza |
|---|---:|---:|---:|---:|
| Benchmark `sub_grade` | 0,1216 | 12,4% | 14,9% | −2,5 punti |
| Scorecard (calibrata) | 0,1212 | 13,3% | 14,9% | −1,6 punti |
| LightGBM (calibrato) | 0,1196 | 13,7% | 14,9% | −1,2 punti |

- **Sottostima in tutti i decili.** Il LightGBM calibrato sottostima in tutti e 10 i decili di
  PD prevista: −0,3 punti nel primo, tra −0,5 e −2,0 nei decili intermedi, −2,1 nell'ultimo (PD
  30,0% contro 32,1% osservato). L'ordinamento dei decili è rispettato.
- **Il benchmark sottostima di più nella coda:** −8,7 punti nel decile più rischioso.
- **Effetto della calibrazione:** riduce la sottostima del LightGBM da −1,8 a −1,2 punti e il
  Brier da 0,1199 a 0,1196.

![Calibrazione del LightGBM sul test](figures/m5_calibration_gbm_test.png)

**Come si interpreta la sottostima.** Il tasso di default sale di vintage in vintage dal 2013
(12,3% → 13,7% → 14,9%). Il modello, calibrato sul 2014, non può anticipare il peggioramento del
2015: è il drift dichiarato nella pre-registrazione, e la calibrazione non è stata corretta dopo
aver visto il test (`reports/figures/m5_default_rate_by_vintage.png`).

![PD media prevista e tasso osservato per vintage](figures/m5_default_rate_by_vintage.png)

**Come verrebbe gestita in banca (discussione; nulla di questo è applicato al modello).**
- **Un'analogia, non un confronto diretto.** La PD di questo modello è **lifetime a 36 mesi**:
  la probabilità che il prestito vada in default in qualunque momento della sua durata. Le PD
  dei modelli IRB sono invece **a 12 mesi**. I livelli non sono confrontabili: se i default
  fossero distribuiti in modo uniforme sui tre anni, una PD a 12 mesi sarebbe circa un terzo di
  quella lifetime. Il ragionamento che segue applica alla PD lifetime la logica della
  calibrazione IRB, ma resta un'analogia.
- **Media di lungo periodo.** In un sistema IRB la PD di una classe di rating va ancorata al
  tasso di default medio di lungo periodo (*long-run average*, LRA), su una finestra che
  comprenda un ciclo economico rappresentativo (CRR art. 180; linee guida EBA sulla stima della
  PD). La calibrazione sul solo 2014 è invece una calibrazione su un anno.
- **LRA sui dati di sviluppo (vintage 2007–2014).** Si può calcolare in due modi:
  - **media pesata per numero di prestiti: 13,1%.** Pesa quasi solo i vintage recenti: 2013 e
    2014 da soli sono il 78% dei prestiti;
  - **media semplice dei tassi per vintage: 13,3%.** I tassi annuali sono 17,9%, 15,8%, 12,6%,
    9,9%, 10,6%, 13,6%, 12,3% e 13,7% (2007–2014). È più vicina alla prassi regolamentare, che
    calcola la LRA come media dei tassi di default annuali, così che ogni anno del ciclo conti
    allo stesso modo indipendentemente dal volume erogato.

  Due osservazioni:
  - una ricalibrazione su questa LRA, con l'una o l'altra media, avrebbe **abbassato** la PD
    media (dal 13,7% al 13,1–13,3%) e aumentato la sottostima sul 2015;
  - la finestra non contiene un ciclo completo osservato bene: i vintage 2007–2008 della crisi
    sono solo 1.813 prestiti.
- **Margin of Conservatism (MoC).** La differenza tra la stima centrale e un livello prudente si
  copre con un MoC, quantificato per categorie:
  - **A**, carenze di dati e di metodo: variabili non raccolte prima del 2012, calibrazione su
    un solo anno;
  - **B**, cambi rilevanti di policy o di contesto: limite DTI oltre 35, richieste cointestate,
    drift del tasso di default tra vintage;
  - **C**, errore di stima generale: incertezza statistica della LRA, che con pochi vintage è
    ampia.

  L'ordine di grandezza osservato qui, +1,2 punti assoluti (circa +9% relativo sul 2015), è
  un'indicazione di quanto conservatorismo sarebbe servito.
- **Monitoraggio.** Un backtesting annuale per decile o per classe (test binomiale o di Jeffreys
  sul tasso osservato contro la PD) avrebbe segnalato il problema sul vintage 2015, avviando una
  ricalibrazione documentata.
- **PD per grade (validation), solo descrittiva**
  (`reports/tables/pd_by_grade_validation.md`; vedi §6: non è un test di calibrazione). I due
  modelli, che non usano il grade, comprimono la PD verso la media: per il LightGBM calibrato +1,4 punti sul
  grade A (6,8% contro 5,4%) e −8,3 sul grade G (28,1% contro 36,3%). Il benchmark, costruito sul
  sub_grade, è per costruzione più vicino ai tassi per grade.

### 4.3 Stabilità

| Oggetto | PSI train → validation | PSI train → test | Giudizio (test) |
|---|---:|---:|---|
| PD del LightGBM calibrato (principale) | 0,007 | 0,011 | stabile |
| PD della scorecard calibrata | 0,023 | 0,015 | stabile |
| PD del benchmark `sub_grade` | 0,025 | 0,034 | stabile |
| `fico_mid` | 0,074 | 0,057 | stabile |
| `annual_inc` | 0,005 | 0,011 | stabile |
| `loan_to_income` | 0,003 | 0,004 | stabile |
| `dti` | 0,035 | 0,084 | stabile (vicino a 0,1: policy DTI > 35) |
| `revol_util` | 0,025 | 0,037 | stabile |
| `inq_last_6mths` | 0,003 | 0,053 | stabile |
| `home_ownership` | 0,010 | 0,015 | stabile |
| `purpose` | 0,093 | 0,106 | da monitorare |
| `acc_open_past_24mths` | 2,555 | 2,575 | instabile solo per i "non raccolti" del train; 0,054 dal 2012-04 |

Le variabili vengono dall'EDA (`reports/tables/eda_psi.md`, senza target); lo score da
`reports/tables/m5_psi_score.md`.

- **Score:** la distribuzione delle PD è stabile. Il calo di performance in calibrazione non è
  spiegato da uno spostamento della distribuzione dello score: a parità di PD prevista, il tasso
  osservato è più alto.
- **`purpose`** supera 0,1 nel test: carte di credito dal 22,7% al 25,0% e consolidamento del
  debito dal 54,9% al 56,9%; `other` e `small_business` calano.
- **Variabili di bureau introdotte nel 2012:** il PSI alto è un effetto della raccolta
  (codifica B1), non un cambio di popolazione.

Soglie: < 0,10 stabile; 0,10–0,25 da monitorare; > 0,25 instabile. Quando un bin è vuoto in uno
dei due campioni, il PSI dipende dal valore minimo usato al suo posto (1e-6): i valori molto alti
delle variabili introdotte nel 2012 vanno letti come «instabile», non per la loro grandezza.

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

### 5.2 Spiegabilità del LightGBM (SHAP)

**Metodo.**
- Valori SHAP esatti (TreeSHAP nativo di LightGBM) del modello non calibrato, in log-odds, su un
  campione di 20.000 prestiti del test (seed 42). La somma dei contributi più il valore base
  (−2,15 log-odds, 10,5% di PD) restituisce la previsione non calibrata.
- La calibrazione isotonic è monotona: cambia il livello della PD e non inverte l'ordine, ma
  può creare pari merito. Le PD riportate sono quelle calibrate.
- Analisi eseguita dopo la valutazione sul test, con modelli invariati: è solo descrittiva.

![Beeswarm SHAP, top 15](figures/m6_shap_beeswarm_test.png)

**Importanza globale** (media |SHAP|, `reports/tables/m6_shap_importance_test.md`):
- in testa `fico_mid` (0,26), `loan_to_income` (0,14), `annual_inc` (0,14),
  `acc_open_past_24mths` (0,13), `dti` (0,11) e `purpose` (0,09);
- è lo stesso nucleo della scorecard, e le direzioni sono quelle attese: FICO e reddito alti
  riducono il rischio; molti conti aperti di recente, DTI, `revol_util` e richieste di credito
  lo aumentano;
- in `purpose` la coda a destra è `small_business` (SHAP medio +0,82), la sinistra
  `credit_card` (−0,17);
- nel beeswarm le variabili categoriche sono colorate per codice, quindi il colore non ha un
  ordine.

**Tre casi individuali.** Regola fissata prima di guardarli:
- "PD alta" = PD nel 10% più alto del campione (≥ 25,3%);
- "PD bassa" = PD nel 10% più basso (≤ 4,4%);
- in ciascun gruppo si prende il prestito con la PD mediana, quindi un caso tipico e non estremo.

Tabella: `reports/tables/m6_shap_cases_test.md`.

1. **Default con PD alta, corretto** (PD 29,9%; sub_grade C1;
   `figures/m6_shap_case_hit_test.png`). FICO 667, reddito di 18.000 $ con un prestito pari a un
   terzo del reddito, 6 conti aperti in 24 mesi, anzianità lavorativa non dichiarata e un
   limite sulle carte di soli 4.500 $. Il profilo è debole su quasi tutti i fronti e il modello
   lo segnala ben sopra la PD del suo sub_grade (13,8% nel benchmark).
2. **Default con PD bassa, mancato** (PD 3,2%; sub_grade B2;
   `figures/m6_shap_case_missed_test.png`). FICO 737, reddito di 154.000 $, prestito pari al 6%
   del reddito e ampi fidi inutilizzati. DTI 28 e 7 conti recenti spingono verso l'alto, ma non
   abbastanza. Nei dati all'erogazione nulla segnala il default, valutato a basso rischio anche
   dal lender: forse un evento successivo (lavoro, salute), non verificabile con questi dati, che
   un modello all'erogazione non può vedere.
3. **Non-default con PD alta, falso allarme** (PD 28,7%; sub_grade C1;
   `figures/m6_shap_case_false_alarm_test.png`). FICO 672, richiesta di credito il mese prima,
   6 conti aperti in 24 mesi, un ritardo nei pagamenti 4 mesi prima e meno di un anno di anzianità
   lavorativa. Il profilo è davvero rischioso: con una PD del 29% circa 7 prestiti su 10 vengono
   comunque rimborsati, quindi un falso allarme come questo è atteso. Nel decile più alto il
   tasso osservato è il 32%.

**Rilievo di validazione: `credit_history_months`.**
- Nel modello il suo contributo **tende a crescere** con la durata della storia creditizia: SHAP
  medio da −0,09 nel quintile più corto a +0,06 nel più lungo, non in modo monotono. Si vede
  anche nei casi 1 (storia breve, contributo negativo) e 2 (storia di 451 mesi, +0,16: nono
  contributo, fuori dalla tabella dei primi 8).
- Da sola, invece, nel train il tasso di default **scende** con la storia: dal 14,4% al 10,6%.
- La spiegazione è la correlazione di 0,93 con `mo_sin_old_rev_tl_op` (anzianità del conto
  revolving più vecchio), che nel modello prende l'effetto intuitivo: le due variabili insieme
  danno un effetto netto coerente, ma il contributo singolo di `credit_history_months` non è
  interpretabile.
- La variabile non ha un vincolo di monotonia. Va trattata nella prossima versione (§7), non in
  questa.

## 6. Limiti

- Dati USA di una piattaforma P2P: popolazione e processo di erogazione diversi da quelli bancari.
- Solo prestiti approvati: reject inference non trattata.
- Nessuna variabile macroeconomica (la Parte 2 le aggiunge: §8–10).
- I vintage di training comprendono la crisi 2007–2009.
- **DTI > 35 presente solo nel test: il modello estrapola.** Nel train il DTI non supera mai 34,99
  (il limite di policy del lender all'epoca); nella validation 2.240 prestiti e nel test 9.714
  (3,4%; 9.715 contando il valore sentinella 999, trattato come mancante) lo superano. Per questi prestiti il modello estrapola: la scorecard assegna l'ultimo bin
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

- **Sottostima della PD sui vintage recenti.** Le PD sono calibrate sul 2014 e sottostimano il
  2015 di 1,2 punti. Non vanno usate senza ricalibrazione: per il capitale (logica IRB) su una
  media di lungo periodo con MoC (§4.2); per gli accantonamenti IFRS 9 servono invece PD
  point-in-time, lifetime e forward-looking, senza margini di prudenza.
- **Interpretabilità parziale di alcune variabili** del LightGBM con forte collinearità
  (`credit_history_months`, §5.2).
- **Un solo anno di test.** Il risultato sul 2015 non dice come il modello si comporterebbe in
  una recessione.
- **Scorecard: bin speciali e mancanti a WoE 0.** Difetto di implementazione trovato dopo il
  freeze e non corretto (vedi l'errata): non cambia le conclusioni sulla scorecard.

## 7. Raccomandazioni

**Giudizio complessivo.** Il modello è adatto come **score di ordinamento indipendente** e come
challenger del `sub_grade`:
- il criterio pre-registrato è superato;
- la discriminazione è stabile da validation a test;
- la popolazione è stabile.

Non è adatto, così com'è, a fornire **livelli di PD** per il 2015 e oltre.

**Condizioni d'uso.**
1. Usare lo score per l'ordinamento e la selezione dentro il grade. Prima di usare i livelli di
   PD vanno ricalibrate: su una media di lungo periodo con MoC per il capitale; sul livello
   corrente e con scenari forward-looking per accantonamenti IFRS 9 e pricing.
2. Prestiti con DTI > 35 e richieste cointestate: trattarli come fuori dal dominio di sviluppo
   (override o revisione manuale) finché non entrano nel campione di stima.

**Monitoraggio** (trimestrale sui nuovi prestiti; annuale sui vintage maturati):

| Indicatore | Soglia di attenzione | Soglia di intervento |
|---|---|---|
| PSI della PD | 0,10 | 0,25 |
| PSI delle variabili principali (`purpose` già a 0,106) | 0,10 | 0,25 |
| Gini sui vintage maturati | −0,03 rispetto al test | −0,05 o sotto il `sub_grade` |
| PD media vs tasso osservato (backtesting per decile, test binomiale/Jeffreys) | 1 decile fuori al 95% | sottostima sistematica o > 2 decili fuori |

**Interventi per la prossima versione** (non applicati a questa):
1. `credit_history_months` e `mo_sin_old_rev_tl_op`: tenerne una sola o imporre un vincolo di
   monotonia.
2. Ridurre il gap di overfitting (0,09 di Gini): regolarizzazione più forte, oppure un criterio
   di tuning che penalizzi il gap.
3. Rivedere `mort_acc` (p = 0,15) e `percent_bc_gt_75` (p = 0,046) nella scorecard.
4. Ristimare su una finestra che includa i vintage con DTI > 35 e le richieste cointestate.

**Lavori futuri.**
- **Parte 2 (svolta, §8–10):** dati macro real-time per stato e nazionali; nessun guadagno
  rilevante di discriminazione e nessuna correzione del livello nel backtest 2011–2014.
  Restano aperte l'analisi di scenario e di stress.
- **Prestiti a 60 mesi e vintage 2016–2018** con modelli di sopravvivenza, che gestiscono la
  censura invece di escluderla.
- **Reject inference**, per stimare l'effetto della selezione dei soli prestiti approvati.
- **LGD ed EAD**, per passare dalla PD alla perdita attesa e valutare il valore economico dello
  score con una curva di profitto invece del solo Gini.

## 8. Parte 2: sviluppo dello stadio A (train e validation)

La Parte 2 si articola in tre sezioni:
- questa sezione: sviluppo dello stadio A su train e validation;
- §9: stadio B, con il backtest 2011–2014;
- §10: valutazione unica sul test 2015, già osservato nella Parte 1.

Pre-registrazione: [PREREGISTRATION_v2.md](../PREREGISTRATION_v2.md), con il testo congelato
(tag `prereg-v2-freeze`) e gli addendum A–G. Questa sezione usa in particolare gli addendum B, C,
D ed E.

### 8.1 Dispositivo di calcolo: controllo CPU/GPU

Prima di addestrare A6 e A7 si è verificato se la GPU integrata (AMD Radeon 780M, PyTorch ROCm
sperimentale) desse risultati equivalenti alla CPU. I criteri erano fissati prima della prova.
Prove sulla prima configurazione, 3 epoche, stesso seed, stessi pesi iniziali e stesso ordine dei
batch:

| Misura | Criterio | TabM (A3) | FT-Transformer (A6) |
|---|---|---|---|
| \|AUC_CPU − AUC_GPU\| | ≤ 0,001 | 0,00009 | 0,00013 |
| Correlazione delle PD | ≥ 0,999 | 0,99987 | **0,99784** |
| Speedup | ≥ 1,5 | 2,59 | 1,76 |
| Esito | — | equivalente | **non equivalente** |

- **Conseguenza.** Il criterio sulla correlazione non è superato per FT-Transformer, quindi A6 e
  A7 sono addestrati su CPU, come A3 e A4. **Nessun modello dei risultati usa la GPU.**
- **Cause possibili, non indagate e senza conclusioni:**
  - generatori casuali diversi per il dropout su CPU e GPU: con FT-Transformer (dropout 0,1–0,2)
    due addestramenti possono divergere anche senza errori numerici, mentre TabM (dropout 0,1)
    ha superato il controllo;
  - versioni di PyTorch diverse;
  - ordine delle operazioni in virgola mobile.
- **Tempi.** I tempi di training si riportano sempre con il dispositivo. I tempi su CPU e su GPU
  non si confrontano tra loro.

### 8.2 Limiti noti dello stadio A

- **Epoche dimezzate per FT-Transformer.** A6 e A7 hanno usato 25 epoche massime invece delle 50
  pre-registrate, per il rimedio della regola di tempo: su CPU le stime erano 11,5 e 13,0 ore con
  50 epoche.
- **Epoche dimezzate anche per A4.** La stima di A4 (TabM con macro statali) era 8,2 ore con 100
  epoche, sopra le 8: per il rimedio del §4.5 ha usato 50 epoche massime. La configurazione
  scelta (2 × 256) ha usato tutte le 50 epoche (migliore la 46), quindi il limite è stato
  vincolante; A3 si era fermato per early stopping all'epoca 45 con 100 epoche massime. Il
  confronto A4 − A3 mescola l'effetto delle macro con quello del limite di epoche.
- **A6 senza plateau.** L'epoca migliore di A6 è la 22 su 25, senza early stopping e senza un
  plateau chiaro dell'AUC di validation. FT-Transformer potrebbe quindi essere **sottostimato**
  rispetto alla sua configurazione pre-registrata.
- **A7 con early stopping.** A7 (FT-Transformer con macro statali) si è fermato per early
  stopping all'epoca 17 su 25; l'epoca migliore è la 12. Per A7 il limite delle 25 epoche non
  è stato vincolante.
- **Tempo di A6 contaminato.** Il tempo di training di A6 (5,79 ore su CPU) include qualche
  minuto di contesa con prove diagnostiche nell'epoca 2, durata 1.009 s contro circa 828 s delle
  altre (addendum C.3). Il modello non cambia.

### 8.3 TabPFN (A5): campione e blocchi di predizione

**Campione.** La prova di tempo pre-registrata del §4.4 ha predetto 1.000 prestiti di validation
in 673 s, su CPU con 8 thread. Estrapolando ai due campioni da 50.000 servono 18,7 ore, sopra le
8, quindi si applica il rimedio: campioni da **20.000** prestiti, stima 7,5 ore.

**Controllo dei blocchi** (regola dell'addendum C, dettagli dall'addendum E.2):

- **Cosa si confronta.** Stesso modello di A5 (stesso contesto di 10.000 prestiti, seed 42).
  I primi 2.000 prestiti del campione di train fuori dal contesto si predicono in **2 chiamate
  da 1.000** e, in alternativa, dentro **un'unica chiamata da 10.000** insieme ad altri 8.000
  prestiti. Le PD si confrontano bit per bit.
- **Esito: PD non identiche.** Differisce il 99,9% dei prestiti, ma di poco:

  | Misura sui 2.000 prestiti | Valore |
  |---|---|
  | Differenza assoluta massima | 0,0037 |
  | Differenza assoluta media | 0,0004 |
  | 99° percentile della differenza | 0,0020 |
  | Correlazione delle PD | 0,99996 |
  | AUC con blocchi da 1.000 / da 10.000 | 0,6812 / 0,6815 (ΔAUC −0,0003) |
  | PD media con blocchi da 1.000 / da 10.000 | 0,1170 / 0,1172 |

  Le PD di TabPFN dipendono quindi, in piccola misura, da quali prestiti stanno nella stessa
  chiamata. La regola chiedeva l'identità bit per bit, quindi A5 usa blocchi da 1.000.
- **Ripetizione.** Ripetuto il 2026-12-12 con le PD salvate, il controllo dà la stessa
  differenza massima. Con blocchi da 1.000 le PD coincidono bit per bit con quelle di A5 già
  salvate per gli stessi prestiti: A5 è riproducibile.
- **Dove è documentato il blocco usato:**
  - regola: addendum C, commit `ba690c6` del 2026-12-11 alle 18:52:59, prima di A5;
  - esito del controllo: log `a5.log` alle 05:29:39 del 2026-12-12, poco prima dell'avvio di A5
    alle 05:29:55;
  - blocco effettivo: `predict_batch: 1000` in `timing.json`;
  - questa sezione: commit `e7f3ebe` del 2026-12-12 alle 05:36:58, ampliata con l'addendum E
    (commit `2243e36`).
- **Costo della regola.** La chiamata da 10.000 sarebbe stata circa 6 volte più veloce per
  prestito: 0,11 s contro 0,67 s.

### 8.4 TabPFN contro LightGBM sullo stesso contesto (descrittivo, addendum E.1)

Analisi non pre-registrata. Tutti e tre i modelli sono valutati sugli stessi 20.000 prestiti di
validation (tasso osservato 14,25%):

| Modello | Prestiti di training | Calibrazione | AUC | Gini | Brier |
|---|---|---|---|---|---|
| A5 TabPFN-3.5 (contesto) | 10.000 | Platt | 0,6740 | 0,3481 | 0,1164 |
| LightGBM sullo stesso contesto (266 alberi) | 10.000 | Platt | 0,6623 | 0,3246 | 0,1172 |
| A1 LightGBM completo (801 alberi) | 172.988 | isotonica | 0,6860 | 0,3719 | 0,1156 |

- **Specifica del LightGBM sul contesto.** Iperparametri congelati della Parte 1, stessi 10.000
  prestiti del contesto, numero di alberi con l'early stopping sulla validation come nella
  Parte 1, calibrazione Platt sugli stessi 20.000 prestiti.
- **A parità di dati** (10.000 prestiti), TabPFN discrimina meglio del LightGBM: Gini +0,023.
- **Con tutto il train**, il LightGBM supera TabPFN: Gini +0,024 di A1 su A5. Lo svantaggio di
  A5 rispetto ad A1 dipende quindi almeno in parte dal contesto limitato a 10.000 prestiti, che
  il §4.4 aveva indicato come limite del confronto.
- **Dati descrittivi:** la validation è servita a calibrazione ed early stopping, e non ci sono
  intervalli di confidenza. Il confronto formale A5 − A1 sul test è al §10.2.

### 8.5 Costo di inferenza

Stessi 20.000 prestiti di validation, tutto su CPU:

| Modello | Training | Inferenza su 20.000 prestiti | Per prestito | Dispositivo |
|---|---|---|---|---|
| A5 TabPFN-3.5 | 0,5 s (solo preprocessing del contesto) | **13.471 s (3,7 h)** | 674 ms | CPU, PyTorch 8 thread |
| LightGBM sul contesto | 1,9 s | 0,08 s | 0,004 ms | CPU, LightGBM 16 thread |
| A1 LightGBM completo | 9,8 s (solo la configurazione scelta) | 0,14 s | 0,007 ms | CPU, LightGBM 16 thread |

- **Ordine di grandezza.** TabPFN impiega circa **100.000 volte** il tempo di inferenza del
  LightGBM. Il calcolo del modello avviene tutto in predizione: ogni chiamata ricodifica il
  contesto.
- **Thread diversi.** TabPFN usa 8 thread (§A.5), LightGBM tutti i 16 thread logici come nella
  Parte 1. Il confronto non è a parità di risorse, ma una differenza di cinque ordini di
  grandezza non dipende dai thread.
- **Uso operativo.** Con questo costo, su CPU TabPFN non è praticabile per valutare un
  portafoglio di decine di migliaia di prestiti in tempi operativi.

### 8.6 Tabelle dello stadio A (train e validation, test non usato)

- [p2_stage_a_metrics.md](tables/p2_stage_a_metrics.md): AUC, Gini, KS e Brier di tutti i
  bracci, più A1 sugli stessi prestiti di A5;
- [p2_stage_a_calibration_validation.md](tables/p2_stage_a_calibration_validation.md):
  calibrazione per decili sulla validation 2014;
- [p2_timing.md](tables/p2_timing.md): tempi di training e inferenza, sempre con il dispositivo,
  le epoche massime e il blocco di predizione;
- [p2_a5_comparison_validation.md](tables/p2_a5_comparison_validation.md): A5, LightGBM sul
  contesto e A1 sugli stessi 20.000 prestiti (§8.4–8.5).

La validation 2014 è servita a tuning, early stopping e calibrazione: le sue metriche sono
descrittive. I confronti formali, sul test 2015 già osservato e con IC bootstrap, sono al
§10.

## 9. Parte 2: stadio B, livello della PD (backtest 2011–2014)

**Esito: negativo.** Il criterio di successo pre-registrato (§5.4 di `PREREGISTRATION_v2.md`)
non è superato su **nessuna** delle due condizioni. Il modello con le macro nazionali (B2)
sbaglia il livello del default più della PD di base senza aggiustamenti (B0) e più
dell'aggiustamento costante (B1).

Dati: solo train e validation (prestiti emessi 2007–2014). **Il test 2015 non è usato in questa
sezione**; l'applicazione secondaria al 2015 è al §10.5. Implementazione fissata
nell'addendum F (commit `e13bb8f`), prima di stimare; codice e tabelle nel commit `86cf366`.

### 9.1 Disegno

- **Modello** (§5.1): `logit(PD_adj) = logit(PD_base) + a + b'·macro_t`, regressione logistica
  con offset sui singoli prestiti, errori standard clusterizzati per mese di emissione.
- **PD di base fuori campione** (§5.2): per ogni anno *s* = 2010…2014 un LightGBM con gli
  iperparametri congelati della Parte 1 (801 alberi fissi, seed 42, stessi vincoli), stimato sui
  soli vintage < *s*; la PD di base è la sua PD grezza, non calibrata, sull'anno *s*.
  - **Verifica:** il modello per *s* = 2014 riproduce esattamente la PD grezza del LightGBM
    della Parte 1 sui 162.570 prestiti del 2014 (differenza massima 0).
- **Macro** (§3.4), real-time: `spf_unemp_chg` (segno atteso +), `baa_spread` (+),
  `payems_yoy` (−). Sempre tutte e tre, senza selezione.
- **Backtest a finestra crescente** (§5.3): per *t* = 2011…2014 stima sugli anni 2010…*t*−1,
  previsione sull'anno *t*. Modelli: B0 PD di base, B1 solo costante, B2 costante + macro.

**Perché il backtest parte dal 2010.** Il testo congelato fissa l'inizio senza motivarlo in una
frase dedicata: «Per ogni anno *s* = 2010, …, 2014 si ristima un LightGBM … sui soli vintage <
*s*» (§5.2) e «stima su tutti i prestiti emessi negli anni 2010, …, *t*−1» (§5.3). La scelta è
coerente con due elementi scritti prima di stimare, ma il collegamento è una lettura, non una
citazione:
- **vintage piccoli** (§2): «il 2007 ha 251 prestiti, il 2008 1.562 e il 2009 4.716». La PD di
  base di un anno richiede un modello stimato sui vintage precedenti: il 2010 è il primo anno con
  un modello di base stimato su un campione non trascurabile (6.529 prestiti del 2007–2009);
- **il 2011 è il primo anno prevedibile**: con PD di base dal 2010, la prima finestra di stima
  è il solo 2010, che il §5.3 segnala come fragile («La stima del 2011 si basa sui soli 12 mesi
  del 2010»).

Ne segue che la grande variazione macro del 2008–2009 resta fuori dal backtest (addendum A.1).

**Limite del disegno: esiti non real-time.** Le macro sono real-time, gli esiti no. Per
prevedere l'anno *t* il modello di livello è stimato sui default dei vintage fino a *t*−1, che
per prestiti a 36 mesi sono osservabili per intero solo intorno a *t*+2. Anche i modelli di base
rolling riusano gli iperparametri della Parte 1, scelti con l'early stopping sul 2014. Il
backtest è quindi fuori campione lungo i vintage, non in tempo reale. Questo favorisce B1 e B2,
che risultano comunque peggiori di B0: il risultato negativo ne esce rafforzato.

### 9.2 Tasso osservato e previsto per anno

| Anno | Prestiti | Osservato | B0 nessun aggiustamento | B1 costante | B2 macro |
|---|---|---|---|---|---|
| 2011 | 14.101 | 10,63% | 10,65% | 8,09% | 7,31% |
| 2012 | 43.470 | 13,58% | 12,72% | 11,44% | 15,42% |
| 2013 | 100.422 | 12,33% | 12,88% | 13,05% | 14,05% |
| 2014 | 162.570 | 13,73% | 13,05% | 12,77% | 11,40% |

La previsione del 2011 si basa sui soli 12 mesi del 2010 ed è fragile.

### 9.3 Errori, Brier e bootstrap

| Metrica (prestiti 2011–2014) | B0 | B1 | B2 |
|---|---|---|---|
| **Errore assoluto per anno, pesato per prestiti** (principale) | **0,63 pp** | 1,11 pp | 2,11 pp |
| Errore assoluto per anno, media semplice | 0,53 pp | 1,59 pp | 2,30 pp |
| Errore assoluto per mese, pesato per prestiti | 0,70 pp | 1,11 pp | 2,11 pp |
| Brier | 0,10921 | 0,10928 | 0,10982 |
| Log-loss | 0,3672 | 0,3678 | 0,3694 |

Per B1 e B2 l'errore per mese coincide con quello per anno: in ogni anno tutti i 12 mesi hanno
errore dello stesso segno, cioè l'aggiustamento sposta il livello dell'intero anno nella stessa
direzione.

**Bootstrap a blocchi per mese** (48 mesi 2011–2014, 1.000 ricampionamenti, seed 42, IC 95%
percentile; previsioni del backtest, modelli non ristimati):

| | Valore |
|---|---|
| Differenza di Brier B2 − B1 | **+0,00054** |
| IC al 95% | **[+0,00043; +0,00066]** |

**Criterio di successo (§5.4):**

| Condizione | Esito |
|---|---|
| 1. B2 ha l'errore principale più basso di B0 e di B1 | **non superata**: 2,11 pp contro 0,63 (B0) e 1,11 (B1) |
| 2. IC al 95% della differenza di Brier B2 − B1 tutto sotto zero | **non superata**: intervallo tutto sopra zero, B2 è significativamente peggiore |

**Calibrazione per decili** ([p2_stage_b_calibration.md](tables/p2_stage_b_calibration.md)):
la PD di base grezza è troppo ripida: sottostima i primi otto decili (fino a −1,1 pp), è quasi
in linea nel nono (+0,2 pp) e sovrastima l'ultimo (+3,3 pp). B1 e B2 spostano il livello ma non correggono la pendenza.

### 9.4 Coefficienti per finestra di stima

Coefficienti di B2, errori standard clusterizzati per mese tra parentesi; in grassetto i segni
opposti all'atteso con p < 0,05.

| Variabile | Segno atteso | 2010 (12 mesi) | 2010–11 (24) | 2010–12 (36) | 2010–13 (48) |
|---|---|---|---|---|---|
| costante | | −0,637 (0,849) | +1,050 (0,461) | +0,229 (0,541) | −0,828 (0,171) |
| `spf_unemp_chg` | + | −0,277 (0,586) | +1,213 (0,454) | +0,556 (0,258) | +0,086 (0,160) |
| `baa_spread` | + | +0,029 (0,209) | −0,167 (0,128) | −0,017 (0,149) | +0,264 (0,048) |
| `payems_yoy` | − | −0,053 (0,058) | **+0,127 (0,027)** | **+0,085 (0,024)** | **+0,054 (0,012)** |
| B1: costante | | −0,321 (0,037) | −0,128 (0,043) | +0,016 (0,025) | −0,026 (0,014) |

- `spf_unemp_chg`: segno atteso in 3 finestre su 4, significativo nelle finestre 2010–11 e
  2010–12, non nella più ampia.
- `baa_spread`: segno instabile; positivo e significativo solo nella finestra 2010–13.
- `payems_yoy`: **segno opposto all'atteso**, significativo, in tutte le finestre dal 2010–11.
  Riportato e non rimosso, come previsto dal §5.4.
- Tutte le tabelle: [p2_stage_b_by_year.md](tables/p2_stage_b_by_year.md),
  [p2_stage_b_metrics.md](tables/p2_stage_b_metrics.md),
  [p2_stage_b_coefficients.md](tables/p2_stage_b_coefficients.md),
  [p2_stage_b_by_month.md](tables/p2_stage_b_by_month.md).

### 9.5 Lettura dei risultati (ipotesi, non conclusioni)

Il backtest misura cosa succede, non perché. Le letture che seguono sono ipotesi compatibili
con i dati, che questo disegno non permette di verificare.

- **B0 è il migliore.** Un modello ristimato ogni anno sui vintage precedenti segue già il
  livello del default: l'errore medio di B0 è di 0,6 pp. Gli aggiustamenti stimati su pochi
  anni sembrano aggiungere rumore più che informazione. B1, per esempio, porta nel 2011 la
  correzione stimata sul solo 2010 (costante −0,32), che si rivela troppo forte.
- **Coefficienti instabili.** Il backtest copre circa quattro anni nella stessa fase del ciclo,
  una ripresa lenta: dopo il 2010 l'aspettativa SPF e lo spread BAA variano poco e la crescita
  del payroll sale lentamente. Era un limite dichiarato prima di stimare, nell'addendum A.1: «Il
  backtest 2011–2014 avrà quindi poca variazione temporale da sfruttare». Con 12–48 cluster
  mensili e poca variazione, i coefficienti cambiano segno e grandezza da una finestra all'altra.
- **Segno positivo del payroll.** È compatibile con almeno due spiegazioni non distinguibili qui:
  - criteri di concessione più larghi nelle fasi di crescita, per cui i vintage dei periodi
    buoni sono più rischiosi a parità di feature;
  - altri trend di Lending Club nello stesso periodo (crescita della piattaforma, mix di
    prodotto e di canali di funding), che il payroll, in salita costante, assorbe.

  È l'ipotesi alternativa scritta nel §1 prima dei dati: il livello del default tra vintage
  potrebbe dipendere soprattutto da scelte del lender che le macro non misurano.
- **Sottostima del 2015.** Nel backtest le macro non spiegano il livello del default, quindi
  non c'è evidenza che possano spiegare la sottostima del 2015 osservata nella Parte 1
  (14,89% osservato contro il 13,7% del LightGBM calibrato). Anche B0 sottostima il 2014 di
  circa 0,7 pp (13,05% contro 13,73%). La verifica sul 2015, risultato secondario e test già
  osservato, è al §10.5.

## 10. Parte 2: valutazione sul test 2015 (test già osservato)

> **Test già osservato.** Il test 2015 è stato usato nella Parte 1: il tasso di default
> (14,89%) e la sottostima del LightGBM (13,7%) erano noti prima della Parte 2 (§0 di
> `PREREGISTRATION_v2.md`). Tutti i risultati di questa sezione sono su un test **già
> osservato** e vanno letti con questa riserva.

**Procedura** (addendum G, commit `0ca2bd6`, scritto prima di caricare il test):
- **Congelamento:** SHA-256 di tutti i modelli, del dataset delle feature, delle tabelle macro e
  delle PD di base dello stadio B in `reports/prereg_v2_freeze.json`, committati prima del test.
- **Una sola esecuzione** di `python -m pd_model.final_p2 predict`: il 2026-12-12 dalle 18:03
  alle 21:59, senza interruzioni né `--resume`. Il marcatore impedisce una seconda esecuzione.
- **Metriche** calcolate dopo, solo dalle PD salvate, senza rileggere il test (`metrics`, dalle
  22:09 alle 22:29). Il codice era stato provato prima sulle PD di validation (`dryrun`).
- **Modifica al codice dopo il congelamento:** prima di calcolare le metriche si è aggiunta la
  scrittura della tabella per mese dello stadio B, richiesta da G.4 («errore per mese») ma non
  salvata. Nessun calcolo è cambiato.
- **PD calibrata** con il calibratore congelato di ciascun braccio: è la base di tutte le
  metriche e di tutti i confronti (G.2). La differenza di Gini sulle PD grezze è riportata
  accanto, solo come stima puntuale, senza intervallo.

### 10.1 Esito dei confronti primari

Differenze di Gini sul test, bootstrap accoppiato (stessi indici per i due modelli, 1.000
ricampionamenti, seed 42), IC percentile al **98,75%** (Bonferroni per 4, §4.7). Successo se la
differenza è > 0 e l'estremo inferiore dell'IC è > 0.

| Confronto | Domanda | Prestiti | Gini modello / A1 | Differenza (PD calibrata) | IC 98,75% | Differenza (PD grezza) | Differenza sulla validation | Esito |
|---|---|---|---|---|---|---|---|---|
| A3 − A1 (TabM) | D1 | 283.026 | 0,3825 / 0,3754 | **+0,0071** | [+0,0047; +0,0096] | +0,0067 | −0,0013 | criterio superato; **rilevanza pratica limitata**, **non robusto** |
| A6 − A1 (FT-Transformer) | D1 | 283.026 | 0,3768 / 0,3754 | +0,0014 | [−0,0014; +0,0042] | +0,0010 | −0,0056 | non superato |
| A5 − A1 (TabPFN, stessi prestiti) | D1 | 20.000 | 0,3552 / 0,3798 | **−0,0245** | [−0,0387; −0,0101] | −0,0246 | −0,0239 | non superato: A5 **significativamente peggiore** |
| A2 − A1 (macro statali) | D2 | 283.026 | 0,3754 / 0,3754 | +0,00004 | [−0,0010; +0,0010] | −0,0003 | −0,0014 | non superato |

- **A3 − A1: il criterio di successo pre-registrato è superato.** TabM discrimina meglio del
  LightGBM della Parte 1 sul test: +0,0071 di Gini, con l'estremo inferiore dell'IC al 98,75%
  sopra zero (+0,0047). È l'unico confronto primario che lo supera. Le cautele:
  - **guadagno sotto 0,01 di Gini:** «statisticamente significativa ma di rilevanza pratica
    limitata», secondo la regola pre-registrata;
  - **segno opposto sulla validation 2014** (−0,0013): il miglioramento è **non robusto** (G.3);
  - **costo:** il training di A3 ha richiesto 4,8 ore su CPU (17.165 s, griglia di 4
    configurazioni), contro circa 10 s per A1 (9,8 s, solo la configurazione scelta; l'intera
    griglia della Parte 1, rifatta per A2, richiede 50 s).
- **A3 − A1: cosa era già osservato.** Il test 2015 era già stato osservato **solo per A1**,
  nella Parte 1. TabM è stato specificato, addestrato e congelato prima di vedere il test, e le
  sue PD sul 2015 sono state calcolate una sola volta. La riserva del «test già osservato»
  riguarda la scelta del disegno della Parte 2, fatta conoscendo il tasso e la sottostima del
  2015, non le predizioni di TabM.
- **A3 − A1: una possibile spiegazione (ipotesi, non conclusione).** TabM sembra meno
  sovradattato del LightGBM: Gini sul train 0,439 contro 0,461, con Gini di validation quasi
  uguali (0,3700 contro 0,3713). Un modello che aderisce meno al train potrebbe perdere meno su
  un anno con drift come il 2015. Questo disegno non permette di verificarlo.
- **A6 − A1.** Nessuna differenza significativa. Resta il limite del §8.2: FT-Transformer è
  stato addestrato con 25 epoche invece di 50 e A6 non ha raggiunto un plateau.
- **A2 − A1.** Le macro statali non cambiano la discriminazione del LightGBM: differenza
  praticamente nulla, con segno diverso tra PD calibrata (+0,00004) e grezza (−0,0003).
- **PD grezza e calibrata.** Sulle PD grezze le stime puntuali hanno lo stesso ordine di
  grandezza (senza IC); solo A2 − A1 cambia segno, restando praticamente nulla.

**Ipotesi del §1:**

| Ipotesi | Testo pre-registrato (sintesi) | Esito sul test già osservato |
|---|---|---|
| H1a | né TabM né FT-Transformer superano il LightGBM in modo significativo; un eventuale guadagno sarebbe < 0,01 | **respinta per TabM** (significativa, +0,0071), con un guadagno sotto 0,01 come previsto e non robusto; **non smentita per FT-Transformer** (nessuna differenza significativa, con 25 epoche e senza plateau) |
| H1b | TabPFN su CPU, con contesto limitato, non supera il LightGBM | **confermata**: A5 è significativamente peggiore |
| H2 | le macro statali migliorano poco, guadagno positivo ma < 0,005 | **non confermata**: stima puntuale positiva e sotto 0,005 (+0,00004), ma l'IC al 98,75% [−0,0010; +0,0010] include zero; vedi anche i confronti secondari |

### 10.2 A5 − A1: cosa misura il risultato

- **Configurazione, non modello.** Come scritto al §4.4 prima dei dati, TabPFN-3.5 gira su CPU
  con un contesto di **10.000 prestiti del train**, contro i **172.988** usati da A1. Il
  confronto è sullo stesso campione fisso di 20.000 prestiti del test (tasso osservato 15,04%).
  L'esito negativo misura **TabPFN in questa configurazione su CPU**, non TabPFN in generale:
  con una GPU e un contesto più grande il confronto potrebbe dare un esito diverso, e questo
  progetto non lo verifica.
- **Lettura complementare: addendum E.1 (§8.4).** Sui 20.000 prestiti di validation, un
  LightGBM addestrato sugli **stessi 10.000 prestiti del contesto** aveva un Gini di 0,3246,
  contro 0,3481 di TabPFN (+0,023 per TabPFN). A parità di dati TabPFN discriminava quindi
  meglio del LightGBM; lo svantaggio contro A1 dipende almeno in parte dalla dimensione del
  contesto. È un confronto descrittivo sulla validation, senza intervalli, e **non è stato
  ripetuto sul test**, che si usa una sola volta e solo per i confronti dell'addendum G.
- **Coerenza.** La differenza sul test (−0,0245) è quasi uguale a quella sulla validation
  (−0,0239).
- **Costo.** 13.650 s (3,8 ore) su CPU per 20.000 prestiti del test, contro 1,5 s di A1 per
  283.026 prestiti (§10.6).
- **Nota dell'autore sulla classificazione di A5.** «Prima del congelamento avevo deciso di
  trattare TabPFN come analisi esplorativa, dato il contesto limitato a 10.000 prestiti. La
  decisione è stata presa in una discussione non registrata nel repository e non è stata
  trascritta nel testo congelato. Mi sono accorto della discrepanza prima di calcolare le
  metriche sul test e ho scelto di seguire il testo congelato.» Il §4.7 elenca A5 − A1 tra i
  quattro confronti primari: A5 − A1 resta primario e la correzione di Bonferroni resta per 4
  confronti. **Nessuna deviazione.**

### 10.3 Confronti secondari e informativi (IC al 95%)

| Confronto | Tipo | Differenza (PD calibrata) | IC 95% | Differenza (PD grezza) | Differenza sulla validation | Lettura |
|---|---|---|---|---|---|---|
| A4 − A3 (TabM con / senza macro) | secondario | +0,0009 | [+0,00003; +0,0018] | +0,0009 | −0,0011 | significativa, rilevanza limitata, non robusta |
| A7 − A6 (FT-Transformer con / senza macro) | secondario | **−0,0092** | [−0,0113; −0,0069] | −0,0092 | −0,0081 | le macro **peggiorano** FT-Transformer |
| A2s − A1 (macro come scarto, addendum A.4) | informativo | +0,0016 | [+0,0008; +0,0025] | +0,0012 | −0,0016 | significativa, rilevanza limitata, non robusta |
| A2s − A2 | informativo | +0,0016 | [+0,0009; +0,0023] | +0,0016 | −0,0002 | significativa, rilevanza limitata, non robusta |

- **Macro statali (D2) nel complesso.** Nessun guadagno rilevante: con LightGBM nullo, con TabM
  piccolo e non robusto, con FT-Transformer negativo e significativo. La forma «scarto dalla
  media nazionale» (A2s) dà un guadagno piccolo, che sulla validation aveva segno opposto.
- **A4.** A4 è stato addestrato con 50 epoche massime invece di 100 (§8.2): A4 − A3 mescola
  l'effetto delle macro con quello del limite di epoche.
- **A7.** Il peggioramento di FT-Transformer con le macro si vedeva già sulla validation. A7 si
  è fermato per early stopping all'epoca 17 (§8.2); con poche epoche le feature aggiuntive
  possono pesare sull'addestramento, ma questo disegno non permette di verificarlo.

### 10.4 Metriche per braccio

PD calibrata, IC bootstrap al 95% del Gini (1.000 ricampionamenti dei prestiti, seed 42), PSI
della PD tra train e test.

| Braccio | Prestiti | AUC | Gini [IC 95%] | Gini PD grezza | KS | Brier | PD media | PSI |
|---|---|---|---|---|---|---|---|---|
| A1 LightGBM (Parte 1) | 283.026 | 0,6877 | 0,3754 [0,3702; 0,3808] | 0,3757 | 0,2716 | 0,11963 | 13,68% | 0,011 |
| A2 LightGBM + macro statali | 283.026 | 0,6877 | 0,3754 [0,3702; 0,3810] | 0,3754 | 0,2710 | 0,11968 | 13,53% | 0,007 |
| A2s LightGBM + macro come scarto | 283.026 | 0,6885 | 0,3770 [0,3718; 0,3823] | 0,3770 | 0,2719 | 0,11963 | 13,55% | 0,007 |
| A3 TabM | 283.026 | 0,6912 | 0,3825 [0,3771; 0,3875] | 0,3825 | 0,2775 | 0,11936 | 13,81% | 0,011 |
| A4 TabM + macro statali | 283.026 | 0,6917 | 0,3834 [0,3782; 0,3885] | 0,3834 | 0,2775 | 0,11941 | 13,55% | 0,007 |
| A6 FT-Transformer | 283.026 | 0,6884 | 0,3768 [0,3713; 0,3819] | 0,3768 | 0,2749 | 0,11957 | 13,77% | 0,004 |
| A7 FT-Transformer + macro statali | 283.026 | 0,6838 | 0,3676 [0,3624; 0,3727] | 0,3676 | 0,2650 | 0,12006 | 13,43% | 0,002 |
| A5 TabPFN-3.5 (campione) | 20.000 | 0,6776 | 0,3552 [0,3342; 0,3762] | 0,3552 | 0,2499 | 0,12120 | 14,25% | 0,018 |
| A1 sugli stessi 20.000 prestiti | 20.000 | 0,6899 | 0,3798 [0,3604; 0,4007] | 0,3798 | 0,2787 | 0,12036 | 13,75% | 0,013 |

Tasso osservato: 14,89% sui 283.026 prestiti, 15,04% sul campione di A5. Il PSI di A5 usa come
train il campione di 10.000 prestiti fuori dal contesto (G.3).

- **Stabilità.** PSI della PD sotto 0,02 per tutti i bracci: **stabile** con le soglie della
  Parte 1 (< 0,1).
- **Calibrazione: tutti sottostimano.** PD media tra 13,4% e 14,3% contro il 14,89% osservato.
  Per decili ([p2_test_calibration.md](tables/p2_test_calibration.md)) la PD è sotto il tasso
  osservato in 10 decili su 10 per A1, A3, A4, A6 e A7, in 9 su 10 per A2 e A2s e in 8 su 10 per
  A5, con scarti massimi tra 1,6 e 2,6 pp. È la stessa sottostima del 2015 vista nella Parte 1:
  nessun braccio dello stadio A la corregge, e nessuno era stato costruito per farlo.

### 10.5 Stadio B sul 2015 (risultato secondario)

Non entra in nessun criterio di successo (G.4). B1 e B2 sono stimati sulla finestra 2010–2014
(329.029 prestiti, 60 mesi) con le PD di base rolling-origin di P2-3 e applicati ai prestiti
del 2015 con le macro real-time del 2015. B0 è la PD grezza del LightGBM della Parte 1. Le
PD di base del backtest vengono da modelli stimati fino all'anno precedente; quella del 2015 dal
LightGBM della Parte 1, stimato fino al 2013: i numeri del 2015 non sono del tutto omogenei con
quelli del backtest.

| Modello | PD media | Errore contro 14,89% | Errore per mese, pesato | Brier | Log-loss |
|---|---|---|---|---|---|
| B0 nessun aggiustamento | 13,04% | −1,84 pp | 1,84 pp | 0,11985 | 0,3936 |
| B1 costante | 13,24% | −1,65 pp | 1,65 pp | 0,11978 | 0,3933 |
| B2 macro | **13,71%** | **−1,18 pp** | **1,18 pp** | **0,11965** | **0,3927** |
| *Riferimento: LightGBM calibrato della Parte 1* | *13,7%* | *−1,2 pp* | | | |

- **Tutti sottostimano in tutti i 12 mesi** del 2015
  ([p2_stage_b_2015_by_month.md](tables/p2_stage_b_2015_by_month.md)). B2 riduce l'errore, ma
  resta sotto il tasso osservato di oltre 1 pp e arriva circa al livello del LightGBM calibrato
  della Parte 1.

**Coefficienti sulla finestra 2010–2014** (errori standard clusterizzati per mese):

| Variabile | Segno atteso | Coefficiente (e.s.) | p |
|---|---|---|---|
| B1: costante | | +0,018 (0,012) | 0,12 |
| B2: costante | | −0,057 (0,136) | 0,68 |
| `spf_unemp_chg` | + | −0,024 (0,149) | 0,87 |
| `baa_spread` | + | −0,021 (0,034) | 0,53 |
| `payems_yoy` | − | **+0,078 (0,016)** | < 0,001 |

**Lettura (ipotesi, non conclusioni).** Il miglioramento di B2 sul 2015 **non conferma H3**:
- le due variabili con il segno atteso positivo hanno segno opposto e non sono significative;
- l'unico coefficiente significativo, la crescita del payroll, ha **segno opposto
  all'atteso**, come in tutte le finestre del backtest dal 2010–11 (§9.4);
- nel 2015 la crescita del payroll è la più alta del periodo (media 2,14% contro 1,74% nel
  2014), quindi il coefficiente positivo alza la PD. B2 si avvicina al tasso osservato per
  questa via.

È compatibile con l'ipotesi alternativa del §1 e con la lettura del §9.5: il payroll, in
salita costante, assorbe un trend del livello del default tra vintage, non un effetto macro.
Il risultato principale dello stadio B resta il backtest 2011–2014 (§9), **negativo**: lì B2
era il peggiore dei tre.

### 10.6 Tempi di inferenza sul test

Tutti su CPU ([p2_test_timing.md](tables/p2_test_timing.md)):

| Braccio | Prestiti | Tempo | Dispositivo |
|---|---|---|---|
| A1, A2, A2s | 283.026 | 1,4–1,6 s | LightGBM, 16 thread |
| A3, A4 | 283.026 | 22 s, 16 s | PyTorch, 8 thread |
| A6, A7 | 283.026 | 235 s, 253 s | PyTorch, 8 thread |
| A5 | 20.000 | 13.650 s (3,8 h) | PyTorch, 8 thread, blocchi da 1.000 |

Con le 3,7 ore sui 20.000 prestiti di validation, A5 resta dentro le 8 ore del §4.5.

### 10.7 Tabelle

- [p2_test_metrics.md](tables/p2_test_metrics.md): metriche per braccio, IC del Gini, PSI;
- [p2_test_comparisons.md](tables/p2_test_comparisons.md): tutti i confronti con IC, differenza
  sulla PD grezza e sulla validation, regole di lettura;
- [p2_test_calibration.md](tables/p2_test_calibration.md): calibrazione per decili;
- [p2_test_timing.md](tables/p2_test_timing.md): tempi di inferenza;
- [p2_stage_b_2015.md](tables/p2_stage_b_2015.md),
  [p2_stage_b_2015_coefficients.md](tables/p2_stage_b_2015_coefficients.md),
  [p2_stage_b_2015_calibration.md](tables/p2_stage_b_2015_calibration.md),
  [p2_stage_b_2015_by_month.md](tables/p2_stage_b_2015_by_month.md): stadio B sul 2015.

## Errata dopo la revisione del 2026-12-18

Dopo la pubblicazione il repository è stato rivisto per intero: numeri ricalcolati dalle
previsioni salvate, codice, metodo e testi. Le metriche e il bootstrap ricalcolati coincidono
all'ultima cifra con quelli salvati, e nessuna conclusione cambia. Le correzioni sono soltanto
nei testi, nelle tabelle generate e nei titoli delle figure: **nessun modello è stato
riaddestrato o modificato** e gli hash di freeze restano validi.

**Difetto di implementazione (dichiarato, non corretto).**
- **Scorecard: bin speciali e mancanti a WoE 0.** `woe_transform` usa i default di
  `optbinning` (`metric_missing=0`, `metric_special=0`). I valori mancanti e «non raccolti»
  ricevono quindi WoE 0 (la media della popolazione), non il WoE empirico del loro bin, contro
  quanto dichiarato nel §3 e nella pre-registrazione (§6.1, B1). Il bin esiste nel binning e
  conta nell'IV usato per la selezione, ma il modello non usa il suo WoE.
  - Righe toccate: 38,4% del train, 10,5% della validation, 12,0% del test.
  - Sensitività a posteriori, stessi binning e stesse 17 variabili con il WoE empirico: Gini
    della scorecard (PD non calibrata) 0,329 sul train, 0,324 sulla validation e 0,337 sul test,
    contro 0,332, 0,326 e 0,340 del modello congelato. La scorecard resta sotto il `sub_grade`
    (0,357), e in quella variante `mort_acc` prende il segno sbagliato.
  - Il LightGBM non è toccato: usa i valori mancanti in modo nativo.
  - La tabella dei punti (`tables/m4_scorecard_points.md`) mostrava per questi bin punti
    calcolati con il WoE empirico, diversi da quelli assegnati dal modello. Ora riporta il WoE
    applicato (colonna `WoE_applied`) e i punti effettivi; un test verifica che la somma dei punti
    riproduca lo score anche sui valori mancanti.

**Limiti non dichiarati, ora aggiunti.**
- Backtest dello stadio B con esiti non real-time e iperparametri scelti sul 2014 (§9.1);
  offset del 2015 costruito in modo diverso da quello del backtest (§10.5).
- A4 addestrato con 50 epoche massime per la regola di tempo, con il limite vincolante: il
  confronto A4 − A3 ne è influenzato (§8.2, §10.3).
- L'EDA aveva calcolato PSI e distribuzioni delle feature (senza target) anche sul 2015: la
  formula «prima di qualunque analisi dei dati di test» della pre-registrazione va letta come
  «prima di valutare qualunque modello e di usare il target del test» (nota di revisione in
  `PREREGISTRATION.md`).

**Numeri corretti (arrotondamenti o citazioni).**
- Limite superiore dell'IC della differenza LightGBM − `sub_grade`: +0,023 (0,02348), non
  +0,024.
- KS di validation del benchmark 0,236; AUC di train del LightGBM calibrato 0,730; PSI
  train → validation della PD del LightGBM 0,007; PSI train → test di `dti` 0,084.
- Effetto della calibrazione sul 2015: da −1,8 a −1,2 punti; Gini intra-grade del benchmark per
  il grade C 0,067; aggiunti i grade F e G alla tabella intra-grade.
- Vantaggio in validation del LightGBM calibrato 0,053 (0,052 non calibrato).
- TabPFN contro il LightGBM sullo stesso contesto: +0,023, non +0,024. Brier di A7 0,12006. PD
  media di B0 sul 2015 13,04%. Prestiti del test con DTI > 35: 9.714.
- Il coefficiente del payroll ha il segno opposto all'atteso dalla finestra 2010–11 in poi, non
  in tutte le finestre.

**Formulazioni rese più precise.**
- «Test usato una sola volta» diventa «valutato una sola volta per la Parte 1», con il riuso
  nella Parte 2 dichiarato.
- «Statisticamente chiaro, economicamente modesto» diventa «l'intervallo esclude lo zero, ma il
  guadagno è modesto»: il valore economico non è misurato. La lettura del bootstrap è
  circoscritta alla variabilità campionaria dei prestiti del 2015.
- La calibrazione isotonica non inverte l'ordine ma può creare pari merito.
- IFRS 9: le PD per gli accantonamenti devono essere point-in-time e forward-looking, senza
  margini di prudenza. La ricalibrazione su media di lungo periodo con MoC riguarda il capitale.
  Categorie del MoC allineate alle linee guida EBA sulla stima della PD (A: carenze di dati e di
  metodo; B: cambi di policy o di contesto; C: errore di stima generale).
- Ipotesi H1a per FT-Transformer «non smentita» invece di «confermata»; verdetto esplicito per
  H2 («non confermata»).
- Indipendenza: il rapporto è scritto dallo sviluppatore e non è una convalida indipendente.
