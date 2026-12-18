# Pre-registrazione — Modello PD Lending Club

- **Data di registrazione:** 2026-12-10
- **Commit di riferimento:** primo commit `5940c9f`; freeze prima del test: tag `prereg-freeze`
  (`8d5a3f0`). Cronologia completa al §11.
- **Stato:** scelte fissate prima di qualunque analisi dei dati di test (vintage 2015).

> **Abstract (EN).** This document fixes, before any look at the test data, the perimeter, target,
> out-of-time split, forbidden variables, models, metrics and success criterion of the PD model.
> Any later deviation must be recorded in the "Deviazioni" section with its motivation.

Regola generale: il test set (vintage 2015) viene usato **una sola volta**, al milestone 5. Nessuna
scelta può dipendere da esso. Se il risultato è deludente, lo si documenta: non si torna a
modificare il modello.

Seed fisso: **42**, usato ovunque.

---

## 1. Perimetro

| Regola | Valore |
|---|---|
| Durata | solo `term == 36 months` |
| Vintage | `issue_d` dal 2007-06 al 2015-12 inclusi |
| Credit policy | escluse le righe con status "Does not meet the credit policy. Status: …" |

Motivazione dei vintage: con una durata di 36 mesi, tutti i prestiti emessi entro il 2015-12 sono
scaduti entro lo snapshot (2018Q4), quindi lo stato finale è osservato. I vintage successivi
introdurrebbero bias di censura: le insolvenze precoci emergono prima dei rimborsi completi.

**Risultati** (conteggi per filtro, milestone 2; fonte: `data/interim/ingestion_counts.json`).
I filtri sono applicati in quest'ordine; ogni riga conta le esclusioni sulle righe rimaste dal filtro precedente.

| Passo | Righe | Dettaglio |
|---|---:|---|
| Righe lette dal CSV | 2.260.701 | |
| Righe non-prestito (righe di riepilogo del file Kaggle) | −33 | senza `loan_amnt` né `issue_d` |
| Prestiti in ingresso al perimetro | 2.260.668 | |
| Righe non valide (`issue_d`, `term` o `loan_status` mancanti) | −0 | |
| Durata diversa da 36 mesi | −650.914 | tutte `60 months` |
| Vintage fuori 2007-06..2015-12 | −988.585 | 2016: 323.495; 2017: 320.419; 2018: 344.671 |
| "Does not meet the credit policy" | −2.438 | Status: Fully Paid 1.789; Status: Charged Off 649 |
| Stato non finale (vedi §2) | −147 | |
| **Perimetro finale** | **618.584** | |

## 2. Target

- `default = 1` se `loan_status` ∈ {"Charged Off", "Default"}
- `default = 0` se `loan_status` = "Fully Paid"
- altri stati (Current, Late, In Grace Period, …) esclusi e contati. Attesa: pochissimi.

**Risultati** (milestone 2):
- righe escluse per stato non finale: **147** (0,02% del perimetro): Current 72, Late (31-120 days) 61,
  In Grace Period 9, Late (16-30 days) 5. Tutte emesse nel 2015; nessuna esclusione nei vintage 2007–2014.
- verifica per mese di emissione 2015 (soglia di allerta fissata: 1% del mese):

  | Mese | Prestiti (prima del filtro) | Non finali | % |
  |---|---:|---:|---:|
  | 2015-01 | 23.632 | 1 | 0,004 |
  | 2015-02 | 16.023 | 0 | 0,000 |
  | 2015-03 | 16.914 | 0 | 0,000 |
  | 2015-04 | 23.619 | 0 | 0,000 |
  | 2015-05 | 21.539 | 0 | 0,000 |
  | 2015-06 | 19.064 | 0 | 0,000 |
  | 2015-07 | 30.866 | 2 | 0,006 |
  | 2015-08 | 23.939 | 1 | 0,004 |
  | 2015-09 | 18.767 | 2 | 0,011 |
  | 2015-10 | 33.202 | 16 | 0,048 |
  | 2015-11 | 25.269 | 27 | 0,107 |
  | 2015-12 | 30.339 | 98 | 0,323 |

  Il massimo (dicembre 2015, 0,32%, di cui 47 "Late (31-120 days)") resta sotto la soglia dell'1%: la
  regola di esclusione resta quella pre-registrata, senza riclassificare i "Late" come default né
  accorciare il test. Il possibile effetto (lieve sottostima del default negli ultimi mesi del 2015)
  è trascurabile e documentato qui.
- tasso di default complessivo: **13,90%** (85.955 default su 618.584).

## 3. Split out-of-time

| Set | Vintage (`issue_d`) | Uso |
|---|---|---|
| Train | 2007–2013 | stima |
| Validation | 2014 | tuning iperparametri, early stopping, calibrazione, scelta del binning |
| Test | 2015 | valutazione finale, una sola volta |

**Risultati** (righe e tasso di default per set, milestone 2):

| Set | Vintage | Righe | Default | Tasso |
|---|---|---:|---:|---:|
| Train | 2007–2013 | 172.988 | 21.508 | 12,43% |
| Validation | 2014 | 162.570 | 22.315 | 13,73% |
| Test | 2015 | 283.026 | 42.132 | 14,89% |

Tasso di default per anno di emissione:

| Anno | Righe | Default | Tasso |
|---|---:|---:|---:|
| 2007 | 251 | 45 | 17,93% |
| 2008 | 1.562 | 247 | 15,81% |
| 2009 | 4.716 | 594 | 12,60% |
| 2010 | 8.466 | 842 | 9,95% |
| 2011 | 14.101 | 1.499 | 10,63% |
| 2012 | 43.470 | 5.903 | 13,58% |
| 2013 | 100.422 | 12.378 | 12,33% |
| 2014 | 162.570 | 22.315 | 13,73% |
| 2015 | 283.026 | 42.132 | 14,89% |

**Nota sul drift del tasso di default.** Il tasso di default cresce da train (12,4%) a validation
(13,7%) a test (14,9%). Il tasso aggregato del test è noto dal log di ingestione; nessun modello è
stato ancora valutato sul test. Conseguenze dichiarate ora:
- un modello calibrato su train/validation tenderà a **sottostimare** la PD media sul 2015;
- la calibrazione viene stimata **solo sulla validation 2014** e **non verrà corretta dopo aver visto
  il test** (niente ricalibrazione, aggiustamento dell'intercetta o scelta del metodo di calibrazione
  sul 2015). L'eventuale scostamento tra PD prevista e tasso osservato sul test verrà riportato come
  risultato di calibrazione out-of-time, non corretto.

**Nota sul doppio uso della validation.** La validation 2014 serve sia per l'**early stopping** del
LightGBM (e per il tuning degli iperparametri e la scelta del binning) sia per stimare la
**calibrazione** (isotonic o Platt). Le metriche sulla validation sono quindi ottimistiche e non
vanno lette come stima della performance fuori campione: quella è affidata solo al test 2015. Non
si usa un ulteriore campione di calibrazione separato, per non sottrarre vintage al train o al test.

## 4. Variabili vietate

### 4.1 Leakage (non note all'erogazione)
`total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`,
`recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`,
`last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `out_prncp`, `out_prncp_inv`,
`pymnt_plan`, `loan_status` (dopo la costruzione del target),
`orig_projected_additional_accrued_interest`, `payment_plan_start_date`, `deferral_term`,
tutte le colonne che iniziano con `hardship_`, `settlement_`, `debt_settlement`.

### 4.2 Identificativi e testo libero
`id`, `member_id`, `url`, `desc`, `title`, `emp_title`, `zip_code`.

Un test automatico fallisce se una di queste colonne compare tra le feature.

## 5. Variabili del lender

`grade`, `sub_grade` e `int_rate` sono output del modello di Lending Club.
- Il **modello principale non le usa**: lo score deve essere indipendente.
- `sub_grade` è il **benchmark**. Se il modello principale non lo batte in Gini sul test, lo si
  dichiara come risultato negativo.

## 6. Feature derivate

- `fico_mid` = media di `fico_range_low` e `fico_range_high`
- `credit_history_months` = mesi tra `earliest_cr_line` e `issue_d`
- `loan_to_income` = `loan_amnt` / `annual_inc`
- `installment_to_income` = `installment` · 12 / `annual_inc`
- `revol_util` numerica
- `emp_length` in anni numerici, con categoria "missing"
- colonne `mths_since_*` e simili: un valore mancante significa "evento mai avvenuto". Non si
  imputano con la media: si usa un flag o una categoria dedicata.

### 6.1 Decisioni sulle variabili approvate il 2026-12-10

Approvate dopo l'EDA (`reports/eda_summary.md`), che ha usato il target solo sul train, e **prima di
stimare qualunque modello**.

**Escluse dalle feature** (le colonne restano nei dati):
- E1: costanti o vuote: `term`, `policy_code`, `disbursement_method`, `sec_app_*`, `revol_bal_joint`.
- E2: campi delle richieste cointestate (`application_type`, `annual_inc_joint`, `dti_joint`,
  `verification_status_joint`): i 239 prestiti `Joint App` sono tutti nel test. Restano nel
  perimetro e sono valutati con i campi individuali.
- E3: le 14 variabili introdotte a dicembre 2015, assenti in train e validation.
- E4: `installment`, `installment_to_income` (deviazione D1, §10).
- E5: `funded_amnt`, `funded_amnt_inv`: ridondanti con `loan_amnt` o legati alla domanda degli
  investitori.
- E6: `initial_list_status`: canale di funding, PSI 0,77, IV ≈ 0.
- E7: `verification_status`: è una decisione del lender che riflette la sua valutazione del
  rischio (il lender sceglie quali redditi verificare), quindi rientra nella regola sulle variabili
  del lender (§5). Nel train i prestiti verificati sono più rischiosi (13,0% contro 12,0%): IV 0,0016.
- E8: `num_tl_120dpd_2m`: IV ≈ 0, PSI 0,15 anche senza il blocco di missing.
- E9: `addr_state`: IV 0,015 < 0,02. Esclusa come feature da entrambi i modelli, ma **la colonna
  resta nei dati** (servirà per il join con i dati macro per stato).
- Le colonne grezze sostituite da feature derivate: `fico_range_low`, `fico_range_high`
  (→ `fico_mid`), `earliest_cr_line` (→ `credit_history_months`), `emp_length` (→ `emp_length_years`).

**Le 37 variabili del bureau introdotte nel 2012 (B1, scelta definitiva del modello principale).**
Si usa il train 2007–2013 completo. Se un valore manca e il prestito è stato emesso prima del mese
di disponibilità della variabile (2012-04, 2012-06, 2012-08, 2012-09 o 2012-11, dalla tabella
`reports/tables/eda_missing_availability.md`), il missing è codificato come **"non raccolto"**,
distinto dal missing strutturale o vero:
- scorecard: codice speciale di `optbinning`, con un bin proprio;
- LightGBM: valore mancante più un flag `not_collected_<mese>` per ciascun mese di disponibilità.

**Trasformazioni:**
- T1: `home_ownership` OTHER/NONE/ANY → OTHER.
- T2: `purpose` `educational`, `renewable_energy`, `wedding` → `other`.
- T3: `emp_length` in anni più un flag `emp_length_missing`; il raggruppamento in classi è lasciato
  al binning.
- T4: `dti` ≥ 999 → mancante (valore sentinella).
- T5: rapporti sul reddito mancanti se `annual_inc` ≤ 0.
- T6: flag di missing strutturale `<col>_missing` per `mths_since_*`, `mo_sin_*`, `bc_util`,
  `bc_open_to_buy`, `percent_bc_gt_75` (vale 1 solo per i missing raccolti, non per quelli "non
  raccolti").

## 7. Modelli

| # | Modello | Specifica |
|---|---|---|
| 1 | Benchmark | PD media osservata per `sub_grade` sul train |
| 2 | Scorecard | binning ottimale + WoE (`optbinning`); selezione con IV > 0,02 e \|ρ\| < 0,7; regressione logistica; segni dei coefficienti coerenti col significato economico; scala a 600 punti a odds 50:1 (good:bad), PDO = 20 |
| 3 | LightGBM | early stopping sulla validation; vincoli di monotonia: `fico_mid` (−), `dti` (+), `loan_to_income` (+), ~~`installment_to_income` (+)~~ (rimossa, D1), `revol_util` (+), `inq_last_6mths` (+) |
| 4 | Calibrazione | isotonic o Platt stimata sulla validation; confronto delle curve prima e dopo |
| 5 | Spiegabilità | SHAP sul LightGBM: importanza globale + 3 esempi individuali |

### 7.1 Regole fissate il 2026-12-10, prima del training

- **Tuning del LightGBM:** griglia `num_leaves` ∈ {15, 31, 63} × `min_child_samples` ∈ {200, 1000};
  `learning_rate` 0,03; early stopping dopo 100 round senza miglioramento dell'AUC sulla validation.
  Si sceglie la combinazione con l'AUC di validation più alta.
- **Scorecard, segni:** l'IV e il trend di ogni variabile vengono dal binning ottimale sul train.
  - Una variabile con direzione economica attesa (elenco in `config.EXPECTED_DIRECTION`) il cui
    trend osservato sul train è opposto viene esclusa prima della logistica.
  - Dopo la stima, le variabili con un coefficiente di segno sbagliato vengono rimosse una alla volta
    (prima la violazione più grande) e la logistica viene stimata di nuovo.
- **Calibrazione:** scorecard e LightGBM vengono entrambi calibrati sulla validation 2014. Per
  ciascun modello si sceglie tra isotonic e Platt in base al Brier medio di una cross-validation a 5
  fold sulla validation (seed 42); il metodo scelto viene poi stimato su tutta la validation.
- **Scelta del modello principale:** tra scorecard e LightGBM, quello con il Gini più alto sulla
  validation (PD non calibrata; la calibrazione non cambia l'ordinamento). Se la differenza è
  inferiore a 0,01 si sceglie la scorecard, più interpretabile. Il risultato di B2 non entra in
  questa scelta.

**Modello principale (dichiarato il 2026-12-10, al termine del milestone 4, prima di aprire il
test): LightGBM, calibrato con isotonic sulla validation.** Il Gini sulla validation della PD non
calibrata è 0,370 per il LightGBM e 0,326 per la scorecard; la differenza (0,044) supera la soglia
di 0,01 del §7.1. Il risultato di B2 non è entrato nella scelta. La scorecard resta come modello
interpretabile di confronto.

**Risultati** (milestone 4, solo train e validation):
- **Variabili selezionate dalla scorecard** (17 su 60 candidate; tabelle
  `reports/tables/m4_scorecard_*.md`): `fico_mid`, `annual_inc`, `bc_open_to_buy`,
  `tot_hi_cred_lim`, `loan_to_income`, `acc_open_past_24mths`, `dti`, `revol_util`, `mort_acc`,
  `percent_bc_gt_75`, `num_tl_op_past_12m`, `inq_last_6mths`, `mths_since_recent_bc`,
  `mths_since_recent_inq`, `home_ownership`, `purpose`, `mo_sin_old_rev_tl_op`.
  - Escluse 36 per IV ≤ 0,02 e 5 per correlazione (`total_bc_limit`, `avg_cur_bal`, `tot_cur_bal`,
    `bc_util`, `mo_sin_rcnt_tl`).
  - Escluse 2 per segno sbagliato del coefficiente: `total_rev_hi_lim` (+0,212) e
    `mo_sin_rcnt_rev_tl_op` (+0,101).
  - Nessuna esclusa per trend contrario al significato economico.
  - Tutte le 17 selezionate hanno coefficiente negativo sul WoE e trend coerente con la direzione
    attesa. `mort_acc` (p = 0,15) e `percent_bc_gt_75` (p = 0,046) sono deboli.
- **LightGBM:** `num_leaves` 15 e `min_child_samples` 1000, scelti sulla griglia di 6 punti
  (AUC di validation 0,6850). `learning_rate` 0,03, `subsample` 0,8, `colsample_bytree` 0,8,
  `reg_lambda` 1; 801 iterazioni (early stopping); 80 feature, compresi i flag B1 e di missing.
- **Metodo di calibrazione** (Brier medio in CV a 5 fold sulla validation):
  - scorecard: Platt (sigmoid). Brier praticamente identico per raw, isotonic e Platt (0,1137).
  - LightGBM: isotonic. Brier 0,112328, contro 0,112334 per Platt e 0,112416 per la PD non
    calibrata: differenze minime.

## 8. Metriche

- **Discriminazione:** AUC, Gini (= 2·AUC − 1), KS.
- **Calibrazione:** Brier score, curva di calibrazione per decili, PD media prevista vs tasso
  osservato per grade.
- **Stabilità:** PSI dello score e delle variabili principali tra train e test. Soglie:
  < 0,10 stabile, 0,10–0,25 da monitorare, > 0,25 instabile.
- **Incertezza:** intervalli di confidenza bootstrap (1.000 ricampionamenti) per AUC e Gini sul test.

**Risultati:**
- **Metriche train / validation** (milestone 4; tabella completa in
  `reports/tables/m4_metrics_train_validation.md`):

  | Modello | Gini train | Gini validation | KS validation | Brier validation |
  |---|---:|---:|---:|---:|
  | Benchmark `sub_grade` | 0,277 | 0,318 | 0,236 | 0,1143 |
  | Scorecard (calibrata) | 0,332 | 0,326 | 0,235 | 0,1137 |
  | LightGBM non calibrato | 0,461 | 0,370 | 0,270 | 0,1124 |
  | LightGBM calibrato (principale) | 0,461 | 0,371 | 0,270 | 0,1122 |

  Le metriche di calibrazione sulla validation sono in-sample: il calibratore è stimato lì.
- **Metriche test** (milestone 5, eseguito una sola volta dopo il commit di freeze `8d5a3f0751010b9c8a06056aa7239517ec84e2a5`,
  tag `prereg-freeze`; hash dei modelli verificati identici a quelli del §12). Test 2015:
  283.026 prestiti, tasso di default 14,89%. Tabelle in `reports/tables/m5_*.md`.

  | Modello | AUC | Gini (IC 95% bootstrap) | KS | Brier | PD media | PSI PD train→test |
  |---|---:|---:|---:|---:|---:|---:|
  | Benchmark `sub_grade` | 0,678 | 0,357 (0,351–0,362) | 0,262 | 0,1216 | 12,4% | 0,034 |
  | Scorecard (calibrata) | 0,670 | 0,340 (0,334–0,345) | 0,247 | 0,1212 | 13,3% | 0,015 |
  | LightGBM non calibrato | 0,688 | 0,376 (0,371–0,381) | 0,272 | 0,1199 | 13,0% | 0,011 |
  | **LightGBM calibrato (principale)** | **0,688** | **0,375 (0,370–0,381)** | **0,272** | **0,1196** | **13,7%** | **0,011** |

  - **Discriminazione:** il LightGBM tiene sul test il Gini della validation (0,375 contro 0,371).
    La scorecard (0,340) è **sotto il benchmark** sul test, mentre sulla validation era sopra di
    0,008: risultato negativo per la scorecard. Il benchmark migliora ancora (0,277 train, 0,318
    validation, 0,357 test).
  - **Calibrazione:** tutti i modelli **sottostimano** il tasso del 2015. LightGBM calibrato: PD
    media 13,7% contro 14,9% osservato (−1,2 punti); sottostima in tutti e 10 i decili, da −0,3
    punti nel decile più basso a −2,1 nel più alto. Scorecard −1,6 punti, benchmark −2,5 (−8,7 nel
    decile più rischioso). È il drift del tasso di default previsto al §3: come stabilito, la
    calibrazione non viene corretta dopo aver visto il test.
  - **Stabilità:** PSI della PD tra train e test sotto 0,1 per tutti i modelli (stabile); tra
    train e validation 0,007 per il LightGBM.
  - Bootstrap: 1.000 ricampionamenti validi su 1.000, seed 42, intervalli percentili.
- PSI: vedi la colonna «PSI PD train→test» della tabella sopra e `reports/tables/m5_psi_score.md`.

## 9. Criterio di successo

Gini sul test del modello principale **>** Gini del benchmark `sub_grade`, **con** intervallo
bootstrap al 95% della differenza (1.000 ricampionamenti) che **non include 0**.

**Risultato: SUPERATO** (valutazione unica sul test, dopo il commit di freeze `8d5a3f0751010b9c8a06056aa7239517ec84e2a5`).

| Confronto (Gini test, bootstrap accoppiato, 1.000 ricampionamenti) | Differenza | IC 95% | Criterio |
|---|---:|---:|---|
| **LightGBM calibrato − benchmark `sub_grade`** (modello principale) | **+0,0186** | **+0,0141 – +0,0235** | **superato** |
| Scorecard calibrata − benchmark `sub_grade` (secondario) | −0,0171 | −0,0219 – −0,0115 | non superato |

Il margine del modello principale è piccolo in valore assoluto (circa 0,02 di Gini, contro 0,05
della validation) ma l'intervallo non include 0. La scorecard, che non usa le variabili del lender,
è significativamente peggiore del `sub_grade` sul test: il risultato va riportato come negativo.

## 10. Deviazioni dalla pre-registrazione

Ogni deviazione è annotata con data, motivazione e impatto atteso.

### D1 — Esclusione di `installment` e `installment_to_income` (E4), 2026-12-10

- **Cosa cambia:** il §6 prevedeva `installment_to_income` tra le feature derivate e il §7 un
  vincolo di monotonia su di essa. Entrambe le cose vengono eliminate, insieme alla variabile grezza
  `installment`.
- **Motivazione:** con durata fissa a 36 mesi la rata dipende solo da importo e tasso.
  `installment / loan_amnt` ha una correlazione di Spearman di 0,997 con `int_rate` (train). Usare la
  rata porterebbe nel modello il pricing del lender, contro la regola del §5 (score indipendente dal
  lender). L'informazione di accessibilità del debito resta in `loan_to_income` e in `dti`.
- **Impatto atteso:** Gini potenzialmente un po' più basso (IV 0,064 contro 0,044 di
  `loan_to_income`), in cambio di un confronto con il benchmark `sub_grade` non contaminato.
- **Quando:** decisa dopo l'EDA sul solo train, prima di stimare qualunque modello.

### D2 — Analisi di sensitività B2 su una finestra di train diversa, 2026-12-10

- **Cosa cambia:** oltre al modello principale (B1, train 2007–2013), scorecard e LightGBM vengono
  stimati anche sui soli prestiti del train emessi **dal 2012-09**, quando tutte le variabili del
  bureau introdotte nel 2012 sono disponibili (120.683 righe). Il train di B2 differisce da quello
  pre-registrato al §3.
- **Uso:** solo come analisi di sensitività, valutata **solo sulla validation** e riportata nel
  rapporto di validazione. Per B2 si riusano gli iperparametri scelti per B1, senza un nuovo tuning.
  **B2 non può sostituire B1** qualunque sia il risultato. I modelli B2 non vengono mai valutati sul
  test; sul test si valutano solo i modelli B1 (benchmark, scorecard e LightGBM principale).
- **Motivazione:** misurare quanto la codifica "non raccolto" di B1 costi o renda rispetto a un
  campione con variabili complete.
- **Impatto atteso:** nessuno sul modello principale.

## 11. Cronologia

Questa sezione dichiara quando le diverse parti del documento sono state scritte e committate, così
da non attribuire al repository una cronologia diversa da quella reale.

| Data | Evento |
|---|---|
| 2026-12-10 | Commit del Milestone 1: perimetro, target, split, variabili vietate, modelli, metriche e criterio di successo (§1–§9). |
| 2026-12-10 | Commit del Milestone 2: conteggi di ingestione, tasso di default per anno, note sul drift e sul doppio uso della validation (§1–§3). |
| 2026-12-10 | Commit del Milestone 3 (EDA). |
| 2026-12-10 | Scritte nel file, **prima di stimare qualunque modello**: le decisioni post-EDA (§6.1), le regole di tuning, calibrazione e scelta del modello principale (§7.1) e le deviazioni D1–D2 (§10). |
| 2026-12-10 | Training del Milestone 4 (solo train e validation). Aggiunti al file i risultati del §7 e le metriche train/validation del §8; dichiarato il modello principale. |
| 2026-12-10 | Commit del Milestone 4, che contiene **insieme** le regole, le deviazioni e i risultati: le regole e le deviazioni del §6.1, §7.1 e §10 sono quindi state committate **dopo** il training, nello stesso giorno. Il repository non prova da solo che siano state scritte prima: lo dichiaro qui. |
| 2026-12-10 | Prima del freeze: riformulata la frase di D2 sui modelli valutati sul test ("solo il modello principale" → "solo i modelli B1; mai i modelli B2"), per renderla coerente con il §8, che prevede metriche sul test per tutti i modelli. Nessun dato di test era stato calcolato. |
| 2026-12-10 | Freeze: protocollo del test (§12), hash dei modelli e commit "Freeze pre-registration before test evaluation" con il tag `prereg-freeze`. Nessun calcolo sul test prima di questo commit. |
| 2026-12-10 | Milestone 5: valutazione unica sul test con `make final` dopo il commit di freeze `8d5a3f0751010b9c8a06056aa7239517ec84e2a5`; hash dei modelli verificati. Risultati aggiunti al §8 e al §9; nessuna modifica a modelli, feature o soglie. |
| 2026-12-10 | Milestone 6: SHAP (20.000 prestiti del test, seed 42), figure, README e rapporto di validazione. Analisi solo descrittive sul test già valutato; modelli, metriche e hash invariati (verificati contro `reports/prereg_freeze.json`). |

## 12. Protocollo di valutazione sul test (congelato il 2026-12-10)

Fissato prima di qualunque calcolo sul test 2015. Dopo il commit di freeze (tag `prereg-freeze`) non
si cambiano modelli, feature, soglie o metriche.

**Modelli valutati** (tutti stimati al milestone 4, B1):

| Modello | PD valutata | Ruolo |
|---|---|---|
| Benchmark `sub_grade` | tasso di default del train per sub_grade | benchmark |
| Scorecard | PD calibrata (Platt); anche la PD non calibrata, come informazione | confronto secondario |
| **LightGBM** | **PD calibrata (isotonic)**; anche la PD non calibrata, come informazione | **modello principale** |

I modelli B2 non vengono valutati sul test.

**Integrità dei modelli.** Gli hash SHA-256 dei file valutati sono in `reports/prereg_freeze.json`.
`python -m pd_model.evaluate --final` rifiuta di partire se un file è diverso e rifiuta una seconda
esecuzione.

| File | SHA-256 |
|---|---|
| `benchmark.joblib` | `e2bfe2fb76c1b3acc55efa7ca3424ba79c1d7ce5ec4022fd2611375cc3b1991a` |
| `scorecard.joblib` | `e9a22e60539d860bfc40a235032698e7e4bd173998f525b5f81bf6a7ffb0e155` |
| `gbm.joblib` | `f3653c1684c985ce523f41c13a8126b1f92317429c5c14e3b106fb3407ec8dae` |
| `loans_features.parquet` | `bea5d33a9b9d22c7d7d47286bce3e1085258535c7f77a702058907535953d1d5` |

**Metriche sul test** (283.026 prestiti emessi nel 2015), per ogni modello:
- AUC, Gini = 2·AUC − 1, KS, Brier.
- Calibrazione per decili della PD prevista (PD media prevista contro tasso osservato in ciascun
  decile) e PD media del portafoglio contro tasso osservato. La tabella per grade è solo
  descrittiva: non è un test di calibrazione.
- PSI della PD di ogni modello tra train e test (10 bin sui quantili del train, più un bin per i
  mancanti; soglie 0,10 e 0,25). Il PSI delle variabili tra train e test, che non usa il target, è
  già stato calcolato nell'EDA (`reports/tables/eda_psi.md`) e non viene ricalcolato.

**Bootstrap.**
- 1.000 ricampionamenti con reinserimento dei prestiti del test, seed 42, intervalli percentili al
  95%. I ricampionamenti con una sola classe vengono scartati e contati.
- IC del Gini (e dell'AUC = (Gini + 1) / 2) di ogni modello.
- IC della differenza di Gini **accoppiata** tra LightGBM calibrato e benchmark: gli stessi
  ricampionamenti per i due modelli. La stessa differenza per la scorecard è riportata come
  informazione secondaria.

**Criterio di successo (§9), applicato solo al modello principale:** superato se e solo se
Gini_test(LightGBM calibrato) − Gini_test(benchmark) > 0 **e** l'estremo inferiore dell'IC al 95%
della differenza accoppiata è > 0. In tutti gli altri casi il criterio non è superato, e il
risultato viene riportato come negativo, senza modificare il modello.

**Esecuzione:** una sola volta, con `make final` (`python -m pd_model.evaluate --final`, poi
`python -m pd_model.report`). I risultati vanno nel §8 e nel §9 citando l'hash del commit di freeze.

## Nota di revisione (2026-12-18, dopo una revisione del repository)

Il testo dei §1–§12 resta quello congelato. Questa nota corregge tre affermazioni che, rilette
dopo la valutazione, sono più forti di quanto è successo. Nessuna cambia modelli o risultati.

- **«Prima di qualunque analisi dei dati di test».** Le scelte sono state fissate prima di
  valutare qualunque modello sul test e prima di qualunque analisi che usasse il target del
  test. L'EDA del milestone 3 però aveva già calcolato, senza target, PSI, quote di missing e
  distribuzioni delle feature anche sul 2015. Il tasso di default aggregato del 2015 era noto
  dal log di ingestione (§3). L'esclusione E6 (`initial_list_status`) cita il PSI
  train → test (0,77); quello train → validation è 0,43, sempre sopra la soglia di 0,25.
- **«La calibrazione non cambia l'ordinamento» (§7).** L'isotonica non inverte l'ordine, ma è
  costante a tratti e crea pari merito (81 livelli di PD distinti sulla validation, 213 sul test). Il
  Gini cambia di poco (test 0,3757 non calibrato contro 0,3754 calibrato). La scelta del modello
  principale, fatta sulle PD non calibrate, non ne dipende, e il criterio di successo è
  superato con l'una e con l'altra PD.
- **«Codice speciale con un bin proprio» (§6.1, B1).** Il bin esiste nel binning, ma la
  trasformazione WoE usa i default di `optbinning` (`metric_special=0`, `metric_missing=0`):
  i valori «non raccolti» e mancanti ricevono WoE 0, non il WoE empirico del loro bin. Il
  difetto è dichiarato e quantificato nell'errata del rapporto di validazione. La scorecard è
  congelata e non è stata corretta: con il WoE empirico il suo Gini sul test sarebbe 0,337
  invece di 0,340, sempre sotto il benchmark.

