# Pre-registrazione — Modello PD Lending Club

- **Data di registrazione:** 2026-12-10
- **Commit di riferimento:** `_hash da inserire dopo il primo commit_`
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

## 7. Modelli

| # | Modello | Specifica |
|---|---|---|
| 1 | Benchmark | PD media osservata per `sub_grade` sul train |
| 2 | Scorecard | binning ottimale + WoE (`optbinning`); selezione con IV > 0,02 e \|ρ\| < 0,7; regressione logistica; segni dei coefficienti coerenti col significato economico; scala a 600 punti a odds 50:1 (good:bad), PDO = 20 |
| 3 | LightGBM | early stopping sulla validation; vincoli di monotonia: `fico_mid` (−), `dti` (+), `loan_to_income` (+), `installment_to_income` (+), `revol_util` (+), `inq_last_6mths` (+) |
| 4 | Calibrazione | isotonic o Platt stimata sulla validation; confronto delle curve prima e dopo |
| 5 | Spiegabilità | SHAP sul LightGBM: importanza globale + 3 esempi individuali |

**Modello principale:** _da dichiarare al termine del milestone 4, sulla base della sola
validation, prima di aprire il test._

**Risultati:**
- variabili selezionate dalla scorecard: _da compilare_
- iperparametri e numero di iterazioni del LightGBM: _da compilare_
- metodo di calibrazione scelto: _da compilare_

## 8. Metriche

- **Discriminazione:** AUC, Gini (= 2·AUC − 1), KS.
- **Calibrazione:** Brier score, curva di calibrazione per decili, PD media prevista vs tasso
  osservato per grade.
- **Stabilità:** PSI dello score e delle variabili principali tra train e test. Soglie:
  < 0,10 stabile, 0,10–0,25 da monitorare, > 0,25 instabile.
- **Incertezza:** intervalli di confidenza bootstrap (1.000 ricampionamenti) per AUC e Gini sul test.

**Risultati:**
- metriche train / validation: _da compilare_
- metriche test: _da compilare_
- PSI: _da compilare_

## 9. Criterio di successo

Gini sul test del modello principale **>** Gini del benchmark `sub_grade`, **con** intervallo
bootstrap al 95% della differenza (1.000 ricampionamenti) che **non include 0**.

**Risultato:** _da compilare_ (superato / non superato)

## 10. Deviazioni dalla pre-registrazione

_Nessuna al momento. Ogni deviazione va annotata qui con data, motivazione e impatto atteso._
