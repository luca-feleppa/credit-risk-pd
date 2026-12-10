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

**Risultati** (conteggi per filtro):
- righe lette: _da compilare_
- escluse per term: _da compilare_
- escluse per vintage: _da compilare_
- escluse per credit policy: _da compilare_

## 2. Target

- `default = 1` se `loan_status` ∈ {"Charged Off", "Default"}
- `default = 0` se `loan_status` = "Fully Paid"
- altri stati (Current, Late, In Grace Period, …) esclusi e contati. Attesa: pochissimi.

**Risultati:**
- righe escluse per stato non finale: _da compilare_
- tasso di default complessivo: _da compilare_

## 3. Split out-of-time

| Set | Vintage (`issue_d`) | Uso |
|---|---|---|
| Train | 2007–2013 | stima |
| Validation | 2014 | tuning iperparametri, early stopping, calibrazione, scelta del binning |
| Test | 2015 | valutazione finale, una sola volta |

**Risultati** (righe e tasso di default per set):
- train: _da compilare_
- validation: _da compilare_
- test: _da compilare_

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
