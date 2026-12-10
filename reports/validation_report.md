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
|---|---|---|---|
| Righe lette | — | _n_ | |
| Term ≠ 36 mesi | _n_ | _n_ | perimetro |
| Vintage fuori 2007-06 – 2015-12 | _n_ | _n_ | bias di censura |
| "Does not meet the credit policy" | _n_ | _n_ | fuori politica di erogazione |
| Stati non finali | _n_ | _n_ | target non osservato |

### 2.3 Split out-of-time

| Set | Vintage | Righe | Default | Tasso di default |
|---|---|---|---|---|
| Train | 2007–2013 | _n_ | _n_ | _%_ |
| Validation | 2014 | _n_ | _n_ | _%_ |
| Test | 2015 | _n_ | _n_ | _%_ |

### 2.4 Qualità dei dati
_Valori mancanti, outlier e trattamento adottato (da compilare al milestone 3)._

## 3. Scelte di sviluppo

- **Leakage:** rimosse le variabili post-erogazione e gli identificativi (elenco in
  PREREGISTRATION.md, §4), con un test automatico a garanzia.
- **Variabili del lender:** `grade`, `sub_grade` e `int_rate` sono escluse dal modello principale;
  `sub_grade` è usato come benchmark.
- **Feature derivate:** _da compilare_
- **Scorecard:** variabili selezionate, IV, coefficienti e segni: _da compilare_
- **LightGBM:** iperparametri, iterazioni, vincoli di monotonia: _da compilare_
- **Calibrazione:** metodo scelto sulla validation e motivazione: _da compilare_

## 4. Performance

### 4.1 Discriminazione

| Modello | Set | AUC | Gini | KS |
|---|---|---|---|---|
| Benchmark `sub_grade` | train / val / test | | | |
| Scorecard WoE | train / val / test | | | |
| LightGBM | train / val / test | | | |
| LightGBM calibrato | train / val / test | | | |

Intervalli bootstrap al 95% (1.000 ricampionamenti) sul test: _da compilare_.

**Criterio di successo pre-registrato** (Gini test del modello principale > Gini `sub_grade`, IC
della differenza che non include 0): _superato / non superato_.

### 4.2 Calibrazione

- Brier score per modello e set: _da compilare_
- Curva di calibrazione per decili, prima e dopo la calibrazione: _figura da generare_
- PD media prevista vs tasso osservato per grade: _tabella da compilare_

### 4.3 Stabilità

| Oggetto | PSI train → test | Giudizio |
|---|---|---|
| Score del modello principale | | |
| Variabili principali | | |

Soglie: < 0,10 stabile; 0,10–0,25 da monitorare; > 0,25 instabile.

## 5. Analisi di sensitività

_Da compilare, ad esempio: performance per vintage, per grade, per fascia di importo; effetto
della calibrazione; scorecard vs LightGBM; contributi SHAP globali e 3 casi individuali._

## 6. Limiti

- Dati USA di una piattaforma P2P: popolazione e processo di erogazione diversi da quelli bancari.
- Solo prestiti approvati: reject inference non trattata.
- Nessuna variabile macroeconomica.
- I vintage di training comprendono la crisi 2007–2009.
- _Altri limiti emersi in fase di sviluppo._

## 7. Raccomandazioni

_Da compilare: condizioni d'uso, monitoraggio (PSI, backtesting della PD), sviluppi futuri._
