# Credit Risk PD Model — Lending Club

> **Abstract (EN).** A Probability of Default (PD) model for 36-month Lending Club loans issued
> 2007–2015, built with a pre-registered methodology: fixed hypotheses before touching the test set,
> out-of-time validation (train 2007–2013, validation 2014, test 2015), strict removal of
> post-origination information, and an independent score benchmarked against the lender's own
> `sub_grade`. Models: sub-grade benchmark, WoE scorecard (logistic regression) and a monotone
> LightGBM with calibration. Negative results are reported as carefully as positive ones.

**In una riga:** modello PD su prestiti Lending Club a 36 mesi, validato out-of-time;
Gini sul test del modello principale vs benchmark `sub_grade`: _da completare al milestone 5_.

---

## 1. Perché questo progetto

Il progetto mostra il lavoro di un *credit risk analyst* su dati reali, con lo stesso rigore usato in
un contesto di convalida bancaria:

- ipotesi, metriche e criterio di successo fissati **prima** di guardare il test set
  ([PREREGISTRATION.md](PREREGISTRATION.md));
- validazione **out-of-time**, senza nessuna informazione dal futuro;
- confronto con un benchmark forte, il `sub_grade` assegnato dal lender;
- risultati negativi documentati quanto quelli positivi.

Il prodotto finale è un **rapporto di validazione**
([reports/validation_report.md](reports/validation_report.md)) leggibile da un model validator.

## 2. Dati e perimetro

**Fonte:** Kaggle, dataset *Lending Club Loan Data* (`wordsforthewise/lending-club`), file
`accepted_2007_to_2018Q4.csv.gz` (snapshot 2018Q4, ~1,6 GB decompresso).

**Download.** Serve un account Kaggle. Due modi:

```bash
# con la CLI di Kaggle (richiede la API key in ~/.kaggle/kaggle.json)
kaggle datasets download -d wordsforthewise/lending-club -p data/raw
```

oppure a mano dalla pagina del dataset. In entrambi i casi in `data/raw/` va **solo**
`accepted_2007_to_2018Q4.csv.gz`: il file dei rifiutati non serve. Il file grezzo non viene mai
modificato. Le trasformazioni scrivono parquet in `data/interim/` e `data/processed/`. La cartella
`data/` non è versionata.

**Perimetro.**

| Filtro | Regola | Motivo |
|---|---|---|
| Durata | `term == 36 months` | prestiti omogenei; tutti scaduti entro lo snapshot |
| Vintage | `issue_d` da 2007-06 a 2015-12 | con 36 mesi di durata lo stato finale è osservato |
| Credit policy | esclusi gli status "Does not meet the credit policy" | fuori dalla politica di erogazione corrente |
| Stato | tenuti solo stati finali | il target deve essere osservato |

**Perché filtrare i vintage.** Un prestito a 36 mesi emesso nel 2016 o dopo non era ancora scaduto
allo snapshot 2018Q4. Tra questi prestiti le insolvenze emergono prima dei rimborsi completi, quindi
includerli sovrastimerebbe il tasso di default dei vintage recenti (**bias di censura**).

**Target.** `default = 1` se `loan_status` ∈ {Charged Off, Default}; `default = 0` se Fully Paid.
Gli altri stati (Current, Late, In Grace Period) vengono esclusi e contati.

I conteggi di ogni filtro sono riportati in [reports/validation_report.md](reports/validation_report.md).

## 3. Metodo

### Split out-of-time

| Set | Vintage | Uso |
|---|---|---|
| Train | 2007–2013 | stima dei modelli |
| Validation | 2014 | tuning, early stopping, calibrazione, scelta del binning |
| Test | 2015 | usato **una sola volta**, alla fine |

### Leakage

Si rimuove tutto ciò che non è noto al momento dell'erogazione: pagamenti e recuperi
(`total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`,
`next_pymnt_d`, `out_prncp*`), interrogazioni successive del bureau (`last_credit_pull_d`,
`last_fico_range_*`), piani di pagamento e programmi di hardship/settlement (`pymnt_plan`,
`hardship_*`, `settlement_*`, `debt_settlement*`, `orig_projected_additional_accrued_interest`),
`loan_status` dopo la costruzione del target, identificativi e testo libero (`id`, `member_id`,
`url`, `desc`, `title`, `emp_title`, `zip_code`). Un test fallisce se una di queste colonne arriva
tra le feature.

### Variabili del lender

`grade`, `sub_grade` e `int_rate` sono output del modello di Lending Club: il modello principale
**non le usa**. `sub_grade` è il benchmark da battere.

### Modelli

1. **Benchmark:** PD media osservata per `sub_grade` sul train.
2. **Scorecard:** binning ottimale + WoE (`optbinning`), regressione logistica, selezione con
   IV > 0,02 e |ρ| < 0,7, segni economicamente coerenti; scala a 600 punti a odds 50:1, PDO 20.
3. **LightGBM:** early stopping sulla validation, vincoli di monotonia (FICO, DTI, rapporti su reddito,
   `revol_util`, interrogazioni recenti).
4. **Calibrazione:** isotonic o Platt stimata sulla validation.
5. **Spiegabilità:** SHAP, con importanza globale e 3 casi individuali.

### Metriche

- **Discriminazione:** AUC, Gini, KS.
- **Calibrazione:** Brier score, curva per decili, PD prevista vs osservata per grade.
- **Stabilità:** PSI (< 0,1 stabile; 0,1–0,25 da monitorare; > 0,25 instabile).
- **Incertezza:** intervalli bootstrap (1.000 ricampionamenti) per AUC e Gini sul test.

**Criterio di successo pre-registrato:** Gini test del modello principale > Gini del benchmark
`sub_grade`, con intervallo bootstrap della differenza che non include 0.

## 4. Risultati

_Da completare: train e validation al milestone 4, test al milestone 5._

| Modello | AUC train | AUC val | AUC test | Gini test [IC 95%] | KS test | Brier test |
|---|---|---|---|---|---|---|
| Benchmark `sub_grade` | | | | | | |
| Scorecard WoE | | | | | | |
| LightGBM | | | | | | |
| LightGBM calibrato | | | | | | |

<!-- ![Curve ROC sul test](reports/figures/roc_test.png) -->
_Figura: curve ROC sul test (da generare)._

<!-- ![Calibrazione per decili](reports/figures/calibration_test.png) -->
_Figura: calibrazione per decili, prima e dopo (da generare)._

## 5. Cosa non ha funzionato

_Da compilare durante lo sviluppo: tentativi scartati, ipotesi non confermate, risultati deludenti
sul test (documentati, non corretti a posteriori)._

## 6. Limiti

- **Dati USA, P2P:** la popolazione e il processo di erogazione non sono quelli di una banca
  retail europea.
- **Solo prestiti approvati:** il modello vede soltanto chi è stato accettato. La *reject inference*
  non è trattata, quindi la PD sulla popolazione dei richiedenti è distorta.
- **Nessuna variabile macro:** il modello non conosce il ciclo economico.
- **Vintage di training 2007–2013:** comprendono la crisi finanziaria, con un livello e una
  composizione del rischio diversi da quelli del 2015.
- **Perimetro ristretto:** solo prestiti a 36 mesi; i 60 mesi restano fuori.

## 7. Come riprodurre

### Setup

Serve [uv](https://docs.astral.sh/uv/). Python 3.11 viene installato da uv se manca.

```bash
uv sync            # crea .venv con Python 3.11 e tutte le dipendenze (dev incluse)
```

Poi scarica i dati come descritto in [Dati e perimetro](#2-dati-e-perimetro).

### Comandi

Con `make` disponibile basta `make <target>`. Su Windows, o in generale senza `make`, ogni target ha
un equivalente diretto:

| Target `make` | Equivalente `uv run` | Cosa fa |
|---|---|---|
| `make data` | `uv run python -m pd_model.data` | CSV → parquet, perimetro, target, conteggi |
| `make eda` | `uv run python -m pd_model.eda` | EDA: figure in `reports/figures/`, tabelle in `reports/tables/` |
| `make features` | `uv run python -m pd_model.features` | rimozione leakage, feature derivate |
| `make train` | `uv run python -m pd_model.benchmark`<br>`uv run python -m pd_model.scorecard`<br>`uv run python -m pd_model.gbm` | benchmark, scorecard, LightGBM + calibrazione |
| `make evaluate` | `uv run python -m pd_model.evaluate` | metriche su train e validation |
| `make final` | `uv run python -m pd_model.evaluate --final` | valutazione unica sul test (milestone 5) |
| `make report` | `uv run python -m pd_model.explain`<br>`uv run python -m pd_model.report` | SHAP, figure e tabelle in `reports/` |
| `make test` | `uv run pytest` | test su dataset sintetico |
| `make lint` | `uv run ruff check .` | controllo stile |
| `make all` | tutti i comandi sopra in ordine, tranne `final` | pipeline completa senza test set |

### Struttura

```
├── README.md
├── PREREGISTRATION.md
├── pyproject.toml
├── Makefile
├── data/                 # non versionata: raw/, interim/, processed/
├── notebooks/            # solo esplorazione e grafici
├── src/pd_model/         # config, data, features, split, benchmark, scorecard,
│                         # gbm, evaluate, explain, report
├── tests/                # test su dataset sintetico
└── reports/
    ├── figures/
    └── validation_report.md
```
