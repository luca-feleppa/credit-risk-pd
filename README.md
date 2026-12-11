# Credit Risk PD Model — Lending Club

> **Abstract (EN).** A Probability of Default (PD) model for 36-month Lending Club loans issued
> 2007–2015, built with a pre-registered methodology. Hypotheses, metrics and the success
> criterion were fixed before touching the test set. Validation is out-of-time (train 2007–2013,
> validation 2014, test 2015), and information not known at origination is strictly removed. The
> score is independent of the lender's grade, sub-grade and interest rate, and is benchmarked
> against the lender's `sub_grade`.
>
> **Result:** on 283,026 test loans the calibrated LightGBM reaches a Gini of **0.375** vs
> **0.357** for `sub_grade`. The paired bootstrap gap is +0.019 (95% CI +0.014 to +0.024), so the
> pre-registered criterion is **met**; the gain is statistically clear but economically modest.
> Two negative results are reported:
> - the WoE scorecard is worse than `sub_grade` on the test set;
> - every model under-predicts the 2015 default rate (13.7% vs 14.9%). The calibration was not
>   corrected after seeing the test.

**In una riga:** modello PD indipendente dalle variabili del lender, validato out-of-time su
283.026 prestiti del 2015. **Gini test 0,375 contro 0,357 del `sub_grade` di Lending Club**:
differenza +0,019, IC bootstrap al 95% da +0,014 a +0,024, quindi il criterio pre-registrato è
superato.

---

## 1. Perché questo progetto

Il progetto mostra il lavoro di un *credit risk analyst* su dati reali, con lo stesso rigore usato in
un contesto di convalida bancaria:

- ipotesi, metriche e criterio di successo fissati **prima** di guardare il test set
  ([PREREGISTRATION.md](PREREGISTRATION.md)). Prima della valutazione i modelli sono stati
  congelati con un commit, il tag `prereg-freeze` e gli hash SHA-256;
- validazione **out-of-time**, senza nessuna informazione dal futuro;
- confronto con un benchmark forte, il `sub_grade` assegnato dal lender;
- risultati negativi documentati quanto quelli positivi.

Il prodotto finale è un **rapporto di validazione**
([reports/validation_report.md](reports/validation_report.md)) leggibile da un model validator.

## 2. Dati e perimetro

**Fonte:** dati dei prestiti di **Lending Club**, piattaforma statunitense di prestiti
peer-to-peer, nella raccolta pubblicata su **Kaggle** come dataset *Lending Club Loan Data*
(<https://www.kaggle.com/datasets/wordsforthewise/lending-club>), file
`accepted_2007_to_2018Q4.csv.gz` (snapshot 2018Q4, ~1,6 GB decompresso).

> **I dati non sono inclusi nel repository.** Vanno scaricati da Kaggle (istruzioni sotto),
> accettandone i termini d'uso. Nel repository ci sono solo codice, test, figure e tabelle
> aggregate: nessun dato a livello di singolo prestito.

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

| Filtro | Regola | Esclusi | Motivo |
|---|---|---:|---|
| Durata | `term == 36 months` | 650.914 | prestiti omogenei; tutti scaduti entro lo snapshot |
| Vintage | `issue_d` da 2007-06 a 2015-12 | 988.585 | con 36 mesi di durata lo stato finale è osservato |
| Credit policy | esclusi gli status "Does not meet the credit policy" | 2.438 | fuori dalla politica di erogazione corrente |
| Stato | tenuti solo stati finali | 147 | il target deve essere osservato |

Restano **618.584 prestiti**.

**Perché filtrare i vintage.** Un prestito a 36 mesi emesso nel 2016 o dopo non era ancora scaduto
allo snapshot 2018Q4. Tra questi prestiti le insolvenze emergono prima dei rimborsi completi, quindi
includerli sovrastimerebbe il tasso di default dei vintage recenti (**bias di censura**).

**Target.** `default = 1` se `loan_status` ∈ {Charged Off, Default}; `default = 0` se Fully Paid.

## 3. Metodo

### Split out-of-time

| Set | Vintage | Prestiti | Tasso di default | Uso |
|---|---|---:|---:|---|
| Train | 2007–2013 | 172.988 | 12,4% | stima dei modelli |
| Validation | 2014 | 162.570 | 13,7% | tuning, early stopping, calibrazione, scelta del modello principale |
| Test | 2015 | 283.026 | 14,9% | usato **una sola volta**, dopo il freeze |

### Leakage

Si rimuove tutto ciò che non è noto al momento dell'erogazione:
- pagamenti e recuperi: `total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`,
  `last_pymnt_*`, `next_pymnt_d`, `out_prncp*`;
- interrogazioni successive del bureau: `last_credit_pull_d`, `last_fico_range_*`;
- piani di pagamento e programmi di hardship/settlement: `pymnt_plan`, `hardship_*`,
  `settlement_*`, `debt_settlement*`, `orig_projected_additional_accrued_interest`;
- `loan_status`, dopo la costruzione del target;
- identificativi e testo libero: `id`, `member_id`, `url`, `desc`, `title`, `emp_title`,
  `zip_code`.

Un test fallisce se una di queste colonne arriva tra le feature.

### Variabili del lender

`grade`, `sub_grade` e `int_rate` sono output del modello di Lending Club: il modello principale
**non le usa**. Per lo stesso motivo sono escluse anche:
- `verification_status`: è il lender a scegliere quali redditi verificare;
- `installment`: con importo e durata fissati ricostruisce il tasso (ρ = 0,997).

`sub_grade` è il benchmark da battere.

### Modelli

1. **Benchmark:** PD media osservata per `sub_grade` sul train.
2. **Scorecard:** binning ottimale + WoE (`optbinning`), regressione logistica.
   - Selezione con IV > 0,02 e |ρ| < 0,7; segni economicamente coerenti.
   - Restano 17 variabili; scala a 600 punti a odds 50:1, PDO 20.
3. **LightGBM:** 80 feature, griglia pre-registrata di 6 punti, early stopping sulla validation.
   Vincoli di monotonia su FICO, DTI, `loan_to_income`, `revol_util` e interrogazioni recenti.
4. **Calibrazione:** isotonic (LightGBM) e Platt (scorecard), scelte con una cross-validation sulla
   validation.
5. **Spiegabilità:** SHAP sul LightGBM, con importanza globale e 3 casi individuali.

**Variabili di bureau introdotte nel 2012.** Prima del mese di raccolta il valore è codificato come
"non raccolto", distinto dal missing con significato. Restringere il train ai soli vintage con
dati completi non migliora i risultati (sensitività B2 nel rapporto).

### Metriche e criterio di successo

- **Discriminazione:** AUC, Gini = 2·AUC − 1, KS.
- **Calibrazione:** Brier, calibrazione per decili della PD prevista, PD media contro tasso
  osservato.
- **Stabilità:** PSI (< 0,1 stabile; 0,1–0,25 da monitorare; > 0,25 instabile).
- **Incertezza:** bootstrap con 1.000 ricampionamenti; per la differenza con il benchmark,
  bootstrap accoppiato.

**Criterio pre-registrato:** Gini test del modello principale > Gini del `sub_grade`, con un
intervallo al 95% della differenza che non include 0.

## 4. Risultati

| Modello | Gini train | Gini val | AUC test | **Gini test [IC 95%]** | KS test | Brier test | PD media test (oss. 14,9%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark `sub_grade` | 0,277 | 0,318 | 0,678 | 0,357 [0,351; 0,362] | 0,262 | 0,1216 | 12,4% |
| Scorecard WoE (calibrata) | 0,332 | 0,326 | 0,670 | 0,340 [0,334; 0,345] | 0,247 | 0,1212 | 13,3% |
| LightGBM (non calibrato) | 0,461 | 0,370 | 0,688 | 0,376 [0,371; 0,381] | 0,272 | 0,1199 | 13,0% |
| **LightGBM calibrato (principale)** | 0,461 | 0,371 | **0,688** | **0,375 [0,370; 0,381]** | **0,272** | **0,1196** | **13,7%** |

**Criterio di successo: superato.** LightGBM − `sub_grade` = **+0,019** di Gini (bootstrap
accoppiato, IC 95% da +0,014 a +0,024). Per la scorecard la differenza è −0,017 (IC da −0,022 a
−0,012).

![Curve ROC sul test](reports/figures/m5_roc_test.png)

![Calibrazione del LightGBM sul test](reports/figures/m5_calibration_gbm_test.png)

Cosa dicono i numeri:
- **Il modello porta informazione che il grade non ha.** Tra prestiti dello stesso grade, il
  LightGBM ha un Gini da 0,15 a 0,30.
- **Il guadagno complessivo è piccolo.** Rifiutando il 10% dei prestiti più rischiosi, il
  LightGBM intercetta 487 default in più del `sub_grade` su 283.026 prestiti: −0,19 punti di
  default nel portafoglio accettato.
- **La popolazione è stabile.** Il PSI della PD tra train e test è 0,011.
- **SHAP** conferma che il modello si appoggia su FICO, rapporto importo/reddito, reddito, conti
  aperti di recente e DTI ([beeswarm](reports/figures/m6_shap_beeswarm_test.png)).

Dettagli, tabelle e casi individuali sono nel
[rapporto di validazione](reports/validation_report.md).

## 5. Cosa non ha funzionato

- **La scorecard non batte il benchmark sul test.** Sopra il `sub_grade` in validation (+0,008),
  sotto sul test (−0,017, significativo). Un modello logistico additivo sui WoE non basta a
  replicare la classificazione del lender.
- **La calibrazione non regge sul 2015.** Calibrato sul 2014, il LightGBM sottostima il default
  del 2015 di 1,2 punti, in tutti e 10 i decili. È il drift previsto nella pre-registrazione: non
  ho ricalibrato dopo aver visto il test. Il rapporto discute come lo gestirebbe una banca
  (ricalibrazione sulla media di lungo periodo e Margin of Conservatism).
- **Il vantaggio si è ridotto.** In validation il LightGBM batteva il `sub_grade` di 0,05 punti di
  Gini; sul test di 0,019. Il benchmark migliora a ogni vintage (0,28 → 0,32 → 0,36) e
  rende il confronto più severo.
- **Overfitting del LightGBM.** Gini 0,46 sul train contro 0,37 in validation. Il tuning ha scelto
  la configurazione più regolarizzata, ma il gap resta.
- **Una variabile non interpretabile.** Nel LightGBM `credit_history_months` ha un effetto
  opposto all'intuizione: la correlazione di 0,93 con `mo_sin_old_rev_tl_op` sposta su
  quest'ultima l'effetto atteso. È segnalato nel rapporto come intervento per la prossima versione.
- **Un proxy del tasso scoperto tardi.** `installment` ricostruisce `int_rate` quasi
  perfettamente ed è stato escluso dopo l'EDA, con una deviazione documentata (D1).

## 6. Limiti

- **Dati USA, P2P:** la popolazione e il processo di erogazione non sono quelli di una banca
  retail europea.
- **Solo prestiti approvati:** il modello vede soltanto chi è stato accettato. La *reject
  inference* non è trattata, quindi la PD sulla popolazione dei richiedenti è distorta.
- **Nessuna variabile macro:** il modello non conosce il ciclo economico, ed è per questo che non
  anticipa il peggioramento del 2015.
- **Un solo anno di test**, in una fase di espansione: nessuna evidenza su come il modello si
  comporterebbe in una recessione.
- **Cambi di policy fuori dal dominio di sviluppo:** DTI > 35 e richieste cointestate esistono
  solo nel test.
- **Perimetro ristretto:** solo prestiti a 36 mesi; i 60 mesi restano fuori.
- **Valore economico non quantificato:** senza LGD e margini il confronto resta sul Gini.

## 7. Come riprodurre

### Setup

Serve [uv](https://docs.astral.sh/uv/). Python 3.11 viene installato da uv se manca.

```bash
uv sync            # crea .venv con Python 3.11 e tutte le dipendenze (dev incluse)
```

Poi scarica i dati come descritto in [Dati e perimetro](#2-dati-e-perimetro).

### Ambiente GPU facoltativo (Parte 2, sperimentale)

**Il progetto funziona anche solo su CPU.** `uv sync` basta per l'intera pipeline, Parte 2
compresa. La GPU può solo accelerare le reti neurali dello stadio A (TabM e FT-Transformer), e
solo dopo un controllo di equivalenza CPU/GPU con criteri fissati in anticipo (addendum B di
[PREREGISTRATION_v2.md](PREREGISTRATION_v2.md)).

**In questo repository tutti i modelli sono addestrati su CPU.** Gli esiti del controllo:
- TabM lo supera, ma A3 e A4 erano già stati addestrati su CPU;
- FT-Transformer non lo supera: la correlazione delle PD è 0,9978, sotto la soglia di 0,999.

L'ambiente GPU resta documentato per chi vuole ripetere il controllo.

Ambiente usato:
- Windows 11, AMD Radeon 780M integrata (gfx1103), driver AMD 32.0.32029.2010;
- Python 3.12, la versione per cui è compilata la build di PyTorch usata (wheel `cp312`);
- PyTorch `2.10.0+rocm7.14.0a20260611`, una build nightly ROCm per Windows di AMD.

**È un ambiente sperimentale, non supportato ufficialmente** per questa combinazione di
sistema operativo e GPU. Le build nightly vengono rimosse dopo un po' di tempo. Se quella indicata
non c'è più, se ne usa una più recente e si ripete il controllo CPU/GPU.

L'ambiente sta fuori dal progetto, così non tocca `.venv` né `uv.lock`. Comandi in PowerShell:

```powershell
$gpu = "$HOME\.venvs\credit-risk-gpu"
uv venv $gpu --python 3.12
# 1. PyTorch ROCm (per le GPU della famiglia gfx110X; con una GPU NVIDIA si usa invece la
#    build CUDA indicata su pytorch.org)
uv pip install --python $gpu\Scripts\python.exe `
    --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ "torch==2.10.0+rocm7.14.0a20260611"
# 2. Le altre librerie da PyPI, alle stesse versioni di uv.lock (torch resta quello ROCm)
uv pip install --python $gpu\Scripts\python.exe pandas==3.1.2 numpy==2.2.6 pyarrow==26.0.1 `
    scikit-learn==1.9.1 lightgbm==4.7.0 optbinning==1.1.0 statsmodels==0.15.0 `
    matplotlib==3.11.2 joblib==1.6.0 tabm==0.0.3 rtdl-revisiting-models==0.0.2
```

Uso. PyTorch ROCm presenta la GPU AMD come dispositivo `cuda`:

```powershell
$env:PYTHONPATH = "src"           # il pacchetto si usa dai sorgenti, senza installarlo
$env:PD_PREDICT_BATCH = "2048"    # batch di predizione più piccolo: meno memoria, stesso modello
# controllo di equivalenza (criteri nell'addendum B): una prova per ambiente, poi il confronto
$env:PD_TORCH_DEVICE = "cuda"
& $gpu\Scripts\python.exe -m pd_model.stage_a devicerun a6 gpu       # ambiente GPU
$env:PD_TORCH_DEVICE = "cpu"; Remove-Item Env:PYTHONPATH
uv run python -m pd_model.stage_a devicerun a6 cpu_main                # ambiente principale
uv run python -m pd_model.stage_a devicecompare a6 cpu_main gpu
$env:PYTHONPATH = "src"
# solo se il controllo è superato: stima e training sulla GPU
$env:PD_TORCH_DEVICE = "cuda"
& $gpu\Scripts\python.exe -m pd_model.stage_a estimate a6
& $gpu\Scripts\python.exe -m pd_model.stage_a train a6
```

Senza `PD_TORCH_DEVICE` tutto gira su CPU. Ogni tempo registrato riporta il dispositivo usato.
I tempi su CPU e su GPU non sono confrontabili tra loro.

### Comandi

Con `make` disponibile basta `make <target>`. Su Windows, o in generale senza `make`, ogni target ha
un equivalente diretto:

| Target `make` | Equivalente `uv run` | Cosa fa |
|---|---|---|
| `make data` | `uv run python -m pd_model.data` | CSV → parquet, perimetro, target, conteggi |
| `make eda` | `uv run python -m pd_model.eda` | EDA: figure in `reports/figures/`, tabelle in `reports/tables/` |
| `make features` | `uv run python -m pd_model.features` | rimozione leakage, feature derivate |
| `make train` | `uv run python -m pd_model.benchmark`<br>`uv run python -m pd_model.scorecard`<br>`uv run python -m pd_model.gbm`<br>`uv run python -m pd_model.sensitivity` | benchmark, scorecard, LightGBM + calibrazione, sensitività B2 |
| `make evaluate` | `uv run python -m pd_model.evaluate` | metriche su train e validation |
| `make freeze` | `uv run python -m pd_model.freeze` | hash SHA-256 di modelli e feature, prima del test |
| `make final` | `uv run python -m pd_model.evaluate --final`, poi `make report` | valutazione unica sul test |
| `make report` | `uv run python -m pd_model.report`<br>`uv run python -m pd_model.explain [--final]` | figure, tabelle e SHAP; dopo `make final` anche sul test |
| `make test` | `uv run pytest` | test su dataset sintetico |
| `make lint` | `uv run ruff check .` | controllo stile |
| `make all` | `data eda features train evaluate report` | pipeline completa senza test set |

**Protezioni sulla valutazione finale.** `make final` non parte in due casi:
- un modello o il dataset delle feature è diverso da quello congelato in
  `reports/prereg_freeze.json`;
- il test è già stato valutato.

Per rieseguire da zero bisogna ricostruire anche il freeze, e quindi la cronologia della
pre-registrazione non sarebbe più quella del repository.

### Struttura

```
├── README.md
├── LICENSE
├── PREREGISTRATION.md       # ipotesi, deviazioni, cronologia e risultati
├── pyproject.toml
├── Makefile
├── data/                    # non versionata: raw/, interim/, processed/, models/
├── notebooks/               # 01_eda, 02_results: solo chiamate a src/ e grafici
├── src/pd_model/            # config, data, features, split, eda, benchmark, scorecard,
│                            # gbm, calibration, sensitivity, evaluate, freeze, explain, report
├── tests/                   # test su dataset sintetico
└── reports/
    ├── figures/             # eda_*: EDA (train); m5_*: test; m6_*: SHAP sul test
    ├── tables/              # m4_*: train/validation; m5_*, m6_*: test
    ├── prereg_freeze.json   # hash dei modelli valutati sul test
    └── validation_report.md
```

## Licenza

Codice e documentazione sono rilasciati con licenza [MIT](LICENSE). La licenza non copre i dati di
Lending Club, che restano soggetti ai termini della fonte e non sono redistribuiti qui.

### Componenti di terze parti (Parte 2)

- **TabPFN-3.5 (Prior Labs).**
  - Il codice del pacchetto `tabpfn` è rilasciato con licenza Apache 2.0.
  - I pesi del modello sono distribuiti con la licenza **non commerciale**
    [TABPFN-3.5 License v1.0](https://huggingface.co/Prior-Labs/tabpfn_3_5), che ammette ricerca,
    valutazione e benchmarking.
  - I pesi non sono inclusi in questo repository: ogni utente li scarica dopo aver accettato la
    licenza con il proprio account Prior Labs.
  - Qui TabPFN serve solo come benchmark di ricerca, non per decisioni di credito.
- **TabM** (`tabm`) e **FT-Transformer** (`rtdl_revisiting_models`): licenza Apache 2.0.
- **Dati macro:** FRED e ALFRED (Federal Reserve Bank of St. Louis) e Survey of Professional
  Forecasters (Federal Reserve Bank of Philadelphia). Vengono scaricati da ciascun utente e non
  sono redistribuiti.
