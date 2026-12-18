# Credit Risk PD Model — Lending Club

> **Abstract (EN).** A Probability of Default (PD) model for 36-month Lending Club loans issued
> 2007–2015, built with a pre-registered methodology. Hypotheses, metrics and the success
> criterion were fixed before any model was evaluated on the test set. Validation is out-of-time (train 2007–2013,
> validation 2014, test 2015), and information not known at origination is strictly removed. The
> score is independent of the lender's grade, sub-grade and interest rate, and is benchmarked
> against the lender's `sub_grade`.
>
> **Result:** on 283,026 test loans the calibrated LightGBM reaches a Gini of **0.375** vs
> **0.357** for `sub_grade`. The paired bootstrap gap is +0.019 on unrounded values (95% CI
> +0.014 to +0.023), so the pre-registered criterion is **met**: the interval excludes zero, but
> the gain is modest in practical terms.
> Two negative results are reported:
> - the WoE scorecard is worse than `sub_grade` on the test set;
> - every model under-predicts the 2015 default rate (main LightGBM: 13.7% vs 14.9% observed).
>   The calibration was not corrected after seeing the test.
>
> **Part 2** (second pre-registration, frozen before any macro data or training) asks whether
> new architectures and real-time macro data improve on that LightGBM. Real-time means the vintage
> published before an information date set conservatively at the first day of the month before
> issuance (the application date is not observed). The 2015 test had already been seen in
> Part 1, and every result on it is labelled so. Primary comparisons use a paired bootstrap
> with Bonferroni-adjusted 98.75% CIs:
> - **TabM** beats the LightGBM by +0.007 Gini (CI +0.0047 to +0.0096). The pre-registered
>   criterion is met, but the gain is below 0.01 and had the opposite sign on validation.
> - **FT-Transformer** and **state macro data** bring no significant gain in the primary
>   comparisons (state macro on TabM: +0.0009, significant at 95% but not robust; on
>   FT-Transformer: −0.009).
> - **TabPFN-3.5** is significantly worse (−0.025), with a 10,000-loan context on CPU against
>   172,988 training loans for the LightGBM.
> - **National macro data** (expected unemployment, credit spread, payroll growth) do not fix
>   the level of the default rate in a 2011–2014 backtest, a negative result.

**In una riga:** modello PD indipendente dalle variabili del lender, validato out-of-time su
283.026 prestiti del 2015. **Gini test 0,375 contro 0,357 del `sub_grade` di Lending Club**:
differenza +0,019 sui valori non arrotondati (0,3754 − 0,3568), IC bootstrap al 95% da +0,014 a
+0,023, quindi il criterio pre-registrato è
superato.

**Parte 2 in una riga:** reti neurali tabellari, TabPFN e dati macro real-time non migliorano in
modo rilevante il LightGBM. Solo TabM lo supera, di +0,007 di Gini, sotto la soglia di rilevanza
pratica e senza conferma sulla validation ([sezione 8](#8-parte-2-macro-aspettative-e-nuove-architetture)).

---

## 1. Perché questo progetto

Il progetto mostra il lavoro di un *credit risk analyst* su dati reali, con un impianto ispirato alla
convalida dei modelli in banca. Il rapporto è scritto dallo sviluppatore, quindi ne riprende la
struttura ma non è una convalida indipendente:

- ipotesi, metriche e criterio di successo fissati **prima** di valutare qualunque modello sul test set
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
| Test | 2015 | 283.026 | 14,9% | valutato **una sola volta** per la Parte 1, dopo il freeze; riusato nella Parte 2 come «test già osservato» |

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
accoppiato, IC 95% da +0,014 a +0,023). Per la scorecard la differenza è −0,017 (IC da −0,022 a
−0,012).

![Curve ROC sul test](reports/figures/m5_roc_test.png)

![Calibrazione del LightGBM sul test](reports/figures/m5_calibration_gbm_test.png)

Cosa dicono i numeri:
- **Il modello porta informazione che il grade non ha.** Tra prestiti dello stesso grade, il
  LightGBM ha un Gini da 0,15 a 0,30, contro valori tra −0,01 e 0,20 del `sub_grade`
  ([tabella](reports/tables/m6_gini_by_grade_test.md)).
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
  del 2015 di 1,2 punti, in tutti e 10 i decili. È il drift annunciato nella pre-registrazione (§3),
  scritta quando il tasso aggregato del 2015 era già noto dal log di ingestione, ma prima di
  valutare qualunque modello. Non ho ricalibrato dopo aver visto il test. Il rapporto discute come lo gestirebbe una banca
  (ricalibrazione sulla media di lungo periodo e Margin of Conservatism).
- **Il vantaggio si è ridotto.** In validation il LightGBM batteva il `sub_grade` di 0,05 di Gini;
  sul test di 0,019. Il Gini del benchmark cresce da un set all'altro (train 0,28 → validation
  0,32 → test 0,36) e rende il confronto più severo.
- **Overfitting del LightGBM.** Gini 0,46 sul train contro 0,37 in validation. Il tuning ha scelto
  la configurazione più regolarizzata, ma il gap resta.
- **Una variabile non interpretabile.** Nel LightGBM `credit_history_months` ha un effetto
  opposto all'intuizione: la correlazione di 0,93 con `mo_sin_old_rev_tl_op` sposta su
  quest'ultima l'effetto atteso. È segnalato nel rapporto come intervento per la prossima versione.
- **Un difetto nella scorecard, trovato dopo il freeze.** Nella trasformazione WoE i valori
  mancanti e «non raccolti» ricevono WoE 0 (la media della popolazione), non il WoE empirico
  del loro bin, come invece dichiarato. Il modello è congelato e non è stato corretto: con il
  WoE empirico il Gini della scorecard sul test sarebbe 0,337 invece di 0,340, quindi la
  conclusione non cambia. Il LightGBM non è toccato. Dettagli nell'errata del
  [rapporto](reports/validation_report.md#errata-dopo-la-revisione-del-2026-12-18).
- **Un proxy del tasso scoperto tardi.** `installment` ricostruisce `int_rate` quasi
  perfettamente ed è stato escluso dopo l'EDA, con una deviazione documentata (D1).

## 6. Limiti

- **Dati USA, P2P:** la popolazione e il processo di erogazione non sono quelli di una banca
  retail europea.
- **Solo prestiti approvati:** il modello vede soltanto chi è stato accettato. La *reject
  inference* non è trattata, quindi la PD sulla popolazione dei richiedenti è distorta.
- **Nessuna variabile macro:** il modello non conosce il ciclo economico e non può anticipare un
  peggioramento del livello del default come quello del 2015. La Parte 2 aggiunge dati macro
  real-time: non migliorano la discriminazione e non correggono il livello
  ([sezione 8](#8-parte-2-macro-aspettative-e-nuove-architetture)).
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

I comandi della Parte 2 sono nella [sezione 8.6](#86-come-riprodurre-la-parte-2).

## 8. Parte 2: macro, aspettative e nuove architetture

**In una riga.** Sul test 2015, già osservato nella Parte 1:
- solo **TabM** supera il LightGBM della Parte 1, di **+0,007 di Gini**. Il criterio
  pre-registrato è superato, ma il guadagno è sotto 0,01 e sulla validation aveva segno opposto;
- FT-Transformer non supera il LightGBM e le macro statali non danno guadagni rilevanti (con
  FT-Transformer peggiorano);
- TabPFN su CPU è peggiore di 0,025;
- le macro nazionali non correggono il livello del default nel backtest 2011–2014.

### 8.1 Domande e metodo

Tre domande, fissate in una seconda pre-registrazione
([PREREGISTRATION_v2.md](PREREGISTRATION_v2.md), tag `prereg-v2-freeze`) prima di scaricare dati
macro o addestrare modelli. Le scelte di implementazione successive sono negli addendum A–G:
A–C ed E–G sono committati prima del passo che regolano, D è una nota di documentazione scritta
dopo il training di A6.

1. **Architetture (D1).** Una rete neurale tabellare (TabM, FT-Transformer) o un modello
   foundation (TabPFN-3.5) battono il LightGBM della Parte 1?
2. **Macro per stato (D2).** Tre variabili statali (disoccupazione, sua variazione a 12 mesi,
   variazione annua dei prezzi delle case) migliorano la discriminazione?
3. **Livello (D3).** Tre variabili nazionali, già pubblicate un mese prima dell'emissione, correggono il
   livello della PD:
   - aspettativa SPF sulla disoccupazione;
   - spread BAA;
   - crescita del payroll.

**Regole comuni:**
- stessi split, feature e seed della Parte 1;
- tuning solo sulla validation 2014;
- dati macro **real-time**: per ogni prestito la vintage ALFRED pubblicata prima della data di
  informazione, mai dati rivisti, con un test di assenza di look-ahead per ogni serie;
- `addr_state` serve solo a collegare le macro statali, mai come feature;
- nella Parte 2 il test 2015 è predetto **una sola volta**, dopo il congelamento degli hash di
  tutti gli artefatti.

**Stadio A (discriminazione):** disegno 3×2 (il 2×2 della pre-registrazione esteso a due reti)
{LightGBM, TabM, FT-Transformer} × {senza, con macro statali}, più TabPFN. Confronti di Gini sul test con bootstrap accoppiato a 1.000
ricampionamenti. Per i 4 confronti primari l'IC è al 98,75% (Bonferroni per 4).

**Stadio B (livello):** `logit(PD) = logit(PD_base) + a + b'·macro_t`, regressione logistica con
offset ed errori standard clusterizzati per mese. Prova principale: backtest a finestra
crescente 2011–2014.

### 8.2 Risultati dello stadio A sul test 2015 (test già osservato)

| Confronto primario | Δ Gini | IC 98,75% | Δ sulla validation | Esito |
|---|---:|---:|---:|---|
| A3 − A1: TabM vs LightGBM | **+0,0071** | [+0,0047; +0,0096] | −0,0013 | **superato**; rilevanza pratica limitata, non robusto |
| A6 − A1: FT-Transformer vs LightGBM | +0,0014 | [−0,0014; +0,0042] | −0,0056 | non superato |
| A5 − A1: TabPFN vs LightGBM (20.000 prestiti) | **−0,0245** | [−0,0387; −0,0101] | −0,0239 | non superato: TabPFN peggiore |
| A2 − A1: LightGBM con vs senza macro statali | +0,00004 | [−0,0010; +0,0010] | −0,0014 | non superato |

Differenze sulla PD calibrata. Sulle PD grezze le stime puntuali hanno lo stesso ordine di
grandezza (senza IC); solo A2 − A1 cambia segno, restando praticamente nulla.

![Differenze di Gini sul test 2015](reports/figures/p2_test_comparisons.png)

- **TabM.** È l'unico braccio che supera il criterio. Le predizioni sul test erano già state
  osservate solo per A1 (tasso di default e sottostima erano noti per tutti): TabM è stato
  addestrato e congelato prima e predetto una sola volta. Il guadagno però è
  piccolo, non confermato sulla validation e costoso: 4,8 ore di training su CPU per la griglia di 4
  configurazioni, contro circa 50 s per la griglia di 6 configurazioni del LightGBM (A2). Un'ipotesi, non verificata: TabM è meno sovradattato (Gini sul train 0,439 contro
  0,461), e questo potrebbe aiutarlo in un anno con drift.
- **Macro statali.** Effetto nullo sul LightGBM, minimo e non robusto su TabM (+0,0009),
  negativo su FT-Transformer (−0,0092, significativo).
- **TabPFN.** Il risultato misura la configurazione su CPU: un contesto di 10.000 prestiti
  contro 172.988. Sulla validation, con gli stessi 10.000 prestiti, TabPFN batteva un LightGBM
  addestrato sugli stessi dati (+0,023 di Gini, confronto descrittivo).
- **Calibrazione e stabilità.** Tutti i bracci sottostimano il 2015: PD media 13,4–14,3% contro
  il 14,89% osservato. Il PSI della PD resta sotto 0,02.

### 8.3 Risultati dello stadio B

**Backtest 2011–2014 (prova principale): negativo.**

| Modello | Errore assoluto per anno, pesato |
|---|---:|
| B0, PD di base senza aggiustamento | **0,63 pp** |
| B1, aggiustamento costante | 1,11 pp |
| B2, costante + macro | 2,11 pp |

Su 48 mesi B2 ha un Brier peggiore di B1: differenza +0,00054, IC al 95% da +0,00043 a
+0,00066. Il coefficiente del payroll ha **segno opposto all'atteso**, significativo, in tutte le finestre
dal 2010–11 in poi (nella prima, solo 2010, ha il segno atteso e non è significativo).

**2015 (risultato secondario, test già osservato).** B2 è il più vicino al tasso osservato:
13,71% contro 14,89%, mentre B0 si ferma al 13,04%. Ci arriva però attraverso lo stesso
coefficiente del payroll con il segno sbagliato, in un anno di forte crescita
dell'occupazione. Non è un'evidenza a favore delle macro. È compatibile con l'ipotesi
alternativa pre-registrata: il livello del default tra vintage dipende soprattutto da scelte del
lender che le macro non misurano.

### 8.4 Cosa non ha funzionato

- **Nessuna architettura dà un guadagno rilevante.** TabM supera il criterio formale, ma il
  guadagno è sotto 0,01 di Gini e non è confermato sulla validation. FT-Transformer non supera
  il LightGBM.
- **Le macro statali non aiutano.** Il test copre un solo anno, quindi misura solo le differenze
  tra stati, e con FT-Transformer peggiorano il modello.
- **Le macro nazionali non spiegano il livello del default.** Nel backtest l'aggiustamento
  macro è il peggiore dei tre e il payroll ha il segno sbagliato.
- **TabPFN su CPU non è praticabile.** È peggiore e servono 3,8 ore per 20.000 prestiti, contro
  1,5 s del LightGBM per 283.026. In più le sue PD cambiano leggermente con la composizione dei
  blocchi di predizione (addendum C).
- **La sottostima del 2015 resta.** Nessun braccio la corregge.
- **Una decisione non trascritta.** Prima del congelamento avevo deciso di trattare TabPFN come
  analisi esplorativa, ma la decisione non è entrata nel testo congelato. Me ne sono accorto
  prima di calcolare le metriche sul test e ho seguito il testo congelato, quindi A5 − A1 è
  restato tra i confronti primari.

### 8.5 Limiti

- **Test già osservato.** Il tasso di default del 2015 e la sottostima erano noti dalla Parte 1
  quando è stata disegnata la Parte 2.
- **Solo CPU.** Tutti i modelli sono addestrati su CPU. Il controllo di equivalenza CPU/GPU non
  è stato superato da FT-Transformer.
- **FT-Transformer con 25 epoche** invece delle 50 pre-registrate, per la regola di tempo. A6 non
  ha raggiunto un plateau e potrebbe essere sottostimato.
- **TabM con macro (A4) con 50 epoche** invece di 100, per la stessa regola (stima 8,2 ore). La
  configurazione scelta ha usato tutte le 50 epoche, mentre A3 si era fermato all'epoca 45:
  il confronto A4 − A3 mescola l'effetto delle macro con quello del limite di epoche.
- **Backtest dello stadio B non real-time sugli esiti.** Per prevedere l'anno t stima su vintage
  fino a t−1, i cui default a 36 mesi non erano ancora osservabili all'inizio di t. Le macro
  sono real-time, gli esiti no: il disegno favorisce l'aggiustamento macro, che risulta
  comunque peggiore. I modelli di base del backtest riusano gli iperparametri scelti sul 2014.
- **Contesto di TabPFN** limitato a 10.000 prestiti, con la valutazione su un campione di 20.000
  per set. Il risultato non vale per TabPFN in generale, per esempio su GPU con un contesto più
  ampio.
- **Licenza dei pesi TabPFN-3.5:** non commerciale, ammette solo ricerca, valutazione e
  benchmarking. A5 non può servire a decisioni di credito.
- **Backtest breve.** Il backtest 2011–2014 copre una sola fase del ciclo, una ripresa lenta, e
  i vintage 2007–2009 sono piccoli. La variazione macro del 2008–2009 resta fuori.

### 8.6 Come riprodurre la Parte 2

Servono due variabili d'ambiente, mai scritte nel codice:
- `FRED_API_KEY`, la chiave gratuita di FRED;
- `TABPFN_TOKEN`, il token Prior Labs, solo per A5 e dopo aver accettato la licenza dei pesi.

Tempi su CPU: da secondi per i LightGBM a 4–6 ore per ciascuna rete, circa 4 ore per ogni
campione di TabPFN.

```bash
make macro                                           # dati macro real-time in data/external/
uv run python -m pd_model.stage_a train a1           # tempi del LightGBM della Parte 1
uv run python -m pd_model.stage_a train a2           # e così a2s, a3
uv run python -m pd_model.stage_a train a4 --max-epochs 50   # regola di tempo (§4.5)
uv run python -m pd_model.stage_a train a6 --max-epochs 25   # e così a7
uv run python -m pd_model.stage_a train a5 --eval-size 20000
uv run python -m pd_model.stage_a a5compare          # addendum E: A5 vs LightGBM sul contesto
uv run python -m pd_model.stage_a report             # tabelle su train e validation
uv run python -m pd_model.stage_b                    # stadio B: backtest 2011-2014
uv run python -m pd_model.final_p2 freeze            # hash di tutti gli artefatti
uv run python -m pd_model.final_p2 predict           # unica lettura del test 2015
uv run python -m pd_model.final_p2 metrics           # metriche dalle PD salvate
uv run python -m pd_model.final_p2 figure            # figura dei confronti
```

`predict` si rifiuta di partire in due casi:
- un artefatto è diverso dal congelamento in `reports/prereg_v2_freeze.json`;
- il test è già stato predetto.

Rifare il freeze cambierebbe la cronologia del repository. Dettagli e risultati completi sono
nelle sezioni 8–10 del [rapporto di validazione](reports/validation_report.md).

### Struttura

```
├── README.md
├── LICENSE
├── PREREGISTRATION.md       # ipotesi, deviazioni, cronologia e risultati
├── PREREGISTRATION_v2.md    # Parte 2: testo congelato (tag prereg-v2-freeze) e addendum A–G
├── pyproject.toml
├── Makefile
├── data/                    # non versionata: raw/, interim/, processed/, models/, external/
├── notebooks/               # 01_eda, 02_results: solo chiamate a src/ e grafici
├── src/pd_model/            # config, data, features, split, eda, benchmark, scorecard,
│                            # gbm, calibration, sensitivity, evaluate, freeze, explain, report;
│                            # Parte 2: macro, neural, foundation, stage_a, stage_b, final_p2
├── tests/                   # test su dataset sintetico
└── reports/
    ├── figures/             # eda_*: EDA (train); m5_*: test; m6_*: SHAP sul test; p2_*: Parte 2
    ├── tables/              # m4_*: train/validation; m5_*, m6_*: test; p2_*: Parte 2
    ├── prereg_freeze.json   # hash dei modelli valutati sul test
    ├── prereg_v2_freeze.json  # hash degli artefatti della Parte 2, prima del test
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
