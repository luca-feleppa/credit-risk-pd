# EDA — Sintesi e decisioni proposte (milestone 3)

> **Documento storico del milestone 3.** Le decisioni proposte qui sono state poi approvate e
> applicate in [PREREGISTRATION.md](../PREREGISTRATION.md) (§6.1). Alcune cifre sono state
> corrette nella revisione del 2026-12-18 (errata del
> [rapporto di validazione](validation_report.md#errata-dopo-la-revisione-del-2026-12-18)).

> **Abstract (EN).** Exploratory analysis of the 618,584 loans in the perimeter. Target-based
> analyses (default rates, WoE, preliminary IV) use the train vintages 2007–2013 only; the
> comparisons across sets (missing values, column availability, distributions, PSI) use no target.
> Main findings: the lender's own grades remain the strongest single signal (IV 0.26 for `sub_grade`
> vs 0.14 for FICO, the best independent variable); `installment` is a disguised copy of the
> interest rate; 37 credit-bureau variables only exist from 2012, so ~20–30% of train is missing
> them. That missing block, not a change in the distribution, drives their huge train-to-test PSI;
> 14 variables exist only in the test year and must be dropped. Proposed decisions for milestone 4
> are listed at the end. **None has been applied yet.**

Riproduzione: `make eda` (oppure `uv run python -m pd_model.eda`). Logica in `src/pd_model/eda.py`,
notebook `notebooks/01_eda.ipynb`, figure in `reports/figures/eda_*.png`, tabelle complete in
`reports/tables/eda_*.md`.

**Regola seguita.** Le analisi con il target girano solo sul train 2007–2013: le funzioni rifiutano
righe di validation o test (`require_train`, con un test dedicato). I confronti tra set usano un
frame da cui il target è stato rimosso. Nessun tasso di default di validation o test è stato
calcolato in questo milestone. Le IV sono preliminari (bande per decili): la selezione vera avverrà
con il binning ottimale della scorecard al milestone 4.

---

## Osservazioni chiave

1. **Il default del train oscilla tra i vintage e il train è dominato dal 2012–2013.** Il tasso va dal
   17,9% del 2007 (251 prestiti) al 9,9% del 2010, poi risale al 13,6% (2012) e al 12,3% (2013).
   2012 e 2013 sono l'83% del train, quindi la PD media stimata rifletterà soprattutto quei vintage
   (`eda_default_rate_by_year.png`).

2. **I grade del lender sono monotoni, i sub-grade alti sono rumorosi.** Il default va dal 5,7% di A
   al 30,5% di G. Tra sub-grade adiacenti ci sono 8 passi non crescenti su 34, tutti in D–G, dove i
   conteggi sono piccoli: G3 ha 7 prestiti nel train, con un tasso del 71% (`eda_default_rate_by_grade.png`).

3. **Il benchmark parte avvantaggiato.** IV preliminare: `sub_grade` 0,257, `int_rate` 0,246,
   `grade` 0,228. La migliore variabile indipendente, `fico_mid`, arriva a 0,137, seguita da
   `annual_inc` con 0,089. 25 variabili candidate superano la soglia IV > 0,02 (`eda_iv_train.png`).
   Battere `sub_grade` richiederà di combinare molte variabili deboli.

4. **`installment` è il tasso d'interesse travestito.** Con durata fissa a 36 mesi, la rata è una
   funzione di importo e tasso: `installment / loan_amnt` ha una correlazione di Spearman di 0,997
   con `int_rate` (train). Di conseguenza `installment_to_income`, che ha IV 0,064 contro 0,044 di
   `loan_to_income`, porta nel modello una parte del pricing del lender.

5. **37 variabili del credit bureau esistono solo dal 2012.** 10 esistono da 2012-03, 2 da 2012-06 e
   25 da 2012-08. Il primo mese di 2012-08 è riempito solo in parte (84% mancante), da 2012-09 in poi
   lo è del tutto. Nel train mancano per il 20–30% delle righe (fino all'86% per le strutturali), in
   validation e test quasi mai (`eda_missing_by_year.png`). Il blocco "non ancora raccolto" è neutro
   per il rischio: default 12,3% prima di 2012-08 contro 12,5% dopo.

6. **La loro instabilità è un artefatto del blocco di missing.** Il PSI train→test di queste variabili
   va da 0,07 a 3,9 (oltre 0,6 per 33 su 37). Ricalcolato usando solo i prestiti del train emessi da quando la variabile esiste,
   scende sotto 0,10 per 36 su 37. L'unica eccezione è `num_tl_120dpd_2m`, con 0,15
   (`eda_psi_train_vs_test.png`). Su questo sotto-campione alcune hanno IV utile:
   `tot_hi_cred_lim` 0,077, `bc_open_to_buy` 0,076, `avg_cur_bal` 0,069.

7. **14 variabili esistono solo nel test.** Sono comparse a dicembre 2015 e mancano anche per circa
   metà dei prestiti di quel mese: `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`,
   `mths_since_rcnt_il`, `total_bal_il`, `il_util`, `open_rv_12m`, `open_rv_24m`, `max_bal_bc`,
   `all_util`, `inq_fi`, `total_cu_tl`, `inq_last_12m`.

8. **Le domande congiunte sono solo nel test.** I 239 prestiti `Joint App` sono stati tutti emessi da
   2015-10 in poi. `annual_inc_joint`, `dti_joint` e `verification_status_joint` esistono solo per
   loro. Le 13 colonne `sec_app_*` e `revol_bal_joint` sono vuote in tutto il perimetro.

9. **Colonne costanti.** `term` (per costruzione del perimetro), `policy_code` (sempre 1) e
   `disbursement_method` (sempre "Cash").

10. **I missing strutturali sono la norma, non l'eccezione.** `mths_since_last_record` manca all'84% e
    `mths_since_last_delinq` al 51%: "evento mai avvenuto". Nel train la loro IV è quasi nulla (0,0016
    e 0,0009). Lo stesso vale per `delinq_2yrs` (0,0004) e `pub_rec` (0,0006). Le delinquenze passate
    non distinguono i prestiti approvati, plausibilmente perché la selezione all'ingresso le ha già
    filtrate.

11. **Le variabili numeriche principali sono monotone e con il segno atteso** (`eda_default_by_band_numeric.png`).
    FICO: dal 18,5% della fascia più bassa al 5,5% della più alta. DTI: dal 9,7% al 16,6%. Reddito:
    dal 18,2% all'8,0%. `revol_util`: dall'8,3% al 16,0%. Anzianità creditizia: dal 15,6% al 10,5%,
    ma con IV 0,018, sotto la soglia. `loan_amnt` da solo non è monotono (IV 0,008); rapportato al
    reddito sì.

12. **Categoriche: `emp_length` conta solo quando manca.** Da 0 a 10 anni il default resta tra 11,5% e
    13,0%. Il "missing" è al 18,2% (`eda_default_by_band_categorical.png`). Per gli altri campi:
    - `home_ownership`: MORTGAGE 10,5%, OWN 13,1%, RENT 14,3%; OTHER/NONE (175 prestiti) 17,1%.
    - `purpose`: small_business 21,9% contro car e major_purchase 9,4%; `wedding` (1.892 prestiti nel
      train) ed `educational` (309) quasi spariscono dopo il 2013 (11 e 1 prestiti).
    - `addr_state`: IV 0,015, sotto la soglia (NV 17,0%, minimo 10,2%; `eda_default_by_state.png`).

13. **Le variabili di base sono stabili; tre campi del processo del lender no.** PSI train→test:
    - `fico_mid` 0,057, `dti` 0,084, `annual_inc` 0,011, `revol_util` 0,037, `loan_to_income` 0,004:
      stabili.
    - `initial_list_status`: PSI 0,77. La quota di prestiti "whole" passa dal 18% del train al 59% del
      test, ma l'IV è 0,0006: è un canale di funding, non un attributo del debitore.
    - `verification_status`: PSI 0,197. Nel train i verificati sono più rischiosi (13,0% contro 12,0%)
      perché il lender verifica i casi dubbi; IV 0,0016.
    - `purpose`: PSI 0,106, da monitorare.

14. **Cambio di policy sul DTI.** Nel train il DTI non supera mai 34,99. In validation 2.240 prestiti
    hanno DTI > 35, nel test 9.714 (3,4%; 9.715 contando il valore sentinella 999). Il modello dovrà quindi estrapolare. Nel test compaiono
    anche 1 prestito con DTI = 999 (valore sentinella) e 2 con reddito annuo pari a 0 (DTI
    mancante, richieste cointestate).

---

## DECISIONI PROPOSTE per il milestone 4 (da approvare, non applicate)

Le decisioni sono prese guardando il target solo sul train e la stabilità senza target. Quelle
marcate **[PREREG]** si discostano dalla pre-registrazione: se approvate, vanno annotate nella
sezione "Deviazioni" prima di stimare i modelli.

### Escludere

| # | Variabili | Motivo |
|---|---|---|
| E1 | `term`, `policy_code`, `disbursement_method`, le 13 `sec_app_*`, `revol_bal_joint` | costanti o vuote nel perimetro |
| E2 | `application_type`, `annual_inc_joint`, `dti_joint`, `verification_status_joint` | esistono solo per 239 prestiti del test; il train non può stimarne l'effetto. I 239 prestiti restano nel perimetro e vengono valutati con i campi individuali |
| E3 | le 14 variabili introdotte a dicembre 2015 (oss. 7) | assenti in train e validation |
| E4 | `installment` e `installment_to_income` **[PREREG]** | proxy di `int_rate` (ρ = 0,997): violano la regola "score indipendente dal lender". Resta `loan_to_income`. `installment_to_income` è tra le feature derivate della pre-registrazione (§6): va dichiarato come deviazione |
| E5 | `funded_amnt`, `funded_amnt_inv` | ridondanti con `loan_amnt`. `funded_amnt_inv` misura la domanda degli investitori dopo la pubblicazione del prestito, che dipende dal grade |
| E6 | `initial_list_status` | PSI 0,77, IV 0,0006, nessun significato di rischio del debitore |
| E7 | `verification_status` | IV 0,0016, PSI 0,197; è una decisione di processo del lender e il segno è controintuitivo |
| E8 | `num_tl_120dpd_2m` | IV ≈ 0 e PSI 0,15 anche dopo aver tolto il blocco di missing |
| E9 | `addr_state` | IV 0,015 < 0,02 (esclusa dalla scorecard dalla regola pre-registrata); propongo di escluderla anche dal LightGBM, per non dare a 51 livelli occasioni di overfitting |

Restano esclusi come da pre-registrazione `grade`, `sub_grade` e `int_rate` (solo benchmark),
oltre alle colonne di leakage e agli identificativi già rimossi da `features.py`.

### Tenere, lasciando la selezione finale a IV e binning ottimale

`fico_mid`, `annual_inc`, `loan_to_income`, `dti`, `revol_util`, `revol_bal`, `inq_last_6mths`,
`purpose`, `home_ownership`, `emp_length` (vedi T3), `credit_history_months`, `open_acc`, `total_acc`,
`delinq_2yrs`, `pub_rec`, `pub_rec_bankruptcies`, `mths_since_last_delinq`, `mths_since_last_record`,
più il blocco 2012 secondo la decisione B1. `credit_history_months` (IV 0,018) e le variabili con
IV ≈ 0 verranno scartate dalla scorecard dalla soglia pre-registrata, ma restano candidate per il
LightGBM.

### Il blocco di variabili del bureau introdotte nel 2012 (37 variabili)

| Opzione | Descrizione | Pro | Contro |
|---|---|---|---|
| **B1 (raccomandata)** | Train 2007–2013 completo. Per le righe emesse prima del mese di disponibilità della variabile, un codice speciale "non raccolto", distinto dal missing strutturale (`special_codes` di optbinning; NaN + flag dedicato per il LightGBM) | nessuna deviazione dalla pre-registrazione; il blocco è neutro per il rischio (oss. 5); usa tutta l'informazione | il bin "non raccolto" esiste solo nel train: non avrà peso in validation e test |
| B2 **[PREREG]** | Campione di sviluppo ristretto ai prestiti emessi da 2012-09 (120.683 righe, default 12,4%) | variabili complete, PSI pulito | cambia la definizione del train pre-registrata; perde 52 mila prestiti |
| B3 | Escludere il blocco | modello più semplice | perde IV utile (`tot_hi_cred_lim` 0,077, `bc_open_to_buy` 0,076 dal 2012-09) |

Proposta: **B1 come modello principale, B2 come analisi di sensitività** valutata solo sulla
validation e riportata nel validation report. Al milestone 5 il PSI di queste variabili si riporta
in entrambe le versioni, su tutto il train e dalla disponibilità in poi.

### Trasformare

| # | Variabile | Trasformazione | Motivo |
|---|---|---|---|
| T1 | `home_ownership` | `OTHER`, `NONE`, `ANY` → `OTHER` | 175 prestiti nel train, 1 nel test |
| T2 | `purpose` | `educational` e `renewable_energy` (quota < 0,5% nel train) e `wedding` (1,1% del train, ma solo 11 prestiti dopo il 2013) → `other` | categorie rare o sparite dopo il 2013 |
| T3 | `emp_length` | tenere `emp_length_missing` come segnale principale; anni in poche classi (0–1, 2–9, 10+) o lasciati al binning | il default è piatto tra 0 e 10 anni, il missing è al 18,2% |
| T4 | `dti` | `dti` ≥ 999 → missing (valore sentinella); nessun cap sui valori 35–999 | la scorecard ha l'ultimo bin aperto; il LightGBM ha un vincolo monotono, quindi oltre il massimo del train estrapola in modo costante. Documentare il rischio di estrapolazione (3,4% del test sopra il massimo del train) |
| T5 | rapporti sul reddito | `annual_inc` ≤ 0 → missing (già così in `safe_divide`) | 2 casi nel test |
| T6 | missing strutturali | flag `<col>_missing` (già in `features.py`), estesi a `bc_util`, `bc_open_to_buy`, `percent_bc_gt_75`, `il_util`, `all_util` (nessun conto bankcard o rateale) | missing con significato, non imputabile con la media |

### Note per calibrazione e benchmark (nessuna azione ora)

- Il benchmark per `sub_grade` avrà PD molto rumorose per i sub-grade F–G (conteggi di decine nel
  train). La pre-registrazione lo definisce come PD media osservata: lo lascio così e lo documento
  come limite del benchmark, non del modello.
- Il default del train non ha un trend monotono tra i vintage (oss. 1): la crescita verso il 2015
  già documentata nella pre-registrazione non viene corretta.
