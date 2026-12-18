# Pre-registrazione v2 — Parte 2: variabili macro, aspettative di mercato e nuove architetture

> **Stato: CONGELATA** con il commit che porta il tag `prereg-v2-freeze`. Prima di quel commit
> non sono stati scaricati dati macro né addestrati modelli. Ogni modifica successiva va
> registrata come deviazione (§8).
>
> **Scelte approvate il 2026-12-10:**
> - tutte le architetture (TabM, FT-Transformer, TabPFN) su CPU, senza GPU esterna; un modello
>   troppo lento viene saltato secondo la regola di tempo del §4.5, che dipende solo dal tempo e
>   mai dai risultati;
> - TabPFN su un sottocampione (§4.4);
> - tre variabili macro nazionali per lo stadio B (§3.4);
> - data di informazione al primo giorno del mese *m*−1 (§3.1);
> - PD di base rolling-origin per il backtest dello stadio B (§5.2).

| Voce | Valore |
|---|---|
| Data di redazione | 2026-12-10 |
| Branch | `part2` |
| Base | Parte 1 completa (tag `prereg-freeze`; commit del Milestone 7 `0ad0643`) |
| Pre-registrazione della Parte 1 | [PREREGISTRATION.md](PREREGISTRATION.md), invariata |

## 0. Nota sul test già osservato

**Il test 2015 è già stato osservato nella Parte 1.** Sono noti:
- il tasso di default (14,89%);
- la sottostima della PD (LightGBM calibrato 13,7%);
- il Gini dei modelli della Parte 1 (LightGBM 0,375, scorecard 0,340, `sub_grade` 0,357);
- l'andamento del default per vintage.

Di conseguenza:
- ogni risultato della Parte 2 sul 2015 è dichiarato come **"test già osservato"** e non come
  stima fuori campione indipendente;
- per lo **stadio A** (discriminazione) il 2015 resta il set di confronto finale, valutato una
  sola volta per tutti i modelli, ma con questa avvertenza;
- per lo **stadio B** (livello della PD) il 2015 è **solo un risultato secondario**: la
  sottostima del 2015 è proprio ciò che lo stadio B cerca di correggere, ed è nota. La prova
  principale è il backtest 2011–2014 (§5.3).

Le scelte di questo documento sono motivate da ragionamento economico e da vincoli pratici. Non
derivano da analisi sul 2015 diverse da quelle già pubblicate nella Parte 1.

## 1. Domande di ricerca e ipotesi

**D1 — Architetture.**
- *Domanda:* due reti neurali per dati tabellari (TabM e FT-Transformer) e un modello
  foundation (TabPFN) battono in discriminazione il LightGBM della Parte 1?
- *H1a:* né TabM né FT-Transformer superano il LightGBM in modo significativo. Su dati
  tabellari di questa dimensione i GBDT restano di solito competitivi; un eventuale guadagno
  sarebbe piccolo (< 0,01 di Gini).
- *H1b:* TabPFN, limitato a un contesto di pochi prestiti di train perché si esegue su CPU (§4.4),
  **non** supera il LightGBM stimato su 172.988 prestiti.

**D2 — Macro per stato (variazione tra stati).**
- *Domanda:* disoccupazione statale e variazione dei prezzi delle case statali, usate come
  feature, migliorano la discriminazione?
- *H2:* migliorano poco. Il test 2015 è un solo anno, quindi misura solo la variazione **tra
  stati** nello stesso periodo; nella Parte 1 `addr_state` aveva IV 0,015. Ci aspettiamo un
  guadagno di Gini positivo ma inferiore a 0,005.

**D3 — Modello di livello (due stadi).**
- *Domanda:* variabili macro nazionali e aspettative di mercato note al momento della richiesta
  spiegano il livello del tasso di default per periodo di emissione, e correggono la sottostima?
- *H3:* le variabili macro riducono l'errore sul tasso di default annuo rispetto a nessun
  aggiustamento e a un aggiustamento costante.
- *Ipotesi alternativa, da tenere esplicita:* il livello del default tra vintage dipende
  soprattutto da scelte del lender (politica di credito, mix di prodotto, canali di funding) che
  le variabili macro non misurano. In questo caso lo stadio B non batte l'aggiustamento costante.

## 2. Dati, perimetro e split

- **Perimetro, target, split e feature: identici alla Parte 1.**
  - train 2007–2013 (172.988 prestiti);
  - validation 2014 (162.570);
  - test 2015 (283.026);
  - 80 feature del LightGBM; seed 42.
- **Vintage piccoli:** il 2007 ha 251 prestiti, il 2008 1.562 e il 2009 4.716. Ogni statistica
  per periodo è pesata per numero di prestiti, e questi vintage sono segnalati nei risultati.
- **`addr_state`** si usa solo come chiave per collegare i dati macro statali. Non entra mai
  come feature.

## 3. Variabili macro e regole real-time

### 3.1 Data di informazione

`issue_d` è noto solo a livello di mese, e la data della richiesta precede l'emissione di un
numero di giorni non osservato. Regola conservativa:

> **Data di informazione** di un prestito emesso nel mese *m* = **primo giorno del mese *m*−1**.
> Si usa solo ciò che era pubblicato **prima** di quella data.

In pratica i dati vengono "congelati" circa un mese prima dell'inizio del mese di emissione, così
da essere noti anche per richieste presentate nel mese precedente.

### 3.2 Regole vincolanti

1. **Fonti gratuite:**
   - FRED e ALFRED (Federal Reserve Bank of St. Louis);
   - Philadelphia Fed: Survey of Professional Forecasters e Real-Time Data Set.
2. **Serie soggette a revisione:** si usa la **versione (vintage) in vigore alla data di
   informazione**, cioè la vintage ALFRED con data ≤ data di informazione, e l'ultima
   osservazione presente in quella vintage. Il ritardo di pubblicazione è quindi quello reale,
   non ipotizzato.
3. **Serie di mercato non soggette a revisione** (rendimenti, spread): media dell'ultimo mese di
   calendario completo prima della data di informazione.
4. **Vintage mancanti:** se per una data non esiste una vintage precedente, il valore è
   **mancante**, con flag. Non si riempie mai con dati rivisti né con osservazioni successive.
   Atteso per i primi mesi del 2007–2008.
5. **Serie senza storia di vintage:** se una serie soggetta a revisione non ha vintage per la
   maggior parte del periodo 2008–2015, viene **esclusa**. La sostituzione è documentata come
   deviazione; nessuna approssimazione con dati rivisti.
6. **Codice e test:** modulo `src/pd_model/macro.py` con cache in `data/external/` (non
   versionata). Per **ogni serie** un test verifica che per ogni prestito:
   - la data della vintage usata sia ≤ data di informazione;
   - il periodo dell'osservazione usata sia anteriore alla data di informazione.

### 3.3 Variabili macro per stato (stadio A, D2)

| Variabile | Fonte (FRED/ALFRED) | Trasformazione | Segno atteso sul rischio |
|---|---|---|---|
| `state_ur` | tasso di disoccupazione statale, destagionalizzato (`{ST}UR`, BLS LAUS), vintage ALFRED | ultimo mese pubblicato | + |
| `state_ur_chg12` | come sopra | variazione sui 12 mesi, nella stessa vintage | + |
| `state_hpi_yoy` | FHFA All-Transactions HPI statale (`{ST}STHPI`), trimestrale, vintage ALFRED | variazione % annua dell'ultimo trimestre pubblicato, nella stessa vintage | − |

Copertura attesa:
- le vintage ALFRED della disoccupazione statale partono dal giugno 2007, quelle dell'HPI
  statale dal maggio 2008;
- per i prestiti precedenti la variabile è mancante con flag (regola 4): sono circa 1.100
  prestiti emessi prima del luglio 2008, tutti nel train;
- la copertura effettiva viene verificata e documentata nel milestone dati.

Nel LightGBM con macro si aggiungono i vincoli di monotonia secondo il segno atteso.

### 3.4 Variabili macro nazionali per lo stadio B (D3): massimo 4

**Scelta: 3 variabili.**

| # | Variabile | Fonte | Costruzione real-time | Segno atteso sul default | Motivazione economica |
|---|---|---|---|---|---|
| 1 | `spf_unemp_chg` | SPF, Philadelphia Fed (mediana, `UNEMP`) | previsione a 4 trimestri meno previsione del trimestre corrente (`UNEMP6 − UNEMP2`), dall'ultima indagine **pubblicata** prima della data di informazione | + | Il default di un prestito a 36 mesi dipende dal mercato del lavoro **futuro**: un aumento atteso della disoccupazione anticipa perdite di reddito dei debitori. È un'aspettativa, nota per costruzione al momento della richiesta. |
| 2 | `baa_spread` | FRED `BAA10Y` (Moody's BAA − Treasury 10 anni) | media del mese completo precedente | + | È il prezzo di mercato del rischio di credito e un indicatore delle condizioni finanziarie: si allarga quando il mercato si aspetta più insolvenze. Dati di mercato, non rivisti. |
| 3 | `payems_yoy` | FRED/ALFRED `PAYEMS` (occupati non agricoli) | variazione % annua dell'ultimo mese pubblicato, nella vintage in vigore | − | È lo stato **attuale** del mercato del lavoro, distinto dall'aspettativa della variabile 1. Rivisto spesso, quindi si usano le vintage. |

**Candidati non proposti, con motivazione:**
- **Percorso atteso dei tassi** (spread Treasury 2 anni − fed funds, o forward a 1 anno). Dal
  dicembre 2008 al dicembre 2015 i fed funds erano al limite inferiore dello zero, quindi lo
  spread varia pochissimo per gran parte del campione e l'effetto economico è ambiguo (rialzi
  attesi = economia forte, ma anche oneri maggiori sul debito a tasso variabile). Non incluso.
- **Livello della disoccupazione nazionale:** molto correlato con la variabile 3 e con la
  disoccupazione statale; si preferisce la coppia stato attuale (payroll) + aspettativa (SPF).
- **PIL real-time:** trimestrale e rilasciato con più ritardo; ridondante con il payroll.

**Perché 3 e non 4.** Lo stadio B si stima su pochi cluster mensili: 12 mesi per prevedere il
2011, 48 per il 2014. Ogni variabile in più consuma gradi di libertà su una dimensione (il tempo)
dove i dati sono scarsi.

## 4. Stadio A — Discriminazione (D1, D2)

### 4.1 Disegno

Disegno 2×2 esteso a due reti neurali, più un braccio foundation:

| | Senza macro | Con macro per stato |
|---|---|---|
| **LightGBM** | A1 = LightGBM della Parte 1, **invariato** (nessun nuovo tuning) | A2 = stessa griglia della Parte 1 (6 punti), feature + 3 macro statali e relativi flag |
| **TabM** | A3 | A4 = come A3, con le 3 macro statali |
| **FT-Transformer** | A6 | A7 = come A6, con le 3 macro statali |
| **TabPFN** | A5 (§4.4) | — |

Ordine di esecuzione: A2, A3, A4, A6, A7, A5 (dal più economico al più costoso).

### 4.2 Preprocessing comune alle reti neurali

Stimato solo sul train, identico per TabM e FT-Transformer:
- numeriche: trasformazione quantile verso una normale; i mancanti diventano 0 dopo la
  trasformazione, affiancati dai flag `_missing` e `not_collected_*` già presenti;
- categoriche (`home_ownership`, `purpose`): one-hot per TabM, embedding nativi per
  FT-Transformer;
- nessuna feature nuova.

**Limiti noti:** le reti neurali non hanno vincoli di monotonia, a differenza del LightGBM. Le
direzioni economiche delle variabili principali vengono verificate a posteriori con le
dipendenze parziali, solo come descrizione.

### 4.3 Le due reti neurali

**TabM** (Gorishniy et al., ICLR 2025; pacchetto `tabm` 0.0.3, Apache 2.0): un ensemble
efficiente di MLP.
- fissi: k = 32 membri dell'ensemble, AdamW, batch 1.024, massimo 100 epoche, early stopping
  sull'AUC di validation (pazienza 10), seed 42;
- griglia di 4 punti: profondità {2, 3} × larghezza {256, 512}, learning rate 1e-3, weight
  decay 1e-4;
- **selezione sull'AUC della validation 2014.**

**FT-Transformer** (Gorishniy et al., NeurIPS 2021; pacchetto `rtdl_revisiting_models` 0.0.2,
Apache 2.0): un transformer con un token per feature.
- **una sola configurazione, quella predefinita degli autori** (`get_default_kwargs()`: 3
  blocchi, dimensione 192, 8 teste, dropout di attenzione 0,2, dropout FFN 0,1), proposta dagli
  autori come forte senza tuning. Nessuna griglia, perché su CPU ogni configurazione costa ore;
- AdamW con learning rate 1e-4 e weight decay 1e-5 (i valori predefiniti degli autori), batch
  1.024, massimo 50 epoche, early stopping sull'AUC di validation (pazienza 5), seed 42.

### 4.4 TabPFN (modello foundation)

**Versione verificata il 2026-12-10** (repository e documentazione ufficiale di Prior Labs):

| Voce | Situazione |
|---|---|
| Pacchetto | `tabpfn` 10.3.0 (26 novembre 2026), codice Apache 2.0, Python ≥ 3.10, richiede PyTorch |
| Checkpoint locale predefinito | TabPFN-3.5 (il successivo TabPFN-4 è disponibile solo via API) |
| Licenza dei pesi 3.5 | "TABPFN-3.5 License v1.0", **non commerciale**: ricerca, valutazione e benchmarking; i risultati non possono servire a decisioni commerciali o prodotti a pagamento |
| Download dei pesi | richiede un account Prior Labs e l'accettazione della licenza (token `TABPFN_TOKEN`) |
| Limiti di dimensione | fino a 1.000.000 di righe e 20.000 colonne **su GPU**; **su CPU 5.000 righe di training** (TabPFN-3 e 3.5), superabili con `TABPFN_ALLOW_CPU_LARGE_DATASET=true`, ma "lento" secondo la documentazione |
| Alternativa a licenza permissiva | pesi TabPFN-2 (Apache 2.0 con obbligo di attribuzione), massimo 10.000 righe |

**Configurazione** (approvata: niente GPU esterna, quindi sottocampione su CPU):
- TabPFN-3.5 su CPU, con impostazioni predefinite e nessun tuning. La licenza dei pesi viene
  accettata dall'utente con il proprio account Prior Labs; se non viene accettata, A5 non si
  esegue e lo si documenta;
- contesto di **10.000 prestiti del train** estratti a caso (seed 42, stratificati per target);
- valutazione su un **campione casuale fisso di 50.000 prestiti** della validation e del test
  (seed 42). Il LightGBM A1 viene valutato **sugli stessi prestiti**, per un confronto accoppiato.

Se dopo una prova di tempo su 1.000 prestiti l'inferenza stimata sui due campioni supera 8 ore,
il campione scende a 20.000 per set; se anche così supera 8 ore, A5 è "non eseguito per limiti di
calcolo" (§4.5). È una regola dipendente solo dal tempo, non dai risultati.
TabPFN non viene usato con le variabili macro.

**Limite del confronto:** TabPFN vede 10.000 prestiti contro i 172.988 del LightGBM. Un esito
negativo misurerà TabPFN **in questa configurazione su CPU**, non il modello in assoluto.

### 4.5 Risorse di calcolo e regola di tempo

- **Hardware:** nessuna GPU NVIDIA. CPU AMD a 16 thread, circa 20 GB di RAM. Tutto gira su CPU
  (PyTorch in versione CPU).
- **Tempi:** si registrano i tempi di training e di inferenza (secondi, per modello e set) in
  `reports/tables/p2_timing.md`.
- **Budget:** 8 ore di training per braccio (A3, A4, A6, A7, griglia inclusa); 8 ore di
  inferenza per A5 (§4.4).
- **Stima:** prima di ogni braccio si misura la durata della prima epoca della prima
  configurazione e la si moltiplica per il numero massimo di epoche e di configurazioni. Il
  giro di prova viene scartato e il training riparte da zero con lo stesso seed. Le metriche di
  validation del giro di prova non vengono guardate.
- **Se la stima supera il budget**, nell'ordine:
  1. il massimo di epoche si dimezza (TabM 50, FT-Transformer 25), con la stessa pazienza;
  2. se ancora non basta, il braccio è **"non eseguito per limiti di calcolo"** e lo si
     documenta come risultato. La decisione si prende con l'utente, guardando solo la stima di
     tempo.
- Un braccio saltato non cambia il resto del disegno: la correzione di Bonferroni resta quella
  per quattro confronti primari (§4.7), quindi conservativa.

### 4.6 Calibrazione

Per A2–A7 si usa la stessa procedura della Parte 1:
- metodo (isotonic o Platt) scelto per Brier medio in una CV a 5 fold sulla validation 2014;
- calibratore stimato su tutta la validation.

### 4.7 Metriche e criteri di successo (stadio A)

**Metriche per ogni modello, su train, validation e test (già osservato):**
- AUC, Gini, KS, Brier;
- calibrazione per decili della PD prevista e PD media contro tasso osservato;
- PSI della PD tra train e test;
- IC bootstrap al 95% del Gini (1.000 ricampionamenti, seed 42).

**Confronti primari** (differenze di Gini sul test, **bootstrap accoppiato** a 1.000
ricampionamenti). Con quattro confronti primari si applica Bonferroni: intervalli al **98,75%**
(1 − 0,05/4).

| Confronto | Domanda | Successo se |
|---|---|---|
| A3 − A1 (TabM vs LightGBM, senza macro) | D1 | differenza > 0 e estremo inferiore dell'IC al 98,75% > 0 |
| A6 − A1 (FT-Transformer vs LightGBM, senza macro) | D1 | come sopra |
| A5 − A1 sugli stessi prestiti (TabPFN vs LightGBM) | D1 | come sopra |
| A2 − A1 (LightGBM con vs senza macro) | D2 | come sopra |

**Confronti secondari** (IC al 95%, informativi): A4 − A3 e A7 − A6, cioè ciascuna rete
neurale con e senza macro.

**Rilevanza pratica:** una differenza significativa ma inferiore a 0,01 di Gini viene dichiarata
"statisticamente significativa ma di rilevanza pratica limitata", come nella Parte 1.

**Coerenza con la validation:** un miglioramento sul test accompagnato da un peggioramento sulla
validation 2014 viene segnalato come non robusto.

## 5. Stadio B — Livello della PD (D3)

### 5.1 Modello

    logit(PD_adj) = logit(PD_base) + a + b' · macro_t

- regressione logistica con **offset** `logit(PD_base)` sui dati a livello di prestito;
- errori standard **clusterizzati per mese di emissione**, perché le macro sono costanti nel
  mese;
- nessuna selezione automatica delle variabili: sempre tutte e sole le variabili del §3.4.

### 5.2 PD di base senza informazione dal futuro

Il LightGBM della Parte 1 è stato stimato sui vintage 2007–2013. Le sue PD su quegli anni sono
**in campione**: usarle come offset nel backtest 2011–2013 significherebbe che la PD di base
dell'anno *t* "conosce" già i default dell'anno *t*. Scelta:

- **PD di base nel backtest, rolling-origin.** Per ogni anno *s* = 2010, …, 2014 si ristima un
  LightGBM con gli **iperparametri congelati della Parte 1** (`num_leaves` 15,
  `min_child_samples` 1000, `learning_rate` 0,03, 801 iterazioni fisse, seed 42, stessi vincoli),
  sui soli vintage < *s*. Le sue PD non calibrate sui prestiti dell'anno *s* sono la PD di base
  di quell'anno: fuori campione per costruzione.
- **Questi modelli non sostituiscono il LightGBM della Parte 1:** servono solo a costruire offset
  onesti per il backtest. Il modello per *s* = 2014 è stimato sugli stessi vintage del LightGBM
  della Parte 1, con gli stessi parametri e iterazioni, e coincide con la sua PD non calibrata;
  viene verificato nel milestone.
- **Applicazione secondaria al 2015.** PD di base = PD non calibrata del LightGBM della Parte 1;
  lo stadio B è stimato sugli offset onesti 2010–2014.

### 5.3 Backtest con finestra crescente (prova principale)

Per *t* = 2011, 2012, 2013, 2014:
- stima su tutti i prestiti emessi negli anni 2010, …, *t*−1, con le PD di base del §5.2;
- previsione sui prestiti dell'anno *t*.

La stima del 2011 si basa sui soli 12 mesi del 2010: è segnalata come fragile.

**Modelli confrontati**, tutti con la stessa PD di base e la stessa finestra:

| Modello | Specificazione |
|---|---|
| B0 — nessun aggiustamento | PD di base |
| B1 — aggiustamento costante | solo `a`: riporta la PD al tasso medio di lungo periodo della finestra di stima |
| B2 — macro | `a + b' · macro_t`, con le variabili del §3.4 |

### 5.4 Metriche e criteri di successo (stadio B)

**Metriche:**
- **metrica principale:** errore assoluto medio tra tasso di default previsto (PD media) e
  osservato per anno, sugli anni 2011–2014, **pesato per numero di prestiti**. Si riporta anche
  la media semplice per anno;
- Brier e log-loss sui prestiti degli anni di backtest;
- errore per mese (pesato per prestiti) e calibrazione per decili;
- coefficienti con errori clusterizzati, e loro stabilità tra le finestre.

**Successo di D3** se e solo se valgono entrambe le condizioni:
1. B2 ha l'errore principale più basso sia di B0 sia di B1;
2. la differenza di Brier B2 − B1 sugli anni 2011–2014 è negativa, con IC al 95% da un
   **bootstrap a blocchi per mese di emissione** (1.000 ricampionamenti dei mesi, seed 42) tutto
   sotto zero.

**Segni attesi** (§3.4): un coefficiente di segno opposto viene riportato, non rimosso.

**Risultato secondario, 2015 (test già osservato):**
- PD media prevista da B0, B1 e B2 contro il 14,89% osservato, Brier e calibrazione per decili;
- confronto con il 13,7% del LightGBM calibrato della Parte 1;
- non entra nel criterio di successo.

## 6. Cosa non cambia

- Il LightGBM della Parte 1, la sua calibrazione e i suoi risultati restano quelli congelati con
  `prereg-freeze`.
- Nessuna scelta della Parte 2 modifica i risultati della Parte 1.
- I risultati negativi della Parte 2 vengono riportati nel README e nel rapporto di validazione
  quanto quelli positivi.

## 7. Milestone

| Milestone | Contenuto | Uso del test 2015 |
|---|---|---|
| P2-0 | Questo documento, commit e tag `prereg-v2-freeze` | nessuno |
| P2-1 | Dati macro: `macro.py`, cache, test di assenza di look-ahead, copertura per serie | nessuno (solo dati macro) |
| P2-2 | Stadio A: A2–A7 su train e validation, tuning, calibrazione, tempi | nessuno |
| P2-3 | Stadio B: PD di base rolling-origin, backtest 2011–2014 | nessuno |
| P2-4 | Valutazione sul 2015, una sola volta, dichiarata "test già osservato" | sì, una volta |
| P2-5 | Sezioni "Parte 2" di README e rapporto, risultati negativi inclusi | — |

## 8. Deviazioni

_Nessuna al momento della redazione._

## 9. Risultati

_Da compilare dopo i milestone P2-1 … P2-4._

---

## Addendum A — 2026-12-10, scritto prima di qualsiasi training dello stadio A

Il testo sopra questa riga è identico a quello congelato con il tag `prereg-v2-freeze` (commit
`feaf758982c791f23c52204e1d080ed3148e397a`). Si verifica con
`git diff prereg-v2-freeze -- PREREGISTRATION_v2.md`, che mostra solo questo addendum.

Il commit di P2-1 (`881a708`) aveva scritto i risultati dei dati macro nel §9, modificando il
segnaposto congelato "_Da compilare dopo i milestone P2-1 … P2-4._". Quel testo è stato
ripristinato e i risultati sono stati spostati qui (§A.1). Il contenuto non cambia.

### A.1 Risultati di P2-1 (dati macro, commit `881a708`)

Dettagli in [reports/tables/p2_macro_coverage.md](reports/tables/p2_macro_coverage.md) e
nella figura [p2_macro_national.png](reports/figures/p2_macro_national.png). Nessun dato sui
prestiti è stato usato oltre a mese di emissione e stato, per la copertura.

- **Fonti scaricate il 2026-12-10:**
  - 51 serie `{ST}UR` e 51 serie `{ST}STHPI` (50 stati più DC) e `PAYEMS`, con tutte le
    vintage ALFRED 2005–2015;
  - `BAA10Y` giornaliera;
  - il file SPF `medianLevel.xlsx` e il calendario dei rilasci SPF.

  Sorgenti, orari e hash SHA-256 sono in un manifest locale in `data/external/`, non versionato.
- **Look-ahead: zero violazioni** su tutte e sei le variabili. Per ogni valore il controllo
  verifica tre condizioni:
  - pubblicazione strettamente prima della data di informazione;
  - periodo osservato concluso entro quella data;
  - per le vintage, periodo concluso entro la data della vintage.

  Il controllo gira a ogni esecuzione e nei test.
- **Età dei valori alla data di informazione:**
  - disoccupazione statale: periodo osservato 2–3 mesi prima;
  - HPI statale: trimestre osservato 5–7 mesi prima, per il ritardo di pubblicazione FHFA;
  - payroll: 2 mesi prima;
  - indagine SPF: rilasciata da 6 a 84 giorni prima;
  - spread BAA: media del mese completo precedente.
- **Copertura:** 100% dal 2009 per tutte le variabili. Valori mancanti, con flag e mai
  riempiti:
  - `state_ur`: 29 prestiti del 2007. Solo 7 stati (AR, IL, IN, KY, MO, MS, TN) hanno vintage
    ALFRED prima del giugno 2007;
  - `state_hpi_yoy`: 1.124 prestiti emessi fino al giugno 2008, perché la prima vintage
    ALFRED dell'HPI statale è del 22 maggio 2008. Il numero coincide con la stima del §3.3.
- **Revisioni di `BAA10Y`:** confrontati i valori giornalieri di oggi con la prima vintage
  ALFRED disponibile (2014-01-27), sui 2.019 giorni in comune nessun valore è diverso. La
  serie si conferma non rivista, come assunto dalla regola 3 del §3.2.
- **SPF:** l'errata della Philadelphia Fed non riporta correzioni a `UNEMP` per le indagini
  2006–2015. Sono state usate 35 indagini, dal 2007Q1 al 2015Q3.
- **Nota per lo stadio B** (spostata qui dal §9, dove era stata scritta per errore
  modificando il testo congelato), basata sui soli dati macro:
  - dopo il 2010 l'aspettativa SPF (tra −0,7 e −0,3 punti) e lo spread BAA (tra 2,2 e 3,4
    punti) variano poco;
  - la crescita del payroll sale lentamente, da circa 0 a circa +2,4%;
  - la grande variazione è nel 2008–2010, dove i vintage di prestiti sono piccoli.

  Il backtest 2011–2014 avrà quindi poca variazione temporale da sfruttare. È un limite noto
  prima di stimare lo stadio B, non un risultato.
- **Deviazioni:** nessuna.

### A.2 Verifica delle versioni, prima del training

Pacchetti installati il 2026-12-10, confrontati con il §4:

| Componente | Pre-registrazione | Installato | Esito |
|---|---|---|---|
| `tabpfn` | 10.3.0 | 10.3.0 | coincide |
| Checkpoint TabPFN | TabPFN-3.5, predefinito del pacchetto | TabPFN-3.5, `tabpfn-v3.5-20260909.safetensors` (predefinito di 10.3.0) | coincide |
| Licenza dei pesi | TABPFN-3.5 License v1.0, non commerciale | idem, accettata dall'utente con il proprio account Prior Labs | coincide |
| `tabm` | 0.0.3 | 0.0.3 | coincide |
| `rtdl_revisiting_models` | 0.0.2 | 0.0.2 | coincide |
| PyTorch | versione CPU | 2.15.0+cpu | coincide |

- **Librerie della Parte 1** (pandas, numpy, scikit-learn, LightGBM, optbinning): nessuna
  versione è cambiata nel lockfile; l'installazione ha solo aggiunto dipendenze nuove.
- **Token:** il pacchetto lo legge dalla variabile d'ambiente `TABPFN_TOKEN`, impostata
  dall'utente e mai scritta in file del progetto. Con `TABPFN_NO_BROWSER=1` non apre il login
  nel browser.
- **Rete:** nel codice di `tabpfn` 10.3.0 le chiamate di rete sono solo per l'autenticazione e
  il download dei pesi; tra le dipendenze non ci sono pacchetti di telemetria. I dati dei
  prestiti restano in locale.

**Esito: nessuna differenza dalla pre-registrazione, quindi nessuna modifica.**

### A.3 Regola di scarto per tutti i modelli dello stadio A

Vale per A2, A2s (§A.4), A3, A4, A5, A6 e A7, e completa i §4.4 e §4.5 senza sostituirli.

- **Soglia di tempo: 8 ore di training per modello**, griglia inclusa. La stima si fa prima del
  training completo:
  - reti neurali: durata della prima epoca della prima configurazione, moltiplicata per il
    numero massimo di epoche e di configurazioni (§4.5);
  - LightGBM: una prova ridotta, cioè un punto della griglia, moltiplicata per il numero di
    punti;
  - TabPFN non ha una fase di training: la soglia si applica all'inferenza, stimata con la
    prova su 1.000 prestiti del §4.4.
- **Soglia di memoria:** un modello si scarta se il processo esaurisce la memoria disponibile
  (circa 20 GB di RAM) anche dopo aver ridotto il batch di inferenza.
- **Rimedi prima dello scarto**, già pre-registrati:
  - per le reti, si dimezzano le epoche massime (§4.5);
  - per TabPFN, i campioni scendono da 50.000 a 20.000 (§4.4).
- **Mai per i risultati.**
  - Un modello si scarta **solo** per tempo o memoria.
  - Le metriche delle prove di tempo non vengono guardate.
  - Nessun modello si scarta o si ripete per le sue prestazioni.
- **Rendicontazione:** ogni modello scartato è riportato nel README e nel rapporto di
  validazione con il motivo e la stima di tempo o di memoria. I confronti che lo
  riguardano sono indicati come "non eseguiti".
- I tempi effettivi di training e inferenza vanno in `reports/tables/p2_timing.md`.

### A.4 Analisi di sensitività A2s: macro statali come scarto dalla media nazionale

È un'**analisi di sensitività, non un confronto principale**: non entra nei criteri di
successo né nella correzione di Bonferroni.

- **Scopo.** Le variabili statali di A2 mescolano due fonti di variazione:
  - la differenza **tra stati** nello stesso mese, che è la domanda D2;
  - l'andamento **nel tempo** comune a tutti gli stati.

  Nel train (2007–2013) la seconda è grande e il LightGBM potrebbe usarla come indicatore del
  periodo di emissione. A2s la toglie.
- **Specificazione.** Per ogni mese di emissione e per ciascuna delle tre variabili statali
  (`state_ur`, `state_ur_chg12`, `state_hpi_yoy`):
  - la media nazionale è la **media semplice tra gli stati** con un valore in quel mese (51
    con DC, non pesata), calcolata con gli stessi valori real-time;
  - la feature è il valore dello stato meno quella media;
  - i flag di valore mancante restano gli stessi di A2.
- **Il resto è identico ad A2:**
  - stesse 80 feature della Parte 1;
  - stessa griglia di 6 punti, early stopping e selezione sulla validation 2014;
  - stessi vincoli di monotonia, con lo stesso segno atteso;
  - stessa procedura di calibrazione.
- **Risultati:**
  - P2-2: metriche su train e validation, accanto ad A1 e A2;
  - P2-4: Gini sul test, già osservato, con IC al 95% del bootstrap accoppiato delle
    differenze A2s − A1 e A2s − A2, solo informativi.
- **Lettura prevista:**
  - se A2s e A2 sono simili, il contributo delle macro statali viene dalla differenza tra
    stati;
  - se A2 è migliore di A2s in validation, una parte del suo guadagno viene dalla variazione
    nel tempo, che in un singolo anno di test pesa poco.

### A.5 Chiarimenti di implementazione, decisi prima del training

Sono dettagli non specificati nel §4, fissati qui prima di vedere qualsiasi risultato.

- **Preprocessing delle reti (§4.2):**
  - colonne binarie, cioè con due valori (flag inclusi): restano 0/1, senza trasformazione
    quantile;
  - colonne numeriche: `QuantileTransformer` verso una normale (1.000 quantili, seed 42),
    stimato sul train;
  - valori mancanti: 0 dopo la trasformazione.
- **TabM:**
  - senza embedding numerici e con dropout 0,1, i valori predefiniti di `TabM.make`;
  - loss: media della log-loss binaria sui 32 membri dell'ensemble;
  - PD: media delle probabilità dei membri, come nella ricetta degli autori.
- **FT-Transformer:** `home_ownership` e `purpose` come feature categoriche con embedding,
  con una categoria in più per i valori non visti nel train.
- **Early stopping delle reti:** AUC sull'intera validation 2014 a ogni epoca. Il tempo di
  questa valutazione è incluso nel tempo di training.
- **TabPFN (A5):**
  - stesse 80 feature della Parte 1, con `home_ownership` e `purpose` dichiarate
    categoriche;
  - metriche di train su 10.000 prestiti del train **fuori dal contesto** (seed 42), per non
    valutare TabPFN sugli stessi prestiti che vede;
  - metriche di validation sul campione fisso di 50.000 prestiti;
  - calibrazione (§4.6) stimata su quel campione di validation;
  - A1 valutato sugli stessi prestiti.
- **Thread CPU:** il valore predefinito di PyTorch (8, i core fisici).

---

## Addendum B — 2026-12-11, scritto prima del training di A6 e A7

Si aggiunge all'addendum A senza modificarlo. `git diff prereg-v2-freeze -- PREREGISTRATION_v2.md`
mostra solo gli addendum A e B.

**Stato al momento della scrittura:**
- A2, A2s, A3 e A4 sono già addestrati, tutti su CPU. Le loro metriche di validation esistono
  nei file di training.
- **Di A6 e A7 non esiste alcuna metrica.** Le prove descritte qui conservano solo differenze
  tra dispositivi e tempi.
- A5 non è ancora stato eseguito.

### B.1 Cosa si è valutato e cosa ne segue

Per accelerare le reti si è valutato di usare la GPU integrata del portatile al posto della CPU
prevista dal §4.5 («Tutto gira su CPU (PyTorch in versione CPU)»). L'uso della GPU era
subordinato a due condizioni:
- superare il controllo di equivalenza del §B.3, con criteri fissati prima della prima prova;
- applicare la regola di tempo sul dispositivo usato (§B.5).

**Esito:** FT-Transformer non supera il controllo (§B.4). **A6 e A7 si addestrano quindi su CPU**,
nello stesso ambiente di A3 e A4, come prevede il §4.5. **Nessun modello dei risultati usa la
GPU.** L'ambiente GPU e il controllo restano documentati per trasparenza.

**Cosa non cambia:**
- architetture, iperparametri, pazienza, seed, preprocessing, early stopping e calibrazione
  restano quelli dei §4.2–4.6 e dell'addendum A;
- A5 (TabPFN) resta su CPU, nella configurazione del §4.4.

### B.2 Ambiente GPU (sperimentale)

| Componente | Versione |
|---|---|
| GPU | AMD Radeon 780M integrata (gfx1103), memoria condivisa con la RAM |
| Driver AMD | 32.0.32029.2010 (18 novembre 2026) |
| Sistema operativo | Windows 11 Pro, build 26300 |
| Python | 3.12.14, perché la build di PyTorch è per cp312; l'ambiente principale usa 3.11.16 |
| PyTorch | `2.10.0+rocm7.14.0a20260611`, build nightly ROCm per Windows di AMD, indice `https://rocm.nightlies.amd.com/v2/gfx110X-all/` |
| ROCm SDK | `rocm-sdk-core`, `rocm-sdk-libraries-gfx110x-all` 7.14.0a20260611 |
| Altre librerie | identiche a `uv.lock`: `tabm` 0.0.3, `rtdl_revisiting_models` 0.0.2, numpy 2.2.6, pandas 3.1.2, scikit-learn 1.9.1, LightGBM 4.7.0 |

- **Sperimentale.** Ambiente nightly, non supportato ufficialmente per questa combinazione di
  sistema operativo e GPU.
- **Separazione.** Vive fuori dal progetto (`~/.venvs/credit-risk-gpu`) e non modifica `.venv`
  né `uv.lock`. Le istruzioni per ricrearlo sono nel README.
- **Solo CPU.** Il progetto funziona anche senza GPU.
- **Riproducibilità.** Un training su GPU non è riproducibile bit per bit, per l'ordine non
  deterministico di alcune somme nel backward. Una ripetizione può differire per arrotondamenti,
  nei limiti verificati al §B.3.

### B.3 Controllo di equivalenza CPU/GPU: criteri

I criteri sono stati fissati il 2026-12-11, prima di qualsiasi prova su GPU, e scritti nel codice
(`stage_a.py`, costanti `DEVICE_*`).

**Procedura:**
- prima configurazione del braccio, 3 epoche sulla CPU e sulla GPU;
- stesso seed, pesi iniziali generati sulla CPU, stesso ordine dei batch, float32;
- dopo ogni epoca, PD sull'intera validation 2014;
- i modelli di prova si scartano;
- si conservano solo differenze e tempi, nessuna AUC in sé.

**Criteri:**
- **equivalenza:** |AUC_CPU − AUC_GPU| ≤ 0,001 sulla validation dopo l'ultima epoca, e correlazione
  tra le PD di validation ≥ 0,999;
- **uso della GPU:** solo se c'è equivalenza **e** se lo speedup è ≥ 1,5. Lo speedup è il rapporto
  tra le mediane dei secondi per epoca, prima esclusa, con la validation inclusa;
- se un criterio non è soddisfatto, il braccio resta su CPU.

**Svolgimento:**
1. Prima versione: CPU e GPU nello stesso processo, quindi la CPU della build ROCm.
   - TabM (A3): superata, vedi §B.4.
   - FT-Transformer: un primo tentativo con batch di predizione 8.192 si è interrotto prima di
     produrre risultati. Il secondo, con batch 2.048, è stato fermato dopo 4,5 ore ancora nelle
     epoche su CPU, senza alcun risultato.
2. Causa: la build ROCm usa OpenBLAS invece di MKL.
   - Prodotto di matrici 2.048 × 2.048: 975 ms contro 41 ms.
   - Un'epoca di FT-Transformer su quella CPU costa circa 2,4 ore.
   - Lo speedup misurato così sarebbe gonfiato.
3. Versione definitiva, **con criteri invariati**:
   - la prova CPU gira nell'**ambiente principale** (PyTorch 2.15.0+cpu con MKL, lo stesso di A3
     e A4), quella GPU nell'ambiente del §B.2 (comandi `devicerun` e `devicecompare`);
   - si registra se pesi iniziali e ordine dei batch coincidono tra i due ambienti (impronte
     SHA-256);
   - il confronto include così anche la differenza di versione di PyTorch, oltre a quella di
     dispositivo.

### B.4 Controllo di equivalenza: risultati

Il controllo riguarda A3 (TabM, configurazione 2 × 256) e A6 (FT-Transformer predefinito). A4 e A7
hanno le stesse architetture con 5 feature in più (le 3 macro statali e i loro flag), quindi
valgono gli stessi esiti.

| | TabM (A3, 2 × 256) | FT-Transformer (A6) |
|---|---|---|
| Ambiente CPU | PyTorch 2.15.0+cpu, 8 thread | idem |
| Ambiente GPU | PyTorch 2.10.0+rocm, Radeon 780M | idem |
| Stessi pesi iniziali (SHA-256) | sì | sì |
| Stesso ordine dei batch (SHA-256) | sì | sì |
| \|AUC_CPU − AUC_GPU\| (soglia ≤ 0,001) | 0,00009 ✓ | 0,00013 ✓ |
| Correlazione delle PD (soglia ≥ 0,999) | 0,99987 ✓ | **0,99784 ✗** |
| Massima differenza assoluta delle PD | 0,012 | 0,035 |
| Secondi per epoca, CPU (3 epoche) | 64 / 63 / 63 | 738 / 804 / 829 |
| Secondi per epoca, GPU (3 epoche) | 26 / 24 / 24 | 465 / 463 / 463 |
| Speedup (soglia ≥ 1,5) | 2,59 ✓ | 1,76 ✓ |
| **Esito** | equivalente, GPU utilizzabile | **non equivalente: resta su CPU** |

- **Prima versione del controllo** (stessa build ROCm), per TabM:
  - |ΔAUC| 0,00007 e correlazione 0,99987;
  - speedup 8,79, gonfiato dalla CPU lenta della build ROCm.
- **Non si cerca la causa della differenza di FT-Transformer.** Potrebbe venire dal dispositivo
  o dalla versione di PyTorch, che qui cambiano insieme. Il criterio era fissato prima e **non si
  rilassa dopo averlo visto fallire**.
- **TabM supera il controllo, ma A3 e A4 sono già addestrati su CPU**, quindi la GPU non viene
  usata per nessun braccio.

### B.5 Regola delle 8 ore sul dispositivo usato

La regola delle 8 ore (§4.5 e §A.3) si applica al **tempo misurato sul dispositivo effettivamente
usato per il training**, con lo stesso metodo: prima epoca della prima configurazione × epoche
massime × configurazioni, validation inclusa.

- **Stima di A6 sulla GPU** (2026-12-11, 17:10, batch di predizione 2.048): 468,8 s × 50 × 1 =
  6,51 ore. Conservata in `estimates.json` sotto la chiave `a6_gpu`; non si usa, perché A6 non
  gira sulla GPU.
- **Stima di A6 sulla CPU**, quella che vale: misurata il 2026-12-11 alle 18:08 nell'ambiente
  principale (8 thread, batch di predizione 2.048):
  - prima epoca 828,4 s × 50 epoche × 1 configurazione = **11,5 ore**, sopra le 8 ore;
  - **rimedio pre-registrato (§4.5, punto 1):** il massimo di epoche si dimezza a **25**, con la
    stessa pazienza 5. Stima dopo il rimedio: 828,4 s × 25 = **5,75 ore**, sotto le 8 ore;
  - **A6 si addestra su CPU con 25 epoche massime.** La decisione dipende solo dalla stima di
    tempo.
- **A7** si stima sulla CPU subito prima del suo training, con la stessa regola e gli stessi
  rimedi (prima 25 epoche, poi "non eseguito" con decisione dell'utente).

### B.6 Tempi nel rapporto

- **Indicazione del dispositivo.** Ogni tempo di training o di inferenza si riporta sempre con il
  dispositivo, per esempio "CPU (8 thread)" oppure "GPU (Radeon 780M)". La colonna `device` è in
  `reports/tables/p2_timing.md`.
- **Nessun confronto tra dispositivi.** I tempi su CPU e su GPU non si confrontano tra loro.
- **Unica eccezione.** Lo speedup del §B.4, che serve solo alla decisione sul dispositivo.
- **Situazione attuale.** Tutti i tempi del training dello stadio A sono su CPU (8 thread).
  - I tempi su GPU compaiono solo qui, nel controllo e nel profilo.
  - Restano non confrontabili con quelli dei bracci.

### B.7 Ottimizzazioni che non cambiano il modello

Prima del controllo si era profilata un'epoca di A6 sulla GPU (modello di prova scartato, nessuna
metrica):

| Fase | Secondi per epoca |
|---|---|
| forward (training) | 122,7 |
| backward | 233,6 |
| passo dell'ottimizzatore | 0,9 |
| estrazione dei batch, rimescolamento, loss, lettura della loss | 0,35 |
| predizione sulla validation, batch 1.024 / 2.048 / 4.096 | 100,6 / 109,2 / 112,1 |
| calcolo dell'AUC | 0,03 |
| caricamento e preprocessing dei dati (una volta per esecuzione) | 4,7 |

- **Su GPU:** il tempo è quasi tutto calcolo della rete, e un batch di predizione da 1.024 avrebbe
  fatto risparmiare circa il 2% con PD identiche.
- **Su CPU**, dove gira A6, si applica solo una modifica: **batch di predizione 2.048** invece di
  8.192 (`PD_PREDICT_BATCH=2048`) per A6 e A7.
  - Serve a contenere la memoria dell'attenzione di FT-Transformer: a 8.192 righe le sole
    matrici di attenzione di un blocco occupano circa 1,7 GB.
  - Un primo tentativo del controllo a 8.192 si era interrotto prima di produrre risultati.
  - È coerente con il §A.3, che prevede la riduzione del batch di inferenza come rimedio di
    memoria.
  - Cambia solo quante righe passano insieme in predizione, non il modello né il training.
  - A3 e A4 hanno usato 8.192.
- **Nient'altro:** i thread CPU restano 8, come fissato al §A.5.
- **Esclusi** perché cambiano l'aritmetica o la procedura: precisione mista, `torch.compile`,
  kernel di attenzione diversi, valutazione della validation meno frequente (contraria al §A.5).

---

## Addendum C — 2026-12-11, scritto durante il training di A6 e prima di A5

Si aggiunge agli addendum A e B senza modificarli.

**Stato al momento della scrittura:**
- A6 è in training su CPU dalle 18:09;
- A7 e A5 non sono iniziati;
- di A5 non esiste alcuna esecuzione su dati reali.

### C.1 Ricerca di risparmi di tempo che non cambiano i risultati (CPU)

Verifiche fatte il 2026-12-11 su modelli e dati sintetici, con i pesi confrontati bit per bit:

| Possibile risparmio | Esito | Decisione |
|---|---|---|
| Piano energetico di Windows | già su «Prestazioni migliori» | nessuna modifica |
| Batch di predizione delle reti, 1.024–8.192 | PD identiche bit per bit; 2.048 è già il più veloce | resta 2.048 (§B.7) |
| Thread di PyTorch da 8 a 16 | pesi diversi dopo 3 passi (circa 6·10⁻⁷) | escluso; restano 8 (§A.5) |
| Caricamento dati, rimescolamento, estrazione dei batch | pochi secondi su circa 14 minuti per epoca | nessun guadagno |
| Attenzione di FT-Transformer con un kernel fuso | cambia l'aritmetica | escluso |
| Blocchi di predizione di TabPFN più grandi | vedi §C.2 | regola del §C.2 |

### C.2 TabPFN: blocchi di predizione da 10.000 prestiti, solo se le PD restano identiche

**Situazione attuale:**
- `foundation.py` chiama `predict_proba` su blocchi di 1.000 prestiti. È una scelta di codice,
  non della pre-registrazione;
- con le impostazioni predefinite (`fit_mode="fit_preprocessors"`), a ogni chiamata TabPFN ricodifica
  l'intero contesto di 10.000 prestiti;
- con blocchi di 1.000, il contesto si ricodifica 60 volte su 60.000 prestiti (50.000 di
  validation più 10.000 di train).

**Modifica proposta:** blocchi da 10.000 prestiti. In TabPFN i prestiti da predire guardano solo il
contesto, quindi la dimensione del blocco dovrebbe cambiare solo il tempo.

**Regola, fissata prima di qualsiasi prova:**
1. Prima si fa la prova di tempo pre-registrata del §4.4, invariata: 1.000 prestiti di
   validation in una sola chiamata, estrapolazione lineare. Questa prova decide il campione,
   50.000 oppure 20.000, prima e indipendentemente dal blocco.
2. Poi si fa il controllo `tabpfnbatchcheck`:
   - stesso modello di A5 (stesso contesto, seed 42);
   - i primi 2.000 prestiti del campione di train fuori dal contesto si predicono in blocchi da
     1.000 e dentro un'unica chiamata da 10.000;
   - si confrontano le PD con `numpy.array_equal`;
   - non si calcola alcuna metrica.
3. A5 usa blocchi da 10.000 **solo se le PD sono identiche bit per bit**. Altrimenti resta a
   1.000.
4. Se la chiamata da 10.000 esaurisce la memoria (RAM libera sotto 1,5 GB), A5 resta a 1.000. È
   il rimedio di memoria del §A.3.
5. Le impostazioni di TabPFN restano quelle predefinite. `fit_with_cache`, più veloce ma più
   pesante in memoria, è un'impostazione del modello ed è escluso.
6. Il blocco usato si registra con i tempi di inferenza (`predict_batch` in `timing.json`).

### C.3 Nota sui tempi di A6

Tra le 18:25 e le 18:39 circa le prove del §C.1, compresa una prova su TabPFN interrotta, sono
girate in parallelo ad A6 e lo hanno rallentato. Più tardi, i test unitari hanno aggiunto
qualche secondo.
- Il tempo di training di A6 contiene questa contesa.
- Nel rapporto si indicherà accanto al tempo di A6, insieme ai secondi per epoca di
  `history_a6_ftt.csv`, che permettono di vedere quali epoche ne sono toccate.
- Il modello non cambia: la contesa altera solo i tempi.

---

## Addendum D — 2026-12-12, note di documentazione dopo il training di A6 (A7 in corso)

Si aggiunge agli addendum A, B e C senza modificarli. Non cambia nessuna scelta: registra fatti,
cause possibili e limiti.

### D.1 Cronologia dei commit rispetto ai training

| Evento | Data e ora | Commit |
|---|---|---|
| Addendum B: controllo CPU/GPU, A6 e A7 su CPU, regola delle 8 ore, rimedio a 25 epoche | 2026-12-11 18:09:01 | `04f35ce` |
| **Avvio del training di A6** (processo) | 2026-12-11 18:09:33 | — |
| Correzione dell'orario della stima di A6 nell'addendum B (18:10 → 18:08, dal log) | 2026-12-11 18:09:53 | `99cde05` |
| Addendum C: blocchi di predizione di TabPFN, nota sulla contesa | 2026-12-11 18:52:59 | `ba690c6` |
| Fine del training di A6 | 2026-12-12 00:02 | — |
| Avvio del training di A7 | 2026-12-12 00:18 | — |

- **Addendum B:** committato **prima** dell'avvio di A6.
- **Addendum C:** committato **durante** il training di A6, all'epoca 3, e lo dichiara nel suo
  testo. Precede A7 e A5. Riguarda solo A5 e i tempi di A6, non il modello A6.
- **Correzione `99cde05`:** cambia solo l'orario di una misura, non una regola.

### D.2 Controllo CPU/GPU su FT-Transformer: valori contro i criteri

I dettagli sono al §B.4. Valori di A6, prima configurazione, 3 epoche, CPU nell'ambiente
principale e GPU nell'ambiente ROCm:

| Misura | Valore | Criterio | Esito |
|---|---|---|---|
| \|AUC_CPU − AUC_GPU\| sulla validation | 0,00013 | ≤ 0,001 | superato |
| Correlazione delle PD di validation | 0,99784 | ≥ 0,999 | **non superato** |
| Speedup (mediana dei secondi per epoca, prima esclusa) | 1,76 | ≥ 1,5 | superato |
| Esito complessivo | non equivalente | — | **A6 e A7 su CPU** |

### D.3 Cause possibili della differenza, senza conclusioni

Non sono state indagate. Il criterio era fissato prima e la decisione non dipende dalla causa.
Si elencano solo per completezza:

1. **Generatori casuali diversi per il dropout.** Con lo stesso seed, CPU e GPU estraggono le
   maschere di dropout da generatori diversi: Mersenne Twister sulla CPU, Philox sulla GPU. I
   due addestramenti seguono quindi traiettorie diverse anche senza alcun errore numerico, come
   due seed diversi. FT-Transformer ha dropout di attenzione 0,2 e dropout FFN 0,1 (valori
   predefiniti degli autori). TabM, che ha superato il controllo, ha dropout 0,1.
2. **Versioni di PyTorch diverse:** 2.15.0 con MKL sulla CPU, 2.10.0 ROCm sulla GPU.
3. **Ordine delle operazioni in virgola mobile** diverso tra i kernel CPU e quelli GPU.

Nel controllo queste fonti agiscono insieme e non si possono separare.

### D.4 Limiti di A6 e A7 dovuti alle epoche

- **Epoche dimezzate.** A6 e A7 sono stati addestrati con **25 epoche massime invece delle 50**
  del §4.3, per il rimedio pre-registrato del §4.5. Le stime su CPU superavano le 8 ore con 50
  epoche: 11,5 ore per A6, 13,0 per A7.
- **A6 senza plateau.** L'epoca migliore di A6 è la **22 su 25**; l'early stopping, con pazienza
  5, non è scattato. Nelle ultime epoche l'AUC di validation oscilla senza un plateau chiaro.
- **Conseguenza.** FT-Transformer potrebbe essere **sottostimato** rispetto alla configurazione
  pre-registrata. Un esito negativo di A6 − A1 o di A7 − A6 va letto anche alla luce di questo
  limite.
- **A7.** L'epoca migliore si conoscerà a fine training e si riporterà nel rapporto con lo stesso
  criterio.

---

## Addendum E — 2026-12-12, analisi descrittive aggiuntive su A5, prima di eseguirle

Si aggiunge agli addendum A–D senza modificarli. **Nessuna di queste analisi è pre-registrata.**
Sono descrittive, non entrano nei criteri di successo né nella correzione di Bonferroni, e non
cambiano A5. Si eseguono dopo il training di A5, i cui risultati di validation sono già noti.

### E.1 LightGBM addestrato sul contesto di TabPFN

**Scopo.** Separare l'effetto del modello da quello della dimensione del campione. A5 vede 10.000
prestiti, A1 ne vede 172.988.

**Specifica:**
- LightGBM con gli iperparametri congelati della Parte 1: `num_leaves` 15,
  `min_child_samples` 1.000, gli altri come in `gbm.DEFAULT_PARAMS`;
- stesse feature e stessi vincoli di monotonia;
- addestrato sugli **stessi 10.000 prestiti del contesto di A5**: campione stratificato per
  target, seed 42, `foundation.context_and_train_eval`;
- numero di alberi fissato con l'early stopping sull'AUC della validation 2014, come nella Parte
  1, dove gli 801 alberi di A1 erano stati scelti così. Il numero di alberi non era un
  iperparametro congelato;
- calibrazione Platt stimata sugli **stessi 20.000 prestiti di validation** di A5, come per A5.

**Quadro a tre sugli stessi 20.000 prestiti** (comando `a5compare`):
- A5;
- LightGBM sul contesto;
- A1 completo, con la sua calibrazione congelata (isotonica).

Per ciascun modello si riportano AUC, Gini, Brier, PD media e tasso osservato.

### E.2 Documentazione del controllo dei blocchi di A5

Il controllo dell'addendum C ha conservato solo l'esito e la differenza massima. Per descrivere la
differenza si ripete con le PD salvate: stesso modello, stessi 2.000 prestiti del campione di
train fuori dal contesto, blocchi da 1.000 contro un'unica chiamata da 10.000.

**Si riportano:**
- differenza massima e media;
- correlazione;
- ΔAUC sui 2.000 prestiti.

**Si verifica anche** che i blocchi da 1.000 riproducano bit per bit le PD di A5 già salvate per
gli stessi prestiti.

**La decisione non cambia:** A5 resta con blocchi da 1.000.

### E.3 Costo di inferenza

I tempi di inferenza di A5, del LightGBM sul contesto e di A1 sugli stessi 20.000 prestiti si
riportano con il dispositivo. Tutti girano su CPU ma con thread diversi:
- PyTorch per TabPFN: 8 thread, come fissato al §A.5;
- LightGBM: tutti i thread logici, come nella Parte 1 (`n_jobs=-1`).

Il confronto è quindi indicativo, non a parità di risorse.

---

## Addendum F — 2026-12-12, chiarimenti di implementazione dello stadio B, prima di stimarlo

Si aggiunge agli addendum A–E senza modificarli. Fissa dettagli che i §5.1–5.4 non specificano,
prima di qualsiasi stima dello stadio B. Nessun dato dei prestiti è stato ancora usato per lo
stadio B.

- **Dati:**
  - solo train (2007–2013) e validation (2014), cioè `load_splits()` senza test;
  - **il 2015 non viene caricato in P2-3**: l'applicazione secondaria al 2015 appartiene al
    milestone P2-4.
- **PD di base (§5.2):**
  - `LGBMClassifier` con i parametri di `gbm.DEFAULT_PARAMS`, più `num_leaves` 15,
    `min_child_samples` 1.000 e `n_estimators` 801;
  - nessun set di valutazione e nessun early stopping;
  - stesse feature della Parte 1 (`model_feature_columns`) e stessi vincoli di monotonia;
  - le categorie delle variabili categoriche sono quelle viste nei vintage di stima di
    ciascun modello;
  - la PD di base è `predict_proba` grezza.
- **Verifica per *s* = 2014:**
  - si confrontano le PD grezze sul 2014 con quelle del LightGBM congelato della Parte 1 e si
    riporta la differenza assoluta massima;
  - si considerano coincidenti se la differenza è sotto 1e-6;
  - se non coincidono lo si documenta, ma per coerenza di costruzione si usa comunque il
    modello ristimato del §5.2.
- **Stima di B1 e B2:**
  - `statsmodels` GLM binomiale con link logit e offset `logit(PD_base)`;
  - PD di base limitata a [1e-6, 1 − 1e-6] prima del logit;
  - costante più le 3 macro del §3.4 **nelle unità originali**, senza standardizzazione:
    punti percentuali per `spf_unemp_chg` e `baa_spread`, variazione % annua per `payems_yoy`;
  - errori standard clusterizzati per mese di emissione (`cov_type="cluster"`);
  - B1 è lo stesso modello con la sola costante.
- **Metrica principale:** Σ_t n_t · |PD media prevista_t − tasso osservato_t| / Σ_t n_t sugli
  anni 2011–2014. Si riporta anche la media semplice per anno.
- **Bootstrap del criterio 2:**
  - si ricampionano con reinserimento i 48 mesi di emissione 2011–2014 (1.000 volte, seed 42);
  - in ogni replica la differenza di Brier B2 − B1 si calcola su tutti i prestiti dei mesi
    estratti, quindi pesata per prestiti;
  - le previsioni sono quelle del backtest: i modelli non si ristimano nelle repliche;
  - IC al 95% percentile, come nella Parte 1.
- **Metriche secondarie:** Brier e log-loss sui prestiti 2011–2014, errore per mese pesato per
  prestiti, calibrazione per decili sul 2011–2014 e coefficienti di ogni finestra con gli
  errori clusterizzati.

---

## Addendum G — 2026-12-12, implementazione di P2-4, prima di leggere il test 2015

Si aggiunge agli addendum A–F senza modificarli. Fissa i dettagli della valutazione sul 2015
che i §4.7 e §5.4 non specificano. È scritto e committato prima di caricare il test.

**Il test 2015 è già stato osservato nella Parte 1** (§0): ogni risultato su questo anno è
dichiarato «test già osservato».

### G.1 Una sola esecuzione

- **Congelamento:** prima del test si salva in `reports/prereg_v2_freeze.json`, committato con
  questo addendum, lo SHA-256 di:
  - tutti i modelli: A1 `gbm.joblib` della Parte 1, A2, A2s, A3, A4, A5, A6, A7;
  - il dataset delle feature e le due tabelle macro;
  - le PD di base 2010–2014 dello stadio B.
- **Comando unico** `python -m pd_model.final_p2 predict`:
  - è l'unico punto del codice che legge il test;
  - rifiuta di partire se un file differisce dal congelamento;
  - scrive un marcatore e non riparte una seconda volta;
  - salva le PD di ciascun braccio appena calcolate. Dopo un'interruzione, `--resume`
    completa solo i bracci mancanti e non ricalcola quelli già fatti.
- **Metriche** dalle PD salvate, senza rileggere il test (`metrics`). Se il codice delle
  metriche richiede una correzione, la si documenta e le PD non si ricalcolano.
- Il codice delle metriche è stato provato prima sulle PD di validation (`dryrun`).

### G.2 PD e campioni

- **PD calibrata** con il calibratore congelato di ciascun braccio, come nelle tabelle della
  Parte 1 e dello stadio A. Su questa si calcolano tutte le metriche e i confronti.
- La differenza di Gini sulle PD grezze si riporta accanto, solo come informazione.
- **A5:** campione casuale fisso di **20.000** prestiti del test
  (`foundation.evaluation_sample`, seed 42). È il ripiego del §4.4, già applicato «per set»
  alla validation; blocchi da 1.000 (addendum C).
  - A1 è valutato sugli stessi prestiti.
  - Il tempo previsto è di circa 3,7 ore su CPU. Insieme alla validation fa circa 7,5 ore per
    i due campioni, dentro le 8 ore del §4.5.
  - Il campione di train da 10.000 prestiti dell'addendum A.5 (1,9 ore) è in più e non era
    nella stima del §4.4.

### G.3 Bootstrap, confronti e regole di lettura

- **Bootstrap:** ricampionamento con reinserimento dei prestiti del test, 1.000 volte, seed 42,
  IC percentile.
  - Nei confronti è **accoppiato**: stessi indici per i due modelli.
  - Per A5 − A1 si ricampionano i 20.000 prestiti del campione.
- **Confronti primari**, con IC al **98,75%** (Bonferroni per 4):
  - A3 − A1, A6 − A1, A5 − A1, A2 − A1;
  - successo se la differenza è > 0 e l'estremo inferiore dell'IC è > 0.
- **Altri confronti:**
  - secondari, al 95%: A4 − A3 e A7 − A6;
  - informativi, al 95% (addendum A.4): A2s − A1 e A2s − A2.
- **Rilevanza pratica:** una differenza significativa sotto 0,01 di Gini è «di rilevanza
  pratica limitata».
- **Robustezza:** una differenza significativa sul test con differenza negativa sulla
  validation 2014 è «non robusta». Per A5 − A1 la validation è il campione di 20.000 prestiti.
- **Per ogni braccio:**
  - AUC, Gini con IC al 95%, KS e Brier;
  - PD media contro tasso osservato e calibrazione per decili;
  - PSI della PD tra train e test, con le soglie della Parte 1. Per A5 il train è il campione
    di 10.000 prestiti fuori dal contesto.

### G.4 Stadio B sul 2015 (risultato secondario)

- **B0:** PD grezza del LightGBM della Parte 1 (§5.2), cioè la `pd_raw` di A1 sul test.
- **B1 e B2:** stimati sulla finestra **2010–2014**, con le PD di base rolling-origin di P2-3,
  e applicati ai prestiti del 2015 con le macro real-time del 2015.
- **Si riportano:**
  - PD media prevista contro il 14,89% osservato e contro il 13,7% del LightGBM calibrato
    della Parte 1;
  - Brier, log-loss e calibrazione per decili;
  - errore per mese;
  - coefficienti della finestra 2010–2014.
- Non entra in nessun criterio di successo.

---

## Risultati (aggiunti dopo la valutazione sul test)

Sezione aggiunta il 2026-12-12, dopo la valutazione sul test 2015. Riporta i risultati che il
§9 «Risultati» del testo congelato lasciava da compilare. Il §9 resta com'era nel testo
congelato (tag `prereg-v2-freeze`).

**Il test 2015 è già stato osservato nella Parte 1** (§0): tutti i risultati su questo anno sono
su un test già osservato.

**Riferimenti:**
- valutazione sul test (P2-4): commit `ef406952d88f0294a2919ce92d0be0a0f7af4b74`;
- congelamento prima del test: `reports/prereg_v2_freeze.json`, commit `0ca2bd6`;
- predizioni: una sola esecuzione di `final_p2 predict`, il 2026-12-12 dalle 18:03 alle 21:59;
- risultati completi: §8–10 di `reports/validation_report.md` e tabelle `reports/tables/p2_*`.

**Deviazioni:** nessuna. La decisione di trattare TabPFN come analisi esplorativa, presa prima
del congelamento ma non trascritta, non è stata applicata. A5 − A1 è rimasto primario come al
§4.7, con Bonferroni per 4 (§10.2 del rapporto).

### Stadio A: confronti primari (§4.7)

Differenze di Gini sul test sulla PD calibrata, bootstrap accoppiato (1.000 ricampionamenti,
seed 42), IC percentile al 98,75%. Successo se la differenza è > 0 e l'estremo inferiore dell'IC
è > 0.

| Confronto | Domanda | Prestiti | Differenza | IC 98,75% | Differenza (PD grezza) | Differenza sulla validation | Esito |
|---|---|---|---|---|---|---|---|
| A3 − A1 (TabM vs LightGBM) | D1 | 283.026 | +0,0071 | [+0,0047; +0,0096] | +0,0067 | −0,0013 | **criterio superato**; rilevanza pratica limitata (< 0,01); non robusto (validation negativa) |
| A6 − A1 (FT-Transformer vs LightGBM) | D1 | 283.026 | +0,0014 | [−0,0014; +0,0042] | +0,0010 | −0,0056 | non superato |
| A5 − A1 (TabPFN vs LightGBM, stessi prestiti) | D1 | 20.000 | −0,0245 | [−0,0387; −0,0101] | −0,0246 | −0,0239 | non superato; A5 significativamente peggiore |
| A2 − A1 (LightGBM con vs senza macro statali) | D2 | 283.026 | +0,00004 | [−0,0010; +0,0010] | −0,0003 | −0,0014 | non superato |

### Stadio A: confronti secondari e informativi (IC al 95%)

| Confronto | Tipo | Differenza | IC 95% | Differenza sulla validation | Lettura |
|---|---|---|---|---|---|
| A4 − A3 (TabM con vs senza macro) | secondario | +0,0009 | [+0,00003; +0,0018] | −0,0011 | significativa, rilevanza limitata, non robusta |
| A7 − A6 (FT-Transformer con vs senza macro) | secondario | −0,0092 | [−0,0113; −0,0069] | −0,0081 | significativamente peggiore |
| A2s − A1 (addendum A.4) | informativo | +0,0016 | [+0,0008; +0,0025] | −0,0016 | significativa, rilevanza limitata, non robusta |
| A2s − A2 (addendum A.4) | informativo | +0,0016 | [+0,0009; +0,0023] | −0,0002 | significativa, rilevanza limitata, non robusta |

### Ipotesi del §1

| Ipotesi | Esito |
|---|---|
| H1a | respinta per TabM (differenza significativa, sotto 0,01 come previsto, non robusta); per FT-Transformer non smentita (nessuna differenza significativa, con 25 epoche e senza plateau) |
| H1b | confermata: TabPFN non supera il LightGBM ed è significativamente peggiore |
| H2 | non confermata: stima puntuale positiva e sotto 0,005 (+0,00004), ma l'IC al 98,75% [−0,0010; +0,0010] include zero |
| H3 | non confermata: il criterio del §5.4 non è superato nel backtest |

### Stadio B (§5.4)

**Backtest 2011–2014 (prova principale): criterio non superato su entrambe le condizioni.**

| Metrica (prestiti 2011–2014) | B0 | B1 | B2 |
|---|---|---|---|
| Errore assoluto per anno, pesato per prestiti | **0,63 pp** | 1,11 pp | 2,11 pp |
| Brier | 0,10921 | 0,10928 | 0,10982 |

- Condizione 1, B2 con l'errore più basso di B0 e B1: non superata.
- Condizione 2, IC al 95% della differenza di Brier B2 − B1 tutto sotto zero: non superata.
  La differenza è +0,00054, IC da +0,00043 a +0,00066 (bootstrap a blocchi per mese).
- `payems_yoy` ha segno opposto all'atteso, significativo, in tutte le finestre dal 2010–11.

**2015 (risultato secondario, addendum G.4; non entra nei criteri di successo):**

| Modello | PD media | Errore contro 14,89% | Brier | Log-loss |
|---|---|---|---|---|
| B0 | 13,04% | −1,84 pp | 0,11985 | 0,3936 |
| B1 | 13,24% | −1,65 pp | 0,11978 | 0,3933 |
| B2 | 13,71% | −1,18 pp | 0,11965 | 0,3927 |

- Il LightGBM calibrato della Parte 1 prevede il 13,7%.
- I coefficienti della finestra 2010–2014 sono:
  - `spf_unemp_chg` −0,024 (e.s. 0,149);
  - `baa_spread` −0,021 (0,034);
  - `payems_yoy` +0,078 (0,016, p < 0,001), con segno opposto all'atteso.
- Il miglioramento di B2 sul 2015 passa da questo coefficiente e non conferma H3.

### Nota di revisione (2026-12-18, dopo una revisione del repository)

Il testo congelato (§0–§9) e gli addendum restano invariati. Questa nota completa i risultati
con tre punti che non erano scritti; nessuno cambia un esito.

- **A4 con 50 epoche massime.** La stima di A4 (TabM con macro statali) era 8,2 ore con 100
  epoche, sopra le 8: per il rimedio del §4.5 (punto 1) il massimo di epoche è stato dimezzato
  a 50. La configurazione scelta (2 × 256) ha usato tutte le 50 epoche (migliore la 46), quindi
  il limite è stato vincolante; A3 si era fermato per early stopping all'epoca 45 (migliore la
  35) con 100 epoche massime. Il confronto A4 − A3 mescola l'effetto delle macro con quello del
  limite di epoche.
- **Esiti non real-time nel backtest dello stadio B.** Le macro sono real-time, gli esiti no:
  per prevedere l'anno *t* il modello di livello è stimato sui default dei vintage fino a
  *t*−1, che per prestiti a 36 mesi sono osservabili per intero solo intorno a *t*+2. Anche i
  modelli di base rolling riusano gli iperparametri della Parte 1, scelti sul 2014. Il disegno
  è quindi fuori campione lungo i vintage, non in tempo reale, e favorisce B1 e B2: il
  risultato negativo ne esce rafforzato.
- **Offset del 2015.** Nel backtest l'offset di ogni anno viene da un modello stimato fino
  all'anno precedente; sul 2015 (§5.2, come pre-registrato) l'offset è la PD del LightGBM della
  Parte 1, stimato fino al 2013. I numeri del 2015 non sono quindi del tutto omogenei con
  quelli del backtest.
- **Correzioni di forma** in questa sezione: B0 sul 2015 è 13,04% (0,1304), non 13,05%; il
  verdetto su H1a per FT-Transformer è «non smentita» invece di «confermata»; il verdetto su H2
  è ora esplicito.
