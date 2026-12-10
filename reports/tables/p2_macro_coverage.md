# P2-1 Dati macro: copertura e controlli

Generato da `python -m pd_model.macro`. Data di informazione di un prestito emesso nel mese *m*: primo giorno del mese *m*−1; si usano solo valori pubblicati prima.

## Vintage delle serie rivedute (ALFRED, finestra 2005–2015)

| variable | series | first_vintage_min | first_vintage_max | vintages_median |
| --- | --- | --- | --- | --- |
| state_ur | 51 | 2005-06-17 | 2007-06-19 | 103 |
| state_hpi_yoy | 51 | 2008-05-22 | 2008-05-22 | 31 |
| payems_yoy | 1 | 2005-01-07 | 2005-01-07 | 132 |


## Copertura per anno di emissione (quota di prestiti con il valore)

| issue_year | loans | state_ur | state_ur_chg12 | state_hpi_yoy | spf_unemp_chg | baa_spread | payems_yoy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2007 | 251 | 88.4% | 88.4% | 0.0% | 100.0% | 100.0% | 100.0% |
| 2008 | 1562 | 100.0% | 100.0% | 44.1% | 100.0% | 100.0% | 100.0% |
| 2009 | 4716 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2010 | 8466 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2011 | 14101 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2012 | 43470 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2013 | 100422 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2014 | 162570 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2015 | 283026 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2007-2015 | 618584 | 100.0% | 100.0% | 99.8% | 100.0% | 100.0% | 100.0% |


Prestiti senza valore (mancante con flag, mai riempito): `state_ur` 29, `state_ur_chg12` 29, `state_hpi_yoy` 1,124, `spf_unemp_chg` 0, `baa_spread` 0, `payems_yoy` 0.

## Età dei valori alla data di informazione

Giorni dalla pubblicazione (vintage, rilascio dell'indagine o ultima quotazione) e mesi dall'inizio del periodo osservato.

| variable | rows | days_since_publication_median | days_since_publication_max | months_since_period_min | months_since_period_max |
| --- | --- | --- | --- | --- | --- |
| state_ur | 5165 | 12 | 45 | 2 | 3 |
| state_ur_chg12 | 5165 | 12 | 45 | 2 | 3 |
| state_hpi_yoy | 4590 | 37 | 71 | 5 | 7 |
| spf_unemp_chg | 103 | 48 | 84 |  |  |
| baa_spread | 103 | 1 | 4 |  |  |
| payems_yoy | 103 | 27 | 31 | 2 | 2 |


## Controllo di assenza di look-ahead (violazioni per variabile)

Per ogni valore: pubblicazione strettamente prima della data di informazione, periodo osservato concluso entro quella data e, per le vintage, entro la data della vintage.

| variable | violations |
| --- | --- |
| state_ur | 0 |
| state_ur_chg12 | 0 |
| state_hpi_yoy | 0 |
| spf_unemp_chg | 0 |
| baa_spread | 0 |
| payems_yoy | 0 |


## Revisioni dello spread BAA10Y

Valori giornalieri di oggi confrontati con la vintage ALFRED del 2014-01-27 (la prima disponibile): 2019 giorni in comune, 0 diversi, differenza massima 0.0000 punti.

## SPF

Indagini usate (rilasciate tra il 2007 e l'ottobre 2015): 35, dalla 2007Q1 alla 2015Q3.
