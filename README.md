# ESU e RAND-ESU su CollegeMsg

Conteggio di 3 tipi di triadi dirette sul dataset CollegeMsg con **ESU** (esatto) e
**RAND-ESU** (approssimato), e misura di quanto sbaglia RAND-ESU rispetto a ESU.

Serve solo Python 3 (nessuna libreria esterna).

## File

```
lfn_esu/
├── README.md            
├── esu.py               caricamento del grafo, tipo di triade, ESU e RAND-ESU
├── run_collegemsg.py    lancia l'esperimento e salva i risultati
├── data/                viene scaricato il dataset e caricato in questa cartella
└── results/             qui finiscono i risultati
```

## Passi

1. **Scaricare il dataset.** Non serve farlo a mano: al primo avvio lo script scarica
   `https://snap.stanford.edu/data/CollegeMsg.txt.gz` dentro `data/`. Se preferisci farlo a
   mano, scarica quel file dalla pagina https://snap.stanford.edu/data/CollegeMsg.html e mettilo
   in `data/` senza decomprimerlo.
2. **Eseguire**, dalla cartella `lfn_esu/`:
   ```bash
   python run_collegemsg.py
   ```
   Ci mette circa un minuto (ESU < 1 s, il resto sono le 250 run di RAND-ESU).
3. **Guardare i risultati** in `results/`:
   - `risultati.txt`: il riassunto leggibile (lo stesso testo stampato a terminale). **Parti da qui.**
   - `esu_esatto.csv`: i conteggi esatti delle 3 triadi.
   - `randesu_riepilogo.csv`: per ogni scelta di probabilità e triade, le statistiche sulle run.
   - `randesu_run.csv`: la stima di ogni singola run (per eventuali grafici).

## Preprocessing

Il file SNAP ha una riga `u v t` per ogni messaggio (59.835 messaggi). Come nella proposta:
grafo **diretto**, il **tempo t è ignorato**, più messaggi da u a v diventano **un solo arco**
u → v, si tolgono i self-loop. Risultato: 1.899 nodi, 20.296 archi.

## Le 3 triadi

| tipo | forma | perché |
|---|---|---|
| 030T (transitiva) | A→B, B→C, A→C | segno della **gerarchia** (i link puntano "in su") |
| 030C (ciclo) | A→B→C→A | il contrario della gerarchia; è anche **rara**, quindi è il caso difficile per RAND-ESU |
| 300 (tutto mutuo) | A⇄B⇄C⇄A | **reciprocità + chiusura triadica** (gruppo di amici completo) |

Sono contate come sottografi **indotti**: tra i 3 nodi ci devono essere esattamente quegli archi.

## Cosa fanno ESU e RAND-ESU

**ESU** (Wernicke 2006) costruisce un albero di ricerca: livello 1 = nodo di partenza v, poi a ogni
livello aggiunge un vicino, finché il gruppo ha 3 nodi. Ogni foglia è un gruppo **connesso** di 3
nodi, e ogni gruppo compare **una sola volta** (si aggiungono solo nodi con id > v e solo vicini
"esclusivi" del nuovo nodo). Per ogni foglia si guarda il tipo di triade e si incrementa il
contatore. **Restituisce il numero esatto** di ciascuna triade.

**RAND-ESU** percorre lo stesso albero ma al livello d entra in ogni ramo solo con probabilità
p_d (è un lancio di moneta, per questo è casuale). Ogni triade viene vista con probabilità
q = p1·p2·p3, quindi il conteggio osservato si divide per q. **Restituisce una stima**: in media
(su tante run) è uguale al valore vero, ma ogni singola run sbaglia un po'. Più q è piccolo, più è
veloce e più la stima oscilla.

## Come leggere i risultati di RAND-ESU

Per ogni scelta di (p1, p2, p3) RAND-ESU viene eseguito 50 volte con semi diversi. Valori da leggere:

- **media_stime** e **errore_della_media_%**: vicini a 0 → lo stimatore è corretto in media.
- **errore_medio_%**: di quanto sbaglia **una singola run** in media. È il numero principale per
  rispondere a "quanto sbaglia RAND-ESU".
- **dev_std** / **cv_%**: quanto oscillano le stime tra una run e l'altra.
- **min / max**: la run migliore e peggiore.
- **tempo_medio_s** / **speedup**: quante volte RAND-ESU è più veloce di ESU.

## Modifiche possibili

In cima a `run_collegemsg.py`: `PROBABILITA` (le combinazioni da provare) e `N_RUN`.

## Per i grafi più grandi

- ESU visita tutte le triadi connesse: il tempo cresce con il numero di triadi, non solo con i
  nodi. Su soc-Epinions1 ed ego-Twitter in Python puro può richiedere ore.

