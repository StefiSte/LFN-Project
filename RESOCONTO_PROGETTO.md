# Resoconto del progetto LFN

## Scopo

Il progetto studia le relazioni dirette nelle reti sociali attraverso i gruppi
di tre nodi. Conta i diversi tipi di triade e li confronta con reti casuali,
per capire quali configurazioni siano più o meno frequenti del previsto.
Confronta inoltre reti con tipi di relazione diversi e valuta il conteggio
esatto rispetto a quello approssimato.

La proposta considera cinque reti SNAP: email-Eu-core e CollegeMsg
(comunicazione), wiki-Vote (voti), soc-Epinions1 (fiducia) ed ego-Twitter
(relazioni di following).

## Componenti e cosa fanno

- **`src/preprocessing.py`** — prepara una rete SNAP per l'analisi: legge gli
  archi, rimuove collegamenti ripetuti e auto-collegamenti e salva una versione
  pronta da riutilizzare.
- **`src/triads.py`** — conta le 16 configurazioni dirette possibili fra tre
  nodi e calcola le statistiche usate per confrontare i risultati.
- **`src/null_model_a.py`** — genera reti casuali che mantengono il numero di
  collegamenti in entrata e in uscita di ogni nodo. La reciprocità può cambiare.
- **`src/null_model_b.py`** — genera reti casuali che mantengono anche i
  collegamenti reciproci e i gradi dei collegamenti non reciproci. Sceglie una
  rappresentazione adatta alle reti piccole o grandi.
- **`src/convergence.py`** — osserva come cambiano le reti casuali durante la
  generazione e aiuta a valutare quando le statistiche si stabilizzano.
- **`src/zscore_stability.py`** — verifica quanto i risultati statistici
  dipendano dal numero di passaggi usati per generare le reti casuali.
- **`src/motif_counting.py`** — conta le triadi connesse in modo esatto o
  approssimato e permette di confrontare tempi e conteggi.
- **`src/pipeline.py`** — coordina un'analisi completa: prepara i dati se serve,
  genera o riutilizza reti casuali, confronta le triadi e salva i risultati.

## Flusso di lavoro tipico

1. Mettere il dataset SNAP in `data/`.
2. Preparare i dati, automaticamente con la pipeline oppure con
   `python -m src.preprocessing CollegeMsg`.
3. Eseguire il confronto dei due modelli, per esempio:

   ```powershell
   python -m src.pipeline CollegeMsg --models A,B --P 100 --factor 100
   ```

4. Se si vuole isolare il confronto fra conteggio esatto e approssimato:

   ```powershell
   python -m src.motif_counting CollegeMsg --method esu
   python -m src.motif_counting CollegeMsg --method randesu --cut-prob 0,0,0.5
   ```

La pipeline produce tabelle e file di risultato sotto `results/`; le reti
casuali generate vengono conservate sotto `data/random/`. Questi risultati
permettono di confrontare i motivi osservati con quelli attesi dai modelli
casuali.

## Test

La cartella `Tests/` contiene controlli per il caricamento e il conteggio delle
triadi, per i due modelli casuali, per la stabilità statistica e per ESU e
RAND-ESU. Include anche test su piccoli grafi che verificano il comportamento
dei generatori. Per eseguire il test rapido del backend del modello B:

```powershell
python -m pytest Tests/test_null_model_b_storage.py
```

## Note sul progetto

- I comandi vanno eseguiti dalla cartella principale del progetto.
- Python 3.10 o successivo è indicato nelle istruzioni del progetto; Numba è
  facoltativo e accelera la generazione delle reti casuali.
- Un dataset deve essere presente localmente prima di poterlo analizzare. I dati
  e i risultati sperimentali non sono necessariamente inclusi nei file versionati.
- `Proposal/` contiene la descrizione scientifica del progetto e le domande di
  ricerca di riferimento.
