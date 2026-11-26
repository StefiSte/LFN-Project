"""ESU e RAND-ESU (Wernicke, 2006) per contare 3 tipi di triadi dirette.

Triadi contate (sottografi INDOTTI da 3 nodi):
    030T  transitiva   A->B, B->C, A->C   (gerarchia)
    030C  ciclo        A->B, B->C, C->A   (anti-gerarchia)
    300   tutto mutuo  A<->B, B<->C, A<->C (reciprocità + chiusura triadica)
"""

import gzip
import os
import random
import urllib.request

TRIADI = ["030T", "030C", "300"]
URL_COLLEGEMSG = "https://snap.stanford.edu/data/CollegeMsg.txt.gz"


# ---------------------------------------------------------------------------
# 1) Caricamento del grafo
# ---------------------------------------------------------------------------

def scarica_collegemsg(cartella="data"):
    """Scarica CollegeMsg da SNAP (solo se non c'è già) e restituisce il percorso."""
    os.makedirs(cartella, exist_ok=True)
    percorso = os.path.join(cartella, "CollegeMsg.txt.gz")
    if not os.path.exists(percorso):
        print("Scarico", URL_COLLEGEMSG)
        urllib.request.urlretrieve(URL_COLLEGEMSG, percorso)
    return percorso


def carica_grafo(percorso):
    """Legge il file SNAP (righe "u v t") e costruisce il grafo diretto.

    - ignora il tempo t;
    - più messaggi da u a v diventano UN solo arco u -> v;
    - toglie gli eventuali self-loop (u -> u).

    Restituisce:
      succ[u]   = insieme dei nodi a cui u ha scritto      (archi uscenti)
      vicini[u] = insieme dei vicini di u ignorando la direzione
                  (serve a ESU, che cerca gruppi di nodi connessi)
    """
    apri = gzip.open if percorso.endswith(".gz") else open
    archi = set()
    with apri(percorso, "rt") as f:
        for riga in f:
            if not riga.strip() or riga.startswith("#"):
                continue
            u, v = riga.split()[:2]
            u, v = int(u), int(v)
            if u != v:
                archi.add((u, v))

    nodi = sorted({x for arco in archi for x in arco})
    succ = {u: set() for u in nodi}
    vicini = {u: set() for u in nodi}
    for u, v in archi:
        succ[u].add(v)
        vicini[u].add(v)
        vicini[v].add(u)
    return succ, vicini, len(archi)


# ---------------------------------------------------------------------------
# 2) Tipo di una triade
# ---------------------------------------------------------------------------

def tipo_triade(succ, a, b, c):
    """Restituisce '030T', '030C', '300' oppure None (tutti gli altri tipi)."""
    archi = [(x, y) for x, y in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))
             if y in succ[x]]
    if len(archi) == 6:
        return "300"
    if len(archi) == 3:
        coppie = {frozenset(e) for e in archi}
        if len(coppie) == 3:  # 3 coppie diverse collegate, nessun arco reciproco
            uscenti = [sum(1 for x, _ in archi if x == n) for n in (a, b, c)]
            # ciclo: ognuno ha 1 arco uscente; transitiva: uno ne ha 2
            return "030C" if uscenti == [1, 1, 1] else "030T"
    return None


# ---------------------------------------------------------------------------
# 3) ESU e RAND-ESU
# ---------------------------------------------------------------------------

def rand_esu(succ, vicini, k=3, prob=None, seed=None):
    """ESU se prob è None, altrimenti RAND-ESU con prob = [p1, ..., pk].

    ESU costruisce un albero di ricerca: al livello 1 sceglie il nodo di
    partenza v, ai livelli successivi aggiunge un vicino alla volta, finché il
    gruppo ha k nodi (una foglia = un sottografo connesso di k nodi).
    Due regole garantiscono che ogni sottografo venga trovato UNA sola volta:
      - si aggiungono solo nodi con id maggiore di v;
      - si aggiungono solo vicini "esclusivi" del nuovo nodo w, cioè non già
        nel gruppo e non già vicini del gruppo.

    RAND-ESU percorre lo stesso albero, ma al livello d entra in ciascun ramo
    solo con probabilità p_d. Ogni sottografo viene quindi visto con
    probabilità p1*p2*...*pk, e dividendo il conteggio per questo prodotto
    si ottiene una stima corretta (in media) del conteggio vero.

    Restituisce un dizionario {triade: conteggio (ESU) o stima (RAND-ESU)}.
    """
    if prob is None:
        prob = [1.0] * k
    rng = random.Random(seed)
    conteggi = {t: 0 for t in TRIADI}

    def estendi(gruppo, estensione, v, vicinato):
        livello = len(gruppo) + 1          # livello dei figli nell'albero
        p = prob[livello - 1]
        estensione = list(estensione)
        while estensione:
            w = estensione.pop()
            if p < 1.0 and rng.random() >= p:  # RAND-ESU: salto questo ramo
                continue
            nuovo = gruppo + [w]
            if len(nuovo) == k:              # foglia: classifico il sottografo
                t = tipo_triade(succ, *nuovo)
                if t is not None:
                    conteggi[t] += 1
                continue
            esclusivi = {u for u in vicini[w] if u > v and u not in vicinato}
            estendi(nuovo, estensione + list(esclusivi), v, vicinato | vicini[w])

    for v in vicini:                         # livello 1: nodo di partenza
        if prob[0] < 1.0 and rng.random() >= prob[0]:
            continue
        estensione = [u for u in vicini[v] if u > v]
        estendi([v], estensione, v, vicini[v] | {v})

    fattore = 1.0
    for p in prob:
        fattore *= p
    return {t: c / fattore for t, c in conteggi.items()}


def esu(succ, vicini, k=3):
    """Conteggio ESATTO."""
    return rand_esu(succ, vicini, k, prob=None)
