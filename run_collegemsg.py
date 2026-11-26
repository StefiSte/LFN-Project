"""Confronto ESU (esatto) vs RAND-ESU (approssimato) su CollegeMsg.

Uso:   python run_collegemsg.py
Output nella cartella results/ (vedi README).
"""

import csv
import os
import statistics
import time

from esu import TRIADI, carica_grafo, esu, rand_esu, scarica_collegemsg

# Probabilità (p1, p2, p3) da provare per RAND-ESU.
# p1 = livello della radice, p3 = livello delle foglie. Wernicke consiglia p1 = 1.
PROBABILITA = [
    (1, 1, 0.5),
    (1, 1, 0.1),
    (1, 0.5, 0.5),
    (1, 0.3, 0.3),
    (1, 0.1, 0.1),
]
N_RUN = 50          # quante volte ripetere RAND-ESU per ogni scelta di probabilità
CARTELLA_RISULTATI = "results"
righe_report = []   # tutto quello che viene stampato finisce anche in results/risultati.txt


def scrivi(testo=""):
    print(testo)
    righe_report.append(testo)


def main():
    os.makedirs(CARTELLA_RISULTATI, exist_ok=True)

    # 1) dati
    percorso = scarica_collegemsg("data")
    succ, vicini, n_archi = carica_grafo(percorso)
    scrivi(f"CollegeMsg: {len(succ)} nodi, {n_archi} archi diretti\n")

    # 2) ESU esatto
    t0 = time.perf_counter()
    esatti = esu(succ, vicini)
    tempo_esu = time.perf_counter() - t0
    scrivi(f"ESU (esatto) in {tempo_esu:.2f} s")
    for t in TRIADI:
        scrivi(f"  {t}: {int(esatti[t])}")
    with open(os.path.join(CARTELLA_RISULTATI, "esu_esatto.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triade", "conteggio", "tempo_s"])
        for t in TRIADI:
            w.writerow([t, int(esatti[t]), round(tempo_esu, 4)])

    # 3) RAND-ESU, N_RUN volte per ogni scelta di probabilità
    righe_run, righe_riepilogo = [], []
    seed = 0
    for prob in PROBABILITA:
        frazione = prob[0] * prob[1] * prob[2]
        stime = {t: [] for t in TRIADI}
        tempi = []
        for run in range(N_RUN):
            seed += 1
            t0 = time.perf_counter()
            stima = rand_esu(succ, vicini, prob=prob, seed=seed)
            tempi.append(time.perf_counter() - t0)
            for t in TRIADI:
                stime[t].append(stima[t])
            righe_run.append([str(prob), run, seed] +
                             [round(stima[t], 2) for t in TRIADI] + [round(tempi[-1], 4)])

        tempo_medio = statistics.mean(tempi)
        scrivi(f"\nRAND-ESU p = {prob}  (frazione dell'albero = {frazione:g}), "
              f"{N_RUN} run, tempo medio {tempo_medio:.3f} s "
              f"(RAND-ESU {tempo_esu / tempo_medio:.1f} volte più veloce di ESU)")
        for t in TRIADI:
            vero = esatti[t]
            s = stime[t]
            media = statistics.mean(s)
            dev = statistics.stdev(s)
            err_medio = 100 * statistics.mean(abs(x - vero) / vero for x in s)
            err_media = 100 * (media - vero) / vero
            righe_riepilogo.append([
                str(prob), round(frazione, 4), t, int(vero), round(media, 1), round(err_media, 2),
                round(err_medio, 2), round(dev, 1), round(100 * dev / vero, 2),
                round(min(s), 1), round(max(s), 1), round(tempo_medio, 4),
                round(tempo_esu / tempo_medio, 2),
            ])
            scrivi(f"  {t}: esatto {int(vero):5d} | media stime {media:8.1f} "
                  f"({err_media:+.1f}%) | errore medio di una run {err_medio:5.1f}% "
                  f"| dev. std {dev:7.1f} | min {min(s):.0f}, max {max(s):.0f}")

    with open(os.path.join(CARTELLA_RISULTATI, "randesu_run.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probabilita", "run", "seed"] + TRIADI + ["tempo_s"])
        w.writerows(righe_run)
    with open(os.path.join(CARTELLA_RISULTATI, "randesu_riepilogo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probabilita", "frazione", "triade", "esatto", "media_stime",
                    "errore_della_media_%", "errore_medio_%", "dev_std", "cv_%",
                    "min", "max", "tempo_medio_s", "speedup"])
        w.writerows(righe_riepilogo)
    with open(os.path.join(CARTELLA_RISULTATI, "risultati.txt"), "w") as f:
        f.write("\n".join(righe_report) + "\n")
    print(f"\nRisultati salvati in {CARTELLA_RISULTATI}/")


if __name__ == "__main__":
    main()
