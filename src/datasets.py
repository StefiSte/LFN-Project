"""The five SNAP networks of the project, and a script to download them.

    python3 -m src.datasets        # downloads the missing files and preprocesses them

Raw files go in data/<name>.gz, preprocessed ones in data/processed/<name>.npz.
Neither is stored in git: this script recreates them.
"""
import shutil
import urllib.request

from .preprocessing import DATA_DIR, load_processed

SNAP = "https://snap.stanford.edu/data/"

# name used everywhere in the project -> (kind of relationship, file on SNAP)
DATASETS = {
    "email-Eu-core": ("communication", "email-Eu-core.txt.gz"),
    "CollegeMsg": ("communication", "CollegeMsg.txt.gz"),
    "wiki-Vote": ("voting", "wiki-Vote.txt.gz"),
    "soc-Epinions1": ("trust", "soc-Epinions1.txt.gz"),
    "ego-Twitter": ("following", "twitter_combined.txt.gz"),
}


def download(name):
    """Download data/<name>.gz from SNAP, unless it is already there."""
    path = DATA_DIR / f"{name}.gz"
    if path.exists():
        return
    url = SNAP + DATASETS[name][1]
    print(f"{name}: downloading {url}")
    DATA_DIR.mkdir(exist_ok=True)
    partial = path.with_suffix(".part")          # so that a broken download is not
    with urllib.request.urlopen(url) as source, open(partial, "wb") as target:
        shutil.copyfileobj(source, target)       # mistaken for a complete file
    partial.rename(path)


def main():
    print(f"{'network':15s}{'relationship':15s}{'n':>9s}{'|E|':>12s}{'|M|':>10s}{'|O|':>10s}{'r':>7s}")
    for name, (relationship, _) in DATASETS.items():
        download(name)
        g = load_processed(name)
        print(f"{name:15s}{relationship:15s}{g.n:>9,}{g.m:>12,}{len(g.M):>10,}{len(g.O):>10,}"
              f"{2 * len(g.M) / g.m:>7.2f}")


if __name__ == "__main__":
    main()
