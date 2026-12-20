"""Reproduit tout le projet, de la recuperation des donnees aux figures du rapport.

Usage (a la racine du depot) :
    python scripts/run_all.py          # donnees, notebooks 01 a 04
    python scripts/run_all.py --pdf    # + compilation du rapport (latexmk)

Etapes :
1. telechargement du fichier fige et verification du md5 (scripts/get_data.py) ;
2. execution des notebooks dans l'ordre : chacun ecrit ses figures dans
   report/figures/ et ses resultats dans results/ ;
3. (option --pdf) compilation de report/rapport.tex.
Duree : environ 6 minutes sur un portable recent.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["01_exploration", "02_cible", "03_modeles", "04_evaluation"]


def run(cmd, cwd=ROOT):
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=cwd, check=True)
    print(f"   ok ({time.time() - t:.0f} s)", flush=True)


def main():
    py = sys.executable
    run([py, "scripts/get_data.py"])
    for nb in NOTEBOOKS:
        run([py, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
             "--ExecutePreprocessor.timeout=3600", f"notebooks/{nb}.ipynb"])
    if "--pdf" in sys.argv:
        if shutil.which("latexmk") is None:
            sys.exit("latexmk introuvable : installer une distribution LaTeX (par ex. TinyTeX)")
        run(["latexmk", "-pdf", "-interaction=nonstopmode", "rapport.tex"], cwd=ROOT / "report")
    print("\nTermine. Resultats : results/ ; figures : report/figures/")


if __name__ == "__main__":
    main()
