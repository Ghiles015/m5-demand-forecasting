"""Chemins du projet, valables en local comme dans un notebook Kaggle."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR_LOCAL = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

# Fichiers attendus dans le dossier de données M5
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
SALES_FILE = "sales_train_evaluation.csv"

# Horizon officiel de la compétition M5 : 28 jours
HORIZON = 28


def raw_data_dir() -> Path:
    """Renvoie le dossier contenant les CSV M5.

    Sur Kaggle, les données de la compétition sont montées sous /kaggle/input.
    On cherche calendar.csv plutôt que de coder un chemin en dur, car le point
    de montage peut varier selon la façon dont les données sont attachées.
    """
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for candidate in sorted(kaggle_input.rglob(CALENDAR_FILE)):
            return candidate.parent
    return RAW_DIR_LOCAL


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
