from pathlib import Path

TRAIN_YEAR = 2024
TEST_YEAR = 2025
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")

# Five cities spread across Germany as a simple proxy for national irradiance
CITIES = {
    "Hamburg": (53.55, 9.99),
    "Berlin": (52.52, 13.40),
    "Dortmund": (51.51, 7.47),
    "Frankfurt": (50.11, 8.68),
    "Munich": (48.14, 11.58),
}
