"""Put the flat data_prep/ script modules on sys.path for the tests."""

import sys
from pathlib import Path

DATA_PREP_DIR = Path(__file__).resolve().parents[1] / "data_prep"
if str(DATA_PREP_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_PREP_DIR))
