from pathlib import Path
import torch


# ==============================
# Project Paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
METRICS_DIR = OUTPUT_DIR / "metrics"


# ==============================
# Dataset Configuration
# ==============================

IMAGE_SIZE = 28
INPUT_CHANNELS = 1
NUM_CLASSES = 10

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

MEAN = (0.2860,)
STD = (0.3530,)

TRAIN_RATIO = 0.90
VAL_RATIO = 0.10


# ==============================
# Training Configuration
# ==============================

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.30
RANDOM_SEED = 42
NUM_WORKERS = 0


# ==============================
# Device Configuration
# ==============================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==============================
# Model Paths
# ==============================

BASELINE_MODEL_PATH = MODEL_DIR / "baseline_model.pt"
BEST_MODEL_PATH = MODEL_DIR / "best_model.pt"


# ==============================
# Create Required Directories
# ==============================

for directory in [
    DATA_DIR,
    MODEL_DIR,
    PLOTS_DIR,
    METRICS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
