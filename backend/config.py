import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
DATA_DIR = os.path.join(BASE_DIR, "data")


DATA_SUBDIRS = ("raw", "processed", "models", "results")


def _kategori(filename: str) -> str:
    low = filename.lower()
    if low.endswith(".csv"):
        return "raw"
    if low.startswith(("processed_data", "encoders")):
        return "processed"
    if low.startswith(("best_model", "best_sage")):
        return "models"
    return "results"


def _resolve(filename: str) -> str:
    kandidat = [os.path.join(DATA_DIR, sub, filename) for sub in DATA_SUBDIRS]
    kandidat += [os.path.join(DATA_DIR, filename), os.path.join(BASE_DIR, filename)]
    for path in kandidat:
        if os.path.exists(path):
            return path
    return os.path.join(DATA_DIR, _kategori(filename), filename)


resolve = _resolve


CSV_PATH = _resolve("SAML-D_large.csv")
TRAIN_CSV_PATH = _resolve("train.csv")
VAL_CSV_PATH = _resolve("val.csv")
TEST_CSV_PATH = _resolve("test.csv")
DATA_PATH = _resolve("processed_data.pt")
MODEL_PATH = _resolve("best_model.pt")
ENCODERS_PATH = _resolve("encoders.pkl")
METRICS_PATH = _resolve("training_metrics.json")

SEED = 42

EPOCHS = 150
LR = 0.0005
WEIGHT_DECAY = 1e-5
PATIENCE = 40
FOCAL_ALPHA = 0.92
FOCAL_GAMMA = 2.0

FN_COST = 5.0
FP_COST = 1.0

HARD_MINING_ENABLED = True
HARD_MINING_START_EPOCH = 5
HARD_MINING_RATIO = 0.3

LABEL_SMOOTHING = 0.02

MAX_FPR = 0.001
MAX_FNR = 0.001
THRESHOLD_GRID_STEP = 0.01

WARM_START_FROM_CHECKPOINT = True

TRAIN_SIZE = 500_000
TEST_SIZE = 500_000

NODE_FEAT_DIM = 7
EDGE_FEAT_DIM = 8
HIDDEN_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
DROPOUT_TRAIN = 0.3
DROPOUT_INFERENCE = 0.0
USE_LAYER_NORM = False
USE_RESIDUAL = False


DATA_V2_PATH = _resolve("processed_data_v2.pt")
MODEL_V2_PATH = _resolve("best_model_v2.pt")
ENCODERS_V2_PATH = _resolve("encoders_v2.pkl")
METRICS_V2_PATH = _resolve("training_metrics_v2.json")

SYNTHETIC_LAUNDERING_TYPES = {
    "Smurfing",
    "Fan_Out_Fan_In",
    "Rapid_Burst",
    "Cross_Border_Layering",
    "Round_Tripping",
}

NODE_FEAT_DIM_V2 = 20
EDGE_NUMERIC_DIM_V2 = 50
CURRENCY_EMB_DIM = 12
LOCATION_EMB_DIM = 12
PAYMENT_TYPE_EMB_DIM = 8
HIDDEN_DIM_V2 = 64
NUM_HEADS_V2 = 4
NUM_LAYERS_V2 = 3
DROPOUT_V2 = 0.25
USE_LAYER_NORM_V2 = True
USE_RESIDUAL_V2 = True

EPOCHS_V2 = 300
LR_V2 = 0.001
WEIGHT_DECAY_V2 = 1e-5
PATIENCE_V2 = 50
FOCAL_ALPHA_V2 = 0.90
FOCAL_GAMMA_V2 = 2.0
FN_COST_V2 = 12.0
FP_COST_V2 = 1.0
LABEL_SMOOTHING_V2 = 0.01
OVERSAMPLE_RATIO_V2 = 4.0

RARE_POSITIVE_BATCH_RATIO = 0.35
RARE_POSITIVE_LOSS_WEIGHT = 3.0

HARD_MINING_START_EPOCH_V2 = 3
HARD_MINING_RATIO_V2 = 0.35

POS_SLOTS_PER_STEP_V2 = 16_000
STEPS_PER_EPOCH_V2 = 4

MARGIN_LOSS_WEIGHT_V2 = 1.0
MARGIN_VALUE_V2 = 2.0

HARD_NEG_TOPK_V2 = 20_000
HARD_POS_TOPK_V2 = 20_000

CSV_V3_PATH = _resolve("SAML-D_v3.csv")
TRAIN_CSV_V3_PATH = _resolve("train_v3.csv")
VAL_CSV_V3_PATH = _resolve("val_v3.csv")
TEST_CSV_V3_PATH = _resolve("test_v3.csv")
DATA_V3_PATH = _resolve("processed_data_v3.pt")
MODEL_V3_PATH = _resolve("best_model_v3.pt")
ENCODERS_V3_PATH = _resolve("encoders_v3.pkl")
METRICS_V3_PATH = _resolve("training_metrics_v3.json")

TYPE_BALANCED_SAMPLING = False

CSV_V4_PATH = _resolve("SAML-D_v4.csv")
TRAIN_CSV_V4_PATH = _resolve("train_v4.csv")
VAL_CSV_V4_PATH = _resolve("val_v4.csv")
TEST_CSV_V4_PATH = _resolve("test_v4.csv")
DATA_V4_PATH = _resolve("processed_data_v4.pt")
MODEL_V4_PATH = _resolve("best_model_v4.pt")
ENCODERS_V4_PATH = _resolve("encoders_v4.pkl")
METRICS_V4_PATH = _resolve("training_metrics_v4.json")

THESIS_PATTERNS = ["Fan_Out", "Fan_In", "Scatter_Gather", "Gather_Scatter", "Simple_Cycle"]

USE_MOTIF_FEATURES = True
USE_EDGE_ATTENTION = True
USE_MULTITASK = True
MULTITASK_WEIGHT = 0.3


CSV_V5_PATH = CSV_V4_PATH
TRAIN_CSV_V5_PATH = TRAIN_CSV_V4_PATH
VAL_CSV_V5_PATH = VAL_CSV_V4_PATH
TEST_CSV_V5_PATH = TEST_CSV_V4_PATH
DATA_V5_PATH = _resolve("processed_data_v5.pt")
MODEL_V5_PATH = _resolve("best_model_v5.pt")
ENCODERS_V5_PATH = _resolve("encoders_v5.pkl")
METRICS_V5_PATH = _resolve("training_metrics_v5.json")

EDGE_NUMERIC_DIM_V5 = 58

CAT_EMBED_DROPOUT_V5 = 0.15

ENSEMBLE_SEEDS_V5 = [42, 1337, 2024]

MODEL_V5_ENSEMBLE_PATHS = [
    MODEL_V5_PATH,
    _resolve("best_model_v5_seed1337.pt"),
    _resolve("best_model_v5_seed2024.pt"),
]
EVAL_V5_PATH = _resolve("evaluation_v5.json")
PER_POLA_V5_PATH = _resolve("per_pola_v5.json")
