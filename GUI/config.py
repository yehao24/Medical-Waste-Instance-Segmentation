from pathlib import Path


APP_NAME = "医疗废弃物实例分割展示系统"
PROJECT_ROOT = Path(__file__).resolve().parent

WEIGHTS_DIR = PROJECT_ROOT / "weights"

MODEL_REGISTRY_PATH = PROJECT_ROOT / "model_registry.yaml"
CLASS_META_PATH = PROJECT_ROOT / "class_meta.json"
LEGACY_CLASS_THRESHOLDS_PATH = PROJECT_ROOT / "class_thresholds.json"
ROUTE_MAPPING_PATH = PROJECT_ROOT / "management_route_mapping_v1.1.json"
THRESHOLDS_DIR = PROJECT_ROOT / "thresholds"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_IMAGES_DIR = OUTPUT_DIR / "images"
OUTPUT_MASKS_DIR = OUTPUT_DIR / "masks"
OUTPUT_CSV_DIR = OUTPUT_DIR / "csv"
OUTPUT_JSON_DIR = OUTPUT_DIR / "json"
OUTPUT_BATCH_DIR = OUTPUT_DIR / "batch"
OUTPUT_CAMERA_DIR = OUTPUT_DIR / "camera_snapshots"

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "gui.log"
ULTRALYTICS_CONFIG_DIR = PROJECT_ROOT / "ultralytics_config"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

DEFAULT_IMAGE_SIZE = 640
DEFAULT_CAMERA_INFER_INTERVAL = 3
