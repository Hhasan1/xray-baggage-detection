from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
YOLO_DATA_DIR = DATA_DIR / "opixray_yolo"
DATA_YAML_PATH = YOLO_DATA_DIR / "data.yaml"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
BEST_WEIGHTS_PATH = WEIGHTS_DIR / "best.pt"
REPORTS_DIR = PROJECT_ROOT / "reports"
RUNS_DIR = PROJECT_ROOT / "runs"

# Official OPIXray 5 cutter categories (consistent canonical order)
CLASS_NAMES = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife",
]

CLASS_NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Aliases for robustness against minor naming/casing differences in annotations
CLASS_ALIASES = {
    "folding_knife": "Folding_Knife",
    "folding knife": "Folding_Knife",
    "straight_knife": "Straight_Knife",
    "straight knife": "Straight_Knife",
    "scissor": "Scissor",
    "scissors": "Scissor",
    "utility_knife": "Utility_Knife",
    "utility knife": "Utility_Knife",
    "multi-tool_knife": "Multi-tool_Knife",
    "multi_tool_knife": "Multi-tool_Knife",
    "multi-tool knife": "Multi-tool_Knife",
    "multitool_knife": "Multi-tool_Knife",
}

CLASS_LABELS_TR = {
    "Folding_Knife": "Katlanabilir Bıçak (Folding Knife)",
    "Straight_Knife": "Düz Bıçak (Straight Knife)",
    "Scissor": "Makas (Scissor)",
    "Utility_Knife": "Maket Bıçağı (Utility Knife)",
    "Multi-tool_Knife": "Çok Amaçlı Çakı (Multi-tool Knife)",
}

# Distinct BGR / RGB colors per class for clear visualization on X-Ray scans
CLASS_COLORS_RGB = {
    "Folding_Knife": (239, 68, 68),      # Red
    "Straight_Knife": (249, 115, 22),    # Orange
    "Scissor": (16, 185, 129),           # Emerald
    "Utility_Knife": (59, 130, 246),     # Blue
    "Multi-tool_Knife": (168, 85, 247),  # Purple
}

# Working public Google Drive mirror for OPIXray (original GitHub GDrive link returns 404)
OPIXRAY_GDRIVE_ID = "1py2UJSzEEGR66jJ447lTgbOjF75sU6yp"
