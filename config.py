import os
import platform
from pathlib import Path

# ==================================================
# PLATFORM DETECTION
# ==================================================

PLATFORM = platform.system()  # "Windows", "Darwin", "Linux"

# ==================================================
# DEVICE DETECTION
# ==================================================

def _detect_device() -> str:
    """Auto-detect best available device."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"

def _cuda_device_name() -> str:
    """Return GPU name or empty string."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return ""

# ── Device used by Chatterbox TTS and faster-whisper ──────────
# "auto"  — detected at startup (cuda if available, else cpu)
# "cuda"  — force GPU
# "cpu"   — force CPU
DEVICE = "auto"

# ==================================================
# DIRECTORY STRUCTURE
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# User data — persistent, survives reinstall
# Windows : %APPDATA%\laifo
# macOS   : ~/Library/Application Support/laifo
# Linux   : ~/.local/share/laifo
# --------------------------------------------------
if PLATFORM == "Windows":
    DATA_DIR = Path(os.environ.get("APPDATA", Path.home())) / "laifo"
elif PLATFORM == "Darwin":
    DATA_DIR = Path.home() / "Library" / "Application Support" / "laifo"
else:
    DATA_DIR = Path.home() / ".local" / "share" / "laifo"

# --------------------------------------------------
# Machine-level cache — safe to delete, regeneratable
# Windows : %LOCALAPPDATA%\laifo
# macOS   : ~/Library/Caches/laifo
# Linux   : ~/.cache/laifo
# --------------------------------------------------
if PLATFORM == "Windows":
    CACHE_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "laifo"
elif PLATFORM == "Darwin":
    CACHE_DIR = Path.home() / "Library" / "Caches" / "laifo"
else:
    CACHE_DIR = Path.home() / ".cache" / "laifo"

# --------------------------------------------------
# Config — user preferences
# Windows : %APPDATA%\laifo\config
# macOS   : ~/Library/Preferences/laifo
# Linux   : ~/.config/laifo
# --------------------------------------------------
if PLATFORM == "Windows":
    CONFIG_DIR = DATA_DIR / "config"
elif PLATFORM == "Darwin":
    CONFIG_DIR = Path.home() / "Library" / "Preferences" / "laifo"
else:
    CONFIG_DIR = Path.home() / ".config" / "laifo"

# --------------------------------------------------
# Subdirectories
# --------------------------------------------------

# Logs — persistent user data
LOG_DIR              = DATA_DIR / "logs"
CHECKPOINT_DIR       = LOG_DIR  / "checkpoints"
OPERATIONS_LOG       = LOG_DIR  / "operations.jsonl"

# Config files
SETTINGS_FILE        = CONFIG_DIR / "settings.json"
WATCHED_FOLDERS_FILE = CONFIG_DIR / "watched_folders.json"

# Models — cached, can be redownloaded
MODEL_DIR            = CACHE_DIR / "models"
STT_MODEL_DIR        = MODEL_DIR / "stt"
TTS_MODEL_DIR        = MODEL_DIR / "tts"
WAKEWORD_DIR         = MODEL_DIR / "wakeword"

# RAG — vector index + hash log
RAG_DIR              = DATA_DIR  / "rag"
RAG_INDEX_DIR        = RAG_DIR   / "index"
RAG_HASH_LOG         = RAG_DIR   / "indexed_files.log"

# --------------------------------------------------
# Create all directories on import
# --------------------------------------------------
for _dir in [
    DATA_DIR, LOG_DIR, CHECKPOINT_DIR,
    CONFIG_DIR,
    CACHE_DIR, MODEL_DIR, STT_MODEL_DIR, TTS_MODEL_DIR, WAKEWORD_DIR,
    RAG_DIR, RAG_INDEX_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# ==================================================
# OLLAMA SETTINGS
# ==================================================

OLLAMA_BASE_URL = "http://localhost:11434"

TEXT_MODELS = [
    "llama3.2:3b",
    "mistral",
    "qwen3.5:4b",
    "gemma3",
]

VISION_MODELS = [
    "qwen3.5:4b",
    "qwen3.5:9b",
    "llava", 
    "qwen2.5vl",
    "moondream",
]

DEFAULT_TEXT_MODEL   = "llama3.2:3b"
DEFAULT_VISION_MODEL = "qwen3.5:4b"

SUPPORTED_OLLAMA_MODELS = list(set(TEXT_MODELS + VISION_MODELS))

# Embedding model for RAG (must be pulled via: ollama pull nomic-embed-text)
EMBEDDING_MODEL      = "nomic-embed-text"

# ==================================================
# ASSETS
# ==================================================

ASSETS_DIR         = BASE_DIR / "assets"
CHIME_PATH         = ASSETS_DIR / "chime.wav"
VOICE_CLONE_PATH   = ASSETS_DIR / "laifo_voice.wav"

# ==================================================
# STT SETTINGS  (faster-whisper)
# ==================================================

# Model size tradeoff:
# tiny  ~75MB  — fastest, less accurate
# base  ~145MB — good balance (recommended)
# small ~466MB — better accuracy
# medium ~1.5GB — high accuracy, slow on CPU
WHISPER_MODEL_SIZE = "base"
WHISPER_MODEL_PATH = STT_MODEL_DIR / f"whisper-{WHISPER_MODEL_SIZE}.pt"
WHISPER_LANGUAGE   = "en"

# Whisper device and compute type resolve from DEVICE at runtime
# int8  → CPU quantized (fast, low memory)
# float16 → GPU half precision (faster on CUDA)
WHISPER_COMPUTE_MAP = {"cuda": "float16", "cpu": "int8"}

# ==================================================
# TTS SETTINGS  (Kokoro-82M)
# ==================================================

# To change voice edit KOKORO_VOICE below.
# To swap TTS engine entirely edit assistant/tts.py — see instructions there.

# Default voice — changeable from the UI dropdown
KOKORO_VOICE = "bm_george"
KOKORO_SPEED = 1.0            # 0.5 (slow) → 2.0 (fast)
KOKORO_LANG  = "en-gb"        # "en-us" or "en-gb"

# Full voice catalogue — displayed in the UI dropdown
# Format: { "voice_id": ("Display Name", "lang") }
KOKORO_VOICES = {
    # ── British male (JARVIS-style) ──────────────────
    "bm_george"    : ("🇬🇧 George  (British Male)",    "en-gb"),
    "bm_lewis"     : ("🇬🇧 Lewis   (British Male)",    "en-gb"),
    # ── British female ───────────────────────────────
    "bf_emma"      : ("🇬🇧 Emma    (British Female)",  "en-gb"),
    "bf_isabella"  : ("🇬🇧 Isabella(British Female)",  "en-gb"),
    # ── American male ────────────────────────────────
    "am_adam"      : ("🇺🇸 Adam    (American Male)",   "en-us"),
    "am_michael"   : ("🇺🇸 Michael (American Male)",   "en-us"),
    # ── American female ──────────────────────────────
    "af_heart"     : ("🇺🇸 Heart   (American Female)", "en-us"),
    "af_bella"     : ("🇺🇸 Bella   (American Female)", "en-us"),
    "af_nicole"    : ("🇺🇸 Nicole  (American Female)", "en-us"),
    "af_sarah"     : ("🇺🇸 Sarah   (American Female)", "en-us"),
    "af_sky"       : ("🇺🇸 Sky     (American Female)", "en-us"),
}

# ==================================================
# WAKE WORD SETTINGS  (OpenWakeWord)
# ==================================================

# ── Change this to swap wake word models ──────────
#
# Built-in OpenWakeWord models (no file needed, just use the name):
#   "hey_jarvis"    — default, works out of the box
#   "alexa"
#   "hey_mycroft"
#
# Custom trained model (point to your .tflite file):
#   WAKEWORD_MODEL = WAKEWORD_DIR / "hey_laifo.tflite"
#
# To train a custom wake word:
#   https://github.com/dscripka/openWakeWord#custom-models
# ─────────────────────────────────────────────────

WAKEWORD_MODEL       = "hey_jarvis"   # built-in name OR Path to .tflite

# Detection threshold: 0.0 (triggers easily) → 1.0 (very strict)
# 0.5 is a balanced default — raise if too many false triggers
WAKEWORD_THRESHOLD   = 0.5

# Audio chunk size fed to wake word detector
WAKEWORD_CHUNK_SIZE  = 1280

# ==================================================
# FILE ORGANISER BEHAVIOUR
# ==================================================

AI_SCANNABLE_EXTENSIONS = [
    ".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
    ".jpg", ".jpeg", ".png", ".webp", ".gif",
]

EXTENSION_FOLDER_MAP = {
    ".txt"  : "Documents",
    ".md"   : "Documents",
    ".pdf"  : "Documents",
    ".docx" : "Documents",
    ".pptx" : "Documents",
    ".xlsx" : "Documents",
    ".csv"  : "Documents",
    ".jpg"  : "Images",
    ".jpeg" : "Images",
    ".png"  : "Images",
    ".webp" : "Images",
    ".gif"  : "Images",
    ".mp4"  : "Videos",
    ".mkv"  : "Videos",
    ".mov"  : "Videos",
    ".zip"  : "Archives",
    ".rar"  : "Archives",
    ".7z"   : "Archives",
    ".exe"  : "Applications",
    ".msi"  : "Applications",
    ".dmg"  : "Applications",
}

PDF_MAX_PAGES  = 10
PDF_MAX_CHARS  = 4000
TEXT_MAX_CHARS = 4000

# ==================================================
# UI SETTINGS
# ==================================================

APP_NAME    = "LAIFO"
APP_TAGLINE = "Local AI File Organiser"
APP_ICON    = "🧠"
DEFAULT_THEME = "dark"

# ==================================================
# FIRST RUN FLAG
# ==================================================

FIRST_RUN_FLAG = DATA_DIR / ".setup_complete"

def is_first_run() -> bool:
    return not FIRST_RUN_FLAG.exists()

def mark_setup_complete():
    FIRST_RUN_FLAG.touch()