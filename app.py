import json
import sys
import time
import tempfile
from pathlib import Path

import streamlit as st

# ── Read --folder argument passed by laifo_open.bat ─────────
def _get_cli_folder() -> str | None:
    """
    Streamlit passes custom args after "--" separator.
    e.g. streamlit run app.py -- --folder "C:\path"
    """
    args = sys.argv[1:]
    try:
        idx = args.index("--folder")
        return args[idx + 1]
    except (ValueError, IndexError):
        return None

_CLI_FOLDER = _get_cli_folder()
import pandas as pd

from config import (
    APP_NAME, APP_TAGLINE, APP_ICON,
    DEFAULT_TEXT_MODEL, DEFAULT_VISION_MODEL,
    TEXT_MODELS, VISION_MODELS,
    WAKEWORD_MODEL, WAKEWORD_THRESHOLD, WAKEWORD_DIR, KOKORO_VOICES,
    _detect_device, _cuda_device_name,
)

from engine.analyser          import FileAnalyser
from engine.extractor         import FileExtractor, IMAGE_EXTENSIONS, TEXT_EXTENSIONS
from engine.planner           import OrganisationPlanner
from engine.executor          import PlanExecutor
from engine.reverse_engine    import ReverseEngine
from ai.namer                 import FileNamer
from ai.clients.ollama_client import OllamaClient
from services.watchdog_service import WatchdogService
from services.storage import load_settings, save_settings
from assistant.agent           import LAIFOAgent
from ai.rag.indexer            import RAGIndexer

# ================================================================
# PAGE CONFIG
# ================================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================
# SESSION STATE
# ================================================================

# Load persisted settings from disk on first run of the session
if "settings_loaded" not in st.session_state:
    _saved = load_settings()
    st.session_state.text_model      = _saved["text_model"]
    st.session_state.vision_model    = _saved["vision_model"]
    st.session_state.dry_run         = _saved["dry_run"]
    st.session_state.theme           = _saved["theme"]
    st.session_state.device          = _saved.get("device", "auto")
    st.session_state.tts_voice       = _saved.get("tts_voice", "bm_george")
    st.session_state.settings_loaded = True
    # Apply saved voice to config
    if st.session_state.tts_voice in KOKORO_VOICES:
        import config as _cfg0
        _cfg0.KOKORO_VOICE = st.session_state.tts_voice
        _cfg0.KOKORO_LANG  = KOKORO_VOICES[st.session_state.tts_voice][1]

DEFAULTS = {
    "page"           : "organise",
    "plan"           : None,
    "analysis_done"  : False,
    "stop_requested" : False,
    "chat_history"   : [],
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ================================================================
# SIDEBAR
# ================================================================

with st.sidebar:

    st.title(f"{APP_ICON} {APP_NAME}")
    st.caption(APP_TAGLINE)

    st.divider()

    # --- Navigation ---
    st.subheader("Navigation")

    pages = {
        "organise" : "📂  Organise Files",
        "monitor"  : "👀  Live Monitor",
        "voice"    : "🤖  Virtual Assistant",
        "history"  : "📋  Activity Logs & Restoration",
    }

    for key, label in pages.items():
        if st.button(
            label,
            use_container_width=True,
            key=f"nav_{key}",
            type="primary" if st.session_state.page == key else "secondary",
        ):
            st.session_state.page = key
            st.rerun()

    st.divider()

    # --- Folder ---
    st.subheader("Folder")

    # Initialise folder value in session state once
    if "folder_value" not in st.session_state:
        # Use path passed from Explorer right-click if available
        if _CLI_FOLDER and Path(_CLI_FOLDER).exists():
            st.session_state.folder_value = _CLI_FOLDER
            st.session_state.cli_folder_loaded = True
        else:
            st.session_state.folder_value = str(Path.home() / "Downloads")

    # Monitor page can update this before the widget renders
    if "monitor_scan_folder" in st.session_state:
        st.session_state.folder_value = st.session_state.pop("monitor_scan_folder")

    folder_path = st.text_input(
        "Folder path",
        value=st.session_state.folder_value,
        label_visibility="collapsed",
        placeholder="Paste folder path...",
    )

    # Keep session state in sync with whatever the user types
    st.session_state.folder_value = folder_path

    uploaded_files = st.file_uploader(
        "Or upload files",
        accept_multiple_files=True,
        key="sidebar_upload",
    )

    st.divider()

    # --- Settings ---
    with st.expander("⚙️  Settings"):

        st.session_state.text_model = st.selectbox(
            "Text Model",
            TEXT_MODELS,
            index=TEXT_MODELS.index(st.session_state.text_model)
                  if st.session_state.text_model in TEXT_MODELS else 0,
            key="text_model_select",
        )

        st.session_state.vision_model = st.selectbox(
            "Vision Model",
            VISION_MODELS,
            index=VISION_MODELS.index(st.session_state.vision_model)
                  if st.session_state.vision_model in VISION_MODELS else 0,
            key="vision_model_select",
        )

        # ── Device selector ──────────────────────────────
        detected     = _detect_device()
        gpu_name     = _cuda_device_name()
        device_options = ["auto", "cuda", "cpu"]
        device_labels  = {
            "auto" : f"Auto — {'GPU detected' if detected == 'cuda' else 'CPU only'}",
            "cuda" : "GPU (CUDA)",
            "cpu"  : "CPU",
        }

        new_device = st.selectbox(
            "Compute Device",
            device_options,
            index=device_options.index(st.session_state.get("device", "auto")),
            format_func=lambda x: device_labels[x],
            key="device_select",
            help="Which hardware Whisper STT and Chatterbox TTS run on.",
        )

        if gpu_name and new_device in ("auto", "cuda"):
            st.caption(f"🎮 {gpu_name}")
        elif new_device == "cuda" and not gpu_name:
            st.warning(
                "No CUDA GPU detected.""Make sure you installed the CUDA version of torch:"
                "`pip install torch --index-url https://download.pytorch.org/whl/cu121`",
                icon="⚠️",
            )
        elif detected == "cpu" and new_device == "auto":
            st.caption("💻 No GPU found — running on CPU")

        if new_device != st.session_state.get("device", "auto"):
            st.session_state.device = new_device
            import config as _cfg
            _cfg.DEVICE = new_device
            save_settings({
                "text_model"   : st.session_state.text_model,
                "vision_model" : st.session_state.vision_model,
                "dry_run"      : st.session_state.dry_run,
                "theme"        : st.session_state.theme,
                "device"       : new_device,
            })

        # ── TTS Voice selector ────────────────────────────
        st.markdown("**🎙 TTS Voice**")
        voice_ids    = list(KOKORO_VOICES.keys())
        voice_labels = [KOKORO_VOICES[v][0] for v in voice_ids]
        current_voice = st.session_state.get("tts_voice", "bm_george")

        selected_voice = st.selectbox(
            "TTS Voice",
            voice_ids,
            index=voice_ids.index(current_voice) if current_voice in voice_ids else 0,
            format_func=lambda v: KOKORO_VOICES[v][0],
            key="tts_voice_select",
            label_visibility="collapsed",
        )

        if selected_voice != current_voice:
            st.session_state.tts_voice = selected_voice
            # Update config at runtime
            import config as _cfg2
            _cfg2.KOKORO_VOICE = selected_voice
            _cfg2.KOKORO_LANG  = KOKORO_VOICES[selected_voice][1]
            # Reset TTS singleton so it picks up the new voice
            from assistant import tts as _tts_mod
            _tts_mod._instance = None
            st.session_state.laifo_tts = None
            save_settings({
                "text_model"   : st.session_state.text_model,
                "vision_model" : st.session_state.vision_model,
                "dry_run"      : st.session_state.dry_run,
                "theme"        : st.session_state.theme,
                "device"       : st.session_state.get("device", "auto"),
                "tts_voice"    : selected_voice,
            })
            st.info(f"Voice changed to {KOKORO_VOICES[selected_voice][0]}. Kokoro will reload on next speech.", icon="🎙")

        # Preview button
        if st.button("▶ Preview Voice", key="voice_preview", use_container_width=True):
            tts_inst = st.session_state.get("laifo_tts")
            if tts_inst is None:
                try:
                    from assistant.tts import get_tts
                    tts_inst = get_tts()
                    st.session_state.laifo_tts = tts_inst
                except Exception as _pe:
                    st.error(f"TTS not ready: {_pe}")
                    tts_inst = None
            if tts_inst:
                import tempfile, base64
                with st.spinner(f"Generating preview for {KOKORO_VOICES[selected_voice][0]}..."):
                    try:
                        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                        tmp_path = tmp.name
                        tmp.close()
                        tts_inst.preview_voice(selected_voice, tmp_path)
                        with open(tmp_path, "rb") as _f:
                            preview_b64 = base64.b64encode(_f.read()).decode()
                        from pathlib import Path as _P
                        _P(tmp_path).unlink(missing_ok=True)
                        st.markdown(
                            f'<audio controls autoplay style="width:100%;margin-top:0.3rem;">'                            f'<source src="data:audio/wav;base64,{preview_b64}" type="audio/wav">'                            f'</audio>',
                            unsafe_allow_html=True,
                        )
                    except Exception as _pe:
                        st.error(f"Preview failed: {_pe}")

        # ── Ollama status ──────────────────────────────────
        client = OllamaClient()
        if client.is_available():
            st.success("Ollama connected", icon="🟢")
        else:
            st.error("Ollama not running", icon="🔴")

        st.divider()

        # ── Wake Word ─────────────────────────────────────
        st.markdown("**🎤 Wake Word**")

        # Built-in options + any custom trained models
        builtin_ww  = ["hey_jarvis", "alexa", "hey_mycroft"]
        custom_models = sorted(WAKEWORD_DIR.glob("*.onnx")) if WAKEWORD_DIR.exists() else []
        custom_names  = [p.stem for p in custom_models]

        ww_display  = builtin_ww + custom_names + ["+ Train custom..."]
        current_ww  = str(st.session_state.get("wakeword_model", WAKEWORD_MODEL))
        ww_idx      = ww_display.index(current_ww) if current_ww in ww_display else 0

        sel_ww = st.selectbox(
            "Wake word model",
            ww_display,
            index=ww_idx,
            key="ww_sidebar_select",
            label_visibility="collapsed",
            help="Built-in models work out of the box. Train a custom one below.",
        )

        # Threshold slider
        new_threshold = st.slider(
            "Detection sensitivity",
            min_value=0.1, max_value=1.0,
            value=float(st.session_state.get("ww_threshold", WAKEWORD_THRESHOLD)),
            step=0.05, key="ww_threshold_slider",
            help="Lower = triggers more easily. Higher = more strict. Default 0.5",
        )
        if new_threshold != st.session_state.get("ww_threshold", WAKEWORD_THRESHOLD):
            st.session_state.ww_threshold = new_threshold
            import config as _cfg3
            _cfg3.WAKEWORD_THRESHOLD = new_threshold

        # Apply selected model
        if sel_ww != "+ Train custom..." and sel_ww != current_ww:
            st.session_state.wakeword_model = sel_ww
            import config as _cfg3
            if sel_ww in builtin_ww:
                _cfg3.WAKEWORD_MODEL = sel_ww
            else:
                # Custom model — find the path
                for p in custom_models:
                    if p.stem == sel_ww:
                        _cfg3.WAKEWORD_MODEL = p
                        break
            # Restart pipeline if running
            vp_inst = st.session_state.get("voice_pipeline")
            if vp_inst and vp_inst.is_running():
                vp_inst.stop()
                st.session_state.voice_pipeline = None
            st.success(f"Wake word set to: {sel_ww}", icon="🎤")

        # ── Custom wake word training ──────────────────────
        if sel_ww == "+ Train custom...":
            st.markdown("---")
            st.markdown("**🧠 Train Custom Wake Word**")

            # Tips box
            st.info(
                "**Tips for a good wake word:**\n"
                "- Use 2–4 syllables (e.g. *Hey LAIFO*, *Activate*)\n"
                "- Avoid common words like *okay* or *yes*\n"
                "- Distinct sounds work better than similar-sounding phrases\n"
                "- More samples = better accuracy (500 recommended)",
                icon="💡",
            )

            ww_phrase = st.text_input(
                "Wake word phrase",
                placeholder="e.g. Hey LAIFO",
                key="ww_train_phrase",
                help="The exact phrase users will say to activate LAIFO.",
            )

            ww_model_name = st.text_input(
                "Model name (used as filename)",
                placeholder="e.g. hey_laifo",
                key="ww_train_name",
                help="Saved as models/wakeword/<name>.onnx",
                value=ww_phrase.lower().replace(" ", "_") if ww_phrase else "",
            )

            col_a, col_b = st.columns(2)
            with col_a:
                ww_samples = st.number_input(
                    "Training samples",
                    min_value=100, max_value=5000,
                    value=500, step=100,
                    key="ww_train_samples",
                    help="More samples = better accuracy but slower training.",
                )
            with col_b:
                ww_lang = st.selectbox(
                    "Language",
                    ["en", "de", "fr", "es", "zh", "ja"],
                    key="ww_train_lang",
                    help="Language of the wake word phrase.",
                )

            ww_neg_samples = st.number_input(
                "Negative samples (background noise rejection)",
                min_value=100, max_value=2000,
                value=500, step=100,
                key="ww_neg_samples",
                help="Higher = fewer false triggers from background noise.",
            )

            # Model manager — list existing custom models
            if custom_models:
                st.markdown("**Existing custom models:**")
                for cm in custom_models:
                    col_m1, col_m2 = st.columns([4, 1])
                    col_m1.caption(f"🔵 {cm.stem}.onnx")
                    if col_m2.button("🗑", key=f"del_ww_{cm.stem}",
                                     help=f"Delete {cm.stem}"):
                        cm.unlink(missing_ok=True)
                        if st.session_state.get("wakeword_model") == cm.stem:
                            st.session_state.wakeword_model = "hey_jarvis"
                            import config as _cfg3
                            _cfg3.WAKEWORD_MODEL = "hey_jarvis"
                        st.success(f"Deleted {cm.stem}")
                        st.rerun()

            # Train button
            st.markdown("")
            if st.button(
                "🚀 Start Training",
                key="ww_train_btn",
                use_container_width=True,
                type="primary",
                disabled=not ww_phrase or not ww_model_name,
            ):
                if not ww_phrase:
                    st.error("Enter a wake word phrase first.")
                elif not ww_model_name:
                    st.error("Enter a model name first.")
                else:
                    st.session_state.ww_training = True
                    st.session_state.ww_train_params = {
                        "phrase"       : ww_phrase,
                        "model_name"   : ww_model_name,
                        "n_samples"    : int(ww_samples),
                        "n_neg"        : int(ww_neg_samples),
                        "language"     : ww_lang,
                    }
                    st.rerun()

            # Training execution
            if st.session_state.get("ww_training"):
                params = st.session_state.get("ww_train_params", {})
                log    = st.empty()
                prog   = st.progress(0, text="Initialising training...")

                with st.spinner("Training in progress — this may take several minutes..."):
                    try:
                        import subprocess, sys as _sys
                        output_path = WAKEWORD_DIR / f"{params['model_name']}.onnx"
                        WAKEWORD_DIR.mkdir(parents=True, exist_ok=True)

                        # Build training command using openwakeword CLI
                        cmd = [
                            _sys.executable, "-m", "openwakeword.train",
                            "--target_phrase",    params["phrase"],
                            "--output_dir",       str(WAKEWORD_DIR),
                            "--model_name",       params["model_name"],
                            "--n_samples",        str(params["n_samples"]),
                            "--n_negative_samples", str(params["n_neg"]),
                            "--language",         params["language"],
                        ]

                        prog.progress(10, text="Generating synthetic training data...")
                        log.code(f"$ {' '.join(cmd)}", language="bash")

                        result = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=600,   # 10 min max
                        )

                        prog.progress(90, text="Finalising model...")

                        if result.returncode == 0:
                            prog.progress(100, text="Training complete!")
                            st.session_state.ww_training = False
                            # Auto-select the new model
                            import config as _cfg3
                            _cfg3.WAKEWORD_MODEL = output_path
                            st.session_state.wakeword_model = params["model_name"]
                            st.success(
                                f"✅ Model trained and saved: {output_path.name}\n\n"
                                f"Wake word set to **{params['phrase']}**. "
                                f"Restart voice pipeline to activate.",
                                icon="🎉",
                            )
                            if result.stdout:
                                log.code(result.stdout[-2000:], language="bash")
                        else:
                            prog.empty()
                            st.session_state.ww_training = False
                            st.error("Training failed. See log below.", icon="❌")
                            log.code(
                                (result.stderr or result.stdout or "No output")[-3000:],
                                language="bash",
                            )

                    except subprocess.TimeoutExpired:
                        st.session_state.ww_training = False
                        prog.empty()
                        st.error("Training timed out after 10 minutes.", icon="⏱")
                    except FileNotFoundError:
                        st.session_state.ww_training = False
                        prog.empty()
                        st.error(
                            "openwakeword training module not found.\n\n"
                            "Make sure openwakeword is installed:\n"
                            "`pip install openwakeword`",
                            icon="⚠️",
                        )
                    except Exception as _te:
                        st.session_state.ww_training = False
                        prog.empty()
                        st.error(f"Training error: {_te}", icon="❌")

            # Test button — live detection test
            if custom_models and not st.session_state.get("ww_training"):
                st.markdown("---")
                st.markdown("**🧪 Test Wake Word**")
                st.caption("Listens for 10 seconds and shows detection scores live.")

                test_model = st.selectbox(
                    "Model to test",
                    [p.stem for p in custom_models],
                    key="ww_test_select",
                )

                if st.button("🎙 Start 10s Test", key="ww_test_btn",
                             use_container_width=True):
                    score_box = st.empty()
                    try:
                        import pyaudio, numpy as np
                        from openwakeword.model import Model as _OWW

                        oww_test = _OWW(
                            wakeword_models=[str(WAKEWORD_DIR / f"{test_model}.onnx")],
                            inference_framework="onnx",
                        )
                        pa  = pyaudio.PyAudio()
                        stm = pa.open(format=pyaudio.paInt16, channels=1,
                                      rate=16000, input=True,
                                      frames_per_buffer=1280)

                        best_score = 0.0
                        for tick in range(125):   # ~10 seconds
                            raw   = stm.read(1280, exception_on_overflow=False)
                            frame = np.frombuffer(raw, dtype=np.int16)
                            preds = oww_test.predict(frame)
                            for _, sc in preds.items():
                                if sc > best_score:
                                    best_score = sc
                            bar = "█" * int(best_score * 20)
                            score_box.markdown(
                                f"**Score:** `{best_score:.3f}`  `{bar}`  "
                                f"({'✅ DETECTED' if best_score >= WAKEWORD_THRESHOLD else '⏳ listening...'})"
                            )

                        stm.stop_stream()
                        stm.close()
                        pa.terminate()

                        if best_score >= WAKEWORD_THRESHOLD:
                            st.success(f"Wake word detected! Peak score: {best_score:.3f}", icon="✅")
                        else:
                            st.warning(
                                f"Not detected in 10s. Peak score: {best_score:.3f}\n\n"
                                f"Try lowering sensitivity or retraining with more samples.",
                                icon="⚠️",
                            )
                    except Exception as _te:
                        st.error(f"Test failed: {_te}", icon="❌")

    st.divider()

    # --- Dry Run ---
    new_dry_run = st.toggle(
        "🧪  Dry Run (preview only)",
        value=st.session_state.dry_run,
        key="dry_run_toggle",
    )
    if new_dry_run != st.session_state.dry_run:
        st.session_state.dry_run = new_dry_run
        save_settings({"text_model": st.session_state.text_model, "vision_model": st.session_state.vision_model, "dry_run": st.session_state.dry_run, "theme": st.session_state.theme, "device": st.session_state.get("device", "auto")})

# ================================================================
# RESOLVE FOLDER
# ================================================================

if uploaded_files:
    tmp = Path(tempfile.mkdtemp())
    for uf in uploaded_files:
        (tmp / uf.name).write_bytes(uf.read())
    folder = tmp
else:
    folder = Path(folder_path)

page = st.session_state.page

# ================================================================
# PAGE 1 — ORGANISE FILES
# ================================================================

if page == "organise":

    st.header("📂 Organise Files")
    st.caption("Scan a folder, preview the AI renaming plan, then execute.")

    st.divider()

    # Folder summary
    if folder.exists():
        all_files = [f for f in folder.glob("*") if f.is_file()]
        st.info(
            f"**{folder.name}** — {len(all_files)} files found  \n"
            f"`{folder}`",
            icon="📁",
        )
    else:
        st.warning("Folder not found. Check the path in the sidebar.", icon="⚠️")

    # Analyse / Stop
    col_a, col_s = st.columns([4, 1])
    with col_a:
        analyse = st.button(
            "🔍  Analyse Folder",
            use_container_width=True,
            type="primary",
            key="analyse_btn",
        )
    with col_s:
        if st.button("⛔  Stop", use_container_width=True, key="stop_btn"):
            st.session_state.stop_requested = True

    # Pipeline
    if analyse:
        if not folder.exists():
            st.error("Invalid folder path.")
            st.stop()

        files = [f for f in folder.glob("*") if f.is_file()]
        if not files:
            st.error("No files found in this folder.")
            st.stop()


        analyser  = FileAnalyser()
        extractor = FileExtractor()
        planner   = OrganisationPlanner()

        progress = st.progress(0, text="Starting...")
        status   = st.empty()

        with st.expander("📋 Scan Log", expanded=True):
            log_area = st.empty()

        scanned_log     = []
        classifications = {}

        # Separate files into buckets
        image_files = [
            f for f in files
            if f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        text_files = [
            f for f in files
            if f.suffix.lower() in TEXT_EXTENSIONS
        ]
        other_files = [
            f for f in files
            if f.suffix.lower() not in IMAGE_EXTENSIONS
            and f.suffix.lower() not in TEXT_EXTENSIONS
        ]

        n_images = len(image_files)
        n_texts  = len(text_files)
        n_other  = len(other_files)
        n_name   = n_images + n_texts

        # Progress bands — each pass owns a slice of 0-100
        # Pass 0 sort  :   0 –  5  (instant, no model)
        # Pass 1 vision:   5 – 45  (vision model, slowest per file)
        # Pass 2 read  :  45 – 65  (local read, fast)
        # Pass 3 naming:  65 – 100 (text model, one call per file)
        SORT_END   =  5
        VISION_END = 45
        READ_END   = 65
        NAME_END   = 100

        def band(start, end, i, total):
            """Map step i/total into progress band [start, end]."""
            if total == 0:
                return end
            return start + int((end - start) * (i + 1) / total)

        # ── Pass 0: Sort non-scannable files ──
        for i, f in enumerate(other_files):
            naming_map, _ = analyser.classify_by_extension(f)
            print("naming map: ", naming_map)
            classifications[f] = naming_map
            scanned_log.append(f"📁  {f.name}")
            log_area.text("\n".join(scanned_log[-20:]))
            progress.progress(band(0, SORT_END, i, n_other), text=f"Sorting — {f.name}")

        # ── Pass 1: Describe all images (vision model stays loaded) ──
        image_extracted: list[tuple] = []

        if image_files:
            vision_client = OllamaClient(vision_model=st.session_state.vision_model)
            progress.progress(SORT_END, text="Loading vision model...")
            status.caption(f"🖼️  Vision model — {n_images} images to describe...")

            for i, f in enumerate(image_files):
                if st.session_state.stop_requested:
                    st.session_state.stop_requested = False
                    st.warning("Analysis stopped.")
                    break

                naming_map, _ = analyser.classify_by_extension(f)
                classifications[f] = naming_map

                extracted = extractor.describe_image(f, vision_client)
                print("extracted: ", extracted)
                image_extracted.append((f, extracted))

                scanned_log.append(f"🖼️  {f.name}  — described")
                log_area.text("\n".join(scanned_log[-20:]))
                progress.progress(band(SORT_END, VISION_END, i, n_images), text=f"Vision — {f.name}")

        # ── Pass 2: Read all documents locally (no model) ──
        text_extracted: list[tuple] = []

        if text_files:
            progress.progress(VISION_END, text="Reading documents...")
            status.caption(f"📄  Reading {n_texts} documents...")

            for i, f in enumerate(text_files):
                if st.session_state.stop_requested:
                    st.session_state.stop_requested = False
                    st.warning("Analysis stopped.")
                    break

                naming_map, _ = analyser.classify_by_extension(f)
                classifications[f] = naming_map

                extracted = extractor.extract_text(f)
                print("extracted: ", extracted)
                text_extracted.append((f, extracted))

                scanned_log.append(f"📄  {f.name}  — read")
                log_area.text("\n".join(scanned_log[-20:]))
                progress.progress(band(VISION_END, READ_END, i, n_texts), text=f"Reading — {f.name}")

        # ── Pass 3: Name everything (text model stays loaded for whole batch) ──
        all_to_name = image_extracted + text_extracted

        if all_to_name:
            progress.progress(READ_END, text="Loading text model...")
            status.caption(f"🤖  Text model — naming {n_name} files...")

            namer = FileNamer(st.session_state.text_model)

            for i, (file_path, extracted_text) in enumerate(all_to_name):
                new_name = namer.name(extracted_text)
                classifications[file_path]["new_file_name"] = new_name
                scanned_log.append(f"✅  {file_path.name}  →  {new_name}{file_path.suffix}")
                log_area.text("\n".join(scanned_log[-20:]))
                progress.progress(band(READ_END, NAME_END, i, n_name), text=f"Naming — {file_path.name}")

        progress.progress(100, text="Done.")


        plan = planner.build_plan(folder, classifications)
        st.session_state.plan          = plan
        st.session_state.analysis_done = True
        progress.empty()
        status.empty()
        st.success(f"Analysis complete — {len(plan)} files planned.")
        st.rerun()

    # Plan preview
    if st.session_state.analysis_done and st.session_state.plan:
        plan = st.session_state.plan

        st.divider()
        st.subheader("📊 Plan Preview")

        df = pd.DataFrame([
            {
                "Original Name" : a["original_name"],
                "New Name"      : a["new_name"],
                "Folder"        : a["folder"],
                "Renamed"       : "✅ Yes" if a["renamed"] else "—",
            }
            for a in plan
        ])

        st.dataframe(df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("✏️ Edit Names")

        tree: dict[str, list] = {}
        for a in plan:
            tree.setdefault(a["folder"], []).append(a)

        for folder_name, actions in tree.items():
            with st.expander(f"📁 {folder_name} ({len(actions)} files)", expanded=True):
                for i, action in enumerate(actions):
                    lc, rc = st.columns([2, 3])
                    with lc:
                        st.caption(action["original_name"])
                    with rc:
                        new_name = st.text_input(
                            "New name",
                            value=action["new_name"],
                            key=f"rename_{folder_name}_{i}",
                            label_visibility="collapsed",
                        )
                        action["new_name"]    = new_name
                        action["destination"] = (
                            action["destination"].parent / new_name
                        )

        st.divider()

        ce, cr = st.columns(2)
        with ce:
            if st.button(
                "🚀  Execute Organisation",
                use_container_width=True,
                type="primary",
                key="execute_btn",
            ):
                executor = PlanExecutor()
                results  = executor.execute(
                    st.session_state.plan,
                    dry_run=st.session_state.dry_run,
                )
                ok_n   = sum(1 for r in results if r["success"])
                fail_n = len(results) - ok_n

                if st.session_state.dry_run:
                    st.info(f"Dry run complete — {ok_n} actions previewed.", icon="🧪")
                elif fail_n:
                    st.error(f"Done — {ok_n} moved, {fail_n} failed.")
                else:
                    st.success(f"Done — {ok_n} files organised.")
                    # Auto-index organised files into RAG
                    with st.spinner("Indexing files for RAG search..."):
                        try:
                            indexer      = RAGIndexer(vision_model=st.session_state.vision_model)
                            idx_results  = indexer.index_plan_results(results)
                            indexed_n    = sum(1 for r in idx_results if r["status"] == "indexed")
                            skipped_n    = sum(1 for r in idx_results if r["status"] == "skipped")
                            failed_n     = sum(1 for r in idx_results if r["status"] == "failed")
                            st.caption(
                                f"RAG index — {indexed_n} indexed, "
                                f"{skipped_n} skipped, {failed_n} failed."
                            )
                        except Exception as e:
                            st.caption(f"RAG indexing skipped: {e}")

        with cr:
            if st.button(
                "🔄  Reset",
                use_container_width=True,
                key="reset_btn",
            ):
                st.session_state.plan          = None
                st.session_state.analysis_done = False
                st.rerun()

    # ── Manual RAG index button ──────────────────────────────
    st.divider()
    with st.expander("🔍  RAG Index", expanded=False):
        st.caption(
            "Index this folder so the Virtual Assistant can search its contents. "
            "Runs automatically after Execute, or trigger manually here."
        )
        ci1, ci2 = st.columns([3, 1])
        with ci1:
            try:
                from ai.rag.vector_store import VectorStore
                n = VectorStore().count()
                st.caption(f"Current index: **{n}** chunks stored")
            except Exception:
                st.caption("Index not available.")
        with ci2:
            if st.button("📥  Index Now", use_container_width=True, key="manual_index"):
                if folder.exists():
                    with st.spinner("Indexing..."):
                        try:
                            indexer = RAGIndexer(
                                vision_model=st.session_state.vision_model
                            )
                            results  = indexer.index_folder(folder)
                            indexed  = sum(1 for r in results if r["status"] == "indexed")
                            skipped  = sum(1 for r in results if r["status"] == "skipped")
                            failed   = sum(1 for r in results if r["status"] == "failed")
                            st.success(f"Done — {indexed} indexed, {skipped} skipped, {failed} failed.")
                        except Exception as e:
                            st.error(f"Indexing failed: {e}")
                else:
                    st.error("Folder not found.")

# ================================================================
# PAGE 2 — LIVE MONITOR
# ================================================================

elif page == "monitor":

    st.header("👀 Live Monitor")
    st.caption("Add folders to watch. Toggle monitoring on or off per folder. New files trigger a scan notification.")

    st.divider()

    # Init service in session state
    if not st.session_state.get("watchdog_svc"):
        st.session_state.watchdog_svc = WatchdogService()
        # Add the sidebar folder as the default entry (monitoring OFF)
        st.session_state.watchdog_svc.add_folder(str(Path.home() / "Downloads"))

    svc = st.session_state.watchdog_svc

    # ── Add folder row ──────────────────────────────────────
    st.subheader("Watched Folders")

    add_col, btn_col = st.columns([5, 1])
    with add_col:
        new_folder = st.text_input(
            "Add folder",
            placeholder="Paste a folder path to watch...",
            label_visibility="collapsed",
            key="monitor_add_input",
        )
    with btn_col:
        if st.button("➕  Add", use_container_width=True, key="monitor_add_btn"):
            p = new_folder.strip()
            if p and Path(p).exists():
                svc.add_folder(p)
                st.rerun()
            elif p:
                st.error("Folder not found.")

    # ── Folder table ────────────────────────────────────────
    folders = svc.list_folders()

    if not folders:
        st.info("No folders added yet. Add a folder path above.", icon="📂")
    else:
        # Header row
        h1, h2, h3, h4, h5 = st.columns([4, 1, 1, 1, 1])
        h1.caption("**Folder**")
        h2.caption("**Status**")
        h3.caption("**New Files**")
        h4.caption("**Monitor**")
        h5.caption("**Remove**")

        st.divider()

        for entry in folders:
            fp       = entry["folder"]
            enabled  = entry["enabled"]
            new_cnt  = entry["new_file_count"]
            ev_cnt   = entry["event_count"]

            c1, c2, c3, c4, c5 = st.columns([4, 1, 1, 1, 1])

            with c1:
                st.markdown(f"`{fp}`")

            with c2:
                if enabled:
                    st.success("● On",  icon=None)
                else:
                    st.caption("○ Off")

            with c3:
                if new_cnt > 0:
                    st.warning(f"🔔 {new_cnt} new", icon=None)
                else:
                    st.caption("—")

            with c4:
                toggle_key = f"toggle_{fp}"
                toggled = st.toggle(
                    "on",
                    value=enabled,
                    key=toggle_key,
                    label_visibility="collapsed",
                )
                if toggled and not enabled:
                    svc.enable(fp)
                    st.rerun()
                elif not toggled and enabled:
                    svc.disable(fp)
                    st.rerun()

            with c5:
                if st.button("✕", key=f"remove_{fp}", help="Remove folder"):
                    svc.remove_folder(fp)
                    st.rerun()

            st.divider()

    # ── New file notifications ───────────────────────────────
    all_new = svc.get_all_new_files()

    if all_new:
        st.subheader("🔔 New Files Detected")
        st.caption("These files were added to watched folders. Click Scan to organise them.")

        for folder_path, new_files in all_new.items():
            with st.expander(
                f"📂 {folder_path}  —  {len(new_files)} new file(s)",
                expanded=True,
            ):
                for fp in new_files:
                    fc1, fc2, fc3 = st.columns([5, 1, 1])

                    with fc1:
                        st.markdown(f"`{Path(fp).name}`")

                    with fc2:
                        if st.button(
                            "🔍 Scan",
                            key=f"scan_{fp}",
                            use_container_width=True,
                            type="primary",
                        ):
                            # Send this single file folder to organise page
                            st.session_state.monitor_scan_folder = folder_path
                            st.session_state.monitor_scan_file   = fp
                            svc.dismiss_file(folder_path, fp)
                            st.session_state.page = "organise"
                            st.rerun()

                    with fc3:
                        if st.button(
                            "✕",
                            key=f"dismiss_{fp}",
                            use_container_width=True,
                            help="Dismiss notification",
                        ):
                            svc.dismiss_file(folder_path, fp)
                            st.rerun()

                # Dismiss all for this folder
                if st.button(
                    f"Dismiss all from this folder",
                    key=f"dismiss_all_{folder_path}",
                ):
                    svc.dismiss_folder_notifications(folder_path)
                    st.rerun()

    # ── Event log ───────────────────────────────────────────
    st.divider()
    st.subheader("Event Log")

    all_events = svc.get_all_events(limit=100)

    if not all_events:
        st.caption("No events yet. Enable monitoring on a folder to start.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Created",  sum(1 for e in all_events if e["event_type"] == "created"))
        col2.metric("Deleted",  sum(1 for e in all_events if e["event_type"] == "deleted"))
        col3.metric("Moved",    sum(1 for e in all_events if e["event_type"] == "moved"))
        col4.metric("Modified", sum(1 for e in all_events if e["event_type"] == "modified"))

        st.divider()

        log_lines = "\n".join(
            f"[{e['timestamp'][11:19]}]  {e['event_type'].upper():<10}  {Path(e['path']).name}"
            for e in all_events
        )
        st.code(log_lines, language=None)

    # Auto-refresh while any folder is being monitored
    any_running = any(svc.is_enabled(e["folder"]) for e in folders)
    if any_running:
        time.sleep(2)
        st.rerun()


# ================================================================
# PAGE 3 — VIRTUAL ASSISTANT
# ================================================================

elif page == "voice":

    # ── JARVIS CSS ───────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600&display=swap');

    /* ── Base panel ── */
    .jarvis-wrap {
        background: #010a12;
        border: 1px solid #0a3a5c;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 0 40px rgba(0,180,255,0.06);
        position: relative;
    }
    .jarvis-wrap::before {
        content:'';position:absolute;top:0;left:0;right:0;bottom:0;
        background:repeating-linear-gradient(0deg,transparent,transparent 2px,
            rgba(0,180,255,0.012) 2px,rgba(0,180,255,0.012) 4px);
        pointer-events:none;z-index:0;border-radius:12px;
    }

    /* ── Header ── */
    .jarvis-header {
        background:linear-gradient(90deg,#010f1e 0%,#031828 60%,#010f1e 100%);
        border-bottom:1px solid #0a3a5c;
        padding:0.7rem 1.4rem;
        display:flex;align-items:center;justify-content:space-between;
        position:relative;z-index:1;
    }
    .jarvis-title {
        font-family:'Share Tech Mono',monospace;
        font-size:0.78rem;color:#00b4ff;letter-spacing:4px;text-transform:uppercase;
    }
    .jarvis-status {
        display:flex;align-items:center;gap:0.5rem;
        font-family:'Share Tech Mono',monospace;
        font-size:0.65rem;color:#1a5a7a;letter-spacing:2px;
    }

    /* ── Central display ── */
    .jarvis-center {
        display:flex;flex-direction:column;align-items:center;
        justify-content:center;padding:2rem 1rem 1.5rem;
        position:relative;z-index:1;
        background:#010a12;
    }
    .arc-outer {
        position:relative;width:160px;height:160px;
        display:flex;align-items:center;justify-content:center;
    }
    /* Ring layers */
    .arc-ring {
        position:absolute;border-radius:50%;border-style:solid;
    }
    .arc-r1 {
        width:160px;height:160px;
        border-color:rgba(0,180,255,0.08);border-width:1px;
        animation:spin-cw 20s linear infinite;
    }
    .arc-r2 {
        width:140px;height:140px;
        border-color:transparent #00b4ff transparent transparent;border-width:1px;
        animation:spin-cw 8s linear infinite;
    }
    .arc-r3 {
        width:120px;height:120px;
        border-color:rgba(0,180,255,0.15);border-width:1px;
        animation:spin-ccw 12s linear infinite;
    }
    .arc-r4 {
        width:100px;height:100px;
        border-color:transparent transparent transparent rgba(0,180,255,0.4);border-width:1px;
        animation:spin-ccw 5s linear infinite;
    }
    /* Core circle */
    .arc-core {
        width:80px;height:80px;border-radius:50%;
        background:radial-gradient(circle,rgba(0,80,140,0.6) 0%,rgba(0,20,40,0.9) 70%);
        border:1px solid rgba(0,180,255,0.3);
        box-shadow:0 0 20px rgba(0,180,255,0.2),inset 0 0 20px rgba(0,180,255,0.05);
        display:flex;align-items:center;justify-content:center;
        position:relative;z-index:2;
    }
    .arc-icon {
        font-family:'Share Tech Mono',monospace;
        font-size:0.85rem;color:#00b4ff;
        text-shadow:0 0 12px rgba(0,180,255,0.8);
        letter-spacing:2px;
    }
    /* State-specific glow */
    .state-idle     .arc-core { box-shadow:0 0 15px rgba(0,180,255,0.15); }
    .state-listening .arc-core { box-shadow:0 0 30px rgba(0,255,136,0.4),inset 0 0 20px rgba(0,255,136,0.1); border-color:rgba(0,255,136,0.5); }
    .state-listening .arc-r2  { border-color:transparent #00ff88 transparent transparent; }
    .state-processing .arc-core { box-shadow:0 0 30px rgba(255,180,0,0.4); border-color:rgba(255,180,0,0.5); }
    .state-processing .arc-r2  { border-color:transparent #ffb400 transparent transparent; }
    .state-speaking  .arc-core { box-shadow:0 0 30px rgba(0,180,255,0.6); border-color:rgba(0,180,255,0.8); }

    @keyframes spin-cw  { from{transform:rotate(0)}   to{transform:rotate(360deg)} }
    @keyframes spin-ccw { from{transform:rotate(0)}   to{transform:rotate(-360deg)} }

    /* State label + bars */
    .state-label {
        font-family:'Share Tech Mono',monospace;font-size:0.7rem;
        letter-spacing:3px;text-transform:uppercase;margin-top:1rem;
    }
    .state-idle       .state-label { color:#1a5a7a; }
    .state-listening  .state-label { color:#00ff88; }
    .state-processing .state-label { color:#ffb400; }
    .state-speaking   .state-label { color:#00b4ff; }

    /* Audio bars */
    .audio-bars {
        display:flex;gap:3px;align-items:flex-end;height:20px;margin-top:0.6rem;
    }
    .audio-bars span {
        display:inline-block;width:3px;background:#00b4ff;border-radius:1px;
        animation:bar-pulse 0.8s ease infinite;
    }
    .audio-bars span:nth-child(1){height:4px;animation-delay:0.0s;}
    .audio-bars span:nth-child(2){height:14px;animation-delay:0.1s;}
    .audio-bars span:nth-child(3){height:8px;animation-delay:0.2s;}
    .audio-bars span:nth-child(4){height:18px;animation-delay:0.3s;}
    .audio-bars span:nth-child(5){height:6px;animation-delay:0.15s;}
    .audio-bars span:nth-child(6){height:12px;animation-delay:0.25s;}
    .audio-bars span:nth-child(7){height:5px;animation-delay:0.05s;}
    @keyframes bar-pulse {
        0%,100%{transform:scaleY(0.3);opacity:0.5}
        50%{transform:scaleY(1);opacity:1}
    }
    .state-idle .audio-bars span { animation-duration:3s; opacity:0.2; height:3px!important; transform:none!important; }
    .state-listening .audio-bars span { background:#00ff88; animation-duration:0.4s; }
    .state-processing .audio-bars span { background:#ffb400; animation-duration:1.2s; }
    .state-speaking .audio-bars span { background:#00b4ff; animation-duration:0.6s; }

    /* Transcript line */
    .transcript-line {
        font-family:'Exo 2',sans-serif;font-size:0.78rem;
        color:#4aa8c8;text-align:center;
        padding:0.4rem 1rem;min-height:1.4rem;
        font-style:italic;letter-spacing:0.3px;
    }

    /* ── Chat log ── */
    .jarvis-chat {
        border-top:1px solid #0a2a3c;
        max-height:300px;overflow-y:auto;
        padding:0.75rem 1.4rem;
        display:flex;flex-direction:column;gap:0.7rem;
        position:relative;z-index:1;
        scrollbar-width:thin;scrollbar-color:#0a3a5c #010a12;
        scroll-behavior:smooth;
    }
    .msg-row{display:flex;gap:0.6rem;align-items:flex-start;}
    .msg-row.user-row{flex-direction:row-reverse;}
    .msg-avatar{
        width:24px;height:24px;border-radius:50%;flex-shrink:0;
        display:flex;align-items:center;justify-content:center;
        font-size:0.6rem;font-family:'Share Tech Mono',monospace;margin-top:2px;
    }
    .avatar-ai   {background:#031828;border:1px solid #00b4ff;color:#00b4ff;}
    .avatar-user {background:#031828;border:1px solid #2a6a8a;color:#4aa8c8;}
    .msg-bubble {
        max-width:80%;padding:0.55rem 0.9rem;border-radius:8px;
        font-family:'Exo 2',sans-serif;font-size:0.845rem;line-height:1.6;
    }
    .bubble-ai   {background:rgba(0,25,45,0.8);border:1px solid #0a3a5c;
                  color:#a8d8f0;border-top-left-radius:2px;}
    .bubble-user {background:rgba(0,40,65,0.6);border:1px solid #1a5a7a;
                  color:#cce8f8;border-top-right-radius:2px;}
    .msg-ts{font-family:'Share Tech Mono',monospace;font-size:0.58rem;
            color:#1a4a6a;margin-top:0.2rem;letter-spacing:1px;}
    .user-row .msg-ts{text-align:right;}

    /* ── Footer ── */
    .jarvis-footer {
        border-top:1px solid #0a2a3c;background:#010f1e;
        padding:0.75rem 1.4rem;position:relative;z-index:1;
    }
    .footer-row{display:flex;gap:0.6rem;align-items:center;flex-wrap:wrap;margin-bottom:0.5rem;}
    .f-badge{
        font-family:'Share Tech Mono',monospace;font-size:0.62rem;
        color:#1a5a7a;background:#010f1e;border:1px solid #0a2a3c;
        border-radius:3px;padding:0.15rem 0.45rem;letter-spacing:1.5px;text-transform:uppercase;
    }
    .f-badge.on{color:#00ff88;border-color:#0a4a2c;background:rgba(0,255,136,0.05);}
    .f-badge.speak{color:#00b4ff;border-color:#0a3a5c;}

    /* Override Streamlit inputs */
    [data-testid="stChatInput"] textarea {
        background:#010f1e!important;border:1px solid #0a3a5c!important;
        color:#a8d8f0!important;font-family:'Exo 2',sans-serif!important;
        border-radius:6px!important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color:#00b4ff!important;
        box-shadow:0 0 8px rgba(0,180,255,0.15)!important;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Init agent ───────────────────────────────────────────
    if not st.session_state.get("laifo_agent"):
        st.session_state.laifo_agent = LAIFOAgent(
            text_model=st.session_state.text_model,
        )
    agent = st.session_state.laifo_agent
    agent.model = st.session_state.text_model

    # ── Init TTS ─────────────────────────────────────────────
    if not st.session_state.get("laifo_tts"):
        with st.spinner("Loading TTS (Kokoro) — first run ~300MB download..."):
            try:
                from assistant.tts import get_tts
                st.session_state.laifo_tts = get_tts()
            except Exception as _e:
                st.session_state.laifo_tts = None
                print(f"[TTS] {_e}")
    tts          = st.session_state.laifo_tts
    tts_available = tts is not None

    # ── Init STT ─────────────────────────────────────────────
    if not st.session_state.get("laifo_stt"):
        from assistant.speech import SpeechToText
        st.session_state.laifo_stt = SpeechToText()
    stt = st.session_state.laifo_stt

    # ── Init Voice Pipeline ──────────────────────────────────
    if not st.session_state.get("voice_pipeline") and tts_available:
        from assistant.voice_pipeline import VoicePipeline
        st.session_state.voice_pipeline = VoicePipeline(agent=agent, tts=tts)
    vp = st.session_state.get("voice_pipeline")

    # ── Read current pipeline state ──────────────────────────
    from assistant.voice_pipeline import VoiceState
    vp_state      = vp.state if vp else VoiceState.IDLE
    vp_transcript = vp.last_transcript if vp else ""
    vp_reply      = vp.last_reply      if vp else ""
    vp_running    = vp.is_running()    if vp else False

    state_css = {
        VoiceState.IDLE       : "state-idle",
        VoiceState.LISTENING  : "state-listening",
        VoiceState.PROCESSING : "state-processing",
        VoiceState.SPEAKING   : "state-speaking",
        VoiceState.ERROR      : "state-idle",
    }.get(vp_state, "state-idle")

    state_icon = {
        VoiceState.IDLE       : "AI",
        VoiceState.LISTENING  : "●",
        VoiceState.PROCESSING : "⟳",
        VoiceState.SPEAKING   : "▶",
        VoiceState.ERROR      : "!",
    }.get(vp_state, "AI")

    state_text = {
        VoiceState.IDLE       : "STANDBY",
        VoiceState.LISTENING  : "LISTENING",
        VoiceState.PROCESSING : "PROCESSING",
        VoiceState.SPEAKING   : "SPEAKING",
        VoiceState.ERROR      : "ERROR",
    }.get(vp_state, "STANDBY")

    rag_on  = st.session_state.get("rag_mode", False)
    agent.set_mode("rag" if rag_on else "general")

    # Sync new pipeline replies to chat history
    if vp and vp.last_transcript and vp.last_reply:
        from datetime import datetime as _dt
        ts = _dt.now().strftime("%H:%M:%S")
        # Only add if not already last message
        last = st.session_state.chat_history[-1] if st.session_state.chat_history else {}
        if last.get("content") != vp.last_reply:
            st.session_state.chat_history.append({
                "role":"user","content":vp.last_transcript,"ts":ts,"via":"voice"
            })
            st.session_state.chat_history.append({
                "role":"assistant","content":vp.last_reply,"ts":ts,"via":""
            })
        vp.last_transcript = ""
        vp.last_reply      = ""

    # ── JARVIS panel ─────────────────────────────────────────
    is_online   = agent.is_available()
    dot_cls     = "status-dot-live" if is_online else "status-dot-off"
    status_txt  = "ONLINE" if is_online else "OFFLINE"
    wake_label  = str(WAKEWORD_MODEL).upper().replace("_"," ")

    # Build chat HTML
    if not st.session_state.chat_history:
        chat_html = """
        <div style="text-align:center;padding:1.5rem;color:#0a3a5c;
                    font-family:'Share Tech Mono',monospace;font-size:0.68rem;
                    letter-spacing:2px;">NO CONVERSATION LOG</div>"""
    else:
        rows = []
        for msg in reversed(st.session_state.chat_history[-20:]):
            role = msg["role"]
            # Full HTML escape + convert newlines to <br> so formatting is safe
            raw_body = msg["content"]
            # Strip any accidental HTML that leaked from RAG sources block
            import re as _re
            raw_body = _re.sub(r'<div[^>]*>.*?</div>', '', raw_body, flags=_re.DOTALL)
            raw_body = _re.sub(r'<[^>]+>', '', raw_body)
            body = (raw_body
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("\n", "<br>"))
            ts   = msg.get("ts","")
            via  = msg.get("via","")
            via_tag = f'<span style="color:#0a4060;font-size:0.55rem;margin-left:0.3rem;">via {via}</span>' if via else ""
            icon = "🎙" if via == "voice" else "⌨"
            if role == "assistant":
                rows.append(f"""
                <div class="msg-row">
                  <div class="msg-avatar avatar-ai">AI</div>
                  <div><div class="msg-bubble bubble-ai">{body}</div>
                  <div class="msg-ts">{ts}</div></div>
                </div>""")
            else:
                rows.append(f"""
                <div class="msg-row user-row">
                  <div class="msg-avatar avatar-user">{icon}</div>
                  <div><div class="msg-bubble bubble-user">{body}</div>
                  <div class="msg-ts">{ts}{via_tag}</div></div>
                </div>""")
        chat_html = "".join(rows)

    # Transcript line text
    if vp_transcript and vp_state == VoiceState.PROCESSING:
        transcript_txt = f'"{vp_transcript}"'
    elif vp_state == VoiceState.LISTENING:
        transcript_txt = "Listening for speech..."
    elif vp_state == VoiceState.PROCESSING:
        transcript_txt = "Generating response..."
    elif vp_running:
        transcript_txt = "Conversation active — speak any time"
    else:
        transcript_txt = f"Say &quot;{wake_label}&quot; to activate"

    # Read toggle states BEFORE rendering so badges are always current
    rag_cls = "on"    if rag_on else ""
    run_cls = "on"    if vp_running else ""

    # Render entire panel as one self-contained HTML block
    st.markdown(f"""
    <div class="jarvis-wrap {state_css}">

      <div class="jarvis-header">
        <div class="jarvis-title">◈ &nbsp; L · A · I · F · O &nbsp; ◈</div>
        <div class="jarvis-status">
          <span>{status_txt}</span>&nbsp;·&nbsp;
          <span style="color:#0a4a6a">WAKE: {wake_label}</span>
        </div>
      </div>

      <div class="jarvis-center">
        <div class="arc-outer">
          <div class="arc-ring arc-r1"></div>
          <div class="arc-ring arc-r2"></div>
          <div class="arc-ring arc-r3"></div>
          <div class="arc-ring arc-r4"></div>
          <div class="arc-core"><div class="arc-icon">{state_icon}</div></div>
        </div>
        <div class="state-label">{state_text}</div>
        <div class="audio-bars">
          <span></span><span></span><span></span><span></span>
          <span></span><span></span><span></span>
        </div>
        <div class="transcript-line">{transcript_txt}</div>
      </div>

      <div class="jarvis-chat" id="jchat">{chat_html}</div>

      <div class="jarvis-footer">
        <div class="footer-row">
          <span class="f-badge {'on' if vp_running else ''}">VOICE: {'ON' if vp_running else 'OFF'}</span>
          <span class="f-badge {'on' if rag_on else ''}">RAG: {'ON' if rag_on else 'OFF'}</span>
          <span class="f-badge">MODEL: {st.session_state.text_model[:12].upper()}</span>
        </div>
      </div>

    </div>
    """, unsafe_allow_html=True)

    # TTS audio playback
    if st.session_state.get("tts_audio"):
        import base64
        b64 = base64.b64encode(st.session_state.tts_audio).decode()
        st.markdown(f"""
        <audio autoplay style="display:none">
          <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>
        <script>
          (function(){{
            var a=document.querySelector('audio[autoplay]');
            if(a)a.play().catch(function(){{a.style.display='block';a.controls=true;}});
          }})();
        </script>""", unsafe_allow_html=True)
        st.session_state.tts_audio = None

    # ── Controls ─────────────────────────────────────────────
    st.divider()

    cc1, cc2, cc3 = st.columns([2, 2, 1])

    with cc1:
        # Wake word pipeline toggle
        if vp:
            if vp_running:
                if st.button("⏹  Stop Voice", use_container_width=True, key="vp_stop"):
                    vp.stop()
                    # Clear any queued audio
                    st.session_state.tts_audio = None
                    st.rerun()
            else:
                if st.button("🎙  Start Voice", use_container_width=True,
                             type="primary", key="vp_start"):
                    vp.start()
                    st.rerun()
        else:
            st.button("🎙  Voice N/A", disabled=True, use_container_width=True, key="vp_na")

    with cc2:
        new_rag = st.toggle("🔍 RAG", value=rag_on, key="rag_toggle")
        if new_rag != rag_on:
            st.session_state.rag_mode = new_rag
            st.rerun()

    with cc3:
        if st.button("🗑  Clear", use_container_width=True, key="voice_clear"):
            st.session_state.chat_history = []
            agent.clear_history()
            st.rerun()

    # ── Manual text input (secondary) ────────────────────────
    st.caption("⌨️  Type a message (voice is primary)")

    user_input = st.chat_input(
        "Search your files or ask anything..." if rag_on else "Ask LAIFO anything..."
    )

    if user_input and user_input.strip():
        from datetime import datetime as _dt
        ts_now = _dt.now().strftime("%H:%M:%S")

        st.session_state.chat_history.append({
            "role":"user","content":user_input,"ts":ts_now,"via":"text"
        })

        with st.spinner("Processing..."):
            reply = agent.chat(user_input)

        st.session_state.chat_history.append({
            "role":"assistant","content":reply,"ts":_dt.now().strftime("%H:%M:%S"),"via":""
        })

        if tts_available:
            import tempfile as _tmp
            with st.spinner("Synthesising..."):
                try:
                    t      = _tmp.NamedTemporaryFile(suffix=".wav", delete=False)
                    t_path = t.name
                    t.close()
                    tts.synthesise_to_wav(reply, t_path)
                    with open(t_path, "rb") as f:
                        st.session_state.tts_audio = f.read()
                    Path(t_path).unlink(missing_ok=True)
                except Exception as e:
                    st.warning(f"TTS: {e}")

        st.rerun()

    # Auto-refresh whenever pipeline is running so UI stays in sync
    if vp_running:
        time.sleep(0.8)
        st.rerun()


# ================================================================
# PAGE 4 — ACTIVITY LOGS & RESTORATION
# ================================================================

elif page == "history":

    from engine.reverse_engine import UNDO_OK, UNDO_NOT_FOUND, UNDO_ERROR

    st.header("📋 Activity Logs & Restoration")
    st.caption("Each card below is one execution session. Expand to see individual actions and undo them.")

    st.divider()

    re_engine = ReverseEngine()
    sessions  = re_engine.get_sessions()

    if not sessions:
        st.info("No history yet. Operations appear here after you run an organisation.", icon="📭")

    else:
        total_events = sum(len(s["events"]) for s in sessions)

        c1, c2, c3 = st.columns([3, 2, 1])
        with c1:
            st.metric("Sessions", len(sessions))
        with c2:
            st.metric("Total operations", total_events)
        with c3:
            if st.button("⏪ Undo All", use_container_width=True,
                         type="primary", key="undo_all"):
                all_results = re_engine.undo_all()
                ok    = sum(1 for r in all_results if r["status"] == UNDO_OK)
                nf    = sum(1 for r in all_results if r["status"] == UNDO_NOT_FOUND)
                err   = sum(1 for r in all_results if r["status"] == UNDO_ERROR)
                st.success(f"Undone {ok} operations.")
                if nf:
                    st.warning(f"{nf} file(s) were not found — manually moved or deleted outside LAIFO.")
                if err:
                    st.error(f"{err} error(s) occurred.")
                st.rerun()

        st.divider()

        for s_idx, session in enumerate(sessions):
            sid        = session["session_id"]
            session_ts = session["session_ts"][:19].replace("T", " ")
            s_events   = session["events"]
            n_events   = len(s_events)

            # Check how many files are still in place
            still_there = sum(1 for ev in s_events if Path(ev.get("to","")).exists())
            missing     = n_events - still_there

            # Session label
            label_parts = [f"🗂  Session  ·  {session_ts}  ·  {n_events} file(s)"]
            if missing:
                label_parts.append(f"  ⚠️ {missing} missing")

            with st.expander("  ".join(label_parts), expanded=False):

                # Undo entire session button
                sc1, sc2 = st.columns([5, 1])
                with sc1:
                    st.caption(f"Session ID: `{sid}`")
                with sc2:
                    if st.button("↩ Undo Session", key=f"undo_session_{sid}",
                                 use_container_width=True, type="primary"):
                        results = re_engine.undo_session(sid)
                        ok  = sum(1 for r in results if r["status"] == UNDO_OK)
                        nf  = sum(1 for r in results if r["status"] == UNDO_NOT_FOUND)
                        err = sum(1 for r in results if r["status"] == UNDO_ERROR)
                        if ok:
                            st.success(f"Restored {ok} file(s).")
                        if nf:
                            st.warning(f"{nf} file(s) not found — may have been renamed, moved, or deleted outside LAIFO.")
                        if err:
                            st.error(f"{err} error(s) occurred.")
                        st.rerun()

                st.divider()

                # Individual file rows
                for ev in s_events:
                    original_name = ev.get("original_name") or Path(ev.get("from","")).name
                    new_name      = Path(ev.get("to","")).name
                    folder        = Path(ev.get("to","")).parent.name
                    ts            = ev.get("timestamp","")[:19].replace("T"," ")
                    file_exists   = Path(ev.get("to","")).exists()

                    was_renamed   = original_name != new_name

                    rc1, rc2 = st.columns([5, 1])

                    with rc1:
                        if file_exists:
                            if was_renamed:
                                st.markdown(
                                    f"**{original_name}** → `{new_name}`"
                                    f"<span style='color:grey; font-size:0.8rem;'>"
                                    f"Moved & renamed · {folder}/ · {ts}</span>",
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(
                                    f"**{original_name}**"
                                    f"<span style='color:grey; font-size:0.8rem;'>"
                                    f"Moved · {folder}/ · {ts}</span>",
                                    unsafe_allow_html=True,
                                )
                        else:
                            st.markdown(
                                f"~~{new_name}~~"
                                f"<span style='color:#f59e0b; font-size:0.8rem;'>"
                                f"⚠️ Not found — renamed, moved, or deleted outside LAIFO</span>",
                                unsafe_allow_html=True,
                            )

                    with rc2:
                        btn_key = f"undo_single_{sid}_{ev.get('from','')}_{ev.get('to','')}"
                        if file_exists:
                            if st.button("↩", key=btn_key,
                                         use_container_width=True,
                                         help=f"Restore to {original_name}"):
                                status, message = re_engine.undo_single(
                                    ev.get("from",""), ev.get("to","")
                                )
                                if status == UNDO_OK:
                                    st.success(message)
                                elif status == UNDO_NOT_FOUND:
                                    st.warning(message)
                                else:
                                    st.error(message)
                                st.rerun()
                        else:
                            st.button("↩", key=btn_key,
                                      use_container_width=True,
                                      disabled=True,
                                      help="File not found")