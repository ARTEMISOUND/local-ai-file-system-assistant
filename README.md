# 🧠 LAIFO — Local AI File Organiser

LAIFO is a fully local, privacy-first file organiser powered by Ollama LLMs.
It scans your folders, reads file contents, and uses AI to rename and sort
your files into clean, meaningful folders — all without any cloud API.

---

## Features

- **AI-powered renaming** — reads PDFs, Word docs, images, spreadsheets and generates descriptive filenames
- **Smart folder sorting** — automatically categorises files by type and content
- **Dry run mode** — preview every change before anything is moved
- **Undo history** — reverse any operation, one at a time or all at once
- **Live folder monitor** — watch a folder for changes in real time
- **Voice assistant** — talk to LAIFO using local STT (Whisper) and TTS (Piper)
- **100% local** — no data leaves your machine

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- At least one text model pulled: `ollama pull llama3.1`
- At least one vision model pulled: `ollama pull llava`

---

## Installation

```bash
git clone https://github.com/yourname/laifo
cd laifo
pip install -r requirements.txt
streamlit run app.py
```

---

## Project Structure

```
laifo/
├── app.py                  # Streamlit UI
├── config.py               # All settings and paths
│
├── engine/                 # File operation pipeline
│   ├── analyser.py         # Extension-based classification
│   ├── extractor.py        # Content extraction from files
│   ├── planner.py          # Build move/rename plan
│   ├── executor.py         # Execute the plan
│   └── reverse_engine.py   # Undo operations
│
├── ai/                     # AI logic
│   ├── namer.py            # AI filename generation
│   ├── rag/                # RAG pipeline (coming soon)
│   └── clients/
│       └── ollama_client.py
│
├── voice/                  # Voice assistant pipeline
│   ├── assistant.py        # Main orchestrator
│   ├── wakeword.py         # Wake word detection
│   ├── speech.py           # Speech to text (Whisper)
│   └── tts.py              # Text to speech (Piper)
│
├── system/                 # OS integration
│   ├── logger.py           # Event logging
│   ├── watchdog_service.py # Live folder monitoring
│   ├── checkpoint.py       # Save/restore plan state
│   └── scheduler.py        # Scheduled organisation (coming soon)
│
└── logs/                   # Runtime logs (auto-created)
    ├── events.jsonl
    └── checkpoints/
```

---

## Model Setup

LAIFO uses Ollama for all AI tasks. Pull your preferred models:

```bash
# Text models (for file naming)
ollama pull llama3.1
ollama pull mistral
ollama pull qwen2.5

# Vision models (for image analysis)
ollama pull llava
ollama pull moondream
```

Voice features require additional setup — see `voice/` folder docstrings.

---

## Roadmap

- [ ] RAG search — find files by natural language query
- [ ] Scheduled organisation
- [ ] Full voice pipeline (wake word → STT → LLM → TTS)
- [ ] Setup wizard for first-time users
- [ ] Packaging as standalone installer


C:\Users\Artemisound\AppData\Roaming\laifo