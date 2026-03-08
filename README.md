# VANI — Voice AI Communication Coach

A real-time, voice-to-voice AI coaching system for improving spoken English communication skills. Built entirely on open-source technology. No subscriptions, no proprietary APIs, no data leaving your machine (except the LLM call to Groq's free tier during development).

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [The Streaming Pipeline](#the-streaming-pipeline)
- [Dual-Track Analysis Engine](#dual-track-analysis-engine)
- [Scenario & Coaching System](#scenario--coaching-system)
- [WebSocket Protocol](#websocket-protocol)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Configuration](#configuration)
- [Frontend Integration](#frontend-integration)
- [Design Decisions & Tradeoffs](#design-decisions--tradeoffs)

---

## Overview

VANI puts users through structured speaking scenarios — job interviews, presentations, debates, impromptu speaking — and after each response runs two parallel analysis tracks: a deterministic programmatic pass on the raw transcript (filler words, WPM, vocabulary richness) and an LLM pass for semantic evaluation (answer structure, coherence, vocabulary upgrades). The results from both tracks are fed into the LLM's next prompt so its coaching feedback is grounded in hard numbers, not estimation.

The system is designed around one constraint: **perceived latency must feel like a real conversation.** Everything in the pipeline exists to serve that goal.

[![VANI Demo Video](path/to/your/screenshot.png)](https://drive.google.com/file/d/1ow2Vnq4CtJ-5CitG736AgaIAskCc__ql/view?usp=sharing)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                            BROWSER                                   │
│                                                                      │
│  Microphone → MediaRecorder (WebM/Opus)                              │
│                    ↓                                                 │
│             vani-client.js                                           │
│               • OfflineAudioContext resamples to 16kHz mono          │
│               • Encodes as WAV, base64 encodes                       │
│               • Sends over WebSocket                                 │
│                                                                      │
│  Incoming audio_chunk messages                                       │
│               • base64 decode → ArrayBuffer                          │
│               • Web Audio API decodeAudioData                        │
│               • FIFO queue → seamless sequential playback            │
└───────────────────────────┬──────────────────────────────────────────┘
                            │  ws://localhost:8000/ws/coach
┌───────────────────────────▼──────────────────────────────────────────┐
│                         FASTAPI BACKEND                              │
│                                                                      │
│  WebSocket receives base64 audio                                     │
│       ↓                                                              │
│  ffmpeg (subprocess, in-memory pipe)                                 │
│  WebM/Opus → 16kHz mono WAV                                          │
│       ↓                                                              │
│  faster-whisper                                                      │
│  WAV bytes → transcript string + audio duration (seconds)            │
│       ↓                                                              │
│  Track A: Python analysis (instant)                                  │
│  filler count · WPM · vocab uniqueness · weak word detection         │
│       ↓                                                              │
│  Track B: Groq LLaMA 3.1 streaming                                   │
│  prompt contains all Track A hard numbers                            │
│       ↓ token stream                                                 │
│  Sentence boundary detection                                         │
│  accumulate tokens until [.!?]                                       │
│       ↓ complete sentence                                            │
│  Piper TTS — synthesize_stream_raw()                                 │
│  text → raw PCM → WAV bytes (in memory)                              │
│       ↓                                                              │
│  base64 encode → WebSocket → browser                                 │
│  (browser plays sentence 1 while sentence 2 is being synthesized)   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology | License | Why |
|-----------|-----------|---------|-----|
| API + WebSockets | FastAPI + Uvicorn | MIT | Async-native, WebSocket support built in |
| Audio conversion | ffmpeg (subprocess) | LGPL | Handles any browser audio format reliably |
| Speech-to-Text | faster-whisper | MIT | 4x faster than openai-whisper, identical accuracy, runs on CPU |
| Language Model | LLaMA 3.1 8B via Groq | Meta Llama License | Open-source model, Groq free tier for inference |
| Text-to-Speech | Piper TTS | MIT | Fast, high quality, fully offline, Python 3.13 compatible |
| Audio I/O | soundfile + numpy | BSD | WAV decoding for Whisper input |
| Frontend client | Vanilla JS (Web Audio API) | — | No dependencies, full control over audio pipeline |
| Frontend UI | React + Vite + Tailwind | MIT | |

**On Groq:** LLaMA 3.1 is an open-source model by Meta. For fully local deployment, swap the Groq call for an Ollama endpoint — it is a one-function change in `main.py`. Groq's free tier is used here to avoid GPU requirements during development.

---

## The Streaming Pipeline

This is the core engineering decision in the project. A naive pipeline would be:

```
wait for full LLM response → synthesize all of it → send audio → play
total wait: 5–8 seconds
```

VANI's pipeline:

```
LLM token 1 arrives → buffer
LLM token 2 arrives → buffer
sentence boundary detected (.) → immediately synthesize sentence → send audio chunk → browser plays
LLM continues generating → buffer next sentence
...
```

The browser receives and plays audio chunks as a FIFO queue. Chunk 1 is playing while chunk 2 is being synthesized on the server, while the LLM is still generating chunk 3. The user hears the first word of the response in roughly 1.2–2 seconds, regardless of how long the full response is.

### Sentence boundary detection

```python
import re

def split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]
```

The token buffer accumulates until `split_sentences` returns more than one element — meaning at least one complete sentence exists. All complete sentences are synthesized and sent immediately. The last (incomplete) element stays in the buffer and continues accumulating.

### Piper TTS — correct usage for Python 3.13

Piper's `synthesize()` method has compatibility issues on Python 3.13. The correct approach is `synthesize_stream_raw()` which yields raw PCM chunks that you manually wrap in a WAV container:

```python
def synthesize(text: str) -> bytes:
    raw_audio = b""
    for chunk in voice.synthesize_stream_raw(text):
        raw_audio += chunk
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(raw_audio)
    buf.seek(0)
    return buf.read()
```

Everything stays in memory. No temp files written to disk.

### ffmpeg audio conversion

Browser `MediaRecorder` outputs WebM/Opus. Whisper needs PCM WAV at 16kHz mono. ffmpeg handles this conversion via subprocess with stdin/stdout pipes — no disk I/O:

```python
def webm_to_wav(audio_bytes: bytes) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", "pipe:0",
         "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
        input=audio_bytes,
        capture_output=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode())
    return result.stdout
```

### Groq streaming in async context

The Groq Python SDK is synchronous. Calling it directly inside an `async def` WebSocket handler would block the event loop. The solution is a thread executor + asyncio queue pattern:

```python
executor = ThreadPoolExecutor(max_workers=4)

async def stream_groq_async(system, messages):
    loop = asyncio.get_event_loop()
    queue = asyncio.Queue()

    def run():
        stream = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "system", "content": system}] + messages,
            stream=True,
            max_tokens=180,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                asyncio.run_coroutine_threadsafe(queue.put(token), loop)
        asyncio.run_coroutine_threadsafe(queue.put(None), loop)  # sentinel

    executor.submit(run)
    while True:
        token = await queue.get()
        if token is None:
            break
        yield token
```

The Groq call runs in a thread pool. Tokens are passed back to the async context via a thread-safe queue. The WebSocket handler yields tokens without ever blocking the event loop.

---

## Dual-Track Analysis Engine

Every user turn is analyzed two ways before the LLM generates its response.

### Track A — Programmatic analysis

Runs directly on the Whisper transcript. Pure Python, no LLM, no latency.

```python
FILLER_WORDS = {
    "um", "uh", "uhh", "umm", "er", "ah",
    "like", "basically", "literally", "actually",
    "you know", "i mean", "kind of", "sort of",
}

WEAK_VOCAB = {
    "good", "bad", "very", "really", "stuff",
    "things", "got", "make", "used", "nice", "big",
}

def analyze(transcript: str, duration: float) -> dict:
    lower = transcript.lower()
    words = re.findall(r"\b\w+\b", lower)

    fillers = [f for f in FILLER_WORDS if f in lower]
    filler_count = sum(lower.count(f) for f in fillers)
    wpm = round((len(words) / duration) * 60, 1) if duration > 0 else 0
    unique_ratio = round(len(set(words)) / len(words), 2) if words else 0
    weak_found = [w for w in WEAK_VOCAB if w in lower]
    sentences = [s for s in re.split(r"[.!?]+", transcript) if len(s.split()) > 2]
    avg_sentence_len = round(
        sum(len(s.split()) for s in sentences) / len(sentences), 1
    ) if sentences else 0

    return {
        "filler_count": filler_count,
        "filler_words_found": list(set(fillers)),
        "wpm": wpm,
        "unique_word_ratio": unique_ratio,
        "weak_vocab_found": weak_found,
        "sentence_count": len(sentences),
        "avg_sentence_length": avg_sentence_len,
    }
```

### Track B — LLM semantic analysis

The Track A result is injected directly into the LLM system prompt as structured context:

```python
analysis_context = f"""
[Hard analysis of user's response:
- Filler words: {data['filler_count']} instances ({', '.join(data['filler_words_found']) or 'none'})
- Speaking pace: {data['wpm']} WPM (ideal range: 120–160)
- Vocabulary uniqueness: {int(data['unique_word_ratio'] * 100)}%
- Weak/overused words: {', '.join(data['weak_vocab_found']) or 'none'}
- Sentence count: {data['sentence_count']}, avg length: {data['avg_sentence_length']} words]

User said: {transcript}
"""
```

The LLM never guesses at metrics. When it says "you used 'like' four times", that number came from the Python counter. The LLM's job is only semantic: answer structure, coherence, naturalness, and generating one specific vocabulary upgrade suggestion per turn.

### Scoring

Four dimensions scored 0–100, averaged cumulatively across the session:

| Dimension | How it's calculated |
|-----------|-------------------|
| Confidence | 100 − (filler_count × 8) − WPM penalty (<90 or >180 WPM) |
| Vocabulary | unique_word_ratio × 100 − (weak_vocab_count × 5) |
| Clarity | Derived from sentence count and length variance |
| Structure | LLM-evaluated, returned as a score field in the response |

---

## Scenario & Coaching System

Six tracks, three difficulty levels each, multiple scenarios per level. VANI introduces each scenario, runs `MAX_TURNS_PER_SCENARIO` exchange turns, gives a brief summary, then advances automatically.

```
Tracks:  job_interview · small_talk · storytelling · presentation · debate · impromptu
Levels:  beginner → intermediate → advanced  (auto-escalates on completion)
Turns:   4 per scenario (configurable)
```

Session state is maintained per WebSocket connection:

```python
@dataclass
class SessionState:
    track: str
    level: str
    scenario_index: int
    turn_in_scenario: int
    history: list        # conversation history sent to Groq each turn
    cumulative_score: dict
    total_turns: int
```

Conversation history is reset between scenarios to keep context windows short and LLM responses focused. The cumulative score persists across scenarios.

---

## WebSocket Protocol

Single endpoint: `ws://localhost:8000/ws/coach`

### Client → Server

```jsonc
{ "type": "init", "track": "job_interview", "level": "beginner" }
{ "type": "audio", "data": "<base64 WAV>" }
{ "type": "text", "text": "Hello, I am ready." }   // text fallback for testing
{ "type": "interrupt" }                              // stop playback, ready for input
```

### Server → Client

```jsonc
{ "type": "scenario_intro", "track": "job_interview", "track_label": "Job Interviews",
  "level": "beginner", "scenario_index": 0, "prompt": "Tell me about yourself." }

{ "type": "transcript", "text": "I have been working in product for three years..." }

{ "type": "analysis",
  "filler_count": 2, "filler_words_found": ["like", "um"],
  "wpm": 134.2, "unique_word_ratio": 0.71,
  "weak_vocab_found": ["good", "very"],
  "sentence_count": 4, "avg_sentence_length": 12.3,
  "score": { "clarity": 78, "vocabulary": 65, "confidence": 82, "structure": 70 } }

{ "type": "text_chunk", "text": "That" }            // streaming token, render live
{ "type": "text_chunk", "text": " was" }

{ "type": "audio_chunk", "data": "<base64 WAV>", "sentence": "That was a solid start." }

{ "type": "done", "cumulative_score": { "clarity": 78, "vocabulary": 65,
  "confidence": 82, "structure": 70 }, "advance": false }

{ "type": "error", "message": "Could not understand audio. Please try again." }
```

---

## Project Structure

```
vani/
├── main.py                            # FastAPI backend — entire pipeline
├── requirements.txt
├── .env                               # GROQ_API_KEY, PIPER_MODEL_PATH
├── voices/
│   ├── en_US-lessac-medium.onnx      # Piper voice model (63MB)
│   └── en_US-lessac-medium.onnx.json
└── frontend/
    ├── src/
    │   ├── App.tsx
    │   ├── vani-client.js             # WebSocket + audio client (no framework deps)
    │   └── components/
    ├── package.json
    └── vite.config.ts
```

---

## Setup & Installation

### Prerequisites

- Python 3.11–3.13
- Node.js 18+
- ffmpeg installed system-wide
- Free Groq API key from [console.groq.com](https://console.groq.com)

**macOS:**
```bash
brew install ffmpeg espeak-ng
```

**Ubuntu/Debian:**
```bash
sudo apt install ffmpeg espeak-ng
```

### Backend

```bash
git clone https://github.com/yourusername/vani
cd vani

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Download Piper voice model
mkdir -p voices && cd voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
cd ..

# Configure
cp .env.example .env
# Add GROQ_API_KEY to .env

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Expected startup:
```
⏳ Loading Whisper (base.en)...
✅ Whisper ready
⏳ Loading Piper TTS...
✅ Piper TTS ready
INFO: Uvicorn running on http://0.0.0.0:8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

### Verify

```bash
curl http://localhost:8000/health
curl http://localhost:8000/tracks
```

When mic button is pressed and released, the backend terminal should show:
```
🎤 STT (0.42s): "what the user said"
🔊 TTS (0.21s): "first sentence..."
🔊 TTS (0.19s): "second sentence..."
```

If the STT line never appears, the WebSocket handshake failed — check the browser Network tab for `101 Switching Protocols`.

---

## Configuration

Tunable parameters at the top of `main.py`:

```python
GROQ_MODEL             = "llama-3.1-8b-instant"  # or llama-3.3-70b-versatile
WHISPER_SIZE           = "base.en"   # tiny.en | base.en | small.en
WHISPER_DEVICE         = "cpu"       # "cuda" if GPU available
WHISPER_COMPUTE        = "int8"      # int8 (CPU) | float16 (GPU)
PIPER_MODEL_PATH       = "voices/en_US-lessac-medium.onnx"
MAX_TURNS_PER_SCENARIO = 4
```

### Switching to fully local (Ollama, no Groq)

Replace `stream_groq_async` with:

```python
OLLAMA_URL = "http://localhost:11434/api/chat"

async def stream_groq_async(system, messages):
    payload = {
        "model": "llama3.1:8b",
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", OLLAMA_URL, json=payload) as r:
            async for line in r.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break
```

Run `ollama pull llama3.1:8b` first. No other changes needed.

### Whisper model sizes

| Model | Size | CPU latency (10s audio) | Accuracy |
|-------|------|------------------------|----------|
| `tiny.en` | 75MB | ~0.2s | Good |
| `base.en` | 145MB | ~0.4s | Better — default |
| `small.en` | 484MB | ~1.1s | Great |
| `medium.en` | 1.5GB | ~3s | Best — GPU recommended |

---

## Frontend Integration

`vani-client.js` is a framework-agnostic JS class. Import it anywhere:

```javascript
import VANIClient from './vani-client.js';

const client = new VANIClient({
  wsUrl: "ws://localhost:8000/ws/coach",
  onEvent: (event) => {
    switch (event.type) {
      case "connected":      // WebSocket open
      case "scenario_intro": // event.track_label, event.level, event.prompt
      case "transcript":     // event.text — what user said
      case "analysis":       // event.filler_count, event.wpm, event.score
      case "text_chunk":     // event.text — stream to UI
      case "speaking":       // event.sentence — currently playing
      case "playback_done":  // bot finished speaking
      case "done":           // event.cumulative_score, event.advance
      case "error":          // event.message
    }
  }
});

await client.connect();
client.init({ track: "job_interview", level: "beginner" });

// Hold to record, release to send
micButton.addEventListener("mousedown", () => client.startRecording());
micButton.addEventListener("mouseup",   () => client.stopRecording());

// Interrupt bot mid-sentence
client.interrupt();
```

The client handles all browser audio complexity: mic permissions, WebM → WAV conversion via `OfflineAudioContext`, base64 encoding, WebSocket transport, incoming chunk decoding, and the FIFO playback queue. The UI layer only needs to react to events.

---

## Design Decisions & Tradeoffs

**Why faster-whisper over openai-whisper?**
faster-whisper uses CTranslate2 — same model weights, 4x faster inference, significantly lower memory. `base.en` with int8 quantization runs in ~0.4s on a modern CPU. The `.en` suffix models outperform multilingual variants on English input.

**Why Piper over Coqui TTS or pyttsx3?**
Coqui TTS has been abandoned. pyttsx3 uses system TTS engines which sound robotic and behave inconsistently across operating systems. Piper produces near-commercial quality, runs fully offline, and is actively maintained with Python 3.13 support. `synthesize_stream_raw()` is used instead of the higher-level API to avoid a known incompatibility with Python 3.13's C API changes.

**Why not stream audio directly from the browser to Whisper?**
Whisper is an encoder-decoder model that relies on full audio context for accurate transcription. Real-time streaming on partial audio produces significantly worse transcripts — the quality penalty is not worth the marginal latency gain for a coaching use case where transcript accuracy directly determines feedback quality.

**Why sentence-level TTS rather than word-level?**
Word-level synthesis produces unnatural prosody — Piper needs sentence context to generate correct intonation. Sentence-level is the minimum granularity for natural-sounding output, and combined with sentence streaming it still delivers the first audio within ~0.2s of a sentence boundary appearing in the token stream.

**Why reset history between scenarios?**
LLaMA 3.1 8B degrades with long contexts on CPU — responses slow down and the model loses focus on the current scenario. Resetting per scenario keeps prompts short and inference fast. The cumulative score object carries session continuity from the user's perspective without needing long context.

**Why a thread executor for Groq rather than an async SDK?**
The official Groq Python SDK is synchronous. Wrapping it in `asyncio.run_coroutine_threadsafe` with a thread pool is the correct pattern for integrating sync streaming SDKs into an async FastAPI handler without blocking the event loop. An async Groq SDK exists in beta but introduces additional dependency complexity.

---

## Requirements

```
fastapi==0.115.5
uvicorn[standard]==0.32.1
faster-whisper==1.1.0
groq==0.11.0
piper-tts
soundfile==0.12.1
numpy==1.26.4
httpx==0.28.1
python-dotenv==1.0.1
```

System dependencies: `ffmpeg`, `espeak-ng`
