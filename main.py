import asyncio
import base64
import io
import json
import os
import random
import re
import subprocess
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import AsyncGenerator, Dict, List, Optional

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from piper.voice import PiperVoice

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
PIPER_MODEL_PATH = "voices/en_US-lessac-medium.onnx"
WHISPER_SIZE = "base.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE = "int8"
MAX_TURNS_PER_SCENARIO = 10

FILLER_WORDS = {
    "um", "uh", "uhh", "umm", "er", "err", "ah", "ahh",
    "like", "basically", "literally", "actually", "honestly",
    "you know", "i mean", "kind of", "sort of", "right",
    "okay so", "so yeah", "and stuff", "whatever",
    "i guess", "i think", "maybe", "probably", "obviously",
    "for sure", "definitely", "totally", "literally", "actually",
    "you know what i mean", "at the end of the day", "to be honest",
}

WEAK_WORDS = {
    "good", "bad", "very", "really", "stuff", "things", "got", "make", "used",
    "nice", "cool", "awesome", "great", "fine", "okay", "alright",
}

@dataclass
class TurnScore:
    clarity: int = 0
    vocabulary: int = 0
    confidence: int = 0
    structure: int = 0

@dataclass
class Session:
    track: str = ""
    level: str = ""
    used_scenarios_key: str = ""  # Track which track/level combination we're using
    used_scenarios: list = field(default_factory=list)
    current_scenario: str = ""
    turn_in_scenario: int = 0
    history: list = field(default_factory=list)
    cumulative_score: TurnScore = field(default_factory=TurnScore)
    total_turns: int = 0
    scenario_introduced: bool = False

SCENARIOS = {
    "job_interview": {
        "label": "Job Interviews",
        "levels": {
            "beginner": [
                "Tell me about yourself and your experience.",
                "What makes you interested in this role?",
                "Describe a challenging project you worked on.",
                "What are your greatest strengths?",
                "Why do you want to work here?",
                "Tell me about your educational background.",
            ],
            "intermediate": [
                "How do you handle pressure and deadlines?",
                "Tell me about a time you disagreed with your manager.",
                "What's your greatest professional weakness?",
                "Describe a time you failed at something.",
                "How do you prioritize your work?",
                "What motivates you in your career?",
            ],
            "advanced": [
                "Where do you see yourself in 5 years?",
                "How would you improve our team's performance?",
                "Describe your leadership style.",
                "What's your biggest professional achievement?",
                "How do you handle difficult team members?",
                "What innovations would you bring to this role?",
            ],
        },
    },
    "smalltalk": {
        "label": "Small Talk",
        "levels": {
            "beginner": [
                "How was your weekend?",
                "What do you like to do for fun?",
                "Have you seen any good movies lately?",
                "What kind of music do you enjoy?",
                "Do you have any pets?",
                "What's your favorite food?",
            ],
            "intermediate": [
                "What are your thoughts on current events?",
                "Tell me about your hobbies.",
                "What's the most interesting place you've visited?",
                "What books have you read recently?",
                "How do you stay healthy and active?",
                "What's your favorite way to relax?",
            ],
            "advanced": [
                "What's your opinion on work-life balance?",
                "Discuss a topic you're passionate about.",
                "What advice would you give your younger self?",
                "What social issues matter most to you?",
                "How has technology changed your life?",
                "What does success mean to you?",
            ],
        },
    },
    "storytelling": {
        "label": "Storytelling",
        "levels": {
            "beginner": [
                "Tell me about a memorable moment from your childhood.",
                "Describe a time you learned something new.",
                "Share a funny story that happened to you.",
                "Tell me about your favorite holiday memory.",
                "Describe a time you helped someone.",
                "Share a story about your first job.",
            ],
            "intermediate": [
                "Tell a story about overcoming a challenge.",
                "Describe a person who influenced you.",
                "Share an experience that changed your perspective.",
                "Tell a story about a difficult decision.",
                "Describe a time you surprised yourself.",
                "Share a story about teamwork.",
            ],
            "advanced": [
                "Tell a complex story with multiple characters.",
                "Create a story with an unexpected twist.",
                "Share a story that demonstrates your values.",
                "Tell a story about cultural differences.",
                "Create a story with a moral lesson.",
                "Share a story about personal growth.",
            ],
        },
    },
    "presentations": {
        "label": "Presentations",
        "levels": {
            "beginner": [
                "Introduce yourself to a new team.",
                "Explain a simple concept to beginners.",
                "Describe your daily routine.",
                "Present your favorite hobby.",
                "Explain how to make a sandwich.",
                "Describe your hometown.",
            ],
            "intermediate": [
                "Pitch a new idea to your boss.",
                "Explain a complex topic simply.",
                "Present project results to stakeholders.",
                "Describe a problem and its solution.",
                "Explain a process you've improved.",
                "Present feedback to a colleague.",
            ],
            "advanced": [
                "Deliver a motivational speech.",
                "Present to executive leadership.",
                "Handle difficult questions in a presentation.",
                "Present controversial ideas diplomatically.",
                "Deliver a keynote address.",
                "Present a business case for investment.",
            ],
        },
    },
    "negotiations": {
        "label": "Negotiations",
        "levels": {
            "beginner": [
                "Negotiate a better price for something.",
                "Discuss homework extension with teacher.",
                "Plan weekend activities with friends.",
                "Choose a restaurant with family.",
                "Divide chores with roommates.",
                "Negotiate bedtime with kids.",
            ],
            "intermediate": [
                "Negotiate a project deadline.",
                "Discuss salary expectations.",
                "Resolve conflict with coworker.",
                "Negotiate project resources.",
                "Discuss work responsibilities.",
                "Handle customer complaints.",
            ],
            "advanced": [
                "Negotiate a business partnership.",
                "Handle union negotiations.",
                "Discuss merger terms.",
                "Negotiate international contracts.",
                "Handle high-stakes deals.",
                "Resolve legal disputes.",
            ],
        },
    },
    "networking": {
        "label": "Networking",
        "levels": {
            "beginner": [
                "Introduce yourself at a party.",
                "Start conversation with stranger.",
                "Talk to someone at coffee shop.",
                "Join a new club or group.",
                "Approach someone at conference.",
                "Make small talk in elevator.",
            ],
            "intermediate": [
                "Build professional relationships.",
                "Follow up after meeting someone.",
                "Ask for career advice.",
                "Connect with industry professionals.",
                "Maintain professional network.",
                "Request informational interviews.",
            ],
            "advanced": [
                "Network with senior executives.",
                "Build strategic partnerships.",
                "Leverage network for opportunities.",
                "Mentor others in your field.",
                "Expand network internationally.",
                "Create networking opportunities.",
            ],
        },
    },
    "debate": {
        "label": "Debate",
        "levels": {
            "beginner": [
                "Should homework be banned in schools?",
                "Is social media more harmful than helpful?",
                "Should students wear uniforms?",
                "Is fast food good or bad for society?",
                "Should zoos be banned?",
                "Is online learning better than classroom?",
            ],
            "intermediate": [
                "Should college education be free for everyone?",
                "Is artificial intelligence a threat to humanity?",
                "Should voting be mandatory for all citizens?",
                "Is nuclear energy the solution to climate change?",
                "Should social media platforms regulate content?",
                "Is remote work the future of employment?",
            ],
            "advanced": [
                "Should universal basic income be implemented globally?",
                "Is democracy the best form of government?",
                "Should genetic engineering be allowed in humans?",
                "Is capitalism sustainable for the future?",
                "Should countries open borders completely?",
                "Is privacy more important than security?",
            ],
        },
    },
    "impromptu": {
        "label": "Impromptu Speaking",
        "levels": {
            "beginner": [
                "Describe your perfect day.",
                "Explain your favorite hobby.",
                "Tell us about your best friend.",
                "What would you do with a million dollars?",
                "Describe your dream vacation.",
                "What superpower would you choose?",
            ],
            "intermediate": [
                "Explain a complex topic simply.",
                "Defend an unpopular opinion.",
                "Describe a solution to a common problem.",
                "What would you change about the world?",
                "Explain your personal philosophy.",
                "Describe your biggest achievement.",
            ],
            "advanced": [
                "Create a compelling story on the spot.",
                "Argue both sides of a controversial issue.",
                "Explain quantum physics to a child.",
                "Describe your vision for the future.",
                "Create a metaphor for life.",
                "Improvises a motivational speech.",
            ],
        },
    },
}

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="VANI Communication Coach API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

print("⏳ Loading Whisper...")
stt_model = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
print("✅ Whisper ready")

print("⏳ Loading Piper TTS...")
tts_voice = PiperVoice.load(PIPER_MODEL_PATH)
print("✅ Piper TTS ready")

# ── Audio conversion ───────────────────────────────────────────────────────────

def webm_to_wav(audio_bytes: bytes) -> bytes:
    """Convert any audio format (webm, opus, mp4) →16kHz mono WAV using ffmpeg."""
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", "pipe:0",
         "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
        input=audio_bytes,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg error: {result.stderr.decode()}")
    return result.stdout

# ── Analysis ───────────────────────────────────────────────────────────

def analyze_transcript(transcript: str, duration_seconds: float) -> dict:
    """Fast, deterministic analysis of the transcript. No LLM needed."""
    lower = transcript.lower()
    words = re.findall(r"\b\w+\b", lower)
    word_count = len(words)
    
    # Count filler words
    filler_count = sum(1 for word in words if word in FILLER_WORDS)
    filler_words_found = [word for word in words if word in FILLER_WORDS][:5]
    
    # Calculate WPM
    wpm = (word_count / duration_seconds) * 60 if duration_seconds > 0 else 0
    
    # Calculate unique word ratio
    unique_words = len(set(words))
    unique_word_ratio = unique_words / word_count if word_count > 0 else 0
    
    # Find weak words
    weak_words = [word for word in words if word in WEAK_WORDS][:5]
    
    # Generate scores (simplified scoring)
    clarity_score = max(0, 100 - (filler_count * 5))
    vocabulary_score = min(100, int(unique_word_ratio * 100))
    confidence_score = min(100, max(0, 80 - (len(weak_words) * 3)))
    structure_score = min(100, max(0, 90 - (max(0, duration_seconds - 30) * 2)))
    
    return {
        "filler_count": filler_count,
        "filler_words_found": filler_words_found,
        "wpm": wpm,
        "unique_word_ratio": unique_word_ratio,
        "weak_vocab": weak_words,
        "score": {
            "clarity": clarity_score,
            "vocabulary": vocabulary_score,
            "confidence": confidence_score,
            "structure": structure_score,
        }
    }

# ── Groq LLM ───────────────────────────────────────────────────────────────

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
executor = ThreadPoolExecutor(max_workers=4)

async def stream_groq(system: str, messages: list) -> AsyncGenerator[str, None]:
    """Stream Groq response using httpx directly to avoid library conflicts."""
    loop = asyncio.get_event_loop()
    queue = asyncio.Queue()

    def run():
        try:
            print(f"🔑 Using API key: {GROQ_API_KEY[:20]}...")
            response = httpx.post(
                GROQ_URL,
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "system", "content": system}] + messages,
                    "stream": True,
                    "max_tokens": 180,
                    "temperature": 0.7,
                },
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                timeout=60,
            )
            
            print(f"🤖 Groq response status: {response.status_code}")
            if response.status_code != 200:
                print(f"❌ Groq error response: {response.text}")
                return
            
            for line in response.iter_lines():
                if line.startswith("data: ") and "[DONE]" not in line:
                    try:
                        token = json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                        if token:
                            asyncio.run_coroutine_threadsafe(queue.put(token), loop)
                    except Exception as e:
                        print(f"⚠️ Token parsing error: {e}")
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)  # sentinel
        except Exception as e:
            print(f"❌ Groq API error: {e}")
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    executor.submit(run)

    while True:
        token = await queue.get()
        if token is None:
            break
        yield token

# ── TTS ───────────────────────────────────────────────────────────────────────

def synthesize(text: str) -> bytes:
    """Convert text → WAV bytes via Piper TTS."""
    text = text.strip()
    if not text:
        return b""
    
    # Use synthesize which returns AudioChunk objects
    raw_audio = b""
    for chunk in tts_voice.synthesize(text):
        raw_audio += chunk.audio_int16_bytes
    
    if not raw_audio:
        return b""
    
    # Convert to WAV format
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(raw_audio)
    buf.seek(0)
    return buf.read()

def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]

# ── STT ───────────────────────────────────────────────────────────────────────

def transcribe(wav_bytes: bytes) -> tuple[str, float]:
    """Returns (transcript, duration_seconds)."""
    buf = io.BytesIO(wav_bytes)
    audio, sr = sf.read(buf, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = len(audio) / sr
    segments, _ = stt_model.transcribe(audio, language="en", vad_filter=True, beam_size=3)
    transcript = " ".join(s.text.strip() for s in segments)
    return transcript.strip(), duration

def get_random_scenario(session: Session) -> Optional[str]:
    """Get a random scenario that hasn't been used yet."""
    # Create key for current track/level combination
    current_key = f"{session.track}_{session.level}"
    
    # Reset if track/level changed
    if session.used_scenarios_key != current_key:
        session.used_scenarios = []
        session.used_scenarios_key = current_key
    
    scenarios = SCENARIOS.get(session.track, {}).get("levels", {}).get(session.level, [])
    available_scenarios = [s for s in scenarios if s not in session.used_scenarios]
    
    if not available_scenarios:
        # Reset used scenarios if all have been used
        session.used_scenarios = []
        available_scenarios = scenarios
    
    if available_scenarios:
        scenario = random.choice(available_scenarios)
        session.used_scenarios.append(scenario)
        return scenario
    return None

# ── Session Management ──────────────────────────────────────────────────────────

def create_new_session() -> Session:
    """Create a fresh session with no history."""
    return Session()

# ── WebSocket Handler ───────────────────────────────────────────────────────────

@app.websocket("/ws/coach")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🔌 Client connected")
    
    # Create fresh session for each connection
    session = create_new_session()
    loop = asyncio.get_event_loop()
    
    try:
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            
            async def send(obj):
                await websocket.send_text(json.dumps(obj))
            
            # Handle init message
            if data["type"] == "init":
                session.track = data["track"]
                session.level = data["level"]
                
                print(f"📝 Received init: track={session.track}, level={session.level}")
                
                # Get random scenario
                scenario_text = get_random_scenario(session)
                if scenario_text:
                    session.current_scenario = scenario_text
                    session.scenario_introduced = True
                    print(f"📤 Sending scenario_intro: {scenario_text[:50]}...")
                    print(f"🔢 Used scenarios count: {len(session.used_scenarios)}/{len(SCENARIOS.get(session.track, {}).get('levels', {}).get(session.level, []))}")
                    await send({
                        "type": "scenario_intro",
                        "track": session.track,
                        "level": session.level,
                        "scenario": scenario_text
                    })
                    
                    # Send AI greeting immediately
                    greeting = f"Hello! I'm VANI, your AI communication coach. {scenario_text} I'm ready when you are."
                    print(f"🔊 TTS greeting: {greeting[:50]}...")
                    wav_bytes = synthesize(greeting)
                    if wav_bytes:
                        b64_audio = base64.b64encode(wav_bytes).decode()
                        await send({
                            "type": "audio_chunk",
                            "data": b64_audio,
                            "sentence": greeting
                        })
                else:
                    print(f"❌ No scenarios found for track={session.track}, level={session.level}")
            
            # Get transcript
            transcript = ""
            audio_duration = 0.0
            
            if data["type"] == "audio":
                audio_bytes = base64.b64decode(data["data"])
                try:
                    audio_bytes = webm_to_wav(audio_bytes)
                except RuntimeError as e:
                    print(f"⚠️ ffmpeg conversion failed: {e}, using original audio")
                t0 = time.time()
                transcript, audio_duration = await loop.run_in_executor(None, transcribe, audio_bytes)
                print(f"🎤 STT {time.time()-t0:.2f}s: {transcript!r}")
                
                if not transcript:
                    await send({"type": "error", "message": "Could not understand. Please try again."})
                    continue
                await send({"type": "transcript", "text": transcript})
            
            elif data["type"] == "text":
                transcript = data.get("text", "").strip()
            
            # Process transcript and generate response
            if transcript:
                # Analyze transcript
                analysis = analyze_transcript(transcript, audio_duration)
                
                # Add to history
                session.history.append({"role": "user", "content": transcript})
                
                # Build system prompt with analysis context
                analysis_context = f"""
[Analysis of user's last response:
- Filler words: {analysis['filler_count']} ({', '.join(analysis['filler_words_found']) or 'none'})
- Speaking pace: {analysis['wpm']} WPM (ideal: 120-160)
- Vocabulary uniqueness: {int(analysis['unique_word_ratio'] * 100)}%
- Weak words used: {', '.join(analysis['weak_vocab']) or 'none'}

User said: {transcript}
"""
                
                # Add to history
                session.history.append({"role": "system", "content": analysis_context})
                
                # Generate coaching response
                full_response = ""
                sentence_buffer = ""
                
                # Create a simple flag to handle end_session during TTS
                session_ending = False
                
                async for token in stream_groq(f"""You are VANI, a professional spoken English communication coach.
You are in a voice conversation — keep all responses under 80 words.
Never use bullet points, markdown, or emojis.
After each user response, continue the coaching scenario naturally and weave in exactly one specific coaching tip based on the analysis data you are given.
Use the exact numbers provided — say "you used 'like' three times" not "try to avoid fillers".
Be warm, direct, and encouraging. Sound human.
Pass the analysis data into the user message like this:
{analysis_context}

Current scenario: {session.current_scenario}
Turn {session.turn_in_scenario + 1} of {MAX_TURNS_PER_SCENARIO} in this scenario.
""", session.history):
                    sentence_buffer += token
                    full_response += token
                    
                    # Check for end_session interrupt during TTS streaming (non-blocking)
                    try:
                        # Try to get a message without blocking (0.001s timeout)
                        msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.001)
                        data = json.loads(msg)
                        print(f"📨 Received message during TTS: {data.get('type', 'unknown')}")
                        
                        if data.get("type") == "end_session":
                            print("📝 User requested to end session (during AI speaking)")
                            session_ending = True
                            break  # Exit streaming loop
                    except asyncio.TimeoutError:
                        # No message available, continue streaming
                        pass
                    
                    # Check for sentence boundaries
                    if re.search(r'[.!?]\s*$', sentence_buffer):
                        sentence = sentence_buffer.strip()
                        if sentence:
                            # TTS for complete sentence
                            audio_bytes = synthesize(sentence)
                            audio_b64 = base64.b64encode(audio_bytes).decode()
                            await send({
                                "type": "audio_chunk",
                                "data": audio_b64,
                                "sentence": sentence
                            })
                            sentence_buffer = ""
                
                # Handle end_session if triggered during TTS
                if session_ending:
                    # Immediately stop any current AI speech
                    await send({"type": "interrupted"})
                    
                    # Send thank you message immediately (text, not TTS)
                    thank_you_message = "Thank you for practicing with VANI today! Keep practicing to improve your communication skills."
                    await send({
                        "type": "text_chunk",
                        "text": thank_you_message
                    })
                    
                    # Send done event immediately
                    await send({
                        "type": "done",
                        "cumulative_score": session.cumulative_score.__dict__
                    })
                    continue
                
                # Cancel monitoring task if still running
                if not monitor_task.done():
                    monitor_task.cancel()
                    try:
                        await monitor_task
                    except asyncio.CancelledError:
                        pass
                
                # Send remaining text if any
                if sentence_buffer.strip():
                    audio_bytes = synthesize(sentence_buffer.strip())
                    audio_b64 = base64.b64encode(audio_bytes).decode()
                    await send({
                        "type": "audio_chunk",
                        "data": audio_b64,
                        "sentence": sentence_buffer.strip()
                    })
                    await send({"type": "text_chunk", "text": sentence_buffer.strip()})
                
                # Signal playback complete to reset frontend state
                await send({"type": "playback_complete"})
                
                # Send analysis
                await send({
                    "type": "analysis",
                    "filler_count": analysis["filler_count"],
                    "wpm": analysis["wpm"],
                    "unique_word_ratio": analysis["unique_word_ratio"],
                    "weak_vocab": analysis["weak_vocab"],
                    "score": analysis["score"]
                })
                
                # Update session
                session.turn_in_scenario += 1
                session.total_turns += 1
                
                # Update cumulative scores (simple average)
                for key in session.cumulative_score.__dict__:
                    current = getattr(session.cumulative_score, key)
                    new = analysis["score"][key]
                    setattr(session.cumulative_score, key, int((current + new) / 2))
                
                # Check if scenario is complete
                if session.turn_in_scenario >= MAX_TURNS_PER_SCENARIO:
                    # Generate session completion message
                    completion_message = f"""Great job! You've completed {MAX_TURNS_PER_SCENARIO} turns in this scenario. 

Thank you for practicing with VANI today! Keep up the great work."""
                    
                    print(f"🔊 TTS completion message: {completion_message[:50]}...")
                    wav_bytes = synthesize(completion_message)
                    if wav_bytes:
                        b64_audio = base64.b64encode(wav_bytes).decode()
                        await send({
                            "type": "audio_chunk",
                            "data": b64_audio,
                            "sentence": completion_message
                        })
                    
                    # Send done event after completion message
                    await send({
                        "type": "done",
                        "cumulative_score": session.cumulative_score.__dict__
                    })
                    session.turn_in_scenario = 0
                
    except WebSocketDisconnect:
        print("🔌 Client disconnected")
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        await websocket.close()

# ── HTTP Endpoints ───────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "whisper_model": WHISPER_SIZE,
        "llm_model": "llama-3.1-8b-instant",
        "tts_voice": "en_US-lessac-medium",
        "tracks": list(SCENARIOS.keys()),
    }

@app.get("/tracks")
async def get_tracks():
    return {
        k: {
            "label": v["label"],
            "levels": list(v["levels"].keys()),
            "scenario_counts": {lvl: len(prompts) for lvl, prompts in v["levels"].items()},
        }
        for k, v in SCENARIOS.items()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
