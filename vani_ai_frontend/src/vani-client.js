/**
 * VANI Client — Frontend WebSocket Driver
 * =========================================
 * Handles all browser-side audio work:
 *   - Mic capture → WebM → WAV conversion → base64 → WebSocket
 *   - Incoming audio chunks → seamless queue playback via Web Audio API
 *   - Barge-in: user can interrupt bot mid-sentence
 *   - Event emitter pattern — just listen to onEvent in your React/Vue/vanilla app
 *
 * Usage:
 *   const client = new VANIClient({ onEvent: (e) => console.log(e) });
 *   await client.connect();
 *   await client.init({ track: "job_interview", level: "beginner" });
 *   // user presses mic button:
 *   await client.startRecording();
 *   client.stopRecording();   // fires off the audio automatically
 */

class VANIClient {
  /**
   * @param {Object} opts
   * @param {string}   opts.wsUrl    - WebSocket server URL
   * @param {Function} opts.onEvent  - callback(event) for all server/client events
   */
  constructor({ wsUrl = "ws://localhost:8000/ws/coach", onEvent = () => { } } = {}) {
    this.wsUrl = wsUrl;
    this.onEvent = onEvent;

    this.ws = null;
    this.mediaRecorder = null;
    this.isRecording = false;

    // Web Audio
    this.audioCtx = null;  // created lazily (requires user gesture on some browsers)
    this.audioQueue = [];    // Array<ArrayBuffer> waiting to play
    this.isPlaying = false;
    this.currentSource = null;  // currently playing AudioBufferSource node
    this.sessionEnding = false; // Flag to track if session is ending

    // Session metadata (mirrored from server for convenience)
    this.track = null;
    this.level = null;
    this.cumulativeScore = { clarity: 0, vocabulary: 0, confidence: 0, structure: 0 };
  }

  // ── Connection ─────────────────────────────────────────────────────────────

  connect() {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(this.wsUrl);

      this.ws.onopen = () => {
        console.log("🔌 VANI WebSocket connected to:", this.wsUrl);
        this._emit({ type: "connected" });
        resolve();
      };

      this.ws.onerror = (e) => {
        this._emit({ type: "error", message: "WebSocket connection failed" });
        reject(e);
      };

      this.ws.onclose = () => this._emit({ type: "disconnected" });

      this.ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          console.log("📥 VANI received:", msg.type, msg.type === "audio_chunk" ? "(audio data)" : msg);
          this._handleMessage(msg);
        } catch (e) {
          console.error("VANI: bad message", e);
        }
      };
    });
  }

  disconnect() {
    this.ws?.close();
    this.stopAllAudio();
  }

  // ── Session init ───────────────────────────────────────────────────────────

  /**
   * Send init message to server. Must be called right after connect().
   * @param {Object} opts
   * @param {string} opts.track  - e.g. "job_interview"
   * @param {string} opts.level  - "beginner" | "intermediate" | "advanced"
   */
  init({ track = "job_interview", level = "beginner" } = {}) {
    this.track = track;
    this.level = level;
    this._send({ type: "init", track, level });
  }

  // ── Recording ──────────────────────────────────────────────────────────────

  async startRecording() {
    if (this.isRecording) return;

    // Interrupt bot if currently speaking
    this.interrupt();

    // Ensure AudioContext exists (needs user gesture)
    this._ensureAudioContext();

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const chunks = [];
    // Prefer opus for quality; fall back to whatever is supported
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";

    this.mediaRecorder = new MediaRecorder(stream, { mimeType });
    this.mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };

    this.mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      this.isRecording = false;
      this._emit({ type: "recording_stopped" });
      this._emit({ type: "processing" });

      try {
        const blob = new Blob(chunks, { type: mimeType });
        const wavBlob = await this._toWav(blob);
        const b64 = await this._blobToBase64(wavBlob);
        this._send({ type: "audio", data: b64 });
      } catch (err) {
        this._emit({ type: "error", message: "Audio processing failed: " + err.message });
      }
    };

    this.mediaRecorder.start(100); // collect in 100ms chunks
    this.isRecording = true;
    this._emit({ type: "recording_started" });
  }

  stopRecording() {
    if (this.mediaRecorder && this.isRecording) {
      this.mediaRecorder.stop();
    }
  }

  /** Send a text message instead of audio (useful for testing without mic). */
  sendText(text) {
    this._send({ type: "text", text });
    this._emit({ type: "processing" });
  }

  // ── Barge-in / Interrupt ───────────────────────────────────────────────────

  interrupt() {
    this.stopAllAudio();
    this._send({ type: "interrupt" });
  }

  stopAllAudio() {
    if (this.currentSource) {
      try { this.currentSource.stop(); } catch { }
      this.currentSource = null;
    }
    this.audioQueue = [];
    this.isPlaying = false;
  }

  // ── Message dispatch ───────────────────────────────────────────────────────

  _handleMessage(msg) {
    switch (msg.type) {

      case "scenario_intro":
        this.track = msg.track;
        this.level = msg.level;
        this._emit(msg);
        break;

      case "transcript":
        this._emit(msg);
        break;

      case "analysis":
        this._emit(msg);
        break;

      case "text_chunk":
        this._emit(msg);
        break;

      case "audio_chunk":
        this._enqueueAudio(msg.data, msg.sentence);
        break;

      case "done":
        if (msg.cumulative_score) this.cumulativeScore = msg.cumulative_score;
        this.sessionEnding = true; // Set flag to show summary after audio finishes
        this._emit(msg);
        break;

      case "interrupted":
        this.stopAllAudio();
        this._emit(msg);
        break;

      case "error":
        this._emit(msg);
        break;

      default:
        this._emit(msg);
    }
  }

  // ── Audio playback queue ───────────────────────────────────────────────────

  _enqueueAudio(base64wav, sentence) {
    this._ensureAudioContext();
    const arrayBuffer = this._base64ToArrayBuffer(base64wav);
    this.audioQueue.push({ arrayBuffer, sentence });
    if (!this.isPlaying) this._playNext();
  }

  async _playNext() {
    if (this.audioQueue.length === 0) {
      this.isPlaying = false;
      this._emit({ type: "playback_done" });
      
      // Check if session is ending and this was the final message
      if (this.sessionEnding) {
        this._emit({ type: "session_ending" });
        this.sessionEnding = false;
      }
      return;
    }

    this.isPlaying = true;
    const { arrayBuffer, sentence } = this.audioQueue.shift();

    try {
      console.log("🎵 Playing audio, size:", arrayBuffer.byteLength);
      const audioBuffer = await this.audioCtx.decodeAudioData(arrayBuffer.slice(0));
      const source = this.audioCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.audioCtx.destination);
      this.currentSource = source;

      source.onended = () => {
        console.log("🎵 Audio finished playing");
        this.currentSource = null;
        this._playNext();
      };

      source.start();
      this._emit({ type: "speaking", sentence });
    } catch (e) {
      console.error("VANI: audio decode error", e);
      console.log("Audio buffer size:", arrayBuffer.byteLength);
      console.log("Audio context sampleRate:", this.audioCtx.sampleRate);
      this._playNext(); // skip bad chunk, continue queue
    }
  }

  // ── Audio conversion (WebM/Opus → 16kHz mono WAV) ─────────────────────────

  async _toWav(blob) {
    this._ensureAudioContext();
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await this.audioCtx.decodeAudioData(arrayBuffer);

    // Resample to 16kHz mono via OfflineAudioContext
    const targetSampleRate = 16000;
    const offlineCtx = new OfflineAudioContext(
      1,
      Math.ceil(decoded.length * targetSampleRate / decoded.sampleRate),
      targetSampleRate,
    );
    const src = offlineCtx.createBufferSource();
    src.buffer = decoded;
    src.connect(offlineCtx.destination);
    src.start();
    const rendered = await offlineCtx.startRendering();
    const pcm = rendered.getChannelData(0);

    return new Blob([this._pcmToWav(pcm, targetSampleRate)], { type: "audio/wav" });
  }

  _pcmToWav(pcmFloat32, sampleRate) {
    const numSamples = pcmFloat32.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    const write = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };

    write(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    write(8, "WAVE");
    write(12, "fmt ");
    view.setUint32(16, 16, true);         // PCM
    view.setUint16(20, 1, true);          // format
    view.setUint16(22, 1, true);          // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, numSamples * 2, true);

    const samples = new Int16Array(buffer, 44);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = Math.max(-32768, Math.min(32767, Math.round(pcmFloat32[i] * 32768)));
    }

    return buffer;
  }

  // ── Helpers ────────────────────────────────────────────────────────────────

  _ensureAudioContext() {
    if (!this.audioCtx) {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
    }
    // Resume if suspended (browser autoplay policy)
    if (this.audioCtx.state === "suspended") {
      this.audioCtx.resume();
    }
  }

  _send(obj) {
    console.log("🔍 Checking WebSocket state:");
    console.log("🔍 ws exists:", !!this.ws);
    console.log("🔍 readyState:", this.ws?.readyState);
    console.log("🔍 WebSocket.OPEN constant:", WebSocket.OPEN);

    if (this.ws?.readyState === WebSocket.OPEN) {
      console.log("📤 VANI sending:", obj.type, obj.type === "audio" ? "(audio data)" : obj);
      try {
        this.ws.send(JSON.stringify(obj));
        console.log("✅ Message sent to WebSocket successfully");
      } catch (error) {
        console.error("❌ Error sending to WebSocket:", error);
      }
    } else {
      console.error("❌ WebSocket not ready, cannot send:", obj);
      console.error("❌ Current readyState:", this.ws?.readyState);
    }
  }

  _emit(event) {
    try { this.onEvent(event); } catch (e) { console.error("VANI onEvent error:", e); }
  }

  _base64ToArrayBuffer(b64) {
    const binary = atob(b64);
    const buf = new ArrayBuffer(binary.length);
    const view = new Uint8Array(buf);
    for (let i = 0; i < binary.length; i++) view[i] = binary.charCodeAt(i);
    return buf;
  }

  async _blobToBase64(blob) {
    return new Promise((res, rej) => {
      const reader = new FileReader();
      reader.onload = () => res(reader.result.split(",")[1]);
      reader.onerror = rej;
      reader.readAsDataURL(blob);
    });
  }
}

export default VANIClient;
