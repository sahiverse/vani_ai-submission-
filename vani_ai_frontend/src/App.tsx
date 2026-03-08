import { useState, useEffect, useRef, useCallback } from 'react';
import { Mic, Play, ArrowRight, CheckCircle2, BarChart3, MessageSquare, Zap, Target, Loader2 } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import VANIClient from "./vani-client.js";

type Screen = 'PICKER' | 'SESSION' | 'SUMMARY';

interface Track {
  id: string;
  title: string;
  description: string;
  icon: any;
}

interface Scores {
  clarity: number;
  vocabulary: number;
  confidence: number;
  structure: number;
}

const TRACKS: Track[] = [
  { id: 'job_interview', title: 'Job Interviews', description: 'Master behavioral questions and pitch your value.', icon: Target },
  { id: 'smalltalk', title: 'Small Talk', description: 'Navigate social settings with ease and charm.', icon: MessageSquare },
  { id: 'storytelling', title: 'Storytelling', description: 'Craft compelling narratives that stick.', icon: Zap },
  { id: 'presentations', title: 'Presentations', description: 'Deliver high-stakes talks with authority.', icon: BarChart3 },
  { id: 'debate', title: 'Debate', description: 'Structure arguments and handle rebuttals.', icon: CheckCircle2 },
  { id: 'impromptu', title: 'Impromptu', description: 'Think on your feet and speak clearly under pressure.', icon: Zap },
];

const LEVELS = ['Beginner', 'Intermediate', 'Advanced'];

const ScoreBar = ({ label, value }: { label: string; value: number }) => (
  <div className="flex flex-col gap-1.5 flex-1">
    <div className="flex justify-between items-center text-[10px] uppercase tracking-widest text-white/40 font-bold">
      <span>{label}</span>
      <span>{value > 0 ? `${value}%` : '—'}</span>
    </div>
    <div className="h-0.5 w-full bg-white/5 overflow-hidden">
      <motion.div 
        initial={{ width: 0 }}
        animate={{ width: `${value}%` }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="h-full bg-accent"
      />
    </div>
  </div>
);

const AudioVisualizer = ({ isActive }: { isActive: boolean }) => {
  const [volumes, setVolumes] = useState<number[]>(Array(20).fill(20));
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const animationRef = useRef<number | null>(null);

  useEffect(() => {
    if (isActive) {
      const startAudio = async () => {
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ 
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          } 
        });
          audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)();
          analyserRef.current = audioContextRef.current.createAnalyser();
          const source = audioContextRef.current.createMediaStreamSource(stream);
          source.connect(analyserRef.current);
          analyserRef.current.fftSize = 64;
          
          const bufferLength = analyserRef.current.frequencyBinCount;
          const dataArray = new Uint8Array(bufferLength);

          const update = () => {
            if (!analyserRef.current) return;
            analyserRef.current.getByteFrequencyData(dataArray);
            
            // Map frequency data to 20 bars
            const newVolumes = Array.from({ length: 20 }, (_, i) => {
              const val = dataArray[i % bufferLength];
              return (val / 255) * 100 + 10;
            });
            setVolumes(newVolumes);
            animationRef.current = requestAnimationFrame(update);
          };
          update();
        } catch (err) {
          console.error("Error accessing microphone for visualizer:", err);
        }
      };
      startAudio();
    } else {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close();
      }
      audioContextRef.current = null;
      setVolumes(Array(20).fill(20));
    }

    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close();
      }
      audioContextRef.current = null;
    };
  }, [isActive]);

  return (
    <div className="absolute bottom-0 left-0 w-full h-48 flex items-end justify-center gap-1.5 pointer-events-none overflow-hidden pb-12">
      {volumes.map((vol, i) => (
        <motion.div
          key={i}
          animate={{ height: vol }}
          transition={{ type: "spring", stiffness: 300, damping: 30 }}
          className="w-1.5 bg-accent/40 rounded-full blur-[1px]"
          style={{ height: '20px' }}
        />
      ))}
      {isActive && Array.from({ length: 8 }).map((_, i) => (
        <div 
          key={`fume-${i}`}
          className="fume"
          style={{
            left: `${15 + Math.random() * 70}%`,
            animationDelay: `${Math.random() * 2}s`,
            opacity: 0.2
          }}
        />
      ))}
    </div>
  );
};

export default function App() {
  const [screen, setScreen] = useState<Screen>('PICKER');
  const [tracks, setTracks] = useState<Track[]>(TRACKS);
  const [selectedTrack, setSelectedTrack] = useState<Track | null>(null);
  const [selectedLevel, setSelectedLevel] = useState<string>(LEVELS[0]);
  
  // Session State
  const [scenario, setScenario] = useState<string>('Initializing scenario...');
  const [transcript, setTranscript] = useState<string>('');
  const [vaniResponse, setVaniResponse] = useState<string>('');
  const [isRecording, setIsRecording] = useState(false);
  const [isVaniSpeaking, setIsVaniSpeaking] = useState(false);
  const [scores, setScores] = useState<Scores>({ clarity: 0, vocabulary: 0, confidence: 0, structure: 0 });
  const [sessionStartTime, setSessionStartTime] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isSupported, setIsSupported] = useState(true);
  const [permissionError, setPermissionError] = useState<string | null>(null);
  
  const clientRef = useRef<VANIClient | null>(null);

  useEffect(() => {
    fetch('http://localhost:8000/tracks')
      .then(res => res.json())
      .then(data => {
        // Assume data.tracks is array of { id, name, levels }
        // Map to Track format, but keep icons
        const fetchedTracks = data.tracks?.map((t: any) => ({
          id: t.id,
          title: t.name,
          description: '', // Not provided, keep empty
          icon: TRACKS.find(tr => tr.id === t.id)?.icon || Target
        })) || TRACKS;
        setTracks(fetchedTracks);
      })
      .catch(err => console.error('Failed to fetch tracks', err));

    // Setup VANIClient
    const client = new VANIClient({
      wsUrl: "ws://localhost:8000/ws/coach",
      onEvent: handleEvent,
    });
    client.connect()
      .then(() => {
        clientRef.current = client;
      })
      .catch(err => {
        console.error('Failed to connect to WebSocket', err);
        setPermissionError('Failed to connect to server. Please check if the backend is running.');
      });
  }, []);

  const handleEvent = useCallback((event) => {
    switch (event.type) {
      case "connected":
        setIsLoading(false);
        break;
      case "scenario_intro":
        setScenario(event.scenario);
        setScreen('SESSION');
        setIsLoading(false);
        break;
      case "transcript":
        setTranscript(event.text);
        break;
      case "analysis":
        // Use the scores directly from backend (already cumulative)
        if (event.score) {
          setScores({
            clarity: event.score.clarity || 0,
            vocabulary: event.score.vocabulary || 0,
            confidence: event.score.confidence || 0,
            structure: event.score.structure || 0
          });
        }
        setFeedback(`Filler words: ${event.filler_words_found?.join(', ') || ''} (${event.filler_count || 0}). WPM: ${event.wpm || 0}`);
        setTimeout(() => setFeedback(null), 6000);
        break;
      case "text_chunk":
        setVaniResponse(event.text);
        break;
      case "speaking":
        setIsVaniSpeaking(true);
        break;
      case "playback_done":
        setIsVaniSpeaking(false);
        setIsLoading(false);
        setVaniResponse('');
        break;
      case "playback_complete":
        setIsLoading(false);
        break;
      case "recording_started":
        setIsRecording(true);
        break;
      case "recording_stopped":
        setIsRecording(false);
        break;
      case "processing":
        setIsLoading(true);
        break;
      case "done":
        // Check if this is immediate end session (no speech)
        if (event.cumulative_score) setScores(event.cumulative_score);
        if (!isVaniSpeaking) {
            // No speaking, show summary immediately
            setScreen('SUMMARY');
            setIsLoading(false);
        }
        // Otherwise wait for session_ending after speech finishes
        break;
      case "session_ending":
        // Show summary only after speech finishes
        setScreen('SUMMARY');
        setIsLoading(false);
        break;
      case "error":
        console.error('VANI error:', event.message);
        setPermissionError(event.message);
        setIsLoading(false);
        break;
      default:
        break;
    }
  }, []);

  const getSessionDuration = () => {
    if (!sessionStartTime) return '0m';
    const durationMs = Date.now() - sessionStartTime;
    const durationMinutes = Math.round(durationMs / 60000); // Convert to minutes
    return `${durationMinutes}m`;
  };

  const startSession = () => {
    if (!selectedTrack || !clientRef.current) return;
    // Reset scores to zero for fresh session
    setScores({ clarity: 0, vocabulary: 0, confidence: 0, structure: 0 });
    // Set session start time for duration tracking
    setSessionStartTime(Date.now());
    setScreen('SESSION');
    setIsLoading(true);
    clientRef.current.init({ track: selectedTrack.id, level: selectedLevel.toLowerCase() });
  };

  const toggleRecording = () => {
    if (!clientRef.current) return;
    if (isRecording) {
      clientRef.current.stopRecording();
    } else {
      if (isVaniSpeaking) {
        clientRef.current.interrupt();
      }
      clientRef.current.startRecording();
    }
  };

  const endSession = () => {
    try {
      if (!clientRef.current) {
        return;
      }

      if (!clientRef.current._send) {
        return;
      }

      if (!clientRef.current.ws || clientRef.current.ws.readyState !== WebSocket.OPEN) {
        return;
      }

      clientRef.current._send({ type: "end_session" });
      setIsLoading(true);
      
      // Interrupt any ongoing speech
      if (isVaniSpeaking) {
        clientRef.current.interrupt();
      }
      
      // Immediately show summary screen (scores should be already accumulated from analysis events)
      setScreen('SUMMARY');
      setIsLoading(false);
      
    } catch (error) {
      console.error("Error in endSession:", error);
    }
  };

  const renderPicker = () => (
    <div className="max-w-5xl mx-auto px-6 py-20 flex flex-col items-center">
      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center mb-16"
      >
        <h1 className="text-5xl font-serif mb-4 tracking-tight">Select your path</h1>
        <p className="text-white/40 max-w-md mx-auto">Choose a communication track to begin your personalized coaching session.</p>
      </motion.div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 w-full mb-12">
        {tracks.map((track) => (
          <button
            key={track.id}
            onClick={() => setSelectedTrack(track)}
            className={`p-8 text-left transition-all duration-300 group border border-white/5 hover:border-accent/30 ${
              selectedTrack?.id === track.id ? 'bg-white/5 border-accent/50' : 'bg-transparent'
            }`}
          >
            <track.icon className={`w-6 h-6 mb-6 transition-colors ${selectedTrack?.id === track.id ? 'text-accent' : 'text-white/20 group-hover:text-accent/50'}`} />
            <h3 className="text-lg font-medium mb-2">{track.title}</h3>
            <p className="text-sm text-white/40 leading-relaxed">{track.description}</p>
          </button>
        ))}
      </div>

      <div className="flex flex-col items-center gap-8 w-full">
        {!isSupported && (
          <div className="bg-red-500/10 border border-red-500/20 p-4 rounded-xl text-red-400 text-xs text-center max-w-sm">
            Your browser doesn't support Speech Recognition. Please use a modern browser like Chrome or Edge for the full VANI experience.
          </div>
        )}

        {permissionError && (
          <div className="bg-red-500/10 border border-red-500/20 p-4 rounded-xl text-red-400 text-xs text-center max-w-sm">
            {permissionError}
            <button 
              onClick={() => window.location.reload()}
              className="block mx-auto mt-2 underline font-bold"
            >
              Reload Page
            </button>
          </div>
        )}

        <div className="flex gap-2 p-1 bg-white/5 rounded-full">
          {LEVELS.map((level) => (
            <button
              key={level}
              onClick={() => setSelectedLevel(level)}
              className={`px-6 py-2 rounded-full text-xs font-bold tracking-widest uppercase transition-all ${
                selectedLevel === level ? 'bg-white text-black' : 'text-white/40 hover:text-white'
              }`}
            >
              {level}
            </button>
          ))}
        </div>

        <button
          onClick={startSession}
          disabled={!selectedTrack}
          className={`group flex items-center gap-3 px-10 py-4 rounded-full font-bold transition-all ${
            selectedTrack 
              ? 'bg-accent text-black hover:scale-105 active:scale-95' 
              : 'bg-white/5 text-white/20 cursor-not-allowed'
          }`}
        >
          Start Session
          <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
        </button>
      </div>
    </div>
  );

  const renderSession = () => (
    <div className="h-screen flex flex-col">
      {/* Header */}
      <header className="p-8 flex justify-between items-center">
        <div className="flex items-center gap-3">
          <div className="w-2 h-2 rounded-full bg-accent animate-pulse" />
          <span className="text-[10px] uppercase tracking-[0.2em] font-bold text-white/40">VANI Live Session</span>
        </div>
        <div className="flex items-center gap-4 text-[10px] uppercase tracking-[0.2em] font-bold">
          <span className="text-white/40">{selectedTrack?.title}</span>
          <span className="w-1 h-1 rounded-full bg-white/10" />
          <span className="text-accent">{selectedLevel}</span>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex flex-col items-center justify-center px-8 max-w-4xl mx-auto w-full text-center relative">
        <AudioVisualizer isActive={isRecording} />
        
        {scenario && (
          <AnimatePresence mode="wait">
            <motion.div
              key={`scenario-${scenario.slice(0, 20)}-${Math.random()}`}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="mb-12 z-10"
            >
              <h2 className="text-3xl md:text-5xl font-serif leading-tight text-white/90 italic">
                "{scenario}"
              </h2>
            </motion.div>
          </AnimatePresence>
        )}

        <div className="h-24 flex flex-col items-center justify-center gap-4 z-10">
          <AnimatePresence>
            {!isRecording && !isVaniSpeaking && !isLoading && (
              <motion.div
                key="your-turn"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="text-accent text-[10px] uppercase tracking-[0.3em] font-bold mb-4"
              >
                Your Turn — Tap to speak
              </motion.div>
            )}
            {isRecording && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="text-accent text-[10px] uppercase tracking-[0.3em] font-bold mb-4 flex items-center gap-2"
              >
                <div className="w-1.5 h-1.5 rounded-full bg-accent animate-pulse" />
                Listening...
              </motion.div>
            )}
            {isLoading && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="text-white/40 text-[10px] uppercase tracking-[0.3em] font-bold mb-4"
              >
                VANI is thinking...
              </motion.div>
            )}
          </AnimatePresence>
          {transcript && (
            <motion.p 
              initial={{ opacity: 0 }} 
              animate={{ opacity: 1 }}
              className="text-white/40 text-sm italic"
            >
              You: {transcript}
            </motion.p>
          )}
          {vaniResponse && (
            <motion.p 
              initial={{ opacity: 0 }} 
              animate={{ opacity: 1 }}
              className="text-accent text-lg font-medium"
            >
              {vaniResponse}
            </motion.p>
          )}
        </div>
      </main>

      {/* Footer / Controls */}
      <footer className="p-12 flex flex-col items-center gap-12">
        <div className="w-full max-w-2xl flex flex-col gap-8">
          <div className="flex gap-8 w-full">
            <><ScoreBar label="Clarity" value={scores.clarity} /></>
            <><ScoreBar label="Vocabulary" value={scores.vocabulary} /></>
            <><ScoreBar label="Confidence" value={scores.confidence} /></>
            <><ScoreBar label="Structure" value={scores.structure} /></>
          </div>
          
          <div className="h-6 flex justify-center">
            <AnimatePresence>
              {feedback && (
                <motion.p
                  key="feedback"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="text-xs text-white/40 tracking-wide"
                >
                  {feedback}
                </motion.p>
              )}
            </AnimatePresence>
          </div>
        </div>

        <div className="flex items-center gap-6">
          <button
            onClick={endSession}
            className={`px-6 py-3 rounded-full text-sm font-medium transition-all duration-300 relative z-30 ${
              isLoading
                ? 'bg-red-500/20 cursor-wait text-red-300'
                : 'bg-white/10 hover:bg-white/20 text-white/80 hover:text-white'
            }`}
            style={{ pointerEvents: 'auto', position: 'relative' }}
          >
            End Session
          </button>

          <div className="relative">
            <button
              onClick={toggleRecording}
              disabled={isLoading}
              className={`w-24 h-24 rounded-full flex items-center justify-center transition-all duration-500 relative z-10 ${
                isLoading
                  ? 'bg-white/10 cursor-wait'
                  : isRecording 
                    ? 'bg-red-500 scale-110 shadow-[0_0_50px_rgba(239,68,68,0.4)]' 
                    : isVaniSpeaking 
                      ? 'bg-accent animate-pulse-teal mic-glow' 
                      : 'bg-white hover:scale-105 active:scale-95'
              }`}
            >
              {isLoading ? (
                <Loader2 className="w-8 h-8 text-white/40 animate-spin" />
              ) : isRecording ? (
                <div className="w-6 h-6 bg-white rounded-sm" />
              ) : (
                <Mic className={`w-8 h-8 transition-colors ${isRecording || isVaniSpeaking ? 'text-black' : 'text-black'}`} />
              )}
            </button>
            
            {/* Visual feedback rings */}
            <AnimatePresence>
              {isRecording && (
                <motion.div
                  key="recording-ring"
                  initial={{ scale: 0.8, opacity: 0 }}
                  animate={{ scale: 1.2, opacity: 0.3 }}
                  exit={{ scale: 0.8, opacity: 0 }}
                  transition={{ duration: 1.5, repeat: Infinity, ease: "easeInOut" }}
                  className="absolute inset-0 bg-red-500 rounded-full -z-0"
                />
              )}
            </AnimatePresence>
          </div>
        </div>
      </footer>
    </div>
  );

  const renderSummary = () => (
    <div className="h-screen flex items-center justify-center p-6">
      <motion.div 
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        className="max-w-md w-full bg-white/5 p-12 rounded-3xl border border-white/5 text-center"
      >
        <div className="w-16 h-16 bg-accent rounded-full flex items-center justify-center mx-auto mb-8">
          <CheckCircle2 className="text-black w-8 h-8" />
        </div>
        <h2 className="text-3xl font-serif mb-2">Session Complete</h2>
        <p className="text-white/40 mb-12">Great progress today. Your communication is becoming more structured.</p>
        
        <div className="grid grid-cols-2 gap-8 mb-12">
          <div className="text-left">
            <span className="text-[10px] uppercase tracking-widest text-white/40 font-bold block mb-1">Overall Score</span>
            <span className="text-4xl font-serif text-accent">{Math.round((scores.clarity + scores.vocabulary + scores.confidence + scores.structure) / 4)}%</span>
          </div>
          <div className="text-left">
            <span className="text-[10px] uppercase tracking-widest text-white/40 font-bold block mb-1">Time Spent</span>
            <span className="text-4xl font-serif">{getSessionDuration()}</span>
          </div>
        </div>

        <button
          onClick={() => setScreen('PICKER')}
          className="w-full py-4 bg-white text-black rounded-full font-bold hover:bg-accent transition-colors"
        >
          Return to Tracks
        </button>
      </motion.div>
    </div>
  );

  return (
    <div className="min-h-screen selection:bg-accent selection:text-black">
      {screen === 'PICKER' && renderPicker()}
      {screen === 'SESSION' && renderSession()}
      {screen === 'SUMMARY' && renderSummary()}
    </div>
  );
}
