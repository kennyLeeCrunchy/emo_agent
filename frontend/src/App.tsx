import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import {
  Activity,
  AlertTriangle,
  AudioLines,
  CheckCircle2,
  ChevronRight,
  Clock3,
  CloudRain,
  FileAudio,
  HeartHandshake,
  LoaderCircle,
  Mic,
  MicOff,
  Minus,
  Music2,
  NotebookPen,
  Pause,
  Play,
  Plus,
  Send,
  Sparkles,
  Square,
  Trash2,
  Trees,
  Upload,
  UserRound,
  Volume2,
  Waves,
  Wind,
  X
} from "lucide-react";
import { analyzeAudioBlob, chatWithAgent, deleteSession, deleteUserMemory, fetchEmotionTrend, fetchHealth, fetchMemorySummary, fetchSession, listSessions, streamAgentChat, writeMemoryEvent } from "./api";
import { emotionInfo, formatPercent } from "./emotions";

// 桌面壳（Tauri WebView）里才有 __TAURI_INTERNALS__；浏览器访问时顶栏保持原样
const isDesktopShell = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
const tauriInvoke = (cmd: string, args?: Record<string, unknown>): Promise<unknown> =>
  (window as unknown as { __TAURI_INTERNALS__?: { invoke: (c: string, a?: Record<string, unknown>) => Promise<unknown> } })
    .__TAURI_INTERNALS__?.invoke(cmd, args) ?? Promise.resolve();
const invokeWindowCommand = (command: string) => tauriInvoke(`plugin:window|${command}`);
import {
  ACCEPTED_AUDIO_EXTENSIONS,
  canRecordAudio,
  createMediaRecorder,
  explainRecordingError,
  explainRecordingUnavailable,
  extensionForMimeType
} from "./recording";
import { ambientNoise, type NoiseScene } from "./whiteNoise";
import type {
  AgentToolCall,
  AnalysisResponse,
  AudioAnalysis,
  EmotionCurvePoint,
  EvidenceItem,
  MemorySummaryResponse,
  MemoryTrend,
  SessionRecord,
  StoredMessage
} from "./types";

type UiState = "idle" | "recording" | "analyzing" | "ready" | "error";

interface ChatMessage {
  id: number;
  role: "user" | "ai";
  text: string;
  time: string;
  emotion?: string;
  audioUrl?: string;
  searchStatus?: "searching" | "success" | "empty";
  sourceCount?: number;
}

const waveHeights = [8, 18, 28, 38, 42, 48, 44, 36, 26, 16, 10, 20, 32, 44, 40, 30, 18, 12, 22, 34, 46, 42, 32, 20, 14];

const greetingMessage: ChatMessage = {
  id: 1,
  role: "ai",
  text: "你好，我是心伴。今天感觉怎么样？无论你想聊什么，我都在这里陪着你。",
  time: nowTime(),
  emotion: "平静"
};

const quickEmotions = [
  ["平静", "#8ba8dc"], ["开心", "#ffc670"], ["悲伤", "#788cc8"],
  ["焦虑", "#ffa064"], ["愤怒", "#e65a5a"], ["感动", "#c88cdc"], ["孤独", "#6482b4"]
];

const noiseSceneMeta: Array<{ key: NoiseScene; label: string; icon: typeof CloudRain }> = [
  { key: "rain", label: "雨声", icon: CloudRain },
  { key: "waves", label: "海浪", icon: Waves },
  { key: "forest", label: "森林", icon: Trees }
];

type UiToolAction =
  | { type: "breathing" }
  | { type: "noise-play"; scene: NoiseScene }
  | { type: "noise-stop" }
  | { type: "diary" };

// Agent 通过 function calling 发出的界面指令；只放行白名单内的良性动作。
function uiActionForTool(name: string, args?: Record<string, unknown>): UiToolAction | null {
  if (name === "open_breathing_exercise") return { type: "breathing" };
  if (name === "open_emotion_diary") return { type: "diary" };
  if (name === "stop_ambient_noise") return { type: "noise-stop" };
  if (name === "play_ambient_noise") {
    const scene = String((args as { scene?: unknown } | undefined)?.scene || "");
    if (scene === "rain" || scene === "waves" || scene === "forest") return { type: "noise-play", scene };
  }
  return null;
}

const BREATH_PHASES = [
  { key: "in", label: "吸气", seconds: 4, from: 0.55, to: 1 },
  { key: "hold", label: "屏息", seconds: 7, from: 1, to: 1 },
  { key: "out", label: "呼气", seconds: 8, from: 1, to: 0.55 }
] as const;

function nowTime() {
  return new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

function newRequestId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function getLocalUserId() {
  const storageKey = "emo-agent-local-user-id";
  try {
    const existing = window.localStorage.getItem(storageKey);
    if (existing) return existing;
    const created = `local-${newRequestId()}`;
    window.localStorage.setItem(storageKey, created);
    return created;
  } catch {
    return "local-user";
  }
}

function sessionTime(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function storedMessageToChat(message: StoredMessage): ChatMessage {
  return {
    id: message.id,
    role: message.role === "assistant" ? "ai" : "user",
    text: message.content,
    time: new Date(message.created_at).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }),
    emotion: message.emotion ? emotionInfo(message.emotion).label : undefined,
    audioUrl: message.audio_url
  };
}

function evidenceText(item: EvidenceItem | string) {
  if (typeof item === "string") return item;
  return item.keyword || item.text || item.reason || item.value || "分析线索";
}

function inlineMessageParts(text: string): ReactNode[] {
  return text.split(/(\*\*[^*\n]+\*\*|https?:\/\/[^\s，。！？；：、）】}>]+)/g).filter(Boolean).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("http")) return (
      <a className="message-link" href={part} key={`${part}-${index}`} target="_blank" rel="noreferrer">{part}</a>
    );
    return <span key={index}>{part}</span>;
  });
}

type MessageBlock = {
  kind: "paragraph" | "heading" | "bullet";
  text: string;
  marker?: string;
};

function messageBlocks(text: string): MessageBlock[] {
  const blocks: MessageBlock[] = [];
  let current: MessageBlock | null = null;
  const flush = () => {
    if (current?.text) blocks.push(current);
    current = null;
  };

  for (const rawLine of text.replace(/\r/g, "").split("\n")) {
    const line = rawLine.trim();
    if (!line) {
      flush();
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    const bullet = line.match(/^([-*•])\s+(.+)$/);
    const ordered = line.match(/^(\d+[.)])\s+(.+)$/);
    if (heading) {
      flush();
      blocks.push({ kind: "heading", text: heading[1] });
    } else if (bullet || ordered) {
      flush();
      current = {
        kind: "bullet",
        marker: ordered?.[1] || "•",
        text: bullet?.[2] || ordered?.[2] || ""
      };
    } else if (current) {
      // Markdown single newlines are soft wraps. Joining them prevents bold
      // labels, Chinese punctuation and following text becoming separate rows.
      const needsSpace = /[A-Za-z0-9]$/.test(current.text) && /^[A-Za-z0-9]/.test(line);
      current.text += `${needsSpace ? " " : ""}${line}`;
    } else {
      current = { kind: "paragraph", text: line };
    }
  }
  flush();
  return blocks;
}

function MessageText({ text }: { text: string }) {
  const blocks = messageBlocks(text);
  return (
    <div className="message-text">
      {blocks.map((block, index) => {
        const className = `message-line ${block.kind}`;
        return (
          <div className={className} key={index}>
            {block.kind === "bullet" ? (
              <><span className="bullet-mark">{block.marker}</span><span className="bullet-content">{inlineMessageParts(block.text)}</span></>
            ) : inlineMessageParts(block.text)}
          </div>
        );
      })}
    </div>
  );
}

function pointValue(point: EmotionCurvePoint, emotion: string) {
  if (typeof point.confidence === "number") return point.confidence;
  if (typeof point.probability === "number") return point.probability;
  const value = point[emotion];
  return typeof value === "number" ? value : 0;
}

function VoiceOrb({ state, emotion }: { state: UiState; emotion?: string }) {
  const info = emotionInfo(emotion);
  const active = state === "recording" || state === "analyzing";
  return (
    <div className="voice-orb-wrap" aria-hidden="true">
      <div className={`orb-halo ${active ? "is-active" : ""}`} style={{ "--orb-color": info.color } as React.CSSProperties} />
      <div className={`orb-ring orb-ring-one ${active ? "is-active" : ""}`} />
      <div className={`orb-ring orb-ring-two ${active ? "is-active" : ""}`} />
      <div className="voice-orb" style={{ "--orb-color": info.color, "--orb-glow": info.glow } as React.CSSProperties}>
        {state === "analyzing" ? <LoaderCircle className="spin" size={30} /> : state === "recording" ? <AudioLines size={31} /> : <HeartHandshake size={30} />}
      </div>
    </div>
  );
}

function Waveform({ active }: { active: boolean }) {
  return (
    <div className="waveform" aria-hidden="true">
      {waveHeights.map((height, index) => (
        <span key={index} className={active ? "active" : ""} style={{ "--wave-height": `${height / 4}`, "--wave-delay": `${index * 38}ms` } as React.CSSProperties} />
      ))}
    </div>
  );
}

function EmotionCurve({ analysis }: { analysis: AudioAnalysis }) {
  const curve = Array.isArray(analysis.emotion_curve) ? analysis.emotion_curve : [];
  const emotion = analysis.fusion_prediction || "unknown";
  const info = emotionInfo(emotion);
  if (curve.length < 2) return <div className="curve-empty"><Activity size={18} />暂无足够的单次语音窗口数据</div>;
  const width = 560;
  const height = 150;
  const pad = 14;
  const points = curve.map((point, index) => ({
    x: pad + (index / Math.max(1, curve.length - 1)) * (width - pad * 2),
    y: height - pad - Math.max(0, Math.min(1, pointValue(point, emotion))) * (height - pad * 2)
  }));
  const line = points.map((point, index) => `${index ? "L" : "M"} ${point.x.toFixed(1)} ${point.y.toFixed(1)}`).join(" ");
  const area = `${line} L ${points.at(-1)!.x.toFixed(1)} ${height - pad} L ${points[0].x.toFixed(1)} ${height - pad} Z`;
  return (
    <div className="curve-chart">
      <svg viewBox={`0 0 ${width} ${height}`} aria-label="单次语音窗口情绪曲线">
        <defs><linearGradient id="curve-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={info.color} stopOpacity=".34" /><stop offset="100%" stopColor={info.color} stopOpacity="0" /></linearGradient></defs>
        <path d={area} fill="url(#curve-fill)" /><path d={line} fill="none" stroke={info.color} strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <div className="curve-axis"><span>开始</span><span>单次语音窗口变化</span><span>结束</span></div>
    </div>
  );
}

function LongTermTrend({ trend }: { trend?: MemoryTrend }) {
  if (!trend?.available || !trend.points.length) {
    return <div className="curve-empty"><Activity size={18} />还没有足够的跨会话情绪记录</div>;
  }
  const maxCount = Math.max(1, ...trend.points.map((point) => point.count));
  return (
    <div className="memory-trend" aria-label="近三十天跨会话情绪趋势">
      <div className="trend-summary">
        <span>近 {trend.range_days} 天 · {trend.event_count} 条事件</span>
        <strong>主要为 {emotionInfo(trend.dominant_emotion).label}</strong>
      </div>
      <div className="trend-bars">
        {trend.points.map((point) => {
          const info = emotionInfo(point.dominant_emotion);
          return (
            <div className="trend-day" key={point.date} title={`${point.date} · ${info.label} · ${point.count} 条`}>
              <i style={{ height: `${Math.max(18, point.count / maxCount * 100)}%`, background: info.color }} />
              <small>{point.date.slice(5)}</small>
            </div>
          );
        })}
      </div>
      <p>{trend.note}</p>
    </div>
  );
}

function Avatar({ role }: { role: "user" | "ai" }) {
  return (
    <span className={`chat-avatar ${role}`}>
      {role === "ai" ? <HeartHandshake size={15} /> : <UserRound size={15} />}
    </span>
  );
}

function BreathingDialog({ onClose }: { onClose: () => void }) {
  const [running, setRunning] = useState(true);
  const [phaseIndex, setPhaseIndex] = useState(0);
  const [progress, setProgress] = useState(0);
  const [remaining, setRemaining] = useState<number>(BREATH_PHASES[0].seconds);
  const [cycles, setCycles] = useState(0);
  const progressRef = useRef(0);
  const phase = BREATH_PHASES[phaseIndex];

  useEffect(() => {
    if (!running) return;
    const startedAt = performance.now() - progressRef.current * phase.seconds * 1000;
    const timer = window.setInterval(() => {
      const elapsed = (performance.now() - startedAt) / 1000;
      if (elapsed >= phase.seconds) {
        progressRef.current = 0;
        setProgress(0);
        if (phaseIndex === BREATH_PHASES.length - 1) setCycles((current) => current + 1);
        setPhaseIndex((phaseIndex + 1) % BREATH_PHASES.length);
        return;
      }
      const fraction = elapsed / phase.seconds;
      progressRef.current = fraction;
      setProgress(fraction);
      setRemaining(Math.max(1, Math.ceil(phase.seconds - elapsed)));
    }, 120);
    return () => window.clearInterval(timer);
  }, [running, phaseIndex, phase.seconds]);

  const eased = progress * progress * (3 - 2 * progress);
  const scale = phase.from + (phase.to - phase.from) * eased;

  function reset() {
    progressRef.current = 0;
    setProgress(0);
    setPhaseIndex(0);
    setRemaining(BREATH_PHASES[0].seconds);
    setCycles(0);
    setRunning(true);
  }

  return (
    <div className="dialog-backdrop" onMouseDown={(event) => {
      if (event.currentTarget === event.target) onClose();
    }}>
      <section className="breath-dialog" role="dialog" aria-modal="true" aria-labelledby="breath-dialog-title">
        <div className="dialog-copy">
          <h2 id="breath-dialog-title">4-7-8 放松呼吸</h2>
          <p>跟着圆的节奏：吸气 4 秒、屏息 7 秒、呼气 8 秒。做上几轮，让呼吸慢慢慢下来。</p>
        </div>
        <div className="breath-stage">
          <div className="breath-circle" style={{ transform: `scale(${scale.toFixed(3)})` }} />
        </div>
        <div className="breath-phase">
          <strong>{phase.label}</strong>
          <small>剩余 {remaining} 秒 · 已完成 {cycles} 轮</small>
        </div>
        <div className="dialog-actions">
          <button className="dialog-cancel" onClick={reset}>重新开始</button>
          <button className="dialog-cancel" onClick={() => setRunning((current) => !current)}>
            {running ? <><Pause size={13} />暂停</> : <><Play size={13} />继续</>}
          </button>
          <button className="dialog-confirm soft-confirm" onClick={onClose} autoFocus>完成</button>
        </div>
      </section>
    </div>
  );
}

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioUrlsRef = useRef<Set<string>>(new Set());
  const messagesEndRef = useRef<HTMLDivElement>(null);
  // Streaming should follow the newest message only while the user keeps the
  // list near the bottom; scrolling up to read history must not be yanked back.
  const stickToBottomRef = useRef(true);
  // Latest session id across renders, so in-flight requests can tell whether
  // the user has switched conversations while they were generating.
  const activeSessionRef = useRef("");
  const [userId] = useState(getLocalUserId);
  const [uiState, setUiState] = useState<UiState>("idle");
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState("");
  const [backendOnline, setBackendOnline] = useState(true);
  const [inputText, setInputText] = useState("");
  const [isChatting, setIsChatting] = useState(false);
  const [sessionId, setSessionId] = useState("");
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [memorySummary, setMemorySummary] = useState<MemorySummaryResponse | null>(null);
  const [isLoadingSessions, setIsLoadingSessions] = useState(true);
  const [pendingDelete, setPendingDelete] = useState<SessionRecord | null>(null);
  const [isDeletingSession, setIsDeletingSession] = useState(false);
  const [notice, setNotice] = useState("");
  const [breathOpen, setBreathOpen] = useState(false);
  const [noisePanelOpen, setNoisePanelOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [apiKeySaved, setApiKeySaved] = useState(false);
  const [noiseScene, setNoiseScene] = useState<NoiseScene | null>(null);
  const [noiseVolume, setNoiseVolume] = useState(0.6);
  const [diaryOpen, setDiaryOpen] = useState(false);
  const [diaryText, setDiaryText] = useState("");
  const [diaryEmotion, setDiaryEmotion] = useState<string | null>(null);
  const [isSavingDiary, setIsSavingDiary] = useState(false);
  const [diaryError, setDiaryError] = useState("");
  const [pendingClearMemory, setPendingClearMemory] = useState(false);
  const [isClearingMemory, setIsClearingMemory] = useState(false);
  const [clearMemoryError, setClearMemoryError] = useState("");
  const [trendRange, setTrendRange] = useState<"week" | "month">("month");
  const [isLoadingTrend, setIsLoadingTrend] = useState(false);
  const [trendError, setTrendError] = useState("");
  // A selected quick label intentionally takes precedence over the latest
  // automatic prediction until the user clicks the same label again.
  const [manualEmotion, setManualEmotion] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([greetingMessage]);

  const analysis = result?.analysis || {};
  const fusionInfo = emotionInfo(analysis.fusion_prediction);
  const detectedEmotion = analysis.fusion_prediction ? fusionInfo.label : "平静";
  const detectedColor = analysis.fusion_prediction ? fusionInfo.color : "#8ba8dc";
  const currentEmotion = manualEmotion || detectedEmotion;
  const currentColor = manualEmotion
    ? quickEmotions.find(([label]) => label === manualEmotion)?.[1] || "#8ba8dc"
    : detectedColor;
  const keywords = analysis.keywords || [];
  const reasons = analysis.possible_reasons || [];

  const confidenceRows = useMemo(() => [
    ["声学置信度", analysis.audio_confidence || 0],
    ["文本置信度", analysis.text_confidence || 0],
    ["融合置信度", analysis.fusion_confidence || 0]
  ] as const, [analysis.audio_confidence, analysis.text_confidence, analysis.fusion_confidence]);

  useEffect(() => {
    if (!stickToBottomRef.current) return;
    messagesEndRef.current?.scrollIntoView({ behavior: isChatting ? "auto" : "smooth" });
  }, [messages, isChatting]);

  useEffect(() => {
    activeSessionRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    const checkHealth = () => {
      fetchHealth().then(() => setBackendOnline(true)).catch(() => setBackendOnline(false));
    };
    void checkHealth();
    window.addEventListener("focus", checkHealth);
    return () => window.removeEventListener("focus", checkHealth);
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        const items = await listSessions(userId);
        setSessions(items);
        if (items[0]) await loadSession(items[0].session_id);
        else setMemorySummary(await fetchMemorySummary(userId));
      } catch (loadError) {
        console.warn("会话记忆加载失败", loadError);
      } finally {
        setIsLoadingSessions(false);
      }
    })();
  }, [userId]);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    audioUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    audioUrlsRef.current.clear();
    ambientNoise.stop();
  }, []);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 3200);
    return () => window.clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    if (!pendingDelete && !pendingClearMemory && !diaryOpen && !breathOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (pendingDelete && !isDeletingSession) setPendingDelete(null);
      else if (pendingClearMemory && !isClearingMemory) setPendingClearMemory(false);
      else if (diaryOpen && !isSavingDiary) setDiaryOpen(false);
      else if (breathOpen) setBreathOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [pendingDelete, isDeletingSession, pendingClearMemory, isClearingMemory, diaryOpen, isSavingDiary, breathOpen]);

  async function refreshMemory(targetSessionId?: string) {
    try {
      setMemorySummary(await fetchMemorySummary(userId, (targetSessionId ?? activeSessionRef.current) || undefined));
    } catch (loadError) {
      console.warn("记忆摘要加载失败", loadError);
    }
  }

  async function refreshSessions() {
    try {
      setSessions(await listSessions(userId));
    } catch (loadError) {
      console.warn("会话历史刷新失败", loadError);
    }
  }

  function toggleManualEmotion(label: string) {
    const next = manualEmotion === label ? null : label;
    setManualEmotion(next);
    if (!next) return;
    // 快速标记是用户明确的情绪表达，作为长期事件写入本地记忆库。
    void writeMemoryEvent(userId, {
      kind: "emotion_event",
      content: `我标记此刻的情绪为「${next}」`,
      emotion: next,
      source: "quick_mark",
      session_id: sessionId || undefined
    })
      .then(() => refreshMemory())
      .catch((markError) => console.warn("快速标记写入记忆失败", markError));
  }

  function toggleNoiseScene(scene: NoiseScene) {
    if (noiseScene === scene) {
      ambientNoise.stop();
      setNoiseScene(null);
      return;
    }
    setNoiseScene(scene);
    ambientNoise.play(scene).catch((playError) => {
      console.warn("白噪音播放失败", playError);
      setNoiseScene(null);
      setNotice("当前浏览器无法播放白噪音");
    });
  }

  function runUiToolAction(action: UiToolAction) {
    if (action.type === "breathing") {
      setBreathOpen(true);
    } else if (action.type === "noise-play") {
      setNoisePanelOpen(true);
      if (noiseScene === action.scene) return;
      setNoiseScene(action.scene);
      ambientNoise.play(action.scene).catch((playError) => {
        console.warn("白噪音播放失败", playError);
        setNoiseScene(null);
        setNotice("当前浏览器无法播放白噪音");
      });
    } else if (action.type === "noise-stop") {
      ambientNoise.stop();
      setNoiseScene(null);
    } else if (action.type === "diary") {
      openDiary();
    }
  }

  function applyUiToolCalls(toolCalls: AgentToolCall[]) {
    for (const call of toolCalls) {
      const action = uiActionForTool(call.name, call.arguments);
      if (action) runUiToolAction(action);
    }
  }

  function changeNoiseVolume(value: number) {
    setNoiseVolume(value);
    ambientNoise.setVolume(value);
  }

  function openDiary() {
    setDiaryText("");
    setDiaryEmotion(currentEmotion);
    setDiaryError("");
    setDiaryOpen(true);
  }

  async function submitDiary() {
    const content = diaryText.trim();
    if (!content || isSavingDiary) return;
    setIsSavingDiary(true);
    setDiaryError("");
    try {
      await writeMemoryEvent(userId, {
        kind: "emotion_event",
        content,
        emotion: diaryEmotion || currentEmotion,
        source: "emotion_diary",
        session_id: sessionId || undefined
      });
      setDiaryOpen(false);
      setDiaryText("");
      setNotice("这篇日记已存入本地长期记忆");
      void refreshMemory();
    } catch (saveError) {
      console.error("情绪日记保存失败", saveError);
      setDiaryError((saveError as Error).message || "保存失败，请稍后重试");
    } finally {
      setIsSavingDiary(false);
    }
  }

  async function switchTrendRange(range: "week" | "month") {
    if (range === trendRange || isLoadingTrend) return;
    setTrendRange(range);
    setIsLoadingTrend(true);
    setTrendError("");
    try {
      const trend = await fetchEmotionTrend(userId, range);
      setMemorySummary((previous) => previous
        ? { ...previous, long_term: { ...previous.long_term, trend } }
        : previous);
    } catch (loadError) {
      console.warn("趋势范围切换失败", loadError);
      setTrendError("这个范围的趋势暂时拿不到，请稍后重试");
    } finally {
      setIsLoadingTrend(false);
    }
  }

  async function confirmClearMemory() {
    if (isClearingMemory) return;
    setIsClearingMemory(true);
    setClearMemoryError("");
    try {
      const counts = await deleteUserMemory(userId);
      setPendingClearMemory(false);
      startNewSession();
      void refreshSessions();
      setNotice(`已清空长期记忆：${counts.events} 条事件 · ${counts.preferences} 条偏好 · ${counts.sessions} 个会话`);
    } catch (clearError) {
      console.error("清空记忆失败", clearError);
      setClearMemoryError((clearError as Error).message || "清空失败，请确认后端服务正常后重试");
    } finally {
      setIsClearingMemory(false);
    }
  }

  async function loadSession(nextSessionId: string) {
    try {
      const detail = await fetchSession(userId, nextSessionId);
      setSessionId(nextSessionId);
      setMessages(detail.messages.length ? detail.messages.map(storedMessageToChat) : [greetingMessage]);
      const latestAnalysis = detail.session.latest_analysis || {};
      setResult(Object.keys(latestAnalysis).length ? { ok: true, session_id: nextSessionId, analysis: latestAnalysis } : null);
      setUiState(Object.keys(latestAnalysis).length ? "ready" : "idle");
      setError("");
      await refreshMemory(nextSessionId);
    } catch (loadError) {
      console.error("读取会话失败", loadError);
      setError("这段会话暂时无法读取，请稍后重试");
    }
  }

  function startNewSession() {
    setSessionId("");
    setMessages([{ ...greetingMessage, id: Date.now(), time: nowTime() }]);
    setResult(null);
    setUiState("idle");
    setError("");
    void refreshMemory("");
  }

  async function confirmDeleteSession() {
    if (!pendingDelete || isDeletingSession) return;
    const targetId = pendingDelete.session_id;
    const deletingActiveSession = targetId === sessionId;
    setIsDeletingSession(true);
    setError("");
    try {
      await deleteSession(userId, targetId);
      const remaining = sessions.filter((item) => item.session_id !== targetId);
      setSessions(remaining);
      setPendingDelete(null);
      setNotice("会话及其关联记忆已从本地服务器删除");
      if (deletingActiveSession) {
        if (remaining[0]) await loadSession(remaining[0].session_id);
        else startNewSession();
      } else {
        await refreshMemory(sessionId);
      }
    } catch (deleteError) {
      console.error("删除会话失败", deleteError);
      setError("删除失败，请确认后端服务正常后重试");
    } finally {
      setIsDeletingSession(false);
    }
  }

  function setPreview(blob: Blob) {
    const url = URL.createObjectURL(blob);
    audioUrlsRef.current.add(url);
    return url;
  }

  function addAnalysisMessages(data: AnalysisResponse, audioMessageId: number) {
    const transcript = data.analysis?.asr_text || "我上传了一段语音。";
    const response = data.agent_feedback?.companion_response || "我已经听见了，也整理好了这段声音里的情绪线索。";
    const emotion = emotionInfo(data.analysis?.fusion_prediction).label;
    setMessages((previous) => {
      // The placeholder disappears if the user switched conversations while the
      // analysis was running; never append result messages into that view.
      if (!previous.some((message) => message.id === audioMessageId)) return previous;
      return [
        ...previous.map((message) => message.id === audioMessageId ? { ...message, text: transcript, emotion, audioUrl: data.audio_url || message.audioUrl } : message),
        { id: Date.now(), role: "ai", text: response, time: nowTime(), emotion }
      ];
    });
  }

  async function runAnalysis(blob: Blob, filename: string, previewUrl: string) {
    const audioMessageId = Date.now();
    stickToBottomRef.current = true;
    setMessages((previous) => [
      ...previous,
      { id: audioMessageId, role: "user", text: "正在分析这段语音…", time: nowTime(), emotion: "分析中", audioUrl: previewUrl }
    ]);
    setUiState("analyzing");
    setError("");
    try {
      const data = await analyzeAudioBlob(blob, filename, {
        userId,
        sessionId: sessionId || undefined,
        requestId: newRequestId()
      });
      const activeSessionId = data.session_id || sessionId;
      const sameView = activeSessionRef.current === sessionId;
      if (sameView) {
        if (activeSessionId) setSessionId(activeSessionId);
        addAnalysisMessages(data, audioMessageId);
        void Promise.all([refreshSessions(), refreshMemory(activeSessionId)]);
      } else {
        // Background completion for a conversation the user has left: refresh
        // the sidebar, but keep the currently viewed session untouched.
        void refreshSessions();
      }
      setResult(data);
      setUiState("ready");
    } catch (analysisError) {
      const typedError = analysisError as Error & { technicalDetail?: string };
      console.error("音频分析异常", typedError.technicalDetail || typedError);
      setError(typedError.message || "音频分析失败，请稍后重试");
      setUiState("error");
      setMessages((previous) => previous.map((message) => message.id === audioMessageId ? { ...message, text: "这段语音暂时没有完成分析。", emotion: undefined } : message));
    }
  }

  async function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const previewUrl = setPreview(file);
    await runAnalysis(file, file.name, previewUrl);
  }

  async function toggleRecording() {
    if (uiState === "recording") {
      recorderRef.current?.stop();
      return;
    }
    if (!canRecordAudio()) {
      const message = explainRecordingUnavailable();
      setError(message);
      setUiState("error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];
      const { recorder, format } = createMediaRecorder(stream);
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => { if (event.data.size) chunksRef.current.push(event.data); };
      recorder.onstop = () => {
        const mimeType = recorder.mimeType || format.mimeType;
        const blob = new Blob(chunksRef.current, mimeType ? { type: mimeType } : undefined);
        const filename = `recording.${extensionForMimeType(mimeType)}`;
        stream.getTracks().forEach((track) => track.stop());
        const previewUrl = setPreview(blob);
        void runAnalysis(blob, filename, previewUrl);
      };
      recorder.start();
      setError("");
      setUiState("recording");
    } catch (recordError) {
      setError(explainRecordingError(recordError));
      setUiState("error");
    }
  }

  async function sendTextMessage() {
    const text = inputText.trim();
    if (!text || isChatting) return;
    const userMessageId = Date.now();
    const assistantId = userMessageId + 1;
    const startedSessionId = sessionId;
    stickToBottomRef.current = true;
    const history = messages.map((message) => ({
      role: message.role === "ai" ? "assistant" as const : "user" as const,
      content: message.text
    }));
    setMessages((previous) => [
      ...previous,
      { id: userMessageId, role: "user", text, time: nowTime(), emotion: currentEmotion },
      { id: assistantId, role: "ai", text: "正在整理你的感受…", time: nowTime(), emotion: "平静" }
    ]);
    setInputText("");
    setIsChatting(true);
    setError("");
    const payload = {
      message: text,
      user_id: userId,
      session_id: sessionId || undefined,
      request_id: newRequestId(),
      history,
      latest_analysis: analysis
    };
    let activeSessionId = sessionId;
    let sameView = true;
    let streamedText = "";
    const updateAssistant = (nextText: string) => {
      setMessages((previous) => previous.map((message) => message.id === assistantId ? { ...message, text: nextText } : message));
    };
    const updateSearchStatus = (searchStatus: ChatMessage["searchStatus"], sourceCount = 0) => {
      setMessages((previous) => previous.map((message) => message.id === assistantId ? { ...message, searchStatus, sourceCount } : message));
    };
    const applySearchCalls = (toolCalls: AgentToolCall[]) => {
      const searchCall = [...toolCalls].reverse().find((call) => call.name === "web_search");
      if (!searchCall) return;
      const results = Array.isArray(searchCall.result?.results) ? searchCall.result.results : [];
      updateSearchStatus(searchCall.result?.available ? "success" : "empty", results.length);
    };
    try {
      const response = await streamAgentChat(payload, (chunk) => {
        streamedText += chunk;
        updateAssistant(streamedText);
      }, (event, toolEvent) => {
        if (toolEvent.name === "web_search") {
          if (event === "tool_start") updateSearchStatus("searching");
          if (event === "tool_result") {
            const results = Array.isArray(toolEvent.result?.results) ? toolEvent.result.results : [];
            updateSearchStatus(toolEvent.result?.available ? "success" : "empty", results.length);
          }
          return;
        }
        if (event === "tool_start") {
          const action = uiActionForTool(toolEvent.name, toolEvent.arguments);
          if (action) runUiToolAction(action);
        }
      });
      sameView = activeSessionRef.current === startedSessionId;
      if (sameView) setSessionId(response.session_id);
      activeSessionId = response.session_id;
      applySearchCalls(response.tool_calls || []);
      if (response.search_required && response.fallback_reason) updateSearchStatus("empty");
      if (!streamedText) updateAssistant(response.response);
    } catch (streamError) {
      console.warn("流式文字陪伴不可用，切换普通 JSON", streamError);
      const streamMessage = (streamError as Error)?.message || "";
      if (streamMessage.includes("10分钟后重新发送消息")) {
        updateAssistant(streamMessage);
        return;
      }
      try {
        const response = await chatWithAgent(payload);
        sameView = activeSessionRef.current === startedSessionId;
        if (sameView) setSessionId(response.session_id);
        activeSessionId = response.session_id;
        applySearchCalls(response.tool_calls || []);
        applyUiToolCalls(response.tool_calls || []);
        if (response.search_required && response.fallback_reason) updateSearchStatus("empty");
        updateAssistant(response.response);
      } catch (chatError) {
        console.error("文字陪伴服务异常", chatError);
        updateAssistant((chatError as Error)?.message || "文字陪伴服务暂时不可用，请稍后重试。");
      }
    } finally {
      setIsChatting(false);
      void Promise.all([refreshSessions(), refreshMemory(sameView ? activeSessionId : undefined)]);
    }
  }

  const stateLabel = uiState === "recording" ? "正在聆听…" : uiState === "analyzing" ? "正在理解…" : uiState === "ready" ? "已整理好这段感受" : "等待聆听";

  const saveApiKey = async () => {
    try {
      await tauriInvoke("set_deepseek_key", { key: apiKeyDraft });
      setApiKeySaved(true);
      window.setTimeout(() => setSettingsOpen(false), 800);
    } catch {
      setApiKeySaved(false);
    }
  };

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" /><div className="ambient ambient-two" />
      <header className="topbar" data-tauri-drag-region={isDesktopShell ? "" : undefined}>
        <div className="brand-mark"><HeartHandshake size={20} /></div>
        <div className="brand-copy"><strong>心伴</strong><span>情绪陪伴智能体</span></div>
        <div className="header-actions">
          <div className="header-emotion" style={{ "--emotion": currentColor } as React.CSSProperties}><span />当前情绪：{currentEmotion}</div>
          <button
            className="profile-button"
            aria-label={isDesktopShell ? "设置" : "本地用户"}
            onClick={isDesktopShell
              ? () => {
                  setSettingsOpen(open => !open);
                  if (!settingsOpen) {
                    setApiKeySaved(false);
                    void tauriInvoke("get_deepseek_key").then(key => setApiKeyDraft(typeof key === "string" ? key : ""));
                  }
                }
              : undefined}
          ><UserRound size={17} /></button>
          {isDesktopShell && (
            <div className="window-controls">
              <button aria-label="最小化" onClick={() => void invokeWindowCommand("minimize")}><Minus size={14} /></button>
              <button aria-label="最大化" onClick={() => void invokeWindowCommand("toggle_maximize")}><Square size={12} /></button>
              <button aria-label="关闭" className="window-close" onClick={() => void invokeWindowCommand("close")}><X size={15} /></button>
            </div>
          )}
        </div>
        {isDesktopShell && settingsOpen && (
          <div className="settings-panel">
            <div className="settings-title">设置</div>
            <label htmlFor="deepseek-key">DeepSeek API Key</label>
            <input
              id="deepseek-key"
              type="password"
              autoComplete="off"
              value={apiKeyDraft}
              onChange={event => { setApiKeyDraft(event.target.value); setApiKeySaved(false); }}
              placeholder="sk-…"
            />
            <div className="settings-hint">保存后重启客户端生效；留空则沿用系统环境变量。</div>
            <button className="settings-save" onClick={() => void saveApiKey()}>{apiKeySaved ? "已保存 ✓" : "保存"}</button>
          </div>
        )}
      </header>

      <div className="app-grid">
        <aside className="left-sidebar">
          <div className="side-title">会话历史</div>
          <div className="session-list">
            {sessions.map((session) => (
              <div key={session.session_id} className={`session-item ${session.session_id === sessionId ? "active" : ""}`}>
                <button className="session-open" onClick={() => void loadSession(session.session_id)}>
                  <span><strong>{session.title}</strong><small><Clock3 size={10} />{sessionTime(session.updated_at)}</small></span>
                </button>
                <button
                  className="session-delete"
                  onClick={() => setPendingDelete(session)}
                  disabled={isChatting || uiState === "recording" || uiState === "analyzing"}
                  aria-label={`删除会话：${session.title}`}
                  title="删除会话"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}
            {!sessions.length && <div className="session-empty">{isLoadingSessions ? "正在读取会话…" : "还没有历史会话"}</div>}
          </div>
          <button className="new-session" onClick={startNewSession}><Plus size={14} />新建会话</button>
        </aside>

        <main className="main-stage">
          <section className="voice-stage">
            <VoiceOrb state={uiState} emotion={analysis.fusion_prediction} />
            <Waveform active={uiState === "recording" || uiState === "analyzing"} />
            <div className="state-copy"><strong>{stateLabel}</strong><span>{uiState === "recording" ? "再次点击麦克风结束录音" : "用文字、录音或已有音频，说说此刻的感受"}</span></div>
          </section>

          <Tabs.Root defaultValue="chat" className="tabs-root">
            <Tabs.List className="figma-tabs" aria-label="内容视图">
              <Tabs.Trigger value="chat"><HeartHandshake size={14} />对话</Tabs.Trigger>
              <Tabs.Trigger value="mood"><Activity size={14} />情绪</Tabs.Trigger>
            </Tabs.List>

            <Tabs.Content value="chat" className="chat-tab">
              <div
                className="messages-list"
                onScroll={(event) => {
                  const el = event.currentTarget;
                  stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
                }}
              >
                {!messages.some(message => message.role === "user") && (
                  <div className="first-load-hint">
                    首次录音或上传分析时，本地模型需要加载约 30–60 秒，按钮会持续转圈，属正常现象；之后的分析会明显变快。
                  </div>
                )}
                {messages.map((message) => (
                  <article key={message.id} className={`message-row ${message.role}`}>
                    <Avatar role={message.role} />
                    <div className="message-stack">
                      <div className="message-bubble">
                        <MessageText text={message.text} />
                        {message.role === "ai" && message.searchStatus && (
                          <div className={`search-evidence ${message.searchStatus}`}>
                            {message.searchStatus === "searching" && <><LoaderCircle size={13} />正在使用 DeepSeek 原生联网搜索</>}
                            {message.searchStatus === "success" && <><CheckCircle2 size={13} />{message.sourceCount ? `已联网检索 · ${message.sourceCount} 条可用来源` : "已使用 DeepSeek 原生联网搜索"}</>}
                            {message.searchStatus === "empty" && <><MicOff size={13} />联网搜索未获得可用来源</>}
                          </div>
                        )}
                        {message.audioUrl && <audio className="message-audio" controls preload="metadata" src={message.audioUrl} />}
                      </div>
                      <div className="message-meta"><span>{message.time}</span>{message.emotion && <span style={{ color: currentColor }}>{message.emotion}</span>}</div>
                    </div>
                  </article>
                ))}
                {uiState === "analyzing" && <article className="message-row ai"><Avatar role="ai" /><div className="typing-bubble"><span /><span /><span /></div></article>}
                <div ref={messagesEndRef} />
              </div>

              {!backendOnline && <div className="error-banner" role="status"><MicOff size={16} /><span>无法连接本地后端服务，请确认后端已启动后重试</span></div>}
              {error && <div className="error-banner" role="alert"><MicOff size={16} /><span>{error}</span></div>}
              <div className="figma-composer">
                <input ref={fileInputRef} className="sr-only" type="file" accept={ACCEPTED_AUDIO_EXTENSIONS} onChange={handleFileChange} />
                <button className={`round-action mic-action ${uiState === "recording" ? "recording" : ""}`} onClick={toggleRecording} disabled={uiState === "analyzing"} aria-label={uiState === "recording" ? "停止录音并分析" : "开始麦克风录音"}>
                  {uiState === "recording" ? <MicOff size={19} /> : uiState === "analyzing" ? <LoaderCircle className="spin" size={19} /> : <Mic size={19} />}
                </button>
                <div className="text-input-shell">
                  <button className="upload-inline" onClick={() => fileInputRef.current?.click()} disabled={uiState === "recording" || uiState === "analyzing"} aria-label="上传已有录音或音频文件"><Upload size={17} /></button>
                  <input
                    value={inputText}
                    onChange={(event) => setInputText(event.target.value)}
                    onKeyDown={(event) => {
                      // During IME composition Enter confirms the candidate
                      // text and must not send the message.
                      if (event.key === "Enter" && !event.nativeEvent.isComposing) void sendTextMessage();
                    }}
                    placeholder={isChatting ? "正在回复…（可以继续输入下一条）" : "用文字倾诉，或按麦克风说话…"}
                  />
                  <span className="format-hint">WAV · MP3 · M4A · FLAC · WEBM</span>
                </div>
                <button className="round-action send-action" onClick={() => void sendTextMessage()} disabled={!inputText.trim() || isChatting} aria-label="发送文字消息">{isChatting ? <LoaderCircle className="spin" size={17} /> : <Send size={17} />}</button>
              </div>
            </Tabs.Content>

            <Tabs.Content value="mood" className="mood-tab">
              <section className="mood-overview">
                <div className="mood-ring" style={{ "--emotion": currentColor } as React.CSSProperties}><Activity size={22} /></div>
                <div><small>本次情绪概览</small><strong>{currentEmotion}</strong><p>{analysis.fusion_prediction ? `融合置信度 ${formatPercent(analysis.fusion_confidence)}` : "完成一次语音分析后显示真实数据"}</p></div>
              </section>
              <section className="mood-card">
                <div className="panel-heading"><Activity size={15} />单次语音窗口曲线</div>
                <EmotionCurve analysis={analysis} />
              </section>
              <div className="mood-columns">
                <section className="mood-card"><div className="panel-heading"><Sparkles size={15} />关键词线索</div><div className="chip-list">{keywords.length ? keywords.map((item, index) => <span key={index}>{evidenceText(item)}</span>) : <span>暂无真实数据</span>}</div></section>
                <section className="mood-card"><div className="panel-heading"><ChevronRight size={15} />可能原因</div><div className="reason-list">{reasons.length ? reasons.slice(0, 3).map((item, index) => <p key={index}>{evidenceText(item)}</p>) : <p>完成分析后显示原因线索</p>}</div></section>
              </div>
              <section className="mood-card long-term-card">
                <div className="panel-heading">
                  <Waves size={15} />跨会话长期情绪趋势
                  <div className="trend-range" role="group" aria-label="趋势时间范围">
                    <button className={trendRange === "week" ? "active" : ""} onClick={() => void switchTrendRange("week")} disabled={isLoadingTrend}>近7天</button>
                    <button className={trendRange === "month" ? "active" : ""} onClick={() => void switchTrendRange("month")} disabled={isLoadingTrend}>近30天</button>
                  </div>
                </div>
                <LongTermTrend trend={memorySummary?.long_term.trend} />
                {trendError && <p className="trend-error" role="alert">{trendError}</p>}
                <button
                  className="memory-clear"
                  onClick={() => setPendingClearMemory(true)}
                  disabled={isChatting || uiState === "recording" || uiState === "analyzing"}
                >
                  <Trash2 size={13} />清空长期记忆
                </button>
              </section>
              <div className="mood-columns memory-columns">
                <section className="mood-card">
                  <div className="panel-heading"><Sparkles size={15} />常见触发因素</div>
                  <div className="chip-list">
                    {memorySummary?.long_term.trend.common_triggers.length
                      ? memorySummary.long_term.trend.common_triggers.map((item) => <span key={item.text}>{item.text} · {item.count}</span>)
                      : <span>随真实语音分析逐步积累</span>}
                  </div>
                </section>
                <section className="mood-card">
                  <div className="panel-heading"><HeartHandshake size={15} />已确认陪伴偏好</div>
                  <div className="reason-list">
                    {memorySummary?.long_term.preferences.length
                      ? memorySummary.long_term.preferences.map((item) => <p key={item.key}>{item.value}</p>)
                      : <p>只有你明确表达后才会保存偏好</p>}
                  </div>
                </section>
              </div>
              <p className="memory-safety-note">{memorySummary?.safety_note || "记忆只保存在后端本地数据库中，不用于医疗或心理诊断。"}</p>
            </Tabs.Content>
          </Tabs.Root>
        </main>

        <aside className="right-sidebar">
          <div className="side-title">情感分析</div>
          <section className="current-emotion" style={{ "--emotion": currentColor, "--emotion-glow": `${currentColor}33` } as React.CSSProperties}>
            <div><span>{manualEmotion ? "当前手动标注" : "当前识别情绪"}</span><strong>{currentEmotion}</strong></div>
            {confidenceRows.map(([label, value]) => <div className="metric-row" key={label}><span>{label}</span><small>{value ? formatPercent(value) : "—"}</small><div><i style={{ width: `${value * 100}%` }} /></div></div>)}
          </section>

          <section className="quick-emotions">
            <span className="panel-label">快速标记情绪</span>
            <small className="quick-emotions-hint">{manualEmotion ? "已手动标注，再次点击该标签可取消" : "点击标签可覆盖当前识别结果"}</small>
            <div>{quickEmotions.map(([label, color]) => <button key={label} className={manualEmotion === label ? "active" : ""} style={{ "--emotion": color } as React.CSSProperties} onClick={() => toggleManualEmotion(label)} aria-pressed={manualEmotion === label}>{label}</button>)}</div>
          </section>

          <section className="affirmation-card"><span className="panel-label">今日心语</span><p>“你不必假装一切都好。<br />允许自己感受，<br />是勇气的一种形式。”</p></section>

          <section className="comfort-tools">
            <span className="panel-label">舒缓工具</span>
            <button onClick={() => setBreathOpen(true)}>
              <Wind size={18} /><span><strong>呼吸练习</strong><small>4-7-8 放松呼吸法</small></span>
            </button>
            <button
              className={noiseScene ? "tool-active" : ""}
              onClick={() => setNoisePanelOpen((open) => !open)}
              aria-expanded={noisePanelOpen}
            >
              <Music2 size={18} />
              <span><strong>白噪音</strong><small>{noiseScene ? `正在播放：${noiseSceneMeta.find((scene) => scene.key === noiseScene)?.label}` : "雨声 · 海浪 · 森林"}</small></span>
              {noiseScene && <span className="noise-live-dot" aria-hidden="true" />}
            </button>
            {noisePanelOpen && (
              <div className="noise-panel">
                <div className="noise-scenes" role="group" aria-label="白噪音场景">
                  {noiseSceneMeta.map(({ key, label, icon: Icon }) => (
                    <button
                      key={key}
                      className={noiseScene === key ? "active" : ""}
                      onClick={() => toggleNoiseScene(key)}
                      aria-pressed={noiseScene === key}
                    >
                      <Icon size={16} />{label}
                    </button>
                  ))}
                </div>
                <label className="noise-volume">
                  <Volume2 size={13} />
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={noiseVolume}
                    onChange={(event) => changeNoiseVolume(Number(event.target.value))}
                    aria-label="白噪音音量"
                  />
                  <span>{Math.round(noiseVolume * 100)}%</span>
                </label>
              </div>
            )}
            <button onClick={openDiary}>
              <NotebookPen size={18} /><span><strong>情绪日记</strong><small>记录你的感受</small></span>
            </button>
          </section>

          <section className="analysis-source"><FileAudio size={15} /><span>{result ? <><strong>真实语音分析已接入</strong><small>声学 · ASR · 多模态融合</small></> : <><strong>等待语音输入</strong><small>录音或上传音频后显示结果</small></>}</span>{result && <CheckCircle2 size={15} />}</section>
        </aside>
      </div>

      {pendingDelete && (
        <div className="dialog-backdrop" onMouseDown={(event) => {
          if (event.currentTarget === event.target && !isDeletingSession) setPendingDelete(null);
        }}>
          <section className="delete-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-dialog-title" aria-describedby="delete-dialog-description">
            <div className="dialog-icon"><AlertTriangle size={19} /></div>
            <div className="dialog-copy">
              <h2 id="delete-dialog-title">删除这段会话？</h2>
              <p id="delete-dialog-description">
                该会话的聊天记录、工具调用记录，以及与该会话关联的长期情绪事件都会从本地服务器永久删除。
              </p>
              <small>用户级已确认的陪伴偏好不会随本次会话删除。此操作不可撤销。</small>
            </div>
            <div className="dialog-actions">
              <button className="dialog-cancel" onClick={() => setPendingDelete(null)} disabled={isDeletingSession} autoFocus>取消</button>
              <button className="dialog-confirm" onClick={() => void confirmDeleteSession()} disabled={isDeletingSession}>
                {isDeletingSession ? <><LoaderCircle className="spin" size={14} />正在删除</> : <><Trash2 size={14} />确认删除</>}
              </button>
            </div>
          </section>
        </div>
      )}

      {pendingClearMemory && (
        <div className="dialog-backdrop" onMouseDown={(event) => {
          if (event.currentTarget === event.target && !isClearingMemory) setPendingClearMemory(false);
        }}>
          <section className="delete-dialog" role="dialog" aria-modal="true" aria-labelledby="clear-memory-title" aria-describedby="clear-memory-description">
            <div className="dialog-icon"><AlertTriangle size={19} /></div>
            <div className="dialog-copy">
              <h2 id="clear-memory-title">清空全部长期记忆？</h2>
              <p id="clear-memory-description">
                将永久删除所有长期情绪事件、已确认的陪伴偏好，以及全部会话历史，聊天视图会回到新会话。
              </p>
              <small>此操作不可撤销。</small>
            </div>
            {clearMemoryError && <p className="dialog-error" role="alert">{clearMemoryError}</p>}
            <div className="dialog-actions">
              <button className="dialog-cancel" onClick={() => setPendingClearMemory(false)} disabled={isClearingMemory} autoFocus>取消</button>
              <button className="dialog-confirm" onClick={() => void confirmClearMemory()} disabled={isClearingMemory}>
                {isClearingMemory ? <><LoaderCircle className="spin" size={14} />正在清空</> : <><Trash2 size={14} />确认清空</>}
              </button>
            </div>
          </section>
        </div>
      )}

      {diaryOpen && (
        <div className="dialog-backdrop" onMouseDown={(event) => {
          if (event.currentTarget === event.target && !isSavingDiary) setDiaryOpen(false);
        }}>
          <section className="diary-dialog" role="dialog" aria-modal="true" aria-labelledby="diary-dialog-title">
            <div className="dialog-copy">
              <h2 id="diary-dialog-title">情绪日记</h2>
              <p>写几句此刻的感受或今天发生的事，会存进本地长期记忆，帮助我更懂你。</p>
            </div>
            <textarea
              className="diary-textarea"
              value={diaryText}
              maxLength={1000}
              onChange={(event) => setDiaryText(event.target.value)}
              placeholder="今天发生了什么？此刻感觉怎么样？"
              autoFocus
              disabled={isSavingDiary}
            />
            <small className="diary-counter">{diaryText.length} / 1000</small>
            <div className="diary-chips" role="group" aria-label="给这篇日记选一个情绪">
              {quickEmotions.map(([label, color]) => (
                <button
                  key={label}
                  className={diaryEmotion === label ? "active" : ""}
                  style={{ "--emotion": color } as React.CSSProperties}
                  onClick={() => setDiaryEmotion((current) => current === label ? null : label)}
                  aria-pressed={diaryEmotion === label}
                  disabled={isSavingDiary}
                >{label}</button>
              ))}
            </div>
            {diaryError && <p className="dialog-error" role="alert">{diaryError}</p>}
            <div className="dialog-actions">
              <button className="dialog-cancel" onClick={() => setDiaryOpen(false)} disabled={isSavingDiary}>取消</button>
              <button className="dialog-confirm soft-confirm" onClick={() => void submitDiary()} disabled={isSavingDiary || !diaryText.trim()}>
                {isSavingDiary ? <><LoaderCircle className="spin" size={14} />正在保存</> : <><NotebookPen size={14} />存入长期记忆</>}
              </button>
            </div>
          </section>
        </div>
      )}

      {breathOpen && <BreathingDialog onClose={() => setBreathOpen(false)} />}

      {notice && <div className="toast-notice" role="status" aria-live="polite"><CheckCircle2 size={15} />{notice}</div>}
    </div>
  );
}
