import { synthesizeSpeech } from "@emo/api-client/api";

export type SpeechState = { messageId: number; loading: boolean } | null;

export function splitSpeechText(text: string, flush = false) {
  // Match emoji sequences without treating ordinary digits as emoji.
  text = text.replace(/[#*0-9]\uFE0F?\u20E3|[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}\u200D\uFE0E\uFE0F\u{E0020}-\u{E007F}]/gu, "");
  const segments: string[] = [];
  while (text) {
    const boundary = text.search(/[。！？!?；;\n]/);
    const length = boundary >= 0 && boundary < 80 ? boundary + 1 : text.length >= 80 ? 80 : flush ? text.length : 0;
    if (!length) break;
    const segment = text.slice(0, length).replace(/[*#`]/g, "").trim();
    if (segment) segments.push(segment);
    text = text.slice(length);
  }
  return { segments, rest: text };
}

type AudioResult = { blob: Blob; error?: never } | { blob?: never; error: unknown };

export class SpeechQueue {
  private controller: AbortController | null = null;
  private messageId: number | null = null;
  private buffer = "";
  private pending: string[] = [];
  private prepared: Promise<AudioResult>[] = [];
  private running = false;
  private finished = false;

  constructor(private onState: (state: SpeechState) => void, private onError: (message: string) => void) {}

  start(messageId: number) {
    this.stop();
    this.onError("");
    this.controller = new AbortController();
    this.messageId = messageId;
    this.onState({ messageId, loading: true });
  }

  append(messageId: number, text: string) {
    if (this.messageId !== messageId || this.finished) return;
    const { segments, rest } = splitSpeechText(this.buffer + text);
    this.buffer = rest;
    this.pending.push(...segments);
    this.prefetch();
    void this.pump();
  }

  finish(messageId: number) {
    if (this.messageId !== messageId) return;
    this.pending.push(...splitSpeechText(this.buffer, true).segments);
    this.buffer = "";
    this.finished = true;
    this.prefetch();
    void this.pump();
  }

  stop(messageId?: number) {
    if (messageId !== undefined && this.messageId !== messageId) return;
    this.controller?.abort();
    this.controller = null;
    this.messageId = null;
    this.buffer = "";
    this.pending = [];
    this.prepared = [];
    this.running = false;
    this.finished = false;
    this.onState(null);
  }

  private prefetch() {
    if (!this.controller || this.prepared.length || !this.pending.length) return;
    this.prepared.push(synthesizeSpeech(this.pending.shift()!, this.controller.signal)
      .then((blob): AudioResult => ({ blob }), (error): AudioResult => ({ error })));
  }

  private async pump() {
    if (this.running || !this.controller || this.messageId === null) return;
    const controller = this.controller;
    const messageId = this.messageId;
    this.running = true;
    try {
      while (!controller.signal.aborted) {
        this.prefetch();
        const next = this.prepared.shift();
        if (!next) break;
        this.prefetch();
        this.onState({ messageId, loading: true });
        const result = await next;
        if (controller.signal.aborted) return;
        if (result.error !== undefined) throw result.error;
        await this.play(result.blob!, controller, messageId);
      }
      if (!controller.signal.aborted && this.finished) this.stop();
    } catch (error) {
      if (controller.signal.aborted) return;
      this.stop();
      this.onError(error instanceof TypeError ? "无法连接语音服务，请检查网络后重试" : error instanceof Error ? error.message : "语音播放失败，请重新点击朗读");
    } finally {
      if (this.controller === controller) this.running = false;
    }
  }

  private play(blob: Blob, controller: AbortController, messageId: number): Promise<void> {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      let settled = false;
      const finish = (error?: Error) => {
        if (settled) return;
        settled = true;
        controller.signal.removeEventListener("abort", cancel);
        audio.onended = null;
        audio.onerror = null;
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
        URL.revokeObjectURL(url);
        if (error) reject(error);
        else resolve();
      };
      const cancel = () => finish();
      controller.signal.addEventListener("abort", cancel, { once: true });
      audio.onended = () => finish();
      audio.onerror = () => finish(new Error("语音播放失败，请重新点击朗读"));
      void audio.play().then(() => {
        if (!settled && !controller.signal.aborted) this.onState({ messageId, loading: false });
      }, () => finish(new Error("语音无法播放，请点击回复下方的朗读按钮重试")));
    });
  }
}
