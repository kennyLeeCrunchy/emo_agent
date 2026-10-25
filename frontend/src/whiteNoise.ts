export type NoiseScene = "rain" | "waves" | "forest";

function createNoiseBuffer(ctx: AudioContext, kind: "white" | "brown"): AudioBuffer {
  const length = ctx.sampleRate * 2;
  const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  if (kind === "white") {
    for (let i = 0; i < length; i += 1) data[i] = Math.random() * 2 - 1;
  } else {
    let last = 0;
    for (let i = 0; i < length; i += 1) {
      const white = Math.random() * 2 - 1;
      last = (last + 0.02 * white) / 1.02;
      data[i] = last * 3.2;
    }
  }
  return buffer;
}

export class AmbientNoiseEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private sceneGain: GainNode | null = null;
  private sources: AudioScheduledSourceNode[] = [];
  private timers: number[] = [];
  private current: NoiseScene | null = null;
  private volume = 0.6;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const ctor = window.AudioContext
        || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!ctor) throw new Error("当前浏览器不支持网页音频播放");
      this.ctx = new ctor();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.volume;
      this.master.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  private loopNoise(kind: "white" | "brown"): AudioBufferSourceNode {
    const ctx = this.ctx!;
    const source = ctx.createBufferSource();
    source.buffer = createNoiseBuffer(ctx, kind);
    source.loop = true;
    source.start();
    this.sources.push(source);
    return source;
  }

  private filter(type: BiquadFilterType, frequency: number): BiquadFilterNode {
    const filter = this.ctx!.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = frequency;
    return filter;
  }

  private lfo(frequency: number, depth: number, target: AudioParam): OscillatorNode {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.frequency.value = frequency;
    gain.gain.value = depth;
    osc.connect(gain);
    gain.connect(target);
    osc.start();
    this.sources.push(osc);
    return osc;
  }

  private buildRain(sceneGain: GainNode): void {
    const ctx = this.ctx!;
    const highpass = this.filter("highpass", 500);
    const lowpass = this.filter("lowpass", 5200);
    const level = ctx.createGain();
    level.gain.value = 0.5;
    this.loopNoise("white").connect(highpass);
    highpass.connect(lowpass);
    lowpass.connect(level);
    level.connect(sceneGain);
    this.lfo(0.15, 0.05, level.gain);
  }

  private buildWaves(sceneGain: GainNode): void {
    const ctx = this.ctx!;
    const highpass = this.filter("highpass", 70);
    const lowpass = this.filter("lowpass", 480);
    const swell = ctx.createGain();
    swell.gain.value = 0.34;
    this.loopNoise("brown").connect(highpass);
    highpass.connect(lowpass);
    lowpass.connect(swell);
    swell.connect(sceneGain);
    this.lfo(0.07, 0.22, swell.gain);
    this.lfo(0.043, 0.1, swell.gain);
  }

  private buildForest(sceneGain: GainNode): void {
    const ctx = this.ctx!;
    const lowpass = this.filter("lowpass", 420);
    const level = ctx.createGain();
    level.gain.value = 0.09;
    this.loopNoise("white").connect(lowpass);
    lowpass.connect(level);
    level.connect(sceneGain);
    this.lfo(0.06, 0.05, level.gain);
    this.scheduleBird();
  }

  private scheduleBird(): void {
    this.timers.push(window.setTimeout(() => {
      this.chirp();
      this.scheduleBird();
    }, 1600 + Math.random() * 4200));
  }

  private chirp(): void {
    const ctx = this.ctx!;
    if (!this.sceneGain) return;
    const osc = ctx.createOscillator();
    const envelope = ctx.createGain();
    const panner = ctx.createStereoPanner();
    osc.type = "sine";
    const base = 2100 + Math.random() * 1000;
    const syllables = 2 + Math.floor(Math.random() * 3);
    let time = ctx.currentTime + 0.05;
    for (let s = 0; s < syllables; s += 1) {
      const peak = 0.1 + Math.random() * 0.06;
      osc.frequency.setValueAtTime(base + Math.random() * 300, time);
      osc.frequency.exponentialRampToValueAtTime((base + Math.random() * 300) * 1.3, time + 0.05);
      osc.frequency.exponentialRampToValueAtTime(base * 0.85, time + 0.11);
      envelope.gain.linearRampToValueAtTime(peak, time + 0.02);
      envelope.gain.linearRampToValueAtTime(0, time + 0.13);
      time += 0.17 + Math.random() * 0.09;
    }
    panner.pan.value = Math.random() * 1.6 - 0.8;
    osc.connect(envelope);
    envelope.connect(panner);
    panner.connect(this.sceneGain);
    osc.start(ctx.currentTime + 0.05);
    osc.stop(time + 0.1);
    osc.onended = () => {
      osc.disconnect();
      envelope.disconnect();
      panner.disconnect();
    };
  }

  async play(scene: NoiseScene): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") await ctx.resume();
    if (this.current === scene) return;
    this.stopCurrent();
    this.current = scene;
    const sceneGain = ctx.createGain();
    sceneGain.gain.setValueAtTime(0, ctx.currentTime);
    sceneGain.connect(this.master!);
    this.sceneGain = sceneGain;
    if (scene === "rain") this.buildRain(sceneGain);
    else if (scene === "waves") this.buildWaves(sceneGain);
    else this.buildForest(sceneGain);
    sceneGain.gain.linearRampToValueAtTime(1, ctx.currentTime + 0.9);
  }

  stop(): void {
    this.stopCurrent();
  }

  setVolume(volume: number): void {
    this.volume = Math.max(0, Math.min(1, volume));
    if (this.ctx && this.master) {
      this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.05);
    }
  }

  private stopCurrent(): void {
    if (!this.ctx) return;
    this.timers.forEach((id) => window.clearTimeout(id));
    this.timers = [];
    const gain = this.sceneGain;
    const sources = this.sources;
    this.sceneGain = null;
    this.sources = [];
    this.current = null;
    if (gain) {
      const now = this.ctx.currentTime;
      gain.gain.cancelScheduledValues(now);
      gain.gain.setValueAtTime(gain.gain.value, now);
      gain.gain.linearRampToValueAtTime(0, now + 0.4);
    }
    window.setTimeout(() => {
      sources.forEach((source) => {
        try {
          source.stop();
        } catch {
          // 已停止的节点忽略
        }
        source.disconnect();
      });
      gain?.disconnect();
    }, 480);
  }
}

export const ambientNoise = new AmbientNoiseEngine();
