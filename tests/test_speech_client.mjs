import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, mock, test } from "node:test";
import ts from "typescript";

function compile(source) {
  const code = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
  return `data:text/javascript;base64,${Buffer.from(code).toString("base64")}`;
}

const recording = compile(readFileSync(new URL("../packages/api-client/src/recording.ts", import.meta.url), "utf8"));
const api = readFileSync(new URL("../packages/api-client/src/api.ts", import.meta.url), "utf8")
  .replace('from "./recording"', `from "${recording}"`);
const apiUrl = compile(api);
const { synthesizeSpeech, streamAgentChat, analyzeAudioBlob, AgentStreamError } = await import(apiUrl);
const speechSource = readFileSync(new URL("../packages/app/src/speech.ts", import.meta.url), "utf8")
  .replace('from "@emo/api-client/api"', `from "${apiUrl}"`);
const { SpeechQueue, splitSpeechText } = await import(compile(speechSource));
afterEach(() => mock.restoreAll());

test("speech posts the selected text and returns playable audio", async () => {
  const controller = new AbortController();
  mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url, "/api/tts");
    assert.equal(request.method, "POST");
    assert.equal(request.headers["Content-Type"], "application/json");
    assert.deepEqual(JSON.parse(request.body), { text: "你好" });
    assert.equal(request.signal, controller.signal);
    return new Response("audio", { headers: { "Content-Type": "audio/mpeg" } });
  });
  const audio = await synthesizeSpeech("你好", controller.signal);
  assert.equal(audio.type, "audio/mpeg");
  assert.equal(await audio.text(), "audio");
});

test("speech preserves the backend's actionable failure message", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ message: "语音生成超时，请稍后重试" }, { status: 504 }));
  await assert.rejects(synthesizeSpeech("你好", new AbortController().signal), /语音生成超时/);
});

test("a crashed backend still produces a readable error", async () => {
  mock.method(globalThis, "fetch", async () => new Response("<html>Error</html>", { status: 500 }));
  await assert.rejects(synthesizeSpeech("你好", new AbortController().signal), /语音生成失败/);
});

for (const [name, body, type] of [["empty audio", "", "audio/mpeg"], ["HTML", "not audio", "text/html"]]) {
  test(`speech rejects ${name} instead of trying to play it`, async () => {
    mock.method(globalThis, "fetch", async () => new Response(body, { headers: { "Content-Type": type } }));
    await assert.rejects(synthesizeSpeech("你好", new AbortController().signal), /语音服务返回异常/);
  });
}

test("cancelling speech aborts the pending audio request", async () => {
  const controller = new AbortController();
  mock.method(globalThis, "fetch", (_url, { signal }) => new Promise((_resolve, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  }));
  const result = synthesizeSpeech("你好", controller.signal);
  controller.abort();
  await assert.rejects(result, { name: "AbortError" });
});

const tick = () => new Promise(setImmediate);
const frame = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

test("sentence splitting waits for boundaries and flushes the final tail", () => {
  assert.deepEqual(splitSpeechText("先慢慢呼吸。接下来"), { segments: ["先慢慢呼吸。"], rest: "接下来" });
  assert.deepEqual(splitSpeechText("接下来", true), { segments: ["接下来"], rest: "" });
  assert.equal(splitSpeechText("字".repeat(81)).segments[0].length, 80);
  assert.deepEqual(splitSpeechText("**你好**！\n"), { segments: ["你好！"], rest: "" });
});

function speechHarness() {
  const audios = [], states = [], errors = [], requests = [], revoked = [];
  class Audio {
    constructor(src) { this.src = src; this.paused = false; audios.push(this); }
    play() { return Promise.resolve(); }
    pause() { this.paused = true; }
    removeAttribute() {}
    load() {}
  }
  const original = globalThis.Audio;
  globalThis.Audio = Audio;
  mock.method(URL, "createObjectURL", (blob) => `blob:${blob.size}`);
  mock.method(URL, "revokeObjectURL", (url) => revoked.push(url));
  mock.method(globalThis, "fetch", (_url, request) => new Promise((resolve, reject) => {
    requests.push({ request, resolve: (text) => resolve(new Response(text, { headers: { "Content-Type": "audio/mpeg" } })), reject });
  }));
  const queue = new SpeechQueue((state) => states.push(state), (error) => errors.push(error));
  return { queue, audios, states, errors, requests, revoked, cleanup: () => { queue.stop(); globalThis.Audio = original; } };
}

test("speech omits emoji sequences while keeping numbers, punctuation and chat text", async () => {
  const original = "你好😊👩🏽‍💻❤️🇨🇳1️⃣！今天走了123步，完成50%。";
  assert.deepEqual(splitSpeechText(original, true), {
    segments: ["你好！", "今天走了123步，完成50%。"], rest: ""
  });
  assert.deepEqual(splitSpeechText("😊👨‍👩‍👧‍👦👍🏽🏳️‍🌈", true), { segments: [], rest: "" });
  const h = speechHarness();
  try {
    h.queue.start(1);
    h.queue.append(1, "😊");
    h.queue.finish(1);
    assert.equal(h.requests.length, 0);
    assert.equal(h.states.at(-1), null);
    h.queue.start(2);
    h.queue.append(2, "你好😊。");
    h.queue.finish(2);
    assert.deepEqual(JSON.parse(h.requests[0].request.body), { text: "你好。" });
    h.requests[0].resolve("audio");
    await tick();
  } finally { h.cleanup(); }
});

test("speech prefetches one sentence and plays out-of-order responses in text order", async () => {
  const h = speechHarness();
  try {
    h.queue.start(1);
    h.queue.append(1, "第一句。第二句。第三句。");
    h.queue.finish(1);
    assert.equal(h.requests.length, 2);
    h.requests[1].resolve("second");
    await tick();
    assert.equal(h.audios.length, 0);
    h.requests[0].resolve("one");
    await tick();
    assert.equal(h.audios[0].src, "blob:3");
    assert.equal(h.requests.length, 2);
    h.audios[0].onended();
    await tick();
    assert.equal(h.audios[1].src, "blob:6");
    assert.equal(h.requests.length, 3);
    h.requests[2].resolve("third");
    h.audios[1].onended();
    await tick();
    assert.equal(h.audios[2].src, "blob:5");
    h.audios[2].onended();
    await tick();
    assert.equal(h.states.at(-1), null);
    assert.equal(h.revoked.length, 3);
  } finally { h.cleanup(); }
});

test("stopping speech discards late audio and ignores later tokens from the old message", async () => {
  const h = speechHarness();
  try {
    h.queue.start(1);
    h.queue.append(1, "旧回复。");
    h.queue.stop();
    assert.equal(h.requests[0].request.signal.aborted, true);
    h.queue.start(2);
    h.queue.append(1, "迟到的句子。");
    h.queue.finish(1);
    h.requests[0].resolve("old");
    await tick();
    assert.equal(h.audios.length, 0);
    assert.equal(h.requests.length, 1);
    h.queue.append(2, "新回复。");
    h.queue.finish(2);
    h.requests[1].resolve("new");
    await tick();
    assert.equal(h.audios.length, 1);
    assert.equal(h.states.at(-1).messageId, 2);
    h.queue.stop();
    assert.equal(h.audios[0].paused, true);
    assert.equal(h.revoked.length, 1);
  } finally { h.cleanup(); }
});

test("a failed prefetched sentence ends speech with a Chinese error", async () => {
  const h = speechHarness();
  try {
    h.queue.start(1);
    h.queue.append(1, "第一句。第二句。第三句。");
    h.requests[1].reject(new TypeError("Failed to fetch"));
    h.requests[0].resolve("first");
    await tick();
    h.audios[0].onended();
    await tick();
    assert.equal(h.states.at(-1), null);
    assert.equal(h.errors.at(-1), "无法连接语音服务，请检查网络后重试");
    assert.equal(h.requests.every((r) => r.request.signal.aborted), true);
  } finally { h.cleanup(); }
});

test("SSE decodes split UTF-8, CRLF frames, tool events, and terminal frame without blank line", async () => {
  const encoder = new TextEncoder();
  const text = frame("session", { session_id: "s1" })
    + frame("tool_start", { name: "detect_emotion" })
    + frame("delta", { text: "你好。" })
    + frame("final", { ok: true, session_id: "s1", response: "你好。", tool_calls: [] }) + frame("done", { ok: true }).trimEnd();
  const bytes = encoder.encode(text.replaceAll("\n", "\r\n"));
  mock.method(globalThis, "fetch", async (_url, request) => {
    assert.ok(request.signal);
    return new Response(new ReadableStream({ start(controller) {
      for (let i = 0; i < bytes.length; i += 2) controller.enqueue(bytes.slice(i, i + 2));
      controller.close();
    } }));
  });
  const deltas = [], sessions = [], tools = [];
  const result = await streamAgentChat({ message: "你好" }, (text) => deltas.push(text), (event) => tools.push(event), {
    signal: new AbortController().signal, onSession: (session) => sessions.push(session)
  });
  assert.deepEqual(deltas, ["你好。"]);
  assert.deepEqual(sessions, ["s1"]);
  assert.deepEqual(tools, ["tool_start"]);
  assert.equal(result.response, "你好。");
});

test("mid-stream failure preserves partial text and forbids a second request", async () => {
  let requests = 0;
  mock.method(globalThis, "fetch", async () => {
    requests += 1;
    return new Response(frame("session", { session_id: "s1" }) + frame("delta", { text: "第一句。" }) + frame("error", { message: "回复中断，请稍后重试" }));
  });
  const deltas = [];
  await assert.rejects(streamAgentChat({ message: "你好" }, (text) => deltas.push(text)), (error) => {
    assert.ok(error instanceof AgentStreamError);
    assert.equal(error.canRetry, false);
    assert.match(error.message, /回复中断/);
    return true;
  });
  assert.deepEqual(deltas, ["第一句。"]);
  assert.equal(requests, 1);
});

test("stream EOF without final and malformed JSON are visible failures", async () => {
  for (const suffix of ["", "event: delta\ndata: {bad}\n\n"]) {
    mock.method(globalThis, "fetch", async () => new Response(frame("session", { session_id: "s1" }) + suffix));
    await assert.rejects(streamAgentChat({ message: "你好" }, () => {}), (error) => !error.canRetry && /响应不完整|回复中断/.test(error.message));
    mock.restoreAll();
  }
});

test("audio uploads consume analysis and text deltas from the same SSE request", async () => {
  const analysis = { ok: true, session_id: "s1", audio_url: "/api/audio/s1/a.wav", analysis: { asr_text: "我有点累。" } };
  let requests = 0;
  mock.method(globalThis, "fetch", async (_url, request) => {
    requests += 1;
    assert.equal(request.headers.Accept, "text/event-stream");
    assert.ok(request.signal);
    return new Response(frame("analysis", analysis) + frame("session", { session_id: "s1" })
      + frame("delta", { text: "我们慢慢聊。" }) + frame("final", { ok: true, session_id: "s1", response: "我们慢慢聊。", provider: "deepseek", tool_calls: [] }) + frame("done", { ok: true }), {
      headers: { "Content-Type": "text/event-stream" }
    });
  });
  const received = [], deltas = [];
  const result = await analyzeAudioBlob(new Blob(["wav"], { type: "audio/wav" }), "clip.wav", { userId: "u1" }, {
    signal: new AbortController().signal, onAnalysis: (data) => received.push(data), onDelta: (text) => deltas.push(text)
  });
  assert.equal(requests, 1);
  assert.deepEqual(received, [analysis]);
  assert.deepEqual(deltas, ["我们慢慢聊。"]);
  assert.equal(result.agent_feedback.companion_response, "我们慢慢聊。");
  assert.equal(result.audio_url, analysis.audio_url);
});

test("cancelled audio upload never retries the raw upload path", async () => {
  const controller = new AbortController();
  let requests = 0;
  mock.method(globalThis, "fetch", (_url, { signal }) => new Promise((_resolve, reject) => {
    requests += 1;
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  }));
  const result = analyzeAudioBlob(new Blob(["wav"], { type: "audio/wav" }), "clip.wav", undefined, {
    signal: controller.signal, onDelta: () => {}
  });
  controller.abort();
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(requests, 1);
});

test("speech resumes as new text arrives and flushes a tail without punctuation", async () => {
  const h = speechHarness();
  try {
    h.queue.start(1);
    h.queue.append(1, "第一句。");
    h.requests[0].resolve("first");
    await tick();
    h.audios[0].onended();
    await tick();
    h.queue.append(1, "最后半句");
    assert.equal(h.requests.length, 1);
    h.queue.finish(1);
    assert.equal(h.requests.length, 2);
    h.requests[1].resolve("last");
    await tick();
    h.audios[1].onended();
    await tick();
    assert.equal(h.states.at(-1), null);
  } finally { h.cleanup(); }
});

test("JSON retry is allowed only when the stream endpoint is unsupported", async () => {
  for (const status of [404, 405, 429, 500]) {
    mock.method(globalThis, "fetch", async () => Response.json({ message: "服务暂时不可用" }, { status }));
    await assert.rejects(streamAgentChat({ message: "你好" }, () => {}), (error) => error.canRetry === (status === 404 || status === 405));
    mock.restoreAll();
  }
  mock.method(globalThis, "fetch", async () => { throw new TypeError("Failed to fetch"); });
  await assert.rejects(streamAgentChat({ message: "你好" }, () => {}), (error) => error instanceof AgentStreamError && !error.canRetry && /无法连接/.test(error.message));
});

test("rate limits and daily quotas produce actionable Chinese messages", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ message: "Too many requests" }, { status: 429 }));
  await assert.rejects(synthesizeSpeech("你好", new AbortController().signal), /语音请求过于频繁/);
  mock.restoreAll();
  mock.method(globalThis, "fetch", async () => Response.json({ error: "llm_daily_quota_exceeded", message: "Daily trial quota reached" }, { status: 429 }));
  await assert.rejects(streamAgentChat({ message: "你好" }, () => {}), /今日对话额度已用完/);
});


test("final without done is interrupted, and done without final is invalid", async () => {
  for (const body of [frame("final", { ok: true, response: "partial final", session_id: "s" }), frame("done", { ok: true })]) {
    mock.method(globalThis, "fetch", async () => new Response(body));
    await assert.rejects(streamAgentChat({ message: "hello" }, () => {}), /响应不完整/);
    mock.restoreAll();
  }
});


test("done completes the reply even if the server leaves the connection open", async () => {
  let cancelled = false;
  mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
    start(c) { c.enqueue(new TextEncoder().encode(frame("final", { ok: true, response: "finished", session_id: "s", provider: "local", tool_calls: [] }) + frame("done", { ok: true }))); },
    cancel() { cancelled = true; },
  })));
  const reply = await streamAgentChat({ message: "hi" }, () => {});
  assert.equal(reply.response, "finished");
  assert.equal(cancelled, true);
});

test("local profile credentials stay on API requests, including voice replay", async () => {
  const api = await import(apiUrl + "#profile");
  mock.method(globalThis, "fetch", async (path, init) => {
    assert.equal(init.headers.get("Authorization"), "Bearer owner");
    assert.equal(init.mode, "same-origin");
    assert.equal(init.redirect, "error");
    if (path === "/api/me") return Response.json({ user_id: "local" });
    assert.equal(path, "/api/audio/s/a.wav");
    return new Response("wav");
  });
  assert.equal(await api.connectLocal("owner"), "local");
  const signal = new AbortController().signal;
  await assert.rejects(api.playbackUrl("https://example.org/clip", signal));
  const url = await api.playbackUrl("/api/audio/s/a.wav", signal);
  assert.ok(url.startsWith("blob:"));
  URL.revokeObjectURL(url);
});
