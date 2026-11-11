import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test, mock, afterEach } from "node:test";
import ts from "typescript";
const source = readFileSync(new URL("../Sites/hosted-site/lib/proxy-stream.ts", import.meta.url), "utf8");
const code = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { fetchStreaming } = await import(`data:text/javascript;base64,${Buffer.from(code).toString("base64")}`);
afterEach(() => mock.restoreAll());
const url = new URL("https://backend.example/api/agent/chat/stream");
test("forwards first chunk before completion and keeps status and headers", async () => {
  let stream;
  mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({ start(c) { stream = c; c.enqueue(new TextEncoder().encode("first")); } }), { headers: { "content-type": "text/event-stream" } }));
  const response = await fetchStreaming(url, {}, new AbortController().signal, 1000);
  const reader = response.body.getReader();
  assert.equal(new TextDecoder().decode((await reader.read()).value), "first");
  assert.equal(response.headers.get("content-type"), "text/event-stream");
  stream.close();
  assert.equal((await reader.read()).done, true);
});
for (const trigger of ["timeout", "request", "reader"]) {
  test(`${trigger} cancels upstream after headers arrived`, async () => {
    let upstreamSignal;
    let cancelled = false;
    mock.method(globalThis, "fetch", async (_url, init) => {
      upstreamSignal = init.signal;
      return new Response(new ReadableStream({ cancel() { cancelled = true; } }));
    });
    const controller = new AbortController();
    const response = await fetchStreaming(url, {}, controller.signal, trigger === "timeout" ? 20 : 1000);
    if (trigger === "reader") await response.body.cancel();
    else {
      const pending = response.body.getReader().read();
      if (trigger === "request") controller.abort();
      await assert.rejects(pending, { name: "AbortError" });
    }
    assert.equal(upstreamSignal.aborted, true);
    assert.equal(cancelled, true);
  });
}

const helperUrl = `data:text/javascript;base64,${Buffer.from(code).toString("base64")}`;
const routeSource = readFileSync(new URL("../Sites/hosted-site/app/api/[...path]/route.ts", import.meta.url), "utf8").replace("'../../../lib/proxy-stream'", JSON.stringify(helperUrl));
const routeCode = ts.transpileModule(routeSource, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { POST } = await import(`data:text/javascript;base64,${Buffer.from(routeCode).toString("base64")}`);
test("audio proxy preserves session, request and filename but derives trusted identity", async () => {
  const original = { origin: process.env.EMO_AGENT_ORIGIN, secret: process.env.EMO_AGENT_PROXY_SECRET };
  process.env.EMO_AGENT_ORIGIN = "https://backend.example";
  process.env.EMO_AGENT_PROXY_SECRET = "server-secret";
  try {
    mock.method(globalThis, "fetch", async (target, init) => {
      assert.equal(target.pathname, "/api/analyze-audio");
      assert.equal(init.headers.get("x-session-id"), "session-1");
      assert.equal(init.headers.get("x-request-id"), "turn-1");
      assert.equal(init.headers.get("x-filename"), "clip.wav");
      assert.equal(init.headers.get("x-emo-user-id"), "anonymous:abcdefghijklmnopqrst");
      assert.equal(init.headers.get("x-emo-proxy-secret"), "server-secret");
      assert.equal(init.headers.get("x-user-id"), null);
      assert.equal(init.headers.get("accept"), "text/event-stream");
      return new Response("event: done\ndata: {}\n\n", { headers: { "content-type": "text/event-stream" } });
    });
    const request = new Request("https://site.example/api/analyze-audio", { method: "POST", body: "wav", headers: {
      "X-Session-Id": "session-1", "X-Request-Id": "turn-1", "X-Filename": "clip.wav", "X-User-Id": "spoofed",
      "X-Emo-User-Id": "spoofed", "X-Emo-Proxy-Secret": "spoofed", Accept: "text/event-stream",
    } });
    request.nextUrl = new URL(request.url);
    request.cookies = { get: () => ({ value: "abcdefghijklmnopqrst" }) };
    const response = await POST(request, { params: Promise.resolve({ path: ["analyze-audio"] }) });
    assert.equal(response.status, 200);
    await response.text();
  } finally {
    for (const [key, value] of [["EMO_AGENT_ORIGIN", original.origin], ["EMO_AGENT_PROXY_SECRET", original.secret]]) {
      if (value === undefined) delete process.env[key]; else process.env[key] = value;
    }
  }
});
