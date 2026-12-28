import { useEffect, useState } from "react";
import { memoryRequest } from "@emo/api-client/api";

type Item = {
  item_id: string; slot_key: string; kind: string; status: string;
  revision: number; content: string | null; lifetime: string;
  valid_from?: string; valid_until?: string; end_condition?: string;
  decision_by: "rule" | "user" | "pending";
};
type Settings = { auto_save: boolean; cloud_reply: boolean; cloud_development: boolean; revision: number };
const options = [
  ["auto_save", "从新对话中自动积累记忆"],
  ["cloud_reply", "允许向云端发送回答风格与语言偏好"],
  ["cloud_development", "允许向云端发送开发语言与编辑器偏好"],
] as const;
type Source = { revision: number; source_kind: string; source_ref: string };
const kinds: Record<string, string> = { fact: "事实", preference: "偏好", decision: "决策", episode: "经历" };
const states: Record<string, string> = { active: "有效", candidate: "待确认", superseded: "历史", rejected: "已拒绝", revoked: "已撤销", expired: "已过期" };

export function PersonalMemory({ refresh }: { refresh: () => void }) {
  const [scope, setScope] = useState("global");
  const [filter, setFilter] = useState("active");
  const [items, setItems] = useState<Item[]>([]);
  const [version, setVersion] = useState(0);
  const [offset, setOffset] = useState(0);
  const [edit, setEdit] = useState<Item>();
  const [content, setContent] = useState("");
  const [key, setKey] = useState("");
  const [kind, setKind] = useState("fact");
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState<Item>();
  const [removeOriginals, setRemoveOriginals] = useState(false);
  const [busy, setBusy] = useState(false);
  const [source, setSource] = useState("");
  const [settings, setSettings] = useState<Settings>();
  useEffect(() => {
    let live = true;
    memoryRequest<Settings>("/settings").then(value => {
      if (live) setSettings(value);
    }).catch(e => { if (live) setError(e.message); });
    return () => { live = false; };
  }, []);

  async function toggle(key: keyof Omit<Settings, "revision">) {
    if (!settings || busy) return;
    setBusy(true); setError("");
    try {
      setSettings(await memoryRequest<Settings>("/settings", "PUT", { ...settings, [key]: !settings[key] }));
    } catch (e) {
      setError((e as Error).message);
      setSettings(await memoryRequest<Settings>("/settings").catch(() => undefined));
    } finally { setBusy(false); }
  }
  useEffect(() => {
    let live = true;
    setItems([]); setSource(""); setError("");
    const params = new URLSearchParams({scope, status: filter, offset: String(offset)});
    memoryRequest<{items: Item[]}>("/items?" + params).then(result => {
      if (live) setItems(result.items);
    }).catch(e => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [version, scope, filter, offset]);

  function reset() { setDeleting(undefined); setRemoveOriginals(false); setEdit(undefined); setKey(""); setContent(""); setSource(""); }
  async function execute(path: string, method: string, payload?: object) {
    setBusy(true); setError("");
    try {
      const result = await memoryRequest<{audio_cleanup_failed?: number}>(path, method, payload);
      if (result.audio_cleanup_failed) window.alert("记录已删除，但部分录音清理失败。");
      reset(); setVersion(v => v + 1); refresh();
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  return <section className="mood-card personal-memory">
    <div className="panel-heading">个人记忆</div>
    {settings && <details className="memory-policy">
      <summary>自动积累{settings.auto_save ? "已开启" : "已关闭"} · 分类共享{settings.cloud_reply || settings.cloud_development ? "已开启" : "已关闭"}</summary>
      {options.map(([key, label]) => <label key={key}>
        <input type="checkbox" checked={settings[key]} disabled={busy} onChange={() => void toggle(key)} />{label}
      </label>)}
      <small>自动积累只处理开启后的新消息。云端授权适用于已存和新增的对应偏好，不影响当前对话与会话摘要。</small>
    </details>}
    <form onSubmit={e => {
      e.preventDefault();
      const value = String(new FormData(e.currentTarget).get("project") || "").trim();
      reset(); setOffset(0); setScope(value ? "project/" + value : "global"); setVersion(v => v + 1);
    }}>
      <input name="project" aria-label="项目 ID" placeholder="项目 ID，留空查看全局" maxLength={128}/>
      <button>查看</button>
      <select aria-label="记忆状态" value={filter} onChange={e => { reset(); setFilter(e.target.value); setOffset(0); }}>
        <option value="active">当前有效</option><option value="candidate">待确认</option><option value="all">全部版本</option>
      </select>
    </form>
    <small>{scope === "global" ? "全局" : scope} · 请勿填写敏感信息</small>
    <form onSubmit={e => {
      e.preventDefault();
      if (!content.trim()) return;
      if (edit) void execute("/items/" + edit.item_id, "PATCH", {
        content, expected_revision: edit.revision, lifetime: edit.lifetime,
        valid_from: edit.valid_from, valid_until: edit.valid_until, end_condition: edit.end_condition
      });
      else void execute("/items", "POST", { scope, kind, slot_key: key, content });
    }}>
      <select aria-label="记忆类型" disabled={!!edit} value={kind} onChange={e => setKind(e.target.value)}>
        {Object.entries(kinds).map(([id,title]) => <option key={id} value={id}>{title}</option>)}
      </select>
      <input required disabled={!!edit} maxLength={160} placeholder="名称，如回答风格" aria-label="记忆名称" value={key} onChange={e => setKey(e.target.value)}/>
      <input required maxLength={4000} placeholder="希望记住的内容" aria-label="记忆内容" value={content} onChange={e => setContent(e.target.value)}/>
      <button disabled={busy}>{edit ? "保存修改" : "添加"}</button>
      {edit && <button type="button" onClick={reset}>取消</button>}
    </form>
    {error && <p role="alert">{error}</p>}
    {source && <small>{source}</small>}
    {items.map(item => {
      const path = "/items/" + item.item_id;
      const candidate = item.status === "candidate";
      const expected = {expected_revision: item.revision};
      return <article key={item.item_id + ":" + item.revision}>
        <small>{kinds[item.kind]} · {item.slot_key} · v{item.revision} · {states[item.status]}{item.decision_by === "rule" && " · 自动保存"}</small>
        <p>{item.content}</p>
        <button disabled={busy} onClick={async () => {
          try {
            const result = await memoryRequest<{sources: Source[]}>(path + "/sources");
            setSource(item.slot_key + " · " + result.sources.filter(s => s.revision === item.revision).map(s => s.source_kind + " / " + s.source_ref).join("，"));
          } catch(e) { setError((e as Error).message); }
        }}>来源</button>
        {filter !== "all" && <>
          {candidate ? <button disabled={busy} onClick={() => void execute(path + "/confirm","POST",expected)}>确认</button> :
            <button disabled={busy} onClick={() => {setEdit(item); setContent(item.content || ""); setKey(item.slot_key); setKind(item.kind);}}>编辑</button>}
          <button disabled={busy} onClick={() => void execute(path + "/revoke","POST",expected)}>{candidate ? "拒绝" : "撤销"}</button>
        </>}
        <button disabled={busy} onClick={() => { setDeleting(item); setRemoveOriginals(false); }}>删除</button>
        {deleting === item && <div className="memory-removal">
          <p>将永久删除「{item.slot_key}」及全部版本。默认保留聊天原文。</p>
          <label><input type="checkbox" checked={removeOriginals}
            onChange={e => setRemoveOriginals(e.target.checked)} /> 同时删除相关消息、录音及工具或情绪记录，可能影响其他记忆</label>
          <div>
            <button disabled={busy} onClick={() => setDeleting(undefined)}>取消</button>
            <button disabled={busy} onClick={() => void execute(path + "?expected_revision=" + item.revision + "&remove_sources=" + removeOriginals, "DELETE")}>确认永久删除</button>
          </div>
        </div>}
      </article>;
    })}
    {offset > 0 && <button onClick={() => setOffset(offset - 30)}>上一页</button>}
    {items.length === 30 && <button onClick={() => setOffset(offset + 30)}>下一页</button>}
  </section>;
}
