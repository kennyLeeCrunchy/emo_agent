# API 与流式契约

`backend/contracts.py` 是聊天请求、回复和 SSE 外层事件模型来源。`python tools/export-contracts.py` 生成聊天 OpenAPI、事件 JSON Schema 与客户端 `generated.ts`；`--check` 用于检查生成文件漂移。

SSE 成功顺序为：音频入口可先有 `analysis`，然后 `session`、可选工具/文字事件、`final`、`done`。`session.provider` 可缺省；`final` 是完整结果，不能再次追加朗读。`error` 或缺少 `done` 的 EOF 视为中断，禁止自动重放。各条 Schema 校验结构，顺序与取消由行为测试检查。

音频分析内部字段和记忆响应目前保留共享 TS 类型；完整领域模型的补齐在 T28 继续跟踪。新增字段可兼容；破坏性修改需提高协议主版本并明确旧客户端支持范围。
