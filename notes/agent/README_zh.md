# 智能体

中文 | [English](./README.md)

[← 返回首页](../../README_zh.md)

- [长轨迹跨过权重更新后，哪些 token 还该训练？](./LoongSage-Partial-Rollout.md) · 2026-12-13
  - 同组两条轨迹的 token 来自同一版策略，恢复后却可能只有一条保留旧损失项。沿着队列和掩码看这个差别从哪来。

- [多轮 RL 中的 TITO：何时复用前缀，何时重新分段？](./LoongSage-TITO.md) · 2026-12-13
  - 从工具参数里消失的一个空格出发，追踪 AgentFlow 如何复用采样 ID、处理上下文压缩，并把轨迹拆成训练行。

- [Agent = Model + Harness：大模型 Harness 深度调研](./Agent-Harness-Survey.md) · 2026-10-20
  - harness 是模型之外的整套运行时：系统提示、工具、沙箱、编排与上下文管理。约束紧、或通用 harness 与模型的训练方式不匹配时，换 harness 能让分数翻几倍；条件宽松时，它主要决定的是成本。附 Hermes Agent、Pi、OpenCode、OpenClaw 等主流产品的版图，以及自动化 harness 优化与 harness-native RL 的进展。

- [MCP (Model Context Protocol) 入门整理](./MCP-Model-Context-Protocol.md) · 2026-10-20
  - 给 AI 装的「万能接口」：工具方按标准做一次服务器，所有支持 MCP 的 AI 都能用。含待办事项服务器完整示例与新旧 SDK 的改名坑。
