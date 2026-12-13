# 多轮 RL 中的 TITO：何时复用前缀，何时重新分段？

中文 | [English](./LoongSage-TITO_en.md)

- **原文链接**: [LoongSage 论文第 4.1 节](https://arxiv.org/html/2610.16352v3) · [AgentFlow 解析器](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py)
- **调研日期**: 2026-12-13

LoongSage 有个[回归测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1455-L1497)，前后两次请求里，同一条工具调用的参数差了一个空格。

```text
stored    {"filePath": "/a.go"}
echoed    {"filePath":"/a.go"}
```

第一行是服务端保存的历史。第二行是客户端带着工具执行结果发回来的历史。文件路径没变，调用也没变。直接比较参数字符串，却会判定历史被改写了。每调一次工具就可能多开一个 Segment，把一段连续的推理拆成多个独立的训练样本。

我在 LoongSage 里做 Token-In, Token-Out（TITO）时，最关心的是下一次推理到底接在哪串 token 后面。这个测试里，两份参数可以当作同一次调用来识别。至于模型当时生成了哪些 token，只有采样记录能回答。

## 同一条消息，两种表示

AgentFlow [把工具参数规范化为映射](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1137-L1188)，再比较当前 Segment 的历史是否完整出现在新请求的开头。上面的空格因此不影响匹配。默认路径仍会区分真正改变了的参数值。对会改写历史参数的特定客户端，比较时还可以忽略这些参数。[两个相邻测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1532-L1567)分别约束了这两种行为。

匹配成功以后，[续写路径](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L812-L848)从当前 Segment 取出已有 ID，只编码新增消息。于是客户端重新序列化过的那行 JSON 根本不用再经过分词器。规范化负责认出旧消息，保存下来的 ID 决定模型实际看到的前缀。本文只讨论文本主轨迹。

这也解释了为什么仅检查 token 数量会漏掉错误。以 [PPO](https://arxiv.org/abs/1707.06347) 为例，记采样时的前缀为 $`s_t`$，生成的 token 为 $`a_t`$。策略比率的分子和分母必须对同一个动作、同一段历史求值。

```math
r_t=\frac{\pi_\theta(a_t\mid s_t)}
              {\pi_{\mathrm{old}}(a_t\mid s_t)}
```

哪怕动作 ID 没变，重新渲染历史也可能让分子用上另一个前缀 $`\tilde s_t`$。举个算例，原策略在原前缀下给这个 token 的概率是 0.2，在新前缀下给的是 0.3。权重一步都没更新，算出的比率已经是 1.5。这个数字只用来说明条件变化的后果，上面的 JSON 测试验证的是分段行为。

## 写摘要和用摘要相隔一轮

[另外两条测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1402-L1454)恰好把分段条件反过来测了一遍。一条显式标记 `request_kind="compaction"`，仍沿用原段。另一条没有这个标记，却开了新段。

```text
Segment 0
  [history] [summarize] -> [summary]
                              |
                       client rewrites history
                              v
Segment 1
  [summary as prompt] [continue] -> [answer]
```

写摘要时，模型需要读原文。只要请求在原历史后追加总结指令，前缀就能命中。下一轮客户端把旧对话替换成摘要，模型只能读到压缩后的上下文。[解析器](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L649-L744)为它新开一段，记录父段编号，并从新请求重新编码。父子关系说明摘要从哪儿来，不能据此把父段全文又塞回模型。

## 同一份摘要，为什么只在生成时算损失？

把上图缩成一个可以手算的例子。第一段有 3 个提示 token，生成 2 个摘要 token。第二段重新编码后的提示有 4 个 token，随后生成 1 个回答 token。先不考虑额外的训练过滤。

| 内容 | 全序列区间 | 响应区间 | 写入时的掩码 |
| --- | --- | --- | --- |
| 初始提示 | [0, 3) | — | — |
| 模型生成的摘要 | [3, 5) | [0, 2) | 1 1 |
| 含摘要的新提示 | [5, 9) | [2, 6) | 0 0 0 0 |
| 回答 | [9, 10) | [6, 7) | 1 |

最后一行的响应下标为什么是 6？[写入轨迹时](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1440-L1500)，只有最初的提示不占响应区。后来追加的工具结果和重建的提示都占位置，掩码为 0，对数概率用 0 占位，权重版本记为 −1。若提前删掉这四个位置，回答就从响应下标 6 错移到了 2。

到[组装训练数据](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/data_factory/data_processor.py#L156-L185)时，每个可训练 Segment 单独成为一行。第二行的输入取全序列的 `[5:10]`，损失掩码和采样对数概率只取响应区的 `[6:7]`。训练端用 4 个提示 token 预测最后那个回答，不会再给摘要记一次生成损失。

如果压缩后一轮的 log probability 对不上，我会先从最后这个切片反查。回答 ID 一致、数组等长，仍然不能保证训练和采样时模型看到了同一段历史。
