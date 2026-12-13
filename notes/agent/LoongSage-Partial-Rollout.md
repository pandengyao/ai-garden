# 长轨迹跨过权重更新后，哪些 token 还该训练？

中文 | [English](./LoongSage-Partial-Rollout_en.md)

- **原文链接**: [LoongSage 论文，第 4 节](https://arxiv.org/html/2610.16352v3)
- **调研日期**: 2026-12-13
- **范围**: LoongSage 公开实现中的 Partial Rollout 和组评分。下文是代码分析，例子用于说明状态变化。

一组编程智能体在解同一道题。短轨迹已经通过测试，长轨迹刚拿到编译错误，训练端准备更新权重。等长轨迹结束会延迟更新，丢掉它又要重做前面的工具调用。Partial Rollout 允许把未完成的工作留到下一轮。问题随之而来：拿到新权重后，上一轮生成的 token 还应该贡献梯度吗？

## 一次暂停，三个决定

假设旧策略生成了两个 token，工具返回一个观测 token，恢复后新策略又生成两个。表中只画响应区，省略初始提示。假定两段模型回复原本都可训练。

| 响应区 | 旧回复 | 工具观测 | 新回复 |
| --- | --- | --- | --- |
| 来源 | 策略 A | 环境 | 策略 B |
| 作为后续上下文 | 保留 | 保留 | 保留 |
| 屏蔽续采前缀时的损失掩码 | 1 1 → 0 0 | 0 | 1 1 |

**继续执行。** 要修复刚才的错误，模型仍得看到代码和报错。如果上一次调用已经改了文件，恢复时还要核对沙箱。只恢复对话会让下一轮面对一份与历史记录不符的工作区。[AgentFlow 的取消路径](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L642-L654)在开启 Partial Rollout 时保留沙箱的意图就体现在这里。

**决定哪些位置参与损失。** 开启 `mask_offpolicy_in_partial_rollout` 后，[恢复逻辑](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550)在轨迹副本上把已有响应区的掩码全部置零。它先检查掩码和权重版本数组的长度是否都与采样对数概率数组一致。这里的边界是恢复前已有的响应长度，代码没有逐个比较版本号再决定去留。关闭该选项则保留原掩码。

**决定何时评分。** 对使用组奖励的任务，若把暂停的成员当成失败样本，短轨迹的相对评价也可能改变。[队列测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_trajectory_queue.py#L963-L989)覆盖了这个边界：组内有中断成员时暂缓评分，恢复后等所有成员完成，再交给评分器。

## 如何判断续采是否值得

我会同时记录每 GPU 小时完成的有效组数、进入损失的 token 数和采样到训练之间的版本差分布。屏蔽旧前缀能保留工具执行进度，但也可能让最费时的推理步骤反复失去直接训练信号。若完成组数上升而有效 token 数下降，就按轨迹长度拆开看，最后在相同算力预算下比较任务成功率。这里给出的是评测建议。

[恢复掩码的单元测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439)覆盖开关、长度不匹配和原轨迹保护。要进一步检查 token 本身有没有错位，可以接着读 [TITO 与上下文压缩](./LoongSage-TITO.md)。
