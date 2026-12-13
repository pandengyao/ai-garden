# 长轨迹跨过权重更新后，哪些 token 还该训练？

中文 | [English](./LoongSage-Partial-Rollout_en.md)

- **原文链接**: [LoongSage 论文，第 4 节](https://arxiv.org/html/2610.16352v3) · [AgentFlow](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py)
- **调研日期**: 2026-12-13

对同一个 prompt 采样两条轨迹。A 已经跑完，B 正等编译器返回结果，这时训练端要更新权重。两条轨迹此前的回答都由同一版策略生成。恢复采样后，A 的旧回答可以保留损失项，B 的旧回答却可能整段被屏蔽。

我在 LoongSage 里负责 Partial Rollout 和轨迹恢复。要读懂这里的差别，我建议先把权重版本号盖住，只看每条轨迹恢复时走了哪个分支。

## A 已经完成，为什么还会回来？

这里选用按组评分的数据源，打开 `rollout.partial` 和 `mask_offpolicy_in_partial_rollout`。为方便追踪，设每组恰好两条轨迹。

A 虽然已经生成完毕，却还缺一个同组成员才能评分。把 B 当成失败样本会改变评分器的输入。把 A 单独送去训练，又丢了这次比较。[队列测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_trajectory_queue.py#L963-L990)把这组数据从中断一路跟到评分提交。

```text
          pause                  resume                  group
A     COMPLETED  ---------->  re-emit A  -------------+
                                                       +--> score(A, B)
B     ABORTED    ---------->  resume B  --> COMPLETED -+
```

[采样器清理队列](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L625-L660)时先按 prompt 收拢轨迹。能否放回缓冲区，看的是成员数量。A 完成、B 中断，两条都收回来了，就可以整组保留。等 B 也完成，评分条件才满足。如果清理时只收回 A，连成员数都不够，这段代码会丢弃残组，并记录丢弃的轨迹数。

B 还牵涉一个容易忽略的状态。假如智能体已经改过文件，下一轮读到的源码应该包含这些修改。[多轮调用的取消路径](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L642-L658)在启用续采时跳过常规沙箱释放。保住工作目录和选择哪些 token 参与训练，分别由两处代码负责。

## 掩码的边界在哪里

回到 [generate](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L317-L336)。A 已经处于终态，直接重新提交。B 进入[执行路径](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L458-L470)，先为本次尝试准备一份轨迹副本。只有后面这条路径走到[重写掩码的函数](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550)。

设 A 的回答有两个 token，B 已生成三个，续采又生成两个。下图省去提示和工具观测，只画模型动作。竖线是 B 暂停的位置。

```text
                  policy v    v+1
A  replay            1 1
B  mask on           0 0 0  | 1 1
B  mask off          1 1 1  | 1 1
```

函数取恢复时已有的 `rollout_log_probs` 长度，校验 `loss_masks` 和 `rollout_weight_versions` 是否等长，再把副本上已有的掩码整段置零。版本数组只参与长度检查。若包含工具观测，这些原本就是 0 的位置也在范围内。关掉掩码开关，原来的 0 和 1 都会保留。[单元测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439)还检查了原轨迹没有被就地修改。

仅凭版本号直方图，无法还原哪些位置被屏蔽了。A 和 B 的旧回答版本完全相同，一条保留了损失项，另一条没有。训练端后续还可以做重要性采样修正和过滤，这里追踪到的是交给训练端之前的掩码。

## 少了三个损失项，剩下的权重也变了

只看这两条数据，按有效 token 取均值，令 $`m_t`$ 表示掩码，$`\ell_t`$ 表示每个动作的损失，且至少有一个有效位置。

```math
L=\frac{\sum_t m_t\ell_t}{\sum_t m_t}
```

关掉屏蔽时，A 占 7 项中的 2 项。打开后，A 占 4 项中的 2 项。A 的掩码一个都没动，它在这个均值里的份额却从 2/7 变成了 1/2。若先在各序列内取均值，再等权平均两条序列，A 两次都占 1/2。[训练端的聚合代码](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L36-L59)区分了这两种计算。这里算的是归一化系数，实际梯度大小还要看优势和各项导数。

B 被屏蔽的三个动作仍然能影响后续预测。只要它们还在同一个可见上下文里，后两个动作的概率就以这段前缀为条件。损失里删掉了三个直接求值的位置，注意力仍然可以读它们。上下文被摘要替换时，可见范围才随之改变，具体见 [TITO 的分段过程](./LoongSage-TITO.md)。

再看训练日志里的一个指标。[partial_ratio](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L401-L426)看的是轨迹头尾版本是否不同。上例中两个开关设置下，这个比例都可以是 1/2，进入均值的动作数却分别是 7 和 4。把 A、B 分开看，打开屏蔽后，A 保留了 2/2 的动作，B 只保留了 2/5。若担心长任务丢失太多训练信号，可以按轨迹长度和中断次数分桶，比较各桶中计入损失的动作占比。
