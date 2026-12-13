# 长轨迹跨过权重更新后，哪些 token 还该训练？

中文 | [English](./LoongSage-Partial-Rollout_en.md)

- **原文链接**: [LoongSage 论文，第 4 节](https://arxiv.org/html/2610.16352v3) · [AgentFlow](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py)
- **调研日期**: 2026-12-13

对同一个 prompt 采样两条轨迹。A 已经跑完，B 正等编译器返回结果，这时训练端要更新权重。两条轨迹此前的回答都由同一版策略生成。恢复采样后，A 的旧回答可以保留损失项，B 的旧回答却可能整段被屏蔽。

我在 LoongSage 里负责 Partial Rollout 和轨迹恢复。这里有个容易误读的细节。恢复的是一整组轨迹，真正要接着生成的却只有 B。

## 跨步恢复与组评分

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

## 续采时的损失掩码

回到 [generate](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L317-L336)。A 已经处于终态，直接重新提交。B 进入[执行路径](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L458-L470)，先为本次尝试准备一份轨迹副本。只有后面这条路径走到[重写掩码的函数](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550)。

设 A 的回答有两个 token，B 已生成三个，续采又生成两个。下图省去提示和工具观测，只画模型动作。竖线是 B 暂停的位置。

```text
                  policy v    v+1
A  replay            1 1
B  mask on           0 0 0  | 1 1
B  mask off          1 1 1  | 1 1
```

函数取恢复时已有的 `rollout_log_probs` 长度，校验 `loss_masks` 和 `rollout_weight_versions` 是否等长，再把副本上已有的掩码整段置零。版本数组只参与长度检查。若包含工具观测，这些原本就是 0 的位置也在范围内。关掉掩码开关，原来的 0 和 1 都会保留。[单元测试](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439)还检查了原轨迹没有被就地修改。

从版本号直方图上看，A 和 B 在暂停前的五个动作都属于 v。要知道其中哪三个被屏蔽，还得知道谁走了续采分支。这里追踪到采样器交出的掩码为止，训练端还可以做重要性采样修正和过滤。

## 少了三个损失项，剩下的权重也变了

只看这两条数据，按有效 token 取均值，令 $`m_t`$ 表示掩码，$`\ell_t`$ 表示每个动作的损失，且至少有一个有效位置。

```math
L=\frac{\sum_t m_t\ell_t}{\sum_t m_t}
```

A 的两个动作始终参与损失。屏蔽 B 的前三个动作，A 在均值里的份额就从 2/7 升到 1/2。换成[先按序列取均值，再对序列等权平均](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L36-L59)，A 两次都占 1/2。这里算的是归一化系数，梯度大小还取决于优势和各项导数。

这里 A、B 各只有一个含有效动作的 Segment。如果压缩历史让 B 拆成[两行训练数据](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/data_factory/data_processor.py#L168-L185)，两行可以[共用轨迹编号](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/data.py#L364-L378)。但这个版本的 [Megatron 损失函数](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L83-L97)按至少有一个有效位置的掩码行数计算 `num_sequences`。假设 A 仍占一行，B 的两行都还有有效动作，那么按序列平均后，A 只占 1/3。

B 被屏蔽的三个动作仍然能影响后续预测。只要它们还在同一个可见上下文里，后两个动作的概率就以这段前缀为条件。损失里删掉了三个直接求值的位置，注意力仍然可以读它们。上下文被摘要替换时，可见范围才随之改变，具体见 [TITO 的分段过程](./LoongSage-TITO.md)。

## 每步省下的 92 秒

[LoongSage 论文表 4](https://arxiv.org/html/2610.16352v3#S5.T4) 的前两行可以直接比较。训练和采样分时使用同一批 16 张 H20，模型为 BF16 的 Qwen3-30B-A3B。每步从 DAPO-Math-17k 取 64 个 prompt，每个采样 8 条轨迹，回答上限为 20K token。

| 共置配置 | 全部 100 步均值 | 去掉第 0 步后的均值 |
| --- | ---: | ---: |
| 基线 | 580.79 s | 578.63 s |
| 启用 Partial Rollout | 489.63 s | 486.34 s |

去掉冷启动，每步少用 92.29 秒。表里没有单独切换旧前缀掩码的对照，无法据此判断屏蔽 B 的三个动作值不值得。

要查长轨迹丢了多少监督信号，我会按中断次数和轨迹长度分桶，统计每条轨迹最初采样的模型动作中有多少最终计入损失，分母里排除工具输出和重建的提示。上例中 A 保留了 100%，B 只保留了 40%。只看比较首尾权重版本的 [partial_ratio](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L401-L426)，开关掩码都是 1/2，分辨不出参与损失的动作从 7 个减到了 4 个。
