# 基础概念

中文 | [English](./README.md)

[← 返回首页](../../README_zh.md)

- [训练侧 EPLB：让专家搬家之后，梯度归谁？](./Training-Side-EPLB.md) · 2026-12-13
  - 用一个双卡例子说明临时副本怎样分担热点，以及为什么梯度必须汇回同一个逻辑专家。

- [LLM 位置编码：从直觉到 RoPE 的图解详解](./LLM-Positional-Encoding-Illustrated.md) · 2026-11-06
  - 用 8 幅原创图说明词序、位置注入点、多频率正余弦、相对位移、RoPE 旋转、ALiBi、位置插值与 KV cache；配合可手算的向量与注意力例子，澄清固定内容下的平移性质和长上下文边界。

- [熵、交叉熵与 KL 散度：定义、公式与核心关系](./Entropy-Cross-Entropy-and-KL-Divergence.md) · 2026-10-30
  - 对照信息量、熵、交叉熵和 KL 散度的定义、公式及机器学习中的意义；当真实分布固定时，最小化交叉熵等价于最小化 KL 散度。
