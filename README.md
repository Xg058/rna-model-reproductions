# RNA 模型实验复现

在 Apple M5 MacBook Air 上使用作者公开的权重，复现 UTR-LM 和 RiNALMo 的部分下游评估。各项目目录包含评估脚本、实测指标、依赖版本和重跑步骤。

| 模型 | 评估 | 样本 | 本机指标 |
| --- | --- | ---: | --- |
| UTR-LM | eGFP 平均核糖体负载，4.1 rank 测试集 | 20,000 | Spearman 0.9614 |
| UTR-LM | HEK 表达量，十折评估 | 14,410 | 微调编码器平均 Spearman 0.6507，冻结编码器 0.2039 |
| RiNALMo | ArchiveII tRNA 二级结构 | 557 | 平均 F1 0.9313 |
| RiNALMo | ArchiveII 5S rRNA 二级结构 | 1,283 | 平均 F1 0.8841 |

- [UTR-LM 重跑步骤和结果](UTR-LM/README.md)
- [RiNALMo 重跑步骤和结果](RiNALMo/README.md)
