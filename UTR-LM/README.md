# UTR-LM CPU 评估

使用发布的下游权重在 Mac CPU 上评估 eGFP 平均核糖体负载和 HEK 表达量。HEK 使用 `KFold(n_splits=10, shuffle=True, random_state=1337)`，按上游评估脚本读取原始 `utr` 列。上游代码固定在提交 `b77b589bf182eb9de6a1a5024fa09d44294d94fc`。[上游仓库](https://github.com/a96123155/UTR-LM) · [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11155392/)

| 评估 | 样本数 | Spearman | 本机记录 |
| --- | ---: | ---: | --- |
| eGFP 4.1 rank | 20,000 | 0.961425 | [测试集指标](cpu_evaluation/egfp_mrl_metrics.json) |
| HEK 冻结编码器 | 14,410 | 0.203894 | [十折指标](cpu_evaluation/hek_el_metrics.json) |
| HEK 微调编码器 | 14,410 | 0.650664 | [十折指标](cpu_evaluation/hek_el_metrics.json) |

## 本机重跑

从本复现仓库的根目录执行。使用 Python 3.9 创建环境。稀疏检出清单包含本次评估使用的 21 个权重文件和上游 ESM 实现。

```bash
reproduction_root="$PWD"
git clone --filter=blob:none --sparse https://github.com/a96123155/UTR-LM.git UTR-LM-upstream
git -C UTR-LM-upstream sparse-checkout set --no-cone --stdin < UTR-LM/upstream-sparse-paths.txt
git -C UTR-LM-upstream checkout --detach b77b589bf182eb9de6a1a5024fa09d44294d94fc
cd UTR-LM-upstream
cp -R "$reproduction_root/UTR-LM/cpu_evaluation" .
python3 -m venv .venv
.venv/bin/python -m pip install -r cpu_evaluation/requirements.txt
```

下载下表两份官方数据，放在上游检出目录中的对应路径。评估使用 `utr` 和各任务标签列。[eGFP 数据目录](https://drive.google.com/drive/folders/1csTXwy3LDCLKnzHHtcRsnu4LiJUEYHm3) · [HEK 数据目录](https://drive.google.com/drive/folders/190oihtrwCxWjtDCK9kJzyhXPKxbr5xoR) · [作者的数据存档](https://codeocean.com/capsule/4214075/tree/v1)

| 上游检出目录内的路径 | 实测文件的 SHA-256 |
| --- | --- |
| `Data/MRL_Random50Nuc_SynthesisLibrary_Sample/4.1_test_data_GSM3130435_egfp_unmod_1.csv` | `020f525313afa6d49aaf586379b3574755d2b479202277845b0392201292bbca` |
| `Data/TE_REL_Endogenous_Cao/HEK_sequence.csv` | `bf4adb03edd5ba6170ebaa7deadd27bb92be76093b741e6bc26ed29d9af2739b` |

```bash
PYTHONPATH="$PWD/Scripts" .venv/bin/python -B cpu_evaluation/evaluate_egfp_mrl.py
PYTHONPATH="$PWD/Scripts" .venv/bin/python -B cpu_evaluation/evaluate_hek_el.py
```

重跑后的 JSON 保存在上游检出目录的 `cpu_evaluation/` 中。上游许可证保存在 [LICENSE](LICENSE)。
