# RiNALMo Mac 评估

使用作者发布的 650M 微调权重，在 Apple GPU 的 PyTorch MPS 后端评估 ArchiveII 的 tRNA 和 5S rRNA。评估使用官方留出测试集、权重中的阈值和上游计分规则。适配补丁允许在 Mac 上使用普通注意力，评估以 FP32 运行。上游代码固定在提交 `2c2c5c14a5ae609d8c560a5d9ca32e51e0288955`。[上游仓库](https://github.com/lbcb-sci/RiNALMo) · [论文图 4](https://www.nature.com/articles/s41467-025-60872-5/figures/4)

| 测试集 | 样本 | 本机平均 F1 | 论文平均 F1 | 评估用时 | 本机记录 |
| --- | ---: | ---: | ---: | ---: | --- |
| tRNA | 557 | 0.931275 | 0.93 | 36.2 秒 | [逐样本指标](mac_evaluation/archiveii_trna_metrics.json) |
| 5S rRNA | 1,283 | 0.884144 | 0.88 | 115.6 秒 | [逐样本指标](mac_evaluation/archiveii_5s_metrics.json) |

## 本机重跑

从本复现仓库的根目录执行。实测环境为 Python 3.9 和 PyTorch 2.8.0。

```bash
reproduction_root="$PWD"
git clone https://github.com/lbcb-sci/RiNALMo.git RiNALMo-upstream
cd RiNALMo-upstream
git checkout --detach 2c2c5c14a5ae609d8c560a5d9ca32e51e0288955
git apply "$reproduction_root/RiNALMo/macos-attention.patch"
cp -R "$reproduction_root/RiNALMo/mac_evaluation" .
python3 -m venv .venv
.venv/bin/python -m pip install -r mac_evaluation/requirements.txt
```

从 [官方权重发布页](https://zenodo.org/records/15043668) 下载以下两个文件到上游检出目录的 `weights/`。每份约 2.6 GB。

| 权重文件 | 发布的 MD5 |
| --- | --- |
| `rinalmo_giga_ss_archiveII-tRNA_ft.pt` | `4cca9200320b6713a3fa646f1816ec39` |
| `rinalmo_giga_ss_archiveII-5s_ft.pt` | `64dcc3b36f947a256cdca8bef8dc35a7` |

从上游指定的 ArchiveII 归档解包本次使用的测试集，再执行评估。

```bash
mkdir -p weights ss_data/archiveII
curl -fL --retry 3 -o ss_data/ct-splits.tar.gz https://github.com/marcellszi/dl-rna/releases/download/Data/ct-splits.tar.gz
tar -xzf ss_data/ct-splits.tar.gz -C ss_data/archiveII --strip-components 2 \
  ct/fam-fold/tRNA/test ct/fam-fold/5s/test
.venv/bin/python -B -m mac_evaluation.evaluate_archiveii tRNA --device mps
.venv/bin/python -B -m mac_evaluation.evaluate_archiveii 5s --device mps
```

CPU 抽查可用 `.venv/bin/python -B -m mac_evaluation.evaluate_archiveii tRNA --device cpu --batch-size 1 --limit 8`。重跑后的 JSON 保存在上游检出目录的 `mac_evaluation/` 中。上游许可证保存在 [LICENSE](LICENSE)。
