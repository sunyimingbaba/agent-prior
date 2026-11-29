# E3 首轮 RFPO 四组续训检查点

A/B 两种同预算 R2 和严格 R3 首轮训练各有一个 `resume.pt`。每组独立存放在本仓库的归档分支，由 23 个分卷组成。索引列出每组的分支、提交、文件清单、大小和 SHA-256。发布时已从 GitHub 重新下载、重组并与原始训练备份的哈希核对。[续训归档索引](续训归档索引.json)

把索引与恢复脚本放在一起，在已有 CUP-code 工作目录中执行。例如恢复 A 初始化的严格 R3：

```bash
python3 'reports/E3_续训检查点归档_20261129/恢复续训检查点.py' a_strict --output ./resume.pt
```

需要恢复其他训练组时可选 `a_r2`、`b_r2` 或 `b_strict`。脚本临时获取指定分支，校验文件大小与摘要，通过后才写到指定路径。工作目录不在已有 CUP-code 仓库时，可以通过 `--repository` 指定已有仓库来复用公共历史。推理所需的最终适配器另有对应归档。[四份适配器归档](https://github.com/sunyimingbaba/agent-prior/tree/codex/e3-first-round-weights-20261129)
