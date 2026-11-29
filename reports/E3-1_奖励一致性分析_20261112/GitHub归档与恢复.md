# 历史 E3 归档的 GitHub 保存位置

四份完整归档由原 GitHub 分支的 88 个分卷恢复。已通过 SSH 核对远端分支指向提交 `41d767551b6acd22d6bc87a445e04aba1b35eeae`，并逐字节比对远端提交对应的本地 Git 分卷与完整归档。索引保存原路径、分卷顺序、总大小和 SHA-256。[GitHub 归档分支](https://github.com/sunyimingbaba/agent-prior/tree/codex/e3-1-asset-audit-20261112) · [归档索引](GitHub归档索引.json)

在仓库中运行下面的命令，可将指定归档恢复到原路径。恢复脚本先校验大小及 SHA-256，已有同名文件时会保留原文件。更换命令末尾的文件名即可恢复其他归档。

```bash
python3 'reports/E3-1_奖励一致性分析_20261112/恢复GitHub归档.py' rfpo_sampling_reward_pause_20261117_1844.tar.gz
```

日常需要阅读的报告、结果表及复现说明仍可直接访问。解包时按相应实验原有交付说明操作。
