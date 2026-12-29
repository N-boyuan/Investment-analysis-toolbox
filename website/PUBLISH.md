# 网站发布

源代码在工具箱 develop 维护，公开网站地址为 https://n-boyuan.github.io/AStock-Monitor/ 。

- 修改网站后，提交到 develop 并推送私有仓库。在项目根目录运行 .\website\publish.cmd 或 python website/publish.py 。命令只将 publish.json 逐项列出的已提交文件发布到公开仓 main。先加 --dry-run 可以查看差异。新文件需先加入清单，避免泄露其他模块。
- 仅推送 develop 用于保存代码。发布命令会在临时目录测试公开文件，再推送一个独立的公开提交，随后由 Pages 工作流上线。发布命令不会覆盖 snapshots。
- 北京时间每天 01:37 由公开仓库 GitHub Actions 调度更新。启动时间可能延迟。日常无需打开电脑。
- 漏更时运行 .\website\sync.cmd 。它只推送三份行情到公开仓 snapshots。之后若留有本地生成的快照差异，可先在工具箱提交这些快照，再发布代码。
- 两个脚本都使用现有 Git SSH 认证。不要把工具箱分支直接推送到公开仓。
