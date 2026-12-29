# 网站发布

源代码在工具箱 develop 维护，公开网站地址为 https://n-boyuan.github.io/AStock-Monitor/ 。

- 修改网站后，提交到 develop 并推送私有仓库。在项目根目录运行 .\website\publish.cmd 或 python website/publish.py 。命令只将 publish.json 逐项列出的已提交文件发布到公开仓 main。先加 --dry-run 可以查看差异。新文件需先加入清单，避免泄露其他模块。
- 仅推送 develop 用于保存代码。发布命令会在临时目录测试公开文件，再推送一个独立的公开提交，随后由 Pages 工作流上线。发布命令不会覆盖 snapshots。
- 北京时间每天 01:37 由公开仓库 GitHub Actions 调度更新。启动时间可能延迟。日常无需打开电脑。
- 漏更时运行 .\website\sync.cmd 。它只推送三份行情到公开仓 snapshots。之后若留有本地生成的快照差异，可先在工具箱提交这些快照，再发布代码。
- 两个脚本都使用现有 Git SSH 认证。不要把工具箱分支直接推送到公开仓。

## 发布与更新时序

```mermaid
sequenceDiagram
    participant L as 本地代码仓
    participant T as Investment-analysis-toolbox（私有）
    participant A as AStock-Monitor（公开）
    participant W as Web Server（GitHub Pages）

    rect rgb(235, 244, 255)
        Note over L,W: ① 修改网站代码后发布
        L->>L: 提交改动到 develop
        L->>T: git push origin develop
        Note over T,A: 私有仓推送不会自动发布
        L->>L: publish.cmd 从本地提交提取清单文件并测试
        L->>A: 有差异时独立提交到 main
        A->>A: Actions 合并可用快照、测试、构建静态页面
        A->>W: 部署站点
    end

    rect rgb(236, 250, 240)
        Note over L,W: ② 每日自动更新（无需本地电脑在线）
        A->>A: 北京时间 01:37 调度，恢复缓存并补取行情
        A->>A: 校验后保存到 snapshots
        A->>A: 同一工作流构建网站
        A->>W: 部署站点
    end

    opt ③ 定时更新遗漏时手动补更
        L->>L: sync.cmd 更新并校验三份行情快照
        L->>A: 有变化时仅推送 snapshots
        A->>A: Snapshot ready 触发构建，复用已有快照
        A->>W: 部署站点
    end
    Note over W: 统一访问 https://n-boyuan.github.io/AStock-Monitor/
```

三条路径独立使用。私有仓保存完整开发历史，公开仓仅接收发布清单中的站点代码、依赖和快照。GitHub Pages 只提供构建后的静态资源。更新或构建失败时，用户仍可访问上一次成功部署的版本。
