"""从已提交的 develop 版本发布网站。python website/publish.py [--dry-run]。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "website/publish.json"
TARGET = "ssh://git@ssh.github.com:443/N-boyuan/AStock-Monitor.git"
BRANCH = "refs/heads/main"


def git(*args, **kwargs):
    return subprocess.check_output(["git", *args], cwd=ROOT, **kwargs)


def public_tree(revision, files, folder):
    """独立索引只装入逐项核准的普通文件，绝不合并私有仓库的提交历史。"""
    entries = {}
    for item in git("ls-tree", "-rz", revision).split(b"\0"):
        if not item:
            continue
        metadata, raw = item.split(b"\t", 1)
        name = raw.decode()
        if name in files:
            if not metadata.startswith(b"100644 blob "):
                raise ValueError(f"不支持的文件类型 {name}")
            entries[name] = item + b"\0"
    if set(entries) != set(files):
        raise ValueError(f"发布清单中的文件缺失 {set(files) - set(entries)}")
    env = dict(os.environ, GIT_INDEX_FILE=str(folder / "publish.index"))
    git("read-tree", "--empty", env=env)
    git("update-index", "-z", "--index-info", input=b"".join(entries.values()), env=env)
    return git("write-tree", env=env).decode().strip()


def verify(tree, folder):
    """按线上发布目录测试，确保公开子集没有暗中依赖私有模块。"""
    import io
    import zipfile
    root = folder / "check"
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", tree))) as archive:
        archive.extractall(root)
    for args in (["-m", "unittest", "discover", "-s", "tests"],
                 ["-m", "unittest", "discover", "-s", "website/tests"],
                 ["website/stock_views.py", str(folder / "site")]):
        subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=root, check=True)


def prepare():
    if git("branch", "--show-current").strip() != b"develop":
        raise ValueError("请在工具箱 develop 分支发布")
    revision = git("rev-parse", "HEAD").decode().strip()
    config = json.loads(git("show", f"{revision}:{CONFIG}"))
    if config["remote"] != TARGET:
        raise ValueError("发布仓地址不匹配")
    files = config["files"]
    if git("diff", "--name-only", revision, "--", CONFIG, *files):
        raise ValueError("网站文件有未提交的修改，请先提交或暂存到 stash")
    with tempfile.TemporaryDirectory() as tmp:
        tree = public_tree(revision, files, Path(tmp))
        verify(tree, Path(tmp))
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="仅验证并显示公开差异")
    args = parser.parse_args()
    tree = prepare()
    git("fetch", "--no-tags", "--depth=1", TARGET, BRANCH)
    parent = git("rev-parse", "FETCH_HEAD").decode().strip()
    diff = git("diff", "--name-status", parent, tree).decode()
    if not diff:
        print("发布仓已是当前版本。")
        return
    print(diff, flush=True)
    if args.dry_run:
        return
    # 只引用公开仓父提交。远端有并发更新时，由普通推送拒绝覆盖。
    commit = git("commit-tree", tree, "-p", parent, "-m", "Update market website").decode().strip()
    git("push", TARGET, f"{commit}:{BRANCH}")
    print("已提交发布，请查看 https://github.com/N-boyuan/AStock-Monitor/actions")


if __name__ == "__main__":
    main()
