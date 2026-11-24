"""下载并校验 Google Speech Commands v0.02，仅解压本任务所需的 10 类指令。"""

from __future__ import annotations

import hashlib
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from src.config import (
    ARCHIVE_NAME,
    ARCHIVE_SHA256,
    DATA_DIR,
    DATASET_URLS,
    RAW_DATA_DIR,
    SELECTIVE_EXTRACT,
)


def _sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dataset_is_ready() -> bool:
    lists_ok = (RAW_DATA_DIR / "validation_list.txt").is_file() and (
        RAW_DATA_DIR / "testing_list.txt"
    ).is_file()
    if not lists_ok:
        return False
    for name in ("on", "off", "yes", "no", "up", "down", "stop", "go", "left", "right"):
        folder = RAW_DATA_DIR / name
        if not folder.is_dir():
            return False
        if not any(folder.glob("*.wav")):
            return False
    return True


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"正在下载: {url}")
    print(f"保存到: {dest}")

    # 支持断点续传
    existing = dest.stat().st_size if dest.is_file() else 0
    request = urllib.request.Request(url)
    if existing > 0:
        request.add_header("Range", f"bytes={existing}-")
        print(f"检测到不完整文件，从 {existing} 字节处续传")
        mode = "ab"
    else:
        mode = "wb"

    try:
        with urllib.request.urlopen(request, timeout=60) as resp, dest.open(mode) as out:
            total = resp.headers.get("Content-Length")
            # 若服务器对 Range 返回 200，则整段重下
            if existing > 0 and getattr(resp, "status", 200) == 200:
                out.seek(0)
                out.truncate()
                existing = 0
            read = existing
            total_all = (int(total) + existing) if total else None
            last_print = -1
            while True:
                block = resp.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
                read += len(block)
                if total_all:
                    pct = int(read * 100 / total_all)
                    if pct != last_print and pct % 2 == 0:
                        print(f"  进度 {pct}% ({read / 1e6:.1f} / {total_all / 1e6:.1f} MB)")
                        last_print = pct
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and dest.is_file():
            # 已完整下载时续传会返回 416
            return
        raise


def _verify(dest: Path) -> None:
    print("正在计算 SHA-256 …")
    digest = _sha256(dest)
    if digest != ARCHIVE_SHA256:
        raise RuntimeError(
            f"校验失败：得到 {digest}，期望 {ARCHIVE_SHA256}。请删除 {dest} 后重试。"
        )
    print(f"SHA-256 校验通过: {digest}")


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    members = [f"./{name}" for name in SELECTIVE_EXTRACT] + list(SELECTIVE_EXTRACT)
    print(f"正在解压所需文件到 {dest} …")
    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
        chosen = []
        for member in tar.getmembers():
            rel = member.name.lstrip("./")
            top = rel.split("/")[0] if rel else ""
            if top in SELECTIVE_EXTRACT or rel in SELECTIVE_EXTRACT:
                # 去掉前导 ./
                member.name = rel
                chosen.append(member)
        if not chosen:
            raise RuntimeError(f"压缩包结构异常，未找到目标条目。示例条目: {list(names)[:8]}")
        tar.extractall(dest, members=chosen, filter="data")
    print("解压完成。")


MANUAL_HINT = """
下载失败。请手动处理：
  1. 用浏览器或下载工具获取：
       https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz
     或：
       https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
  2. 将文件保存为：
       {archive}
  3. 在项目根目录重新运行：
       python -m src.download_data
若校园网需要代理，请先为当前终端配置 HTTP(S)_PROXY 后再运行本脚本。
"""


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if dataset_is_ready():
        print(f"数据已就绪: {RAW_DATA_DIR}")
        return 0

    archive = DATA_DIR / ARCHIVE_NAME
    if archive.is_file() and archive.stat().st_size > 0:
        try:
            _verify(archive)
        except RuntimeError as exc:
            print(exc)
            print("将重新下载。")
            print("保留部分文件以便断点续传；若确认损坏，请手动删除后重新下载。")

    if not archive.is_file() or _sha256(archive) != ARCHIVE_SHA256:
        last_error: Exception | None = None
        for url in DATASET_URLS:
            try:
                _download(url, archive)
                _verify(archive)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"从 {url} 下载失败: {exc}")
        if last_error is not None:
            print(MANUAL_HINT.format(archive=archive))
            return 1

    _extract(archive, RAW_DATA_DIR)
    if not dataset_is_ready():
        print("解压后数据仍不完整，请检查压缩包是否完好。")
        return 1
    print("Speech Commands v0.02（10 类指令）准备完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
