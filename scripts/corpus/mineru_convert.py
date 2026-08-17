"""MinerU 批量转换（v3 语料重建第一步，[AI写]）：corpus/raw 全量 PDF → markdown + content_list。

v1 的 parse_pdfs（pdfplumber 线性化）对表格三形态退化：表头词沙拉、数字劈半
（321,100.95 → "321,10"+"0.95"）、名称剁碎——v3 选型样张实测 3/7，MinerU 7/7。
v3 换 MinerU pipeline 后端做表格感知解析：表格出 HTML（含 rowspan/colspan），
标题识别为块，content_list.json 逐块带 page_idx 溯源。

纪律沿袭 v1（scripts.corpus.parse_pdfs）：
- manifest 驱动、按 source_id 排序；逐文档校验 sha256，不符即停（合规与复现凭证）；
- 单文档失败不中断批次、绝不静默——失败进 convert_report.json 并以退出码 1 收场；
- 可续跑：产出（md + content_list.json）已在且非空的文档自动跳过，--force 删除重做；
- 脱敏不在本步：MinerU 原始产出保持原样，脱敏在下一步 content_list → 块 映射时执行
  （与 v1 在 parse 输出侧脱敏等位，v3 顺延一站）。

MinerU 环境独立于本仓（torch/onnx 重依赖不进 uv.lock），复现：
  uv venv D:/newproject/_parse_lab/venv-mineru --python 3.12
  uv pip install --python D:/newproject/_parse_lab/venv-mineru/Scripts/python.exe "mineru[core]"
  # GPU（RTX 4060 8G 实测可用）：PyPI 的 Windows torch 是 CPU 版，换 CUDA 轮子：
  uv pip install --python D:/newproject/_parse_lab/venv-mineru/Scripts/python.exe \
    --reinstall --no-deps --index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.13.0+cu130" "torchvision==0.28.0+cu130"
模型首跑自动下载（MINERU_MODEL_SOURCE=modelscope，缓存定向 --models-cache，防重下到 C 盘）。

CLI：
  uv run python scripts/corpus/mineru_convert.py --only lpz-notice-20241105-9889  # 冒烟 + 计时
  uv run python scripts/corpus/mineru_convert.py                                  # 全量，可中断续跑
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_MINERU_EXE = Path(r"D:\newproject\_parse_lab\venv-mineru\Scripts\mineru.exe")
DEFAULT_MODELS_CACHE = Path(r"D:\newproject\_parse_lab\ms-cache")
STDERR_TAIL = 800  # 失败时留存的日志尾巴长度


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _locate_pdf(raw_dir: Path, source_id: str) -> Path:
    matches = sorted(raw_dir.rglob(f"{source_id}.pdf"))
    if not matches:
        raise FileNotFoundError(f"corpus/raw 下找不到 {source_id}.pdf（命名约定见 corpus/README.md）")
    if len(matches) > 1:
        raise FileNotFoundError(f"{source_id}.pdf 命中多个文件：{[str(m) for m in matches]}")
    return matches[0]


def _find_output(out_root: Path, source_id: str, filename: str) -> Path | None:
    """MinerU 产出在 {out}/{source_id}/{method}/ 下，method 子目录名随模式变，glob 兜住。"""
    hits = sorted((out_root / source_id).glob(f"*/{filename}"))
    return hits[0] if hits else None


def _stats_from_content_list(path: Path) -> dict[str, Any]:
    items = json.loads(path.read_text(encoding="utf-8"))
    kinds = Counter(str(item.get("type")) for item in items)
    pages = 1 + max((int(item.get("page_idx", 0)) for item in items), default=0)
    return {"pages_seen": pages, "blocks": dict(sorted(kinds.items()))}


def convert_doc(
    pdf_path: Path,
    source_id: str,
    *,
    out_root: Path,
    exe: Path,
    models_cache: Path,
    method: str,
    device: str,
) -> dict[str, Any]:
    """单文档转换：调 MinerU CLI，校验产出在场，返回报告条目。失败不抛，回报告。"""
    start = time.monotonic()
    cmd = [
        str(exe), "-p", str(pdf_path), "-o", str(out_root),
        "-b", "pipeline", "-m", method, "-l", "ch",
    ]
    env = {
        **os.environ,
        "MINERU_MODEL_SOURCE": "modelscope",
        "MODELSCOPE_CACHE": str(models_cache),
        "MINERU_DEVICE_MODE": device,
    }
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, check=False,
    )
    duration = round(time.monotonic() - start, 1)
    md = _find_output(out_root, source_id, f"{source_id}.md")
    content_list = _find_output(out_root, source_id, f"{source_id}_content_list.json")
    if proc.returncode != 0 or md is None or content_list is None or md.stat().st_size == 0:
        return {
            "source_id": source_id, "ok": False, "duration_s": duration,
            "returncode": proc.returncode,
            "missing": [n for n, p in [("md", md), ("content_list", content_list)] if p is None],
            "stderr_tail": proc.stderr[-STDERR_TAIL:],
        }
    try:
        stats = _stats_from_content_list(content_list)
    except json.JSONDecodeError as err:
        return {
            "source_id": source_id, "ok": False, "duration_s": duration,
            "returncode": proc.returncode, "missing": [],
            "stderr_tail": f"content_list.json 解析失败：{err}",
        }
    return {
        "source_id": source_id, "ok": True, "duration_s": duration,
        "md_chars": len(md.read_text(encoding="utf-8")), **stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MinerU 批量转换：corpus/raw → md + content_list")
    parser.add_argument("--manifest", type=Path, default=Path("corpus/manifest.json"))
    parser.add_argument("--raw", type=Path, default=Path("corpus/raw"))
    parser.add_argument("--out", type=Path, default=Path("corpus/derived/mineru"))
    parser.add_argument("--mineru-exe", type=Path, default=DEFAULT_MINERU_EXE)
    parser.add_argument("--models-cache", type=Path, default=DEFAULT_MODELS_CACHE)
    parser.add_argument("--method", choices=["auto", "txt", "ocr"], default="auto",
                        help="auto 可对图像页走 OCR（v1 唯一失败页有望捞回）；txt 与选型样张同路")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="cuda 需 venv 里是 CUDA 版 torch（见 docstring）；异常时退 cpu 照样能跑")
    parser.add_argument("--only", action="append", metavar="SOURCE_ID",
                        help="只转指定文档，可重复给多次（冒烟/重跑用）")
    parser.add_argument("--force", action="store_true", help="已有产出也删除重做")
    args = parser.parse_args(argv)

    if not args.mineru_exe.exists():
        print(f"缺 MinerU：{args.mineru_exe}（安装见本文件 docstring，或 --mineru-exe 指定）")
        return 1
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    docs = sorted(manifest["docs"], key=lambda d: str(d["source_id"]))
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {str(d["source_id"]) for d in docs}
        if unknown:
            print(f"--only 里有 manifest 不认识的 source_id：{sorted(unknown)}")
            return 1
        docs = [d for d in docs if str(d["source_id"]) in wanted]
    if not docs:
        print("manifest.docs 为空：先完成语料归档（见 corpus/README.md）")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, Any]] = []
    batch_start = time.monotonic()
    for doc in docs:
        source_id = str(doc["source_id"])
        try:
            pdf_path = _locate_pdf(args.raw, source_id)
        except FileNotFoundError as err:
            print(f"{source_id}: {err}")
            report.append({"source_id": source_id, "ok": False, "duration_s": 0.0,
                           "returncode": None, "missing": ["pdf"], "stderr_tail": str(err)})
            continue
        actual_sha = _sha256_file(pdf_path)
        if actual_sha != doc["sha256"]:
            print(
                f"sha256 不符：{source_id}\n  manifest: {doc['sha256']}\n  实际:     {actual_sha}\n"
                "manifest 是合规与复现凭证，先修正归档或 manifest 再转换。"
            )
            return 1
        if args.force:
            shutil.rmtree(args.out / source_id, ignore_errors=True)
        existing_md = _find_output(args.out, source_id, f"{source_id}.md")
        existing_cl = _find_output(args.out, source_id, f"{source_id}_content_list.json")
        if existing_md is not None and existing_cl is not None and existing_md.stat().st_size > 0:
            entry: dict[str, Any] = {"source_id": source_id, "ok": True, "skipped": True,
                                     "md_chars": len(existing_md.read_text(encoding="utf-8"))}
            try:
                entry.update(_stats_from_content_list(existing_cl))
            except json.JSONDecodeError:
                entry = {"source_id": source_id, "ok": False, "duration_s": 0.0, "returncode": None,
                         "missing": [], "stderr_tail": "已有 content_list.json 解析失败，建议 --force 重做"}
            report.append(entry)
            print(f"{source_id}: 已有产出，跳过（--force 可重做）")
            continue
        entry = convert_doc(pdf_path, source_id, out_root=args.out, exe=args.mineru_exe,
                            models_cache=args.models_cache, method=args.method, device=args.device)
        report.append(entry)
        if entry["ok"]:
            print(f"{source_id}: {entry['pages_seen']} 页 · 块 {entry['blocks']} · {entry['duration_s']}s")
        else:
            print(f"{source_id}: 失败（returncode={entry['returncode']}，详见 convert_report.json）")

    report_path = args.out / "convert_report.json"
    report_path.write_text(
        json.dumps({"docs": report}, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    failed = [e["source_id"] for e in report if not e["ok"]]
    total_min = round((time.monotonic() - batch_start) / 60, 1)
    print(f"共 {len(report)} 份：成功 {len(report) - len(failed)}，失败 {len(failed)}"
          f"{'（' + '，'.join(failed) + '）' if failed else ''} · 总耗时 {total_min} 分钟 · 报告 → {report_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
