"""Interactive & CLI model downloader for Seidan Runtime.

Downloads supported model GGUF shards (currently GLM-5.3-Flash UD-IQ2_XXS / UD-IQ3_XXS)
into `<ROOT>/models/GLM-5.3-Flash/<Quant>/` (Huihui-ai abliterated, default) or
`<ROOT>/models/GLM-5.3-Flash/unsloth/<Quant>/` (Unsloth), plus optional Vision mmproj
into `<ROOT>/vision/`, and builds a relative-path reference pack into `<ROOT>/packs/`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from glm_pack import pack as build_pack  # noqa: E402

SETTINGS_PATH = ROOT / "config" / "user_settings.json"
DEFAULT_SETTINGS_PATH = ROOT / "config" / "user_settings.default.json"
SOURCE_MARKER_NAME = ".source.json"

CATALOG = {
    "huihui-iq2": {
        "label": "GLM-5.3-Flash UD-IQ2_XXS (Huihui-ai abliterated) — 約 95 GiB / 高速 DLL v3対応",
        "model_key": "iq2",
        "source": "huihui",
        "repo_id": "huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
        "subdir": "GLM-5.3-Flash/UD-IQ2_XXS",
        "pack_dir": "glm53-iq2xxs",
        "approx_gib": 95.0,
        "files": [
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00002-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00003-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00004-of-00004.gguf",
        ],
    },
    "huihui-iq3": {
        "label": "GLM-5.3-Flash UD-IQ3_XXS (Huihui-ai abliterated) — 約 112 GiB / 高精度 DLL v3対応",
        "model_key": "iq3",
        "source": "huihui",
        "repo_id": "huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
        "subdir": "GLM-5.3-Flash/UD-IQ3_XXS",
        "pack_dir": "glm53-iq3xxs",
        "approx_gib": 112.5,
        "files": [
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00002-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00003-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00004-of-00004.gguf",
        ],
    },
    "unsloth-iq2": {
        "label": "GLM-5.3-Flash UD-IQ2_XXS (Unsloth 公式ベース / 実動作未検証) — 約 95 GiB",
        "model_key": "iq2",
        "source": "unsloth",
        "repo_id": "unsloth/GLM-5.3-Flash-GGUF",
        "subdir": "GLM-5.3-Flash/unsloth/UD-IQ2_XXS",
        "pack_dir": "glm53-unsloth-iq2xxs",
        "approx_gib": 95.0,
        "files": [
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00002-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00003-of-00004.gguf",
            "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00004-of-00004.gguf",
        ],
    },
    "unsloth-iq3": {
        "label": "GLM-5.3-Flash UD-IQ3_XXS (Unsloth 公式ベース / 実動作未検証) — 約 112 GiB",
        "model_key": "iq3",
        "source": "unsloth",
        "repo_id": "unsloth/GLM-5.3-Flash-GGUF",
        "subdir": "GLM-5.3-Flash/unsloth/UD-IQ3_XXS",
        "pack_dir": "glm53-unsloth-iq3xxs",
        "approx_gib": 112.5,
        "files": [
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00002-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00003-of-00004.gguf",
            "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00004-of-00004.gguf",
        ],
    },
}

VISION_SPEC = {
    "repo_id": "unsloth/GLM-5.3-Flash-GGUF",
    "remote_file": "mmproj-BF16.gguf",
    "local_path": ROOT / "vision" / "GLM-5.3-Flash-mmproj-BF16.gguf",
    "approx_gib": 1.1,
}


class _StripCrossOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when a redirect crosses to a different host (e.g. HF -> S3/CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc.lower()
            new_host = urllib.parse.urlsplit(new_req.full_url).netloc.lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_HTTP_OPENER = urllib.request.build_opener(_StripCrossOriginAuthRedirectHandler())


def fmt_gib(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.2f} GiB"


def _has_gguf_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def _read_source_marker(target_dir: Path) -> dict:
    marker = target_dir / SOURCE_MARKER_NAME
    if not marker.is_file():
        return {}
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_source_marker(target_dir: Path, source: str, repo_id: str, files_sizes: dict[str, int]) -> None:
    marker = target_dir / SOURCE_MARKER_NAME
    payload = {
        "source": source,
        "repo_id": repo_id,
        "files": files_sizes,
    }
    marker.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _remote_content_length(url: str, token: str | None = None) -> int | None:
    headers = {"User-Agent": "seidan-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with _HTTP_OPENER.open(req, timeout=30) as resp:
            clen = resp.headers.get("Content-Length")
            if clen and clen.isdigit():
                return int(clen)
    except Exception:
        return None
    return None


def resolve_model_dir(model_key: str, source: str = "huihui") -> Path:
    quant = "UD-IQ2_XXS" if model_key == "iq2" else "UD-IQ3_XXS"
    if source == "unsloth":
        return ROOT / "models" / "GLM-5.3-Flash" / "unsloth" / quant
    primary = ROOT / "models" / "GLM-5.3-Flash" / quant
    legacy = ROOT / "models" / quant
    if primary.is_dir() and list(primary.glob("*.gguf")):
        return primary
    if legacy.is_dir() and list(legacy.glob("*.gguf")):
        return legacy
    return primary


def pack_dir_for(model_key: str, source: str = "huihui") -> Path:
    if source == "unsloth":
        name = "glm53-unsloth-iq2xxs" if model_key == "iq2" else "glm53-unsloth-iq3xxs"
    else:
        name = "glm53-iq2xxs" if model_key == "iq2" else "glm53-iq3xxs"
    return ROOT / "packs" / name


def model_status(model_key: str, source: str = "huihui") -> str:
    mdir = resolve_model_dir(model_key, source=source)
    pfile = pack_dir_for(model_key, source=source) / "glm_model.json"
    shards = sorted(mdir.glob("*.gguf")) if mdir.is_dir() else []
    if len(shards) >= 4 and pfile.is_file():
        total = sum(s.stat().st_size for s in shards)
        return f"導入済み ({len(shards)} shards / {fmt_gib(total)} / pack OK)"
    if shards:
        return f"一部ファイルあり ({len(shards)} shards / pack {'OK' if pfile.is_file() else '未生成'})"
    return "未ダウンロード"


def vision_status() -> str:
    mmproj = VISION_SPEC["local_path"]
    exe = ROOT / "vision" / "seidan-vision.exe"
    if mmproj.is_file() and exe.is_file():
        return f"導入済み ({fmt_gib(mmproj.stat().st_size)})"
    if mmproj.is_file():
        return "mmproj のみあり (0_build_windows.cmd で seidan-vision.exe をビルドしてください)"
    if exe.is_file():
        return "未ダウンロード (テキスト専用で動作可 / [5] で画像入力を有効化)"
    return "未ダウンロード (テキスト専用で動作可)"


def download_with_urllib(url: str, dest: Path, token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "seidan-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = _HTTP_OPENER.open(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and existing > 0:
            remote_size = _remote_content_length(url, token=token)
            if remote_size is not None and remote_size == existing:
                part.replace(dest)
                return
            raise RuntimeError(
                f"HTTP 416 range mismatch for {dest.name} (local .part={existing}, remote={remote_size}); "
                f"remove {part} and retry"
            ) from e
        raise

    with resp:
        status = getattr(resp, "status", 200)
        if status == 200 and existing > 0:
            # Server ignored Range; restart from 0
            existing = 0
            mode = "wb"
        elif status == 206:
            mode = "ab"
        else:
            mode = "wb"
        clen = resp.headers.get("Content-Length")
        expected_total: int | None = None
        if status == 206:
            crange = resp.headers.get("Content-Range", "")
            if "/" in crange:
                tot_str = crange.rsplit("/", 1)[-1].strip()
                if tot_str.isdigit():
                    expected_total = int(tot_str)
        if expected_total is None and clen and clen.isdigit():
            expected_total = existing + int(clen)

        done = existing
        t0 = time.monotonic()
        last_print = 0.0
        with part.open(mode) as fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_print >= 0.5:
                    elapsed = max(now - t0, 1e-3)
                    mbps = (done - existing) / (1024 * 1024) / elapsed
                    if expected_total:
                        pct = done * 100.0 / expected_total
                        print(f"\r  {dest.name}: {pct:5.1f}% ({fmt_gib(done)} / {fmt_gib(expected_total)}) {mbps:6.1f} MiB/s", end="", flush=True)
                    else:
                        print(f"\r  {dest.name}: {fmt_gib(done)} {mbps:6.1f} MiB/s", end="", flush=True)
                    last_print = now

        if expected_total is not None and done != expected_total:
            print()
            raise RuntimeError(
                f"ダウンロードが途中で中断されました ({dest.name}: {done} / {expected_total} bytes)。"
                "再実行すると続きから再開します。"
            )
        if done == 0:
            print()
            raise RuntimeError(f"空の応答を受信しました ({dest.name})")
        print(f"\r  {dest.name}: 100.0% ({fmt_gib(done)}) 完了" + " " * 20)
    part.replace(dest)


def download_hf_file(repo_id: str, remote_file: str, dest: Path, *, dry_run: bool = False) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_file}"
    if dry_run:
        print(f"  [dry-run] {url} -> {dest}")
        return
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [HF Hub] {repo_id} :: {remote_file}")
        tmp_dir = ROOT / "models" / ".hf_dl_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        got = Path(hf_hub_download(
            repo_id=repo_id,
            filename=remote_file,
            local_dir=str(tmp_dir),
            token=token,
        ))
        if got.resolve() != dest.resolve():
            shutil.move(str(got), str(dest))
        return
    except ImportError:
        pass
    except Exception as exc:
        print(f"  [WARN] huggingface_hub 経由で失敗 ({exc}); 直接 HTTP ダウンロードへ切替えます。")
    download_with_urllib(url, dest, token=token)


def check_free_space(target_dir: Path, need_gib: float) -> bool:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(target_dir).free / (1024 ** 3)
    print(f"[ディスク空き容量] {target_dir}: {free_gib:.1f} GiB (目安必要量: {need_gib:.1f} GiB)")
    if free_gib < need_gib + 2.0:
        print(f"[警告] 空き容量が不足している可能性があります (空き {free_gib:.1f} GiB < 必要目安 {need_gib + 2.0:.1f} GiB)。")
        return False
    return True


def update_selected_model(model_key: str, source: str) -> None:
    existed = SETTINGS_PATH.is_file()
    src_path = SETTINGS_PATH if existed else DEFAULT_SETTINGS_PATH
    if not src_path.is_file():
        return
    data = json.loads(src_path.read_text(encoding="utf-8-sig"))
    data["model_key"] = model_key
    data["model_source"] = source
    if not existed:
        # Leave hardware_calibrated=False so 2_start_server.bat still applies GPU VRAM auto-recommendation!
        data["hardware_calibrated"] = False
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[設定更新] デフォルトモデルを '{model_key}' ({source}) に設定しました: {SETTINGS_PATH}")


def _can_reuse_existing(dest: Path, repo_id: str, remote_file: str, marker: dict, token: str | None) -> bool:
    if not dest.is_file() or not _has_gguf_magic(dest):
        return False
    local_size = dest.stat().st_size
    if local_size < 1_000_000:
        return False
    marker_repo = marker.get("repo_id")
    if marker_repo and marker_repo != repo_id:
        return False
    recorded_size = (marker.get("files") or {}).get(dest.name)
    if isinstance(recorded_size, int) and recorded_size == local_size:
        return True
    url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_file}"
    remote_size = _remote_content_length(url, token=token)
    if remote_size is not None:
        return local_size == remote_size
    # Offline fallback: reuse only when marker repo matches or no conflicting marker exists
    return True


def install_model(entry_key: str, *, dry_run: bool = False, yes: bool = False, with_vision: bool = True) -> int:
    spec = CATALOG[entry_key]
    target_dir = ROOT / "models" / spec["subdir"]
    pack_dir = ROOT / "packs" / spec["pack_dir"]
    mmproj_dest = VISION_SPEC["local_path"]
    need_vision = with_vision and not (
        mmproj_dest.is_file() and _has_gguf_magic(mmproj_dest) and mmproj_dest.stat().st_size > 500_000_000
    )
    need_gib = spec["approx_gib"] + (VISION_SPEC["approx_gib"] if need_vision else 0.0)
    print("\n" + "=" * 68)
    print(f" ダウンロード対象: {spec['label']}")
    print(f" リポジトリ      : https://huggingface.co/{spec['repo_id']}")
    print(f" 保存先          : {target_dir}")
    print(f" Pack 出力先     : {pack_dir} (相対パス参照)")
    if with_vision:
        v_note = "既存利用 (SKIP)" if not need_vision else f"同時ダウンロード (~{VISION_SPEC['approx_gib']:.1f} GiB -> {mmproj_dest})"
        print(f" Vision (mmproj) : {v_note}")
    print("=" * 68)
    enough = check_free_space(ROOT / "models", need_gib)
    if not enough and not yes and not dry_run:
        ans = input("このまま続行しますか? [y/N]: ").strip().lower()
        if ans != "y":
            print("キャンセルしました。")
            return 1

    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
    marker = _read_source_marker(target_dir)
    if marker.get("repo_id") and marker["repo_id"] != spec["repo_id"] and not dry_run:
        raise RuntimeError(
            f"保存先 {target_dir} には別ソース ({marker['repo_id']}) のファイルが存在します。"
            "混在を防ぐため、不要なファイルを移動または削除してから再実行してください。"
        )
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    files_sizes: dict[str, int] = dict(marker.get("files") or {})
    for rel in spec["files"]:
        dest = target_dir / Path(rel).name
        if not dry_run and _can_reuse_existing(dest, spec["repo_id"], rel, marker, token):
            files_sizes[dest.name] = dest.stat().st_size
            print(f"  [SKIP] 既存ファイルを使用: {dest.name} ({fmt_gib(dest.stat().st_size)})")
            continue
        download_hf_file(spec["repo_id"], rel, dest, dry_run=dry_run)
        if not dry_run and dest.is_file():
            files_sizes[dest.name] = dest.stat().st_size

    if dry_run:
        print(f"  [dry-run] build_pack({target_dir}, {pack_dir}, relative=True)")
        if with_vision:
            install_vision(dry_run=True)
        return 0

    _write_source_marker(target_dir, spec["source"], spec["repo_id"], files_sizes)
    print("\n[Pack 生成] GGUF ヘッダを解析し相対パス参照パックを生成しています...")
    build_pack(target_dir, pack_dir, relative=True)
    update_selected_model(spec["model_key"], spec["source"])
    if with_vision:
        try:
            install_vision(dry_run=False)
        except Exception as exc:
            print(f"\n[警告] Vision (mmproj-BF16.gguf) の同時取得に失敗しました: {exc}")
            print("       テキストモデルは導入済みです。画像入力を有効にするには 1_download_model.bat の [5] で再実行してください。")
    print("\n[完了] モデルの準備が完了しました！次は 2_start_server.bat を実行してください。")
    return 0


def install_vision(*, dry_run: bool = False) -> int:
    dest = VISION_SPEC["local_path"]
    print("\n" + "=" * 68)
    print(" Vision コンポーネント (mmproj-BF16.gguf) ダウンロード")
    print(f" リポジトリ : https://huggingface.co/{VISION_SPEC['repo_id']}")
    print(f" 保存先     : {dest}")
    print("=" * 68)
    if dest.is_file() and _has_gguf_magic(dest) and dest.stat().st_size > 500_000_000 and not dry_run:
        print(f"[SKIP] 既に存在します: {dest} ({fmt_gib(dest.stat().st_size)})")
        return 0
    check_free_space(dest.parent, VISION_SPEC["approx_gib"])
    download_hf_file(VISION_SPEC["repo_id"], VISION_SPEC["remote_file"], dest, dry_run=dry_run)
    print("[完了] Vision コンポーネントの準備が完了しました。")
    return 0


def rebuild_pack_only(model_key: str, source: str = "huihui") -> int:
    src = resolve_model_dir(model_key, source=source)
    out = pack_dir_for(model_key, source=source)
    if not src.is_dir() or not list(src.glob("*.gguf")):
        print(f"[ERROR] GGUF ファイルが見つかりません: {src}")
        return 1
    build_pack(src, out, relative=True)
    return 0


def interactive_menu() -> int:
    while True:
        free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
        print("\n" + "=" * 72)
        print("  Seidan モデル ダウンロードツール")
        print("=" * 72)
        print(f"  配置ルート       : {ROOT}")
        print(f"  空き容量         : {free_gib:.1f} GiB")
        print(f"  IQ2 (Huihui)     : {model_status('iq2', 'huihui')}")
        print(f"  IQ3 (Huihui)     : {model_status('iq3', 'huihui')}")
        u2, u3 = model_status("iq2", "unsloth"), model_status("iq3", "unsloth")
        if u2 != "未ダウンロード" or u3 != "未ダウンロード":
            print(f"  IQ2 (Unsloth)    : {u2}")
            print(f"  IQ3 (Unsloth)    : {u3}")
        print(f"  Vision 状態      : {vision_status()}")
        print("-" * 72)
        print("  [1] GLM-5.3-Flash UD-IQ2_XXS (Huihui-ai abliterated)  約 95 GiB + mmproj [高速 / 既定]")
        print("  [2] GLM-5.3-Flash UD-IQ3_XXS (Huihui-ai abliterated)  約 112 GiB + mmproj [高精度 / 既定]")
        print("  [3] GLM-5.3-Flash UD-IQ2_XXS (Unsloth 公式ベース)     約 95 GiB + mmproj [実動作未検証]")
        print("  [4] GLM-5.3-Flash UD-IQ3_XXS (Unsloth 公式ベース)     約 112 GiB + mmproj [実動作未検証]")
        print("  [5] Vision コンポーネント (mmproj-BF16) のみ単独取得  約 1.1 GiB [画像入力用]")
        print("  [6] 手動配置済み models/GLM-5.3-Flash/... から pack 再生成 (IQ2 / IQ3)")
        print("  [0] 終了")
        print("  ※ Huihui-ai 版は拒否応答を除去した改変 (abliterated) モデルです。利用責任は利用者に帰属します。")
        print("=" * 72)
        choice = input("番号を選択してください [0-6]: ").strip()
        try:
            if choice == "0" or choice == "":
                return 0
            elif choice == "1":
                install_model("huihui-iq2")
            elif choice == "2":
                install_model("huihui-iq3")
            elif choice == "3":
                install_model("unsloth-iq2")
            elif choice == "4":
                install_model("unsloth-iq3")
            elif choice == "5":
                install_vision()
            elif choice == "6":
                sub = input("対象モデルを入力してください (iq2 / iq3 / unsloth-iq2 / unsloth-iq3): ").strip().lower()
                if sub in ("iq2", "iq3"):
                    rebuild_pack_only(sub, source="huihui")
                elif sub in ("unsloth-iq2", "unsloth-iq3"):
                    rebuild_pack_only(sub.split("-", 1)[1], source="unsloth")
                else:
                    print("iq2 / iq3 / unsloth-iq2 / unsloth-iq3 のいずれかを指定してください。")
            else:
                print("無効な選択です。")
        except Exception as exc:
            print(f"[ERROR] 処理中にエラーが発生しました: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", choices=list(CATALOG.keys()) + ["vision"], help="非対話でダウンロードを実行")
    ap.add_argument("--rebuild-pack", choices=["iq2", "iq3", "unsloth-iq2", "unsloth-iq3"], help="配置済み GGUF から pack のみ再生成")
    ap.add_argument("--status", action="store_true", help="現在のモデル導入状態を表示して終了")
    ap.add_argument("--dry-run", action="store_true", help="実ダウンロードせず URL・パスのみ検証")
    ap.add_argument("--no-vision", action="store_true", help="モデル取得時に Vision mmproj を同時ダウンロードしない")
    ap.add_argument("--yes", action="store_true", help="確認プロンプトをスキップ")
    args = ap.parse_args()

    if args.status:
        print(f"ROOT   : {ROOT}")
        print(f"IQ2    : {model_status('iq2', 'huihui')}")
        print(f"IQ3    : {model_status('iq3', 'huihui')}")
        u2, u3 = model_status("iq2", "unsloth"), model_status("iq3", "unsloth")
        if u2 != "未ダウンロード":
            print(f"IQ2(U) : {u2}")
        if u3 != "未ダウンロード":
            print(f"IQ3(U) : {u3}")
        print(f"Vision : {vision_status()}")
        return 0
    if args.rebuild_pack:
        if args.rebuild_pack.startswith("unsloth-"):
            return rebuild_pack_only(args.rebuild_pack.split("-", 1)[1], source="unsloth")
        return rebuild_pack_only(args.rebuild_pack, source="huihui")
    if args.download == "vision":
        return install_vision(dry_run=args.dry_run)
    if args.download:
        return install_model(args.download, dry_run=args.dry_run, yes=args.yes, with_vision=not args.no_vision)
    return interactive_menu()


if __name__ == "__main__":
    raise SystemExit(main())
