<h1 align="center">Seidan</h1>

<p align="center"><a href="./README.md">English</a> | <b>日本語</b></p>

<p align="center"><b>Windows &amp; NVIDIA GPU 向け マルチティア MoE 推論ランタイム</b><br>
メイン GPU VRAM + セカンダリ Tesla V100 階層 + システム RAM ストリーミング · OpenAI / Anthropic 互換ヘッドレス API</p>

<p align="center">
  <a href="#ライセンスクレジット商標"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6" alt="Platform: Windows 10/11">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-12.8%20--%2012.9-76B900" alt="CUDA 12.8 - 12.9">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/API-OpenAI%20%2F%20Anthropic-6f42c1" alt="API: OpenAI / Anthropic">
</p>

---

**Seidan** は、超大規模なスパース Mixture-of-Experts（MoE）モデルをコンシューマー／ワークステーション Windows PC 上で高速に動かすために設計された推論ランタイムです。
**メイン GPU VRAM**・任意の **セカンダリ Tesla V100**・**システム RAM** の 3 階層間でエキスパート重みをストリーミングし、CUDA Graph・2 速度 Aged-LFU キャッシュ・MTP 投機デコード・**2,200+ tok/s Fast Prefill**（画像埋め込み直接注入対応）・**ソースビルド型スタンドアロン CPU Vision エンコーダ**（`seidan-vision.exe`）によって、長文および画像付き API 推論を初日からそのまま再現できます。

### 対応モデル

- **GLM-5.3-Flash**（`UD-IQ2_XXS`, `UD-IQ3_XXS`, Vision `mmproj-BF16`）
  - 実測参考速度表（32GB / 24GB 再現 / 16GB 再現 × V100 併用・単体）: **[日本語 (`readme_GLM_5.3_FlashJP.md`)](./readme_GLM_5.3_FlashJP.md)** | [English (`readme_GLM_5.3_Flash.md`)](./readme_GLM_5.3_Flash.md)
  - **Huihui-ai 版（abliterated / 拒否応答除去モデル）GGUF**（`1_download_model.bat` の既定プリセット。利用責任は利用者に帰属します）に加え、**Unsloth 版 GGUF** でも動作対応しています（※Unsloth 版の実機動作は現時点で未検証です）。

### ロードマップ

- 共通マルチティア推論基盤上で、他の大規模スパース MoE モデルや次世代アーキテクチャにも対応できるようモデルアダプタをモジュール化していく予定です。

---

## 主な機能

- **初日から再現できる 2,200+ tok/s Fast Prefill & フルプロンプト Vision Fast Prefill**:
  - マルチアーキテクチャ対応 Fast Prefill DLL（`prebuilt/fastpf/prefix_native.dll`・SHA-256 固定・**`sm_80` / `sm_86` / `sm_89` / `sm_120`** Ampere / Ada / Blackwell 対応）およびエキスパート初期配置プロファイル（`prebuilt/profile/glm53-ud-profile.bin`）をリポジトリに同梱しているため、`git clone` とビルドだけで速度表の Prefill / Decode 性能をそのまま再現できます（`sm_70` / `sm_75` / `sm_90` 等の非対応アーキテクチャでは内蔵の通常経路へ自動フォールバック）。
  - **Full-Prompt Vision Fast Prefill**（`--fast-prefill-vision-full 1`、およびハイブリッド方式 `--fast-prefill-vision-prefix 1`）により、画像埋め込みを Fast Prefill パスへ直接注入し、128K マルチモーダル入力を最大 **3.7 倍（2,200+ tok/s）** 高速化します。
  - **省 VRAM マルチパス Fast Prefill**（Chunk-Streamed IQ `C=16`/`C=8` ＋ FP16 時 `SEIDAN_FASTPF_KV_IN_PLACE=1`）: RTX 5090 の VRAM 制限再現下での 128K 日本語実測は、16 GB で **約 1,583〜1,605 tok/s（`UD-IQ2_XXS`・5 パス・Q8 KV）** / **約 1,130〜1,175 tok/s（`UD-IQ3_XXS`・7 パス・Q4 KV）**、24 GB で **約 2,260〜2,509 tok/s（2 パス・FP16 + `kv_in_place`）**。
- **マルチアーキテクチャ CUDA Fatbin（`sm_70` – `sm_120`）& ソースビルド静的 Vision**:
  - `0_build_windows.cmd` で推論エンジン `build\seidan-serve.exe`（`sm_70;75;80;86;89;120`）と、外部 DLL 不要の静的 CPU Vision 補助バイナリ `vision\seidan-vision.exe` の両方をソースから一括ビルドします。
  - 画像付き API リクエストでは、ダウンロード済みのモデル Shard 1 と `mmproj-BF16.gguf` を直接参照します（個別の `glm53-vocab.gguf` は不要です）。
  - *（※現時点の実機検証は RTX 5090 + Tesla V100 上で実施しており、24GB / 16GB の数値は RTX 5090 の VRAM 制限下での参考値です。）*
- **Fast Prefill 優先のシステム自動判定（`[Z]`）**:
  - 初回起動時（または `2_start_server.bat` で `[Z]` を押したとき）、搭載 GPU の VRAM 総量とアーキテクチャを自動判定し、**最初に Fast Prefill を有効化できる分の VRAM キャッシュを確保したうえで**、残りの VRAM 予算から Fast Prefill が動作する範囲で最適なコンテキスト長と KV 量子化（`fp16` / `q8` / `q4`）を自動決定します（現在の空き VRAM が不足している場合は警告も表示します）。
- **MLA KV キャッシュ量子化（opt-in: `--kv-cache-quant fp16|q8|q4`）**:
  - 既定の `fp16` は従来と 100% ビット一致。
  - Group-32 `q8`（`544 B/row`）は潜在 KV の VRAM を **約 47% 削減**（128K で `+716 MiB` / 256K で `+1.4 GiB` 節約）しつつ Decode 帯域も改善（実測 `+7.7%`、KL `0.003–0.020`）。Group-32 `q4`（`288 B/row`）は **約 72% 削減**（128K で `+1.07 GiB` 節約）。
- **コールドスタート高速化 & マルチスロット RAM プレフィックスキャッシュ**:
  - `SEIDAN_COLD_OVERLAP=1` で起動時のアリーナ読込と V100 転送をオーバーラップします。ホストのピン留めはアリーナ読込の開始前に完了するため、書込み中のページを登録することはありません。
  - `--prefix-cache-ram-gib 16` で会話ターン境界の KV/KDA 状態をホスト RAM に保持し、ロールバックや複数チャット切替を **約 2.45 倍** 高速化（トークン完全一致）。
  - opt-in の `--prefix-cache-auto-pin 1`（既定 OFF）では、会話やサブエージェントの間で共通の **共有プレフィックス**（システムプロンプトやツール定義）も保持します。同じプレフィックスを持つ 2 件目の要求で prefill を共有境界で分割し、その状態を RAM 予算の保護枠（`--prefix-cache-pin-gib`、既定 `min(25%, 8 GiB)`）に置くので、以降の会話は自分の suffix だけを prefill します。`--prefix-cache-report 1` でキャッシュの統計を `DONE`・`/metrics`・`/v1/status` に出し、`POST /v1/prefix_cache/clear`（`{"scope": "all"|"pins"|"turns"}`）で空にできます。キャッシュはエンジンのプロセス内だけにあり、エンジンの再起動で空になります。
- **マルチ GPU 自動協調**:
  - **メイン GPU + セカンダリ Tesla V100**（または **Tesla V100 × 2** のメイン＋セカンダリ構成）を自動検出し、セカンダリ側へエキスパートを自動配置します（`--v100-experts -1`）。
- **OpenAI / Anthropic 互換ヘッドレス API**:
  - `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/v1/status`, `/metrics`。
  - SSE ストリーミング、画像入力（既定で base64 `data:` URL）、思考ブロック（reasoning/thinking）、ツール呼び出し、プライバシー配慮 JSONL テレメトリに対応。

---

## 動作要件

- **OS**: Windows 10 / 11（64-bit）。ネイティブツール互換のため、**半角英数字のみのパス**（例: `C:\Seidan`）への配置を推奨します。
- **CPU**: **AVX2 / FMA / F16C / BMI2** 対応 x86-64 CPU（推論エンジン CPU 経路および静的 CPU 版 `seidan-vision.exe` のビルド・実行に必要）。
- **GPU**: NVIDIA GPU（CUDA Compute Capability 7.0 以上、VRAM 16 GB 以上推奨／24 GB・32 GB で 256K 対応／**Fast Prefill DLL は `sm_80` / `sm_86` / `sm_89` / `sm_120` [Ampere / Ada / Blackwell] 対応**、`sm_70` / `sm_75` / `sm_90` 等では通常プリフィルへ自動フォールバック）
  - 任意でセカンダリ Tesla V100（32 GB）を併用すると Decode 速度が大きく向上します（詳細: [readme_GLM_5.3_FlashJP.md](./readme_GLM_5.3_FlashJP.md)）。
- **システム RAM**: GLM-5.3-Flash `UD-IQ2_XXS` / `UD-IQ3_XXS` の全エキスパートを RAM 常駐させるため **128 GB〜160 GB 以上推奨**。
- **ビルド・実行ツール**:
  - Visual Studio 2022（C++ によるデスクトップ開発 / MSVC C++20）+ Ninja + CMake 3.24+ + Git
  - **NVIDIA CUDA Toolkit 12.8〜12.9**（※CUDA 13.x は Volta / `sm_70` が廃止されたため現時点では未対応）
  - Python 3.11 以上（`1_download_model.bat` / `2_start_server.bat` が自動で `.venv` を作成し `requirements.txt` を導入します）
- **プライバシー & ローカルログ**: 既定では `127.0.0.1` のみ待受、Vision は `data:` URL のみ許可（詳細は [`SECURITY.md`](./SECURITY.md)）。エラー・診断ログはすべてローカルの `logs/`（API サーバ起動・実行ログ `server-<iq2|iq3>.log`、ネイティブエンジン・モデル読込・Vision ログ `seidan-serve-<iq2|iq3>.log`、プライバシー配慮メトリクス `metrics-<iq2|iq3>.jsonl`）へのみ保存され、外部送信は一切ありません。

---

## クイックスタート（3 ステップ）

詳細な導入・検証手順（AI エージェント向け非対話 CLI を含む）は [`AGENTS.md`](./AGENTS.md) を参照してください。

```bat
git clone https://github.com/nailad1031/Seidan.git
cd Seidan
```

1. **手順 0 — エンジンと Vision エンコーダをビルド（`0_build_windows.cmd`）**
   ```bat
   0_build_windows.cmd
   ```
   `[1/2] build\seidan-serve.exe`（`sm_70;75;80;86;89;120`）と、`[2/2] vision\seidan-vision.exe`（画像付き API リクエスト用・静的 CPU バイナリ）を一括ビルドします。
   手元の GPU アーキテクチャのみに絞って短時間でビルドする場合：
   ```bat
   set CUDA_ARCHS=120
   rem 任意: set SEIDAN_GGML_DIR=C:\path\to\llama.cpp
   0_build_windows.cmd
   ```
2. **手順 1 — モデルをダウンロード（`1_download_model.bat`）**
   - `1_download_model.bat` を実行し、Hugging Face から GGUF モデル（`UD-IQ2_XXS` / `UD-IQ3_XXS`）をダウンロードします。画像対応用の `mmproj-BF16.gguf`（約 1.1 GiB）も自動で同時取得されます（不要な場合は `--no-vision` で省略可）。
   - ダウンロード完了後、相対パス参照パック（`packs/`）が自動生成されます。
3. **手順 2 — API サーバを起動（`2_start_server.bat`）**
   - 初回起動時に GPU VRAM を自動判定し、Fast Prefill 優先で最適設定を自動入力します（メニューの `[Z]` でいつでも再判定可能）。
   - `2_start_server.bat` を実行します：
     - `[1]` OpenAI / Anthropic 互換 API サーバ起動（`http://127.0.0.1:8090/v1`）
     - `[2]` モデル・コンテキスト長・KV キャッシュ量子化（`fp16` / `q8` / `q4`）・Temperature / `top_p` / `top_k`・VRAM キャッシュ（`--cache-gib`）・ポート・V100 併用・Vision 設定の変更（`config/user_settings.json` へ保存）
     - `[3]` GPU / CUDA DLL / RAM / FastPF DLL SHA-256 / Vision / モデル整合性の環境診断
   - `[Z]` では標準（FP16）と速度優先（Q8＋エンジン既定の v2_q）を選べます。現在のモデルのパックが準備済みなら維持します。CLI は `2_start_server.bat --auto-recommend --profile standard|speed --model keep|auto`（既定は `standard` と `keep`）です。
   - 一次 GPU が CC 12.0 かつ 32000 MiB 以上の場合、Huihui の 256K プリセットは B2048 を使います。参照容量の 32607 MiB では、標準が IQ3 12.5 GiB / IQ2 14.25 GiB、速度優先が IQ3 14.0 GiB / IQ2 15.25 GiB です。起動前に搭載・空き VRAM を確認し、キャッシュを下げる場合は理由を表示します。
   - **サーバの停止・モデル解放（Unload）**: `2_start_server.bat` のコンソール画面で **`Ctrl+C`** を押すか、**ウィンドウをそのまま閉じる（`×`）** だけで停止できます。Windows Job Object により `seidan-serve.exe` ごと自動終了し、GPU VRAM とシステム RAM がすべて解放されます。

---

## 環境変数（`SEIDAN_*`）

ランタイム設定および診断には `SEIDAN_*` プレフィックスを使用します（後方互換のため旧 `SPARSION_*` / `STRATA_GLM_*` / `STRATA_*` もフォールバック対応）：

> **補足（`2_start_server.bat` 経由と直接起動の違い）:** `2_start_server.bat`（`scripts/launcher.py`）経由で起動する場合、`config/user_settings.json` および生成される `config/runtime-active.json` 内の CLI 引数・`env` 設定がシェル環境変数より優先されます。KDA の `auto` は下表の優先順位に従います。シェルの `SEIDAN_*` による直接上書きは、`seidan-serve` / `serve.server` を手動起動する場合に有効です（`SEIDAN_API_KEY` と `SEIDAN_METRICS_JSONL` は常に有効）。

| 変数名 | 説明 |
|---|---|
| `SEIDAN_API_KEY` | `/v1/*` エンドポイントで要求する任意 API キー（`Authorization: Bearer ...` または `x-api-key`） |
| `SEIDAN_METRICS_JSONL` | プライバシー配慮 JSONL テレメトリの出力パスまたは `1`/`0` |
| `SEIDAN_PREFIX_DIAG` | プレフィックス再利用診断ログを有効化（`1`） |
| `SEIDAN_KDA_GRAPH_KEYED` | `kda_graph_keyed=on/off` は実行時の `env` に `1/0` を設定し、シェル環境より優先します。既定の `auto` は一次 GPU が CC 12.0 の場合、IQ2 および量子化 KV の IQ3 に `env_defaults` へ `1` を設定します（IQ3 FP16 はエンジン既定を維持）。`auto` 時は親環境の `SEIDAN_KDA_GRAPH_KEYED`、`SPARSION_KDA_GRAPH_KEYED`、`STRATA_GLM_KDA_GRAPH_KEYED` の明示指定が優先されます（`0` や空文字も含む）。エンジンはこの順に読みます。`--graphs 0` でグラフは無効になります。 |
| `SEIDAN_V100_GRAPH` | セカンダリ V100 階層での CUDA Graph キャプチャ（`1`/`0`） |
| `SEIDAN_CACHE_DECAY` | `aged_lfu` エキスパートキャッシュの減衰係数（`0.50`–`0.999`） |
| `SEIDAN_CACHE_TWO_SPEED` | 2 速度 Aged-LFU パラメータ（`fast,slow,weight`） |
| `SEIDAN_ELASTIC_FINE` | 細粒度 Elastic VRAM エキスパートキャッシュ（`1`/`0`） |
| `SEIDAN_BRIDGE_GRAPH` | Dense / MoE ブリッジ区間の CUDA Graph キャプチャ（`1`/`0`） |
| `SEIDAN_TOKEN_PF` | トークン→エキスパート先読み層範囲（例: `3,6`） |
| `SEIDAN_MTP_TRACE` | MTP 投機デコード受理トレースを有効化（`1`） |
| `SEIDAN_FAST_PREFILL_VISION_PREFIX` | ハイブリッド Vision Prefix Fast Prefill（`1`/`0`、CLI `--fast-prefill-vision-prefix` 優先） |
| `SEIDAN_FAST_PREFILL_VISION_FULL` | DLL `_img_v1`/`_img_v2` 経由のフルプロンプト Vision Fast Prefill（`1`/`0`、CLI `--fast-prefill-vision-full` 優先） |
| `SEIDAN_FASTPF_KV_IN_PLACE` | Fast Prefill からエンジンの FP16 MLA KV バッファへ直接書込（`1`/`0`。`launcher.py` は FP16 時に自動 ON、`--kv-cache-quant q8\|q4` 時は自動無効） |
| `SEIDAN_COLD_OVERLAP` | コールドスタート時のアリーナ読込・V100 転送オーバーラップ（`1`/`0`） |
| `SEIDAN_KV_CACHE_QUANT` | opt-in MLA 潜在 KV キャッシュ量子化（既定 `fp16`、`q8` または `q4`。CLI `--kv-cache-quant` 優先） |
| `SEIDAN_PREFIX_CACHE_RAM_GIB` | ホスト RAM マルチスロット・プレフィックスキャッシュ上限 GiB（`0`–`128`。CLI `--prefix-cache-ram-gib` 優先） |
| `SEIDAN_PREFIX_CACHE_AUTO_PIN` | opt-in の共有プレフィックス auto-pin（`1`/`0`、既定 `0`。RAM 予算 > 0 が必要で、0 のときは警告して無視。CLI `--prefix-cache-auto-pin` 優先） |
| `SEIDAN_PREFIX_CACHE_PIN_*` | auto-pin の調整値（`_GIB`、`_MAX`、`_MIN_TOKENS`、`_MAX_SUFFIX`、`_ALIGN`、`_SNAP_WINDOW`、`_FIRST`、`_FIRST_MIN_SUFFIX`、`_HISTORY`、`_PROBATION`、`_HALF_LIFE`）。auto-pin が ON のときだけ読み、CLI `--prefix-cache-pin-*` 優先 |
| `SEIDAN_PREFIX_CACHE_REPORT` | プレフィックスキャッシュの統計を `DONE` / `/metrics` / `/v1/status` に出す（`1`/`0`、既定は auto-pin と同じ値） |
| `SEIDAN_PREFIX_CACHE_EVICT` | ターンエントリの追い出し順：`lru`（既定）または `lineage`（会話の古い祖先を先に） |
| `SEIDAN_PREFIX_CACHE_KV_NATIVE` | `--kv-cache-quant q8\|q4` のとき、RAM プレフィックスキャッシュの潜在 KV 行を量子化形式のまま保持（F16 の `1024` ではなく `544` / `288 B/row`、復元時に再量子化しない）。`1`/`0`、既定 `1`。`fp16` では無効果。プレフィックスイメージのファイルは F16 のまま。CLI `--prefix-cache-kv-native` 優先 |
| `SEIDAN_FAST_PREFILL_DEVICE` | Fast Prefill DLL を実行する CUDA デバイス番号の上書き指定（`sm_80/86/89/120`） |

---

## リポジトリ構成

```text
Seidan/
├── CMakeLists.txt             # トップレベル CMake ビルド定義（ターゲット: seidan-serve）
├── 0_build_windows.cmd        # 手順 0: seidan-serve.exe + 静的 vision/seidan-vision.exe 一括ビルド
├── 1_download_model.bat       # 手順 1: 対話式モデル & mmproj ダウンローダー & pack 生成
├── 2_start_server.bat         # 手順 2: FastPF 優先自動判定・環境診断・API サーバ起動ランチャー
├── AGENTS.md                  # 初回導入・検証手順ガイド（ユーザー & AI エージェント向け）
├── cmake/                     # CMake 補助モジュール
├── include/                   # エンジン公開ヘッダ
├── src/                       # C++/CUDA マルチティア推論エンジン本体
├── third_party/ggml/          # GGML 共通定義およびライセンス
├── tools/vision/              # 静的 CPU Vision エンコーダ（seidan-vision.exe）ソースビルド
├── prebuilt/
│   ├── fastpf/                # 同梱 Fast Prefill DLL（prefix_native.dll + LICENSE.txt）
│   └── profile/               # エキスパート頻度プロファイル（glm53-ud-profile.bin, MIT）
├── serve/                     # OpenAI / Anthropic 互換ヘッドレス API サーバ
├── scripts/                   # ランチャー、HF ダウンローダー、GGUF パック生成ツール
├── config/                    # 既定のユーザー設定テンプレート
├── models/                    # モデル格納フォルダ（例: models/GLM-5.3-Flash/UD-IQ3_XXS/）
├── README.md                  # ドキュメント（英語）
├── README_JP.md               # ドキュメント（日本語）
├── readme_GLM_5.3_Flash.md    # GLM-5.3-Flash 実測参考速度表（英語）
├── readme_GLM_5.3_FlashJP.md  # GLM-5.3-Flash 実測参考速度表（日本語）
├── requirements.txt           # Python ランタイム依存一覧
├── LICENSE                    # MIT ライセンス（公開ソースコードおよび prebuilt/profile/）
├── SECURITY.md                # 既定のセキュリティ設計および脆弱性報告窓口
├── NOTICE                     # 著作権一覧・上流由来・ライセンス適用範囲
├── FAST_PREFILL_LICENSE.txt   # prebuilt/fastpf/prefix_native.dll のバイナリ利用条件
└── THIRD_PARTY_LICENSES.txt   # サードパーティ帰属表示およびライセンス全文
```

---

## ライセンス・クレジット・商標

1. **公開ソースコード（`LICENSE`）**:
   - 本リポジトリに含まれるソースコード、スクリプト、ドキュメント、および `prebuilt/profile/glm53-ud-profile.bin` は **MIT License** の下で公開されています（[`LICENSE`](./LICENSE) を参照）。
2. **上流プロジェクトの由来と帰属表示（`NOTICE`）**:
   - Seidan は **[Strata](https://github.com/Niko1221/Strata)**（MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors）をベースに拡張されており、**[llama.cpp](https://github.com/ggml-org/llama.cpp)** および **[ggml](https://github.com/ggml-org/ggml)**（MIT License, Copyright (c) 2023-2026 The ggml authors）のヘッダ・定義を組み込んでいます。著作権者一覧と適用境界の詳細は [`NOTICE`](./NOTICE) を参照してください。
3. **リポジトリ同梱 Fast Prefill DLL（`prebuilt/fastpf/prefix_native.dll`・MIT 対象外）**:
   - `prebuilt/fastpf/prefix_native.dll` は **MIT ライセンスの対象外** であり、バイナリ形式として [`FAST_PREFILL_LICENSE.txt`](./FAST_PREFILL_LICENSE.txt) の条件で配布されます（ビルドに **[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)** v4.8.0 [BSD-3-Clause]、ggml [MIT]、Strata [MIT]、および NVIDIA CUDA Toolkit 12.8 静的ランタイム [NVIDIA CUDA Toolkit EULA] を使用）。詳細は [`THIRD_PARTY_LICENSES.txt`](./THIRD_PARTY_LICENSES.txt) を参照してください。
4. **モデル重み**:
   - 本リポジトリにはモデル重みを含みません。`1_download_model.bat` でダウンロードされる GGUF モデルおよび `mmproj` は Hugging Face の各配布元から直接取得され、それぞれのアップストリームライセンスに従います。
5. **商標および非提携**:
   - NVIDIA、CUDA、cuBLAS、GeForce、RTX、Tesla、Microsoft、Windows、Visual Studio、OpenAI、Anthropic、Hugging Face、Zhipu AI / Z.ai、GLM、Unsloth、Huihui-ai は各社の商標または登録商標です。Seidan は独立したプロジェクトであり、これらの企業・団体とは提携・推奨関係にありません。
