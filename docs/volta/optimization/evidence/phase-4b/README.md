# Phase 4B の証拠と再現

[総括](../../phase-4b-report.md)・[Spark](../../spark-design.md)・[Dense](../../dense-attention-design.md)・[V](../../v-quantization-design.md)・[W4](../../w4a16-design.md)・[計測環境](../../profiler-environment.md)・[実装計画](../../implementation-plan.md)

調査日は2026年12月14日 JST。開始時の WSL/SSH `git ls-remote` と checkout の `rev-parse HEAD` を照合した。作業開始時の Windows 作業ディレクトリには checkout がなく、GitHub から feature を取得し、専用 worktree は差分なしで開始した。

| 対象 | 固定した値 |
|---|---|
| [fork の Phase 4A](https://github.com/maestro-mu/tela-volta/tree/5d88f289c79ae001f0e01555d14fa8de6c267226) | feature/volta-optimization = 5d88f289c79ae001f0e01555d14fa8de6c267226 |
| [安定版](https://github.com/maestro-mu/tela-volta/tree/3a664079bd522853fb722d61335f62cb15504358) | main = v0.1.0 peeled = 3a664079bd522853fb722d61335f62cb15504358。annotated tag object = 3d28b068cd7b1f14e5161b101d942bfa1f60a3d1 |
| archive/volta-sm70、archive/volta-t2va-pr | 38a2566ca4577f383fe3019eaaa85592d1e5df2f、e17d5b3a811f12083a70fa0b858fef33de36a622 |
| [本家](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151) | main = 2ec10aadba0d95899f587c38952504ca92bfe151。Spark 各ファイルと plan の [Git blob 対照表](source-blobs.csv) |
| [1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3)、[CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) | sweet の指定 checkout は各リンクの SHA、git status --porcelain は空。既存 checkout の変更なし |
| [公開 INT4](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/tree/7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b/dit) | revision 7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b。配布 metadata と HTTP Range のみ |

## 何を比較したか

- [source-blobs.csv](source-blobs.csv) は両 tree の `git rev-parse <commit>:<path>`。Spark の12ファイルのうち10個は内容一致。異なる2個は layout.cuh（型付き同期 copy、commit/wait の guard）と reblock_project.cu（Gram の容量等）。一致は SM70 上でそのままコンパイル・実行可能という判定を意味しない。plan と dispatch、共通 PTX、CMake の分岐も確認が必要。
- [int4_header.py](int4_header.py) は範囲を無視したサーバー応答を読まずに終了する。実取得は 8＋146,368 B。dtype、shape、offset から集計し、全範囲と配布サイズを照合した。[int4-header.json](int4-header.json)
- [eros_header.py](eros_header.py) は sweet 上の 4A と同一パスの Eros ファイルをローカルに読み、97,496 B の JSON ヘッダーを集計。948個の格納 tensor と740個の runtime view を区別する。再現は `python3 eros_header.py /path/to/eros.safetensors`。[eros-header.json](eros-header.json)
- [model.py](model.py) は追跡済みの Eros tensor 台帳、公開 INT4 集計、4Aの通常テレメトリを読む。Sparse の sink/padding/summary/2-step warmup を含む演算数、時間の感度、stage 内の NVML サンプル、W4 の条件付き見積もりを再計算する。[model.json](model.json)
- [v_tiles.cu](v_tiles.cu) は実装の normal/diagnostic/strict と同じ `prepare.cu` を直接使用する試験 executable。128行 tile の3-pass版を隣に置き、モデル・CLI をロードせずに計時と bit 比較を行う。6組の parity と22組の timing を記録した。ログ末尾の利用率94%は直前の計測窓を含み、試験後の再照会は空き31,837 MiB・0%。[v-tiles.log](v-tiles.log)
- [4A profiler](../phase-4a/README.md) の counter failure を継承。今回の SSH 読み取りは nvprof 12.9.79、RmProfilingAdminOnly=1、ncu/nsys の PATH 検出なし。モデル・映像・音声、private workflow、raw trace は本証拠に含めない。

## 再現

リポジトリ root で実行する。最初のコマンドは offline。二つ目は pinned model のヘッダーのみを読む任意の再確認。

```bash
python3 docs/volta/optimization/evidence/phase-4b/model.py
python3 docs/volta/optimization/evidence/phase-4b/int4_header.py
```

V100 追試は sweet のディスク上の専用ディレクトリに v_tiles.cu と [v_tiles.sh](v_tiles.sh) を置き、そこで `bash v_tiles.sh /path/to/v0.1.0`。旧版 kernel ソースのハッシュ、既存 lock、アイドル・空き条件をスクリプト内で検査する。timing 行は行数・反復・旧 ms・新 ms、parity 行は行数・policy（0 normal、1 strict、2 diagnostic）・異常入力・一致・旧 admission・旧 warnings。一致フラグには新旧 status と全データの照合を含む。独立ベンチの合成値と、通常 CLI の全尺3回に由来する [4A baseline](../phase-4a/baseline.json) は別集団である。
