# Tela Volta

**NVIDIA Tesla V100（Volta / SM70）で MiniMax H3 の映像とステレオ音声を生成できます。**

[English](README.md) · [V100 ビルド手順](docs/SM70.md) · [v0.1.0 リリースノート](RELEASE_NOTES.md) · [本家の README](README.upstream.md)

Tela Volta は [sfumato-ai/tela](https://github.com/sfumato-ai/tela) の独立フォークです。
**正式版 v0.1.0** と `main` では、文章だけの T2VA と、文章に静止画を1枚添える Ref2VA の両方で、音声付き MP4 を生成できます。
通常の CLI と[公開 C ABI v5](native/include/tela/engine.h) から、LCM と `res_multistep` を選べます。
生成処理はネイティブの C++20 と CUDA で動作し、Python や PyTorch のランタイムは不要です。

## 最初の動画を生成する

1. 検証環境は Tesla V100 32 GiB、Linux、CUDA 12.9、GCC 14、CMake 3.28 以上です。Ninja または Make と、FFmpeg、ffprobe を用意します。
2. [ビルド手順](docs/SM70.md#build)に従い、1Cat-vLLM と CUTLASS を指定コミットで用意します。専用のビルド先で `CMAKE_CUDA_ARCHITECTURES=70` を指定します。SM70 には CUDA 12.x が必要です。CUDA 13 での SM70 コンパイルと、Modern との混在ビルドには対応していません。
3. [モデル一覧](docs/SM70.md#model-files)に記載の Eros-Max INT8、Qwen3-VL INT8、映像・音声 VAE を用意します。リポジトリ直下で [T2VA の生成例](docs/SM70.md#reproducible-smoke-render)を実行すると、おもちゃの船の動画が `native-t2va.mp4` に出力されます。
4. 画像を使う場合は[静止画1枚の Ref2VA の例](docs/SM70.md#single-image-ref2va)を参照してください。画像は動画全体の参考に使われ、先頭フレームは固定されません。

## ビルドとインストール

今回は**ソースコードの配布**です。`maestro-mu/tela-volta` のタグ `v0.1.0` からビルドしてください。
本家由来の `install.sh` と `install.ps1` は sfumato-ai/tela のバイナリを取得します。
CLI のバージョン表示は本家の `0.5.19` と ABI v5 を維持しています。

Volta と Modern はビルド先を分け、同じ CMake ターゲットを使います。Modern の既定は SM86・89・120 です。外部の固定リビジョンが必要なのは SM70 だけです。

| ターゲット | 出力・用途 |
| --- | --- |
| `tela-cli` | エンジンを静的リンクした実行ファイル `tela` |
| `tela` | C ABI v5 の共有ライブラリ。Linux の Ninja では `libtela.so` を指定 |
| `tela_engine` | ビルド内で使う静的エンジン |
| `tela_w4a4` | Modern 版だけに含まれる独立ライブラリ |

Linux の Ninja では `cmake --build build-sm70 --parallel 4 --target tela-cli libtela.so` で SM70 の CLI と共有ライブラリをビルドします。
[インストール先](docs/SM70.md#build)はトークナイザー、プリセット、ライセンスを含めてフォルダ全体を保ってください。
[テスト手順](docs/SM70.md#testing)では CPU、GPU、モデルが必要な診断を分けています。

## V100 での対応範囲

この開発ブランチでは、`-o clip.safetensors` を指定すると、既定でデコードを省き、[映像と音声の潜在表現](docs/SM70.md#av-latent-output)を一緒に保存します。
Spark を使う条件を満たし、総行数が 31,744 を超える場合は、警告を1回出し、そのリクエストの全ステップを Dense で実行します。

| 機能 | SM70 版の動作 |
| --- | --- |
| T2VA と静止画1枚の Ref2VA | Qwen3-VL Vision・LM、Video VAE エンコーダー、映像・ステレオ音声デコーダーをネイティブで実行 |
| [サンプラー](docs/SM70.md#samplers) | 既定の LCM または `res_multistep`。このブランチでは画像付き LCM もステップ数を指定可能 |
| CLI と C ABI v5 | `tela render`、`libtela`、エンコードキャッシュ、中断・再試行に対応。このブランチでは保存済み Request の再実行でも映像と音声の潜在表現を出力 |
| 生成条件 | 既定は Dense Attention、CFG 1、shift 12/3、`--spark off --reuse off`。Ref2VA と `res_multistep` では `--cuda-graph off` が必須 |
| [実験版 Spark Attention](docs/SM70.md#experimental-spark-attention) | `--spark on --cuda-graph off --reuse off` で有効化。局所数値と短尺動作を検証済み。全尺の生成品質は未評価 |
| メモリ | デノイズ中は DiT 全50ブロックが GPU に常駐。末尾ブロックの転送（tail streaming）は診断専用で、通常生成時の自動オフロードは未対応 |

開発版では、対応するパック済み H3 モデルと `--quant dit=w4a16` を指定すると実験版の W4A16 を使えます。
LoRA、I2V、FL2VA、複数画像、参照動画・音声、先頭・末尾フレーム固定には対応していません。本家の実行例を試す前に [SM70 版の制約](docs/SM70.md#supported-operation)を確認してください。

## V100 での性能

[Phase 8D の実測](docs/volta/ref2va/evidence/phase-3b.3-8d/performance.json)では、640 × 1152（約 0.74 MP）、141 フレーム、24 fps の **5.875 秒の動画を約 7 分 30 秒**で生成しました。
Tesla V100 PCIe 32 GiB、CUDA 12.9 で、Eros-Max INT8、Qwen3-VL INT8、映像 VAE FP16、音声 VAE FP32 を使用しました。
全条件で8ステップ、CFG 1、shift 12/3、Dense Attention、CUDA Graph オフです。

| モード | サンプラー | プロセス全体の経過時間 | プロセスの最大 VRAM |
| --- | --- | ---: | ---: |
| T2VA | LCM | 449.833 秒 | 27,454 MiB |
| Ref2VA | LCM | 453.008 秒 | 27,494 MiB |
| Ref2VA | `res_multistep` | 453.307 秒 | 27,494 MiB |

Ref2VA は各2回の平均時間、T2VA は1回の実測です。Ref2VA の最大 VRAM は約 26.85 GiB でした。
数値は今回の入力、モデル、解像度、動画長に限ります。T2VA の `res_multistep` は短尺のみ検証しました。
数値比較で未達の項目、未検証の範囲、音声の最終聴感評価の保留については[完了報告書](docs/volta/ref2va/completion-report.md)を参照してください。

## ライセンス

原著作物 Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI)。[Business Source License 1.1](LICENSE) と[第三者の権利表示](THIRD_PARTY_NOTICES.txt)を参照してください。モデルの重みには個別のライセンスが適用されます。
