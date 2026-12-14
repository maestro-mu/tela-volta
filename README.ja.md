# Tela Volta

**NVIDIA Tesla V100（Volta / SM70）で MiniMax H3 の映像と音声を生成するための、[sfumato-ai/tela](https://github.com/sfumato-ai/tela) の独立フォークです。**

[English](README.md) · [V100 ビルド手順](docs/SM70.md) · [本家の README](README.upstream.md)

テキストに静止画を1枚添えて、ステレオ音声付きの MP4 を生成できます。文章だけの生成にも対応します。文章・画像のエンコーダー、DiT、映像・音声のデコーダーはすべて C++20 と CUDA で動作し、推論時に Python や PyTorch は不要です。

## 最初の動画を生成する

1. 動作確認環境は V100 32 GB、Linux、CUDA 12.9、GCC 14、CMake 3.28 以上、Ninja です。動画の出力には FFmpeg と ffprobe を使います。
2. [ビルド手順](docs/SM70.md#build)に従い、1Cat-vLLM と CUTLASS を指定コミットで用意します。各ディレクトリの絶対パスを `FMHA_ROOT` と `CUTLASS_ROOT` に設定し、`CMAKE_CUDA_ARCHITECTURES=70` を指定して専用ディレクトリでビルドします。CUDA 13 では SM70 向けにコンパイルできません。
3. [生成例](docs/SM70.md#reproducible-smoke-render)に記載の Eros INT8、Qwen3-VL、映像・音声 VAE を用意します。リポジトリ直下で例のコマンドを実行すると、おもちゃの船の動画が `native-t2va.mp4` に出力されます。

## ビルドと配布

Volta と Modern は同じ CMake ターゲットを使います。ビルド先を分け、V100 は SM70 単独を指定します。`tela-cli` が実行ファイル `tela`、`tela` が C ABI v5 の共有ライブラリ、`tela_engine` がビルド内の静的エンジンです。Linux の Ninja では出力名との衝突を避けるため、共有ライブラリに `libtela.so` を指定します。Modern の既定は SM86・89・120 で、専用ライブラリ `tela_w4a4` も配布します。外部の固定 checkout は SM70 のみ必要です。

[インストール](docs/SM70.md#build)したフォルダ全体を保ち、トークナイザー、プリセット、ライセンスを同梱してください。[テスト手順](docs/SM70.md#testing)と[検証結果・保留事項](docs/volta/ref2va/completion-report.md)も参照してください。

## V100 での対応範囲

| 機能 | 状況 |
| --- | --- |
| T2VA（テキストから映像・音声を生成） | Eros INT8、Dense Attention、LCM と `res_multistep`、CFG 1 で動作確認済み |
| CLI と C API | `tela render`、`libtela`、`tela_*` を継続使用 |
| [静止画1枚の Ref2VA](docs/SM70.md#single-image-ref2va) | `feature/volta-ref2va` の CLI と C ABI v5 で利用可能。Eros INT8、LCM8 または `res_multistep`、CFG1、CUDA Graph OFF。[生成品質は本人確認待ち](docs/volta/ref2va/phase-3b.3-7.1-report.md) |
| 複数画像、参照動画・音声、先頭・末尾フレーム固定 | SM70 版では未対応 |
| I2V、FL2VA、LoRA、Spark、INT4、モデルの部分常駐 | SM70 版では未対応 |

既定値は LCM です。[8ステップの例](docs/SM70.md#single-image-ref2va)で `--sampler res_multistep` に変更し、同じ `--knots` と `--cuda-graph off` を使うと比較できます。映像と音声の直前の予測を使い、途中の Noise を追加しません。[指定方法と C API](docs/SM70.md#samplers)を参照してください。

`--spark off --reuse off` を指定してください。デノイズ中は DiT の全 50 ブロックが GPU に常駐します。本家の実行例を試す前に [SM70 版の制約](docs/SM70.md#supported-operation)を確認してください。

## 性能の基準値

旧開発版（Phase 3B.2、`38a2566`）の V100 32 GB での実測値です。640 × 1152、141 フレーム、8 ステップ、OS キャッシュが温まった状態で、プロセス全体が **450.66 秒**、うち DiT が 413.82 秒、テキストエンコードが 2.70 秒、映像・音声デコードが 31.97 秒でした。現行の T2VA 開発基点は `6b3d916` です。

## ライセンス

原著作物 Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI)。[Business Source License 1.1](LICENSE) と[第三者の権利表示](THIRD_PARTY_NOTICES.txt)を参照してください。モデルの重みには個別のライセンスが適用されます。
