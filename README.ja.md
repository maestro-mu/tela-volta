# Tela Volta

**NVIDIA Tesla V100（Volta / SM70）で MiniMax H3 の映像とステレオ音声を生成できます。**

[English](README.md) · [V100 ビルド手順](docs/SM70.md) · [v0.1.0 リリースノート](RELEASE_NOTES.md) · [本家の README](README.upstream.md)

Tela Volta は [sfumato-ai/tela](https://github.com/sfumato-ai/tela) の独立フォークであり、NVIDIA Volta GPU の演算特性とメモリ制約を考慮して独自に開発しています。
SM70 への CUDA カーネルの移植にとどまらず、本家の H3 パイプラインを継承・拡張しながら、数値精度戦略、型付き状態とキャッシュ形式、処理段階ごとの資源管理、数値検証体系に独自の設計を導入しています。
開発は V100 向けの独自の優先順位に従います。本家のすべての機能への追従や、新しい GPU で本家 Tela を置き換えることを目的とはしていません。
**正式版 v0.1.0** と `main` では、文章だけの T2VA と、文章に静止画を1枚添える Ref2VA の両方で、音声付き MP4 を生成できます。
通常の CLI と[公開 C ABI v5](native/include/tela/engine.h) から、LCM と `res_multistep` を選べます。
生成処理はネイティブの C++20 と CUDA で動作し、Python や PyTorch のランタイムは不要です。

## 設計上の選択と本家との差異

H3 のモデル構造、条件付けと packing の意味、サンプリングアルゴリズム、CLI、C ABI は本家 Tela に由来します。一方、数値状態の表現、モデルの実行方法、資源管理には意図的に異なる設計を採用しています。以下はリリース済み SM70 版の設計判断であり、あらゆる点で本家より優れているという主張ではありません。

| 設計上の選択 | 採用理由と利点 | トレードオフ |
| --- | --- | --- |
| 文章・DiT の FP32 状態 | BF16 Tensor Core をネイティブサポートしない Volta で、活性値・残差状態を繰り返し BF16 / FP16 に丸めず、FP32 の状態を維持します。 | 同じテンソル形状では FP32 状態の保存容量は BF16 の2倍です。 |
| W8A16 / W16A16 と動的レンジ調整 | INT8 または16ビットの重みを保持し、FP16 Tensor Core オペランドと FP32 累積を用います。動的スケーリングにより FP16 のオーバーフロー・アンダーフローを抑制します。 | 重み・活性値の準備、スケーリング、数値検査に追加処理と一時領域が必要です。 |
| 処理段階ごとのモデルと資源の生存期間 | エンコーダー・デコーダーの大きな資源を段階間で解放し、通常のデノイズ中は DiT 全50ブロックを常駐させます。検証済みの T2VA と Ref2VA は V100 32 GiB に収まります。 | 処理の重複や先読みが制限されます。通常生成時の自動オフロードはなく、より大きな条件での収容は保証しません。 |
| 型付き Request・キャッシュ形式 | 条件付け、Request 保存、キャッシュを通じて FP32 の文章状態を維持し、dtype・backend・重みの世代を区別してキャッシュを識別します。 | 内部の型と保存形式が変わります。新しい FP32 Request を本家や旧版で読めることは保証しません。 |
| 共通 Pipeline と明示的な backend 境界 | SM70 と本家由来の Modern 版で Request 処理、packing、モデル配置、実行順序、サンプラー制御を共有し、精度別実装を選択します。 | カーネルだけの置き換えではなく、共有型・資源の所有関係にも変更が必要です。本フォークでの Modern GPU による生成は未検証です。 |
| 独立した FP64 参照計算と回帰試験 | 局所的な演算誤差とモデル全体の出力変化を分けて評価し、数値的な退行を測定可能にします。 | 開発・検証コストが増加します。局所的な数値一致だけでモデル全体の同等性や知覚品質を保証するものではありません。 |

SM70 の Dense Attention は固定リビジョンの 1Cat-vLLM と CUTLASS のコードを適応して利用したものであり、新しい Attention アルゴリズムを提案するものではありません。[第三者の権利表示](THIRD_PARTY_NOTICES.txt)を参照してください。

本フォークを評価する開発者や、別の GPU への応用を検討する開発者は、[アーキテクチャと設計判断](docs/volta/ref2va/refactor-design.md)、[共有部分・SM70 固有部分の実装一覧](docs/volta/ref2va/refactor-inventory.md)も参照してください。実際に利用できる機能は後述の「V100 での対応範囲」に示します。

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

| 機能 | SM70 版の動作 |
| --- | --- |
| T2VA と静止画1枚の Ref2VA | Qwen3-VL Vision・LM、Video VAE エンコーダー、映像・ステレオ音声デコーダーをネイティブで実行 |
| [サンプラー](docs/SM70.md#samplers) | 既定の LCM または `res_multistep`。画像付き LCM は8ステップ |
| CLI と C ABI v5 | `tela render`、`libtela`、エンコードキャッシュ、中断・再試行に対応。保存済み Request の再実行では映像の潜在表現を出力 |
| 生成条件 | Dense Attention、CFG 1、shift 12/3、`--spark off --reuse off`。Ref2VA と `res_multistep` では `--cuda-graph off` が必須 |
| メモリ | デノイズ中は DiT 全50ブロックが GPU に常駐。末尾ブロックの転送（tail streaming）は診断専用で、通常生成時の自動オフロードは未対応 |

Spark-H3、INT4 / W4A16、LoRA、I2V、FL2VA、複数画像、参照動画・音声、先頭・末尾フレーム固定には対応していません。本家の実行例を試す前に [SM70 版の制約](docs/SM70.md#supported-operation)を確認してください。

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

## 数値検証

本フォークでは、一部の演算に対する独立した FP64 参照計算、入力を固定した回帰試験、全尺生成結果の比較を用いています。数値的な挙動と主観的な生成品質を分けて評価することを目的としています。

v0.1.0 の[最終回帰試験](docs/volta/ref2va/phase-3b.3-8d-report.md)では、短尺4条件の診断ファイル126個が既存のネイティブ実装の基準とビット単位で一致しました。全尺5本についても全705 RGB フレーム、復号 PCM、MP4 が各基準と一致しました。SM70 Release では CPU 13件、GPU 11件の試験に合格しています。

これは検証条件における再現性の確認であり、本家や ComfyUI のすべての実装との数値的同等性を示すものでは**ありません**。Refiner と Block 49 の厳密検査、ComfyUI との Video VAE Encoder 比較、Qwen Vision / LM の外部互換性の判定基準、最終聴感評価には残存課題があり、公式 golden reference も未取得です。検証範囲と未解決項目の詳細は[完了報告書](docs/volta/ref2va/completion-report.md)を参照してください。

## ライセンス

原著作物 Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI)。[Business Source License 1.1](LICENSE) と[第三者の権利表示](THIRD_PARTY_NOTICES.txt)を参照してください。モデルの重みには個別のライセンスが適用されます。
