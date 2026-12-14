# Native Ref2VA の到達点

2026年12月14日 JST　`maestro-mu/tela-volta` / `v0.1.0`

**2026年12月14日、依頼者は 8D を承認し、Ref2VA の機能実装とアーキテクチャ整理の完了を確認した。** V100 32 GiB で Native の最終数値回帰、性能、メモリ管理の各条件に合格し、Tela Volta v0.1.0 の正式リリースが承認された。

文章と静止画1枚からステレオ音声付き動画を生成できる。通常の CLI と C ABI v5 のどちらからも、文章だけの T2VA と同じ H3Pipeline を通る。[承認対象の提出版](https://github.com/maestro-mu/tela-volta/commit/8a6b4a87026af7604c0939021d6ee3783700ad1e)以降のリリース作業は文書のみ。統合前の T2VA 専用版は [`t2va-final`](https://github.com/maestro-mu/tela-volta/tree/t2va-final) に保存した。

## 1. 機能実装と承認

| 段階 | 到達点 | 依頼者の判断 |
| --- | --- | --- |
| [7](phase-3b.3-7-report.md) | Native Ref2VA、通常 CLI と公開 C API、V100 への収容、従来の T2VA と LCM 回帰 | 2026年12月13日承認済み |
| [7.1](phase-3b.3-7.1-report.md) | T2VA と Ref2VA で res_multistep を選択可能。LCM を既定として維持 | 同日、機能・性能・メモリ管理と回帰を承認済み |
| [8A](phase-3b.3-8a-report.md) | 共有範囲の調査、固定比較条件、モデル判定の整理 | 承認済み |
| [8B](phase-3b.3-8b-report.md) | Registry、H3Pipeline、Codecs、cache の確定と中断処理を共有 | 承認済み |
| [8C 前半](phase-3b.3-8c-front-report.md) | DiT の形式・所有・配置と作業領域を共有 | 約450秒で約2秒の時間差の許容を含め承認済み |
| [8C 後半](phase-3b.3-8c-back-report.md) | Refiner、埋込、層順序、head、sampler、未補正 Result、Qwen の配置と埋込読取りを共有 | 2026年12月14日承認済み |
| [8D](phase-3b.3-8d-report.md) | ビルド、配布、テスト登録の統合と最終回帰 | 2026年12月14日承認済み。Ref2VA 開発完了、正式リリース承認 |

検証対象は Eros INT8、Qwen3-VL INT8、FP16 映像 VAE と FP32 音声 VAE。静止画1枚、Dense、CFG 1、shift 12/3、Graph off、LCM8 または res_multistep を用いた。[ビルドと実行方法](../../SM70.md)を参照。複数参照、FL2VA、LoRA、Spark-H3、W4A16 や自動退避への対応は追加していない。

## 2. アーキテクチャ整理と最終回帰

Phase 8 の開始時には、共通側の修正を Volta の Pipeline、Registry、DiT の進行や独立したビルドにも適用する必要があった。[現在の所有関係](refactor-inventory.md)では、共通側が入力、配置、進行、サンプリング、結果の契約を持つ。SM70 は [実機とビルド済み機能の判定](../../../native/src/gpu/capability.cpp)、FP32 の文章・DiT 状態、W8A16 / W16A16、Attention、Conv、Norm、型別の寿命と数値検査を担当する。未補正の音声 latent は復号入力で一度だけ補正する。

[8D の製品終端](https://github.com/maestro-mu/tela-volta/commit/855a8e992c907f2329560e6a34036cf938c6c580)では、独立 DensePipeline、DenseCodecs、独自 Upload / BlockData、step loop、Qwen の重複配置、SM70 専用の CMake 早期 return と重複製品 target を撤去した。標準の Engine と CLI を共用しながら、SM70 非対応のモデルと機能は公開しない。SM70 の専用ビルド先、CUDA 12.x と固定した外部ソースは引き続き必要。

[最終検証の根拠](evidence/phase-3b.3-8d/README.md)で、短尺4条件の126ファイルと全尺5本の全705フレーム・復号 PCM・MP4 が基準と一致した。全尺の通常 CLI で Ref2VA LCM は平均453.008秒、res_multistep は平均453.307秒、T2VA LCM は1回449.833秒。プロセス VRAM は Ref2VA で最大27,494 MiB、T2VA で最大27,454 MiB。8C 後半からの増加は最大0.021秒、8B からの累積は最大1.362秒。速度の許容判断は数値・リーク・品質には適用しない。

## 3. 残っている数値・検証課題

| 対象 | 判定と限界 |
| --- | --- |
| [Refiner](phase-3b.3-3.1-report.md) と Block 49 | Refiner strict、Block 49 の raw / row / LSE は未達。独立 Oracle と同一 Native 製品間の再現性を別に扱う |
| [Video VAE Encoder](phase-3b.3-5.1-report.md) | ComfyUI との相対 L2 は 0.00264715。上限 0.002 を超えたまま保留 |
| [Qwen Vision / LM](phase-3b.3-6-report.md) | 外部互換性の判定基準は未設定。Official golden 未取得 |
| 検査範囲 | 全 Pipeline の完全な sanitizer、Modern GPU 実行、Windows 実機は未検証。CUDA 13 はバージョン値を模擬した拒否試験のみ |
| SM86 | GCC 14.3 の Release・Debug リンクと各 CPU 25件は合格。追加の strict-hot は変更前後とも5件で未達。CUDA オブジェクト65個はバイト一致 |
| 後続の改善 | `Workspace::finish()` の重複などは同期と時間の再検証を伴うため別の変更として扱う |

## 4. 最終生成品質と依頼者の判断

画像・音声の一致は、基準の出力が保持されたことを示す。画質の好みや効果音の自然さは依頼者による評価が必要で、特に**音声の最終聴感評価は保留**。今回の確認範囲は全フレーム・PCM の機械比較と代表5枚・等倍 crop の目視。連続再生の目視、本人の最終視聴承認を代替しない。

上記の未達・未検証項目と聴感評価は、正式リリース後も同じ基準で追跡する。今後の変更では[構造と回帰の報告](phase-3b.3-8d-report.md)と[共有部分と SM70 固有部分の分担](refactor-design.md)を参照する。
