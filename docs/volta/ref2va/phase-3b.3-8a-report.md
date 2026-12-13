# Phase 3B.3-8A　H3 の構造調査・統合設計・先行リファクタリング

2026-12-13 JST　`maestro-mu/tela-volta` / `feature/volta-ref2va`　**8A 完了候補、依頼者レビュー待ち**

H3 の checkpoint 判定時と実行時に、画像・映像・音声の出力可否を同じ関数で組み立てるようにした。Modern と Volta の4か所の重複を取り除いた。V100 用の CLI、共有ライブラリ、変更した Pipeline のオブジェクトは、同じ場所でビルドした起点とバイト単位で一致した。V100 で T2VA / Ref2VA と LCM / res_multistep を組み合わせた短尺4条件も一致した。

[7](phase-3b.3-7-report.md) と [7.1](phase-3b.3-7.1-report.md) の機能実装、性能、メモリ管理、LCM 回帰は依頼者承認済み。音声の最終聴感評価は保留している。**共有 Pipeline への切替は未着手**。8B 以降は今回の成果物の承認後に開始する。

| 成果物 | 確認できること |
| --- | --- |
| [現行構造と共通化マトリクス](refactor-inventory.md) | 両経路の実装、所有型、資源、先行条件、検査、削除条件、本家との差分 |
| [採用した設計](refactor-design.md) | 3案の比較、コードの接続先、型と生存期間、3観点の設計監査 |
| [8B〜8D の移行手順](refactor-migration-plan.md) | 切替単位と順序、受入条件、退行時に戻す範囲 |
| [検証記録と再現手順](evidence/phase-3b.3-8a/README.md) | 固定した入力、ソースと実行ファイルの識別、実機ログ、CPU での再検査 |
| [実装計画](implementation-plan.md) | 7 / 7.1 の承認、音声の保留、8A と後続の境界 |

## 1　現状と問題

起点は [6343e85](https://github.com/maestro-mu/tela-volta/tree/6343e85c71520737e4aae600e4b2f82e639328f4)。7.1 の製品コード [177e1428](https://github.com/maestro-mu/tela-volta/tree/177e1428a0a024c8b49a8c7a4d045983be3a8b4c) 以降、起点までの native の差分は `ref2va_api.cpp` と `ref2va_request.cpp` の試験だけ。今回の実装終端は [6b77acf](https://github.com/maestro-mu/tela-volta/commit/6b77acf6fde5fbb58359465e9ebca5a5b5bb5a05)。[初期設計](architecture-design.md)からの進展は -2〜-7.1 の報告と実コードで確認した。

通常の CLI、C ABI v5、Engine、Cache、画像前処理、geometry、pack、Request の保存・読込みを両構成で使っている。DiT の行配置、時刻割当て、入出力、`StepHistory` と `step_sampler` も既に共有している。この内側で以下の重複が残る。

| 境界 | 現在の違いと統合時のリスク |
| --- | --- |
| Pipeline / Registry | ビルドが二つの `family()` の片方を選ぶ。標準の H3Pipeline は configure 時に Model を準備する。SM70 の DensePipeline は render ごとに DiT をロードし、成功時に cache を確定する。一括置換すると登録対象、再設定失敗時の動作、同時常駐量が変わる |
| Codecs | 標準の Codecs は先読みと並行実行を扱う。DenseCodecs は FP32 の Qwen を使い、順次エンコードし、DiT 後に FP16 映像、FP32 音声を順次復号する。文章単独と画像付きで GPU 解放の担当が異なる |
| DiT / Loader | `trajectory.cpp` は独自の重み配置、Refiner、50層の進行と step loop を持つ。標準の upload と hidden は BF16 前提。SM70 では文章・DiT を FP32 のまま扱い、FP16 operand、FP32 累積、dynamic-range scaling と非有限値検査を維持する必要がある |
| Build | [製品2 target から辿ったソース](evidence/phase-3b.3-8a/closure.json)は SM70 が96パス、SM86 が180パス、共通81パス。SM70 の早期 return を先に消すと標準専用の kernel と family に依存し、定義も重複する |

**本家の再確認**　旧 API 基準 [86971e1](https://github.com/sfumato-ai/tela/commit/86971e180abe7de497b12c3e2086f2e1e2c603c0) から調査時 main [f4f5c68](https://github.com/sfumato-ai/tela/commit/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b) まで13 commit、10ファイル。window の検査・案内と SM75 の GEMM 等に変更がある。SM75 の実装は SM70 に適用できる前提を置けない。この区間で Codecs、主要 loader、sampler 更新、CMake に変更はなかった。本家の codec 保持判定、窓の検査、CLI の支援 target は将来取り込む際に再利用できる。共通祖先以来の両側変更は53パス、起点との [merge-tree 競合](evidence/phase-3b.3-8a/upstream.json)は15件。自動結合できる ModelSpec の追加フィールドも SM70 の対応範囲を確認する。取り込み、rebase は行っていない。

## 2　採用案と今回の変更

既存の H3Pipeline を残し、設定・進行・成功時の確定を段階的にそこへ集約する。Codecs と Model の具体的な型、重み配置、GPU 演算はビルドごとに選ぶ。型別 overload は実際に2型が必要な入出力等に限る。全面置換は一度に変わる所有者が多く、overload の追加だけでは二重の進行が残る。新たな独立 Pipeline は作らない。

[既存モデルのヘッダー](evidence/phase-3b.3-8a/metadata.json)を調べると、主層の200投影と Refiner の8投影は I8、condition_proj は BF16 だった。標準 loader をそのまま使うと、Refiner は常駐・退避の両方で BF16 になる。codes だけで 735 MiB から 1,470 MiB になる計算で、丸め方も変わる。今回の condition_proj にはこの変換は生じない。8C で群ごとの保存形式を見積り、転送、実行で共用する。これはソースと寸法に基づく判断で、標準 loader に置き換えた実測値はない。

今回抽出したのは、GPU 資源を所有せず設定や演算の順序にも関与しない [model_spec(ModelVariant)](../../../native/src/models/h3/pipeline.h)。probe 時の判定と configure 後の仕様が食い違うと、Engine の事前検査と呼出元が受け取る仕様がずれる。以下の3通りを1関数で定義し、共通の50ブロック、32画素単位、latent 24チャンネルを設定する。

| 選択条件 | 画像出力 | 映像・音声出力 | ControlNet | 既定 fps |
| --- | --- | --- | --- | ---: |
| Modern、audio なし | 可 | 不可 | 不可 | 0 |
| Modern、audio あり | 可 | 可 | 可 | 24 |
| SM70、対象 H3 | 不可 | 可 | 不可 | 24 |

SM70 は引き続き**参照画像1枚の入力**を受け付ける。`supports_image` は静止画の出力可否を表す。SM70 の probe が要求する裸の QKV と audio の2キー、Modern の接頭辞・別名の判定、configure の実形式検査を保った。option 全体、進捗通知、cache 確定と解放には挙動や寿命の違いがあり、抽出を見送った。

- [cb47132](https://github.com/maestro-mu/tela-volta/commit/cb47132) で関数を追加し、[標準](../../../native/src/models/h3/pipeline.cpp) の probe と spec を切り替え、[Registry 試験](../../../native/tests/cpu/engine_registry.cpp)を拡張した。
- [6b77acf](https://github.com/maestro-mu/tela-volta/commit/6b77acf) で [SM70](../../../native/src/models/h3/pipeline_dense.cpp) の両方を切り替えた。[CPU 試験](../../../native/tests/volta/contract.cpp)は3通りの値、実際の family の probe と生成した Pipeline、片方のキーしかない場合、q_weight・接頭辞の拒否を確認する。画像出力を誤って許した隔離版で狙った検査が失敗し、正規版では成功した。[故障を入れた試験の結果](evidence/phase-3b.3-8a/mutation.log)
- 未使用の関数や並行する初期化を中間版に残さず、各 caller の切替と旧初期化の削除を同じ commit にまとめた。元に戻す順序は SM70、標準。公開ヘッダー、数値処理、kernel、CMake、警告設定、閾値に変更はない。

## 3　V100 での回帰

sweet の Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14.3.0。専用領域で最大4並列、CXX / CUDA とも ccache。ビルドと GPU 試験を分け、全 GPU 実行で既存の `/tmp/tela-volta-phase2a.lock` を取得し、実行前後に競合を検査した。

[固定入力](evidence/phase-3b.3-8a/baseline.json)と [13件の SHA-256 照合](evidence/phase-3b.3-8a/inputs.log)に基づく。短尺は 320×192、22フレーム、24 fps、Eros-Max v1.0 orthfix INT8、Qwen INT8、CFG1、shift 12/3、Dense、明示9点の sigma、8段、Graph / encode cache OFF、LoRA なし。マグは seed 703033、toy boat は 702026。

| 入力 / sampler | 比較した診断ファイル | 通常 CLI の区間秒 | MP4 SHA-256 先頭12桁 | 判定 |
| --- | ---: | ---: | --- | --- |
| Ref2VA / LCM | 26 | 12.693589 | `e60092db71d5` | 一致 |
| Ref2VA / res_multistep | 42 | 12.784264 | `bd8ef05e1b95` | 一致 |
| T2VA / LCM | 25 | 11.638433 | `f97b7f3ced4a` | 一致 |
| T2VA / res_multistep | 33 | 11.598386 | `f619ee02c570` | 一致 |

[比較ログ](evidence/phase-3b.3-8a/short-suite.log)と[完全なハッシュ](evidence/phase-3b.3-8a/short.json)。マグは保存済みの 7.1 の診断データ、toy boat はハッシュを確認した 7.1 の観測版で今回別途作成した短尺と比較した。toy boat の res は保存済み短尺 MP4 とも一致した。通常版と観測版の MP4 は4条件とも一致。秒数は [CLI の clip 区間](../../../native/apps/tela/render.cpp)の各1回で、エンジンを開いた後からファイル出力までを含む。全プロセスの速度比較には使わない。

- **入力と出力**　FP32 文章は 180×5120 / 91×5120。マグの参照は pack 前の latent と pack 後の 60×96 行をそれぞれ照合。保存 Request、初期 noise、各段の予測と更新後の状態、映像・音声 latent はファイル単位で一致。多重化前の RGB24 と float PCM は SHA-256 が一致した。
- **進行**　両 sampler とも8段、NFE=8。入力ごとに第1予測が一致し、終端は予測と更新後の値が一致した。LCM は途中 noise 7組、履歴なし。res は途中 noise なし、直前の予測1組を保持し、終端の履歴は第7予測のまま。参照の不変性は両方で最終値を確認し、res は全8段でも確認した。LCM に段別の参照ダンプはない。
- **保存 Request**　[両 sampler の読込み](evidence/phase-3b.3-8a/saved-suite.log)で指定を省略し、直接実行と同じ映像 latent を得た。SM70 の公開 API から音声 latent は取得できない。[内部の res 試験](evidence/phase-3b.3-8a/request.log)では再試行後の両 latent が一致し、完走2回の各8段の警告は0。空き VRAM は前後とも 33,057,669,120 B、追跡対象の pin は前後とも0。通常モードの診断である。
- **C API**　[切替試験](evidence/phase-3b.3-8a/samplers.log)は LCM → res → LCM、履歴更新後の通算53ブロックでの中断、解放、再試行、文章単独の反復を確認。[寿命試験](evidence/phase-3b.3-8a/lifecycle.log)は旧入力、prompt と画素の変更、リサイズ、3ブロック時点での中断、free、元入力の hit、変更入力の miss、再設定失敗時の cache 維持、文章 → 画像 → 文章を確認。計19回の完走で各400ブロック、8 preview、6 stage。CLI でも [sampler 衝突等10件](evidence/phase-3b.3-8a/reject.log)を拒否した。

## 4　ビルド・性能と検証の限界

| 項目 | 結果と根拠 |
| --- | --- |
| SM70-only Release | [構成](evidence/phase-3b.3-8a/configure.log)と[来歴](evidence/phase-3b.3-8a/provenance.log)。固定した 1Cat / CUTLASS の両方が clean。7.1 と同じ警告設定 |
| 製品・配布 | [起点との比較](evidence/phase-3b.3-8a/build.log)で CLI `7d7c02971ee0…`、libtela.so `0ed20e5f74c3…`、pipeline_dense.cpp.o `ee0f400510f5…` が各々同一。ABI v5、既存21 exports と構造体サイズを確認。install 先の exports、headers、assets、presets、LICENSE と第三者 notices を照合 |
| CPU / GPU | [CPU 13/13](evidence/phase-3b.3-8a/cpu.log)、[L0 10/10](evidence/phase-3b.3-8a/l0.log)、[Encoder shapes 1/1](evidence/phase-3b.3-8a/shapes.log)、skip なし。[Video Encoder](evidence/phase-3b.3-8a/vae.log) の異常系・中断・retry、[Pipeline --request-only](evidence/phase-3b.3-8a/pipeline.log) の能力拒否、旧 BF16 / FP32、最終 X0 中断と再試行が成功 |
| Modern SM86 | [変更前](evidence/phase-3b.3-8a/modern-base.log)・[変更後](evidence/phase-3b.3-8a/modern-final.log)とも `-O3 -Werror` で H3 Pipeline、Registry の2構成、engine_registry テストの計4オブジェクトをコンパイル。Modern の Pipeline オブジェクトには差がある。標準テストのリンク・実行は未実施 |
| Modern の既存 FAIL | GCC 14.3 の `dit_sampler.cpp:533`、`build_h3_modes` で `-Werror=stringop-overflow` の2件が両版で同一。警告は緩和していない。Modern 全体のビルド合格には含めない |
| 静的検査 | [style_scan](evidence/phase-3b.3-8a/style.log) は tests を含む全範囲で strict 違反0。類似関数等の参考一覧は残る。[perf_lint](evidence/phase-3b.3-8a/perf.log) strict 違反0。[SM70 strict-hot](evidence/phase-3b.3-8a/spills.log) は223件を読取り、hot 0、許可済み cold 2。差分の空白検査を実施 |

**全尺を省いた根拠**　製品の比較は起点と変更後を同じ構成・パスでビルドし、対象関数を含むオブジェクト全体と両バイナリを `cmp` した。別パスで保存されている 7.1 の製品ファイルとはハッシュが異なる。今回の変更は出力のメタデータだけで、SM70 で実行されるコード、入力の判定結果、重み転送、同期、コピー、型変換、常駐量、履歴・noise の割当て、DiT 評価回数に変更がない。短尺で実経路も確認したため、全尺再生成、`profile_mem.py --repeat 2`、strip・等倍 crop・再生と試聴の再評価は省いた。CUDA の変更はなく sanitizer の再実行も省いた。

[保存基準](evidence/phase-3b.3-8a/baseline.json)の全尺は 640×1152、141フレーム、24 fps。Ref2VA の過去のプロセス wall 2回平均は [LCM 452.846 秒](evidence/phase-3b.3-7/release-memory.json)、[res 452.438 秒](evidence/phase-3b.3-7.1/res-memory.json)、プロセス VRAM は両方 27,496 MiB。今回の測定から全尺の速度差を推定していない。T2VA は既存の LCM 全尺と res 短尺を維持し、res の全尺基準を新設していない。

## 5　承認後の移行と保留事項

[詳細計画](refactor-migration-plan.md)の順序は 8B → 8C → 8D を維持する。どの段階でも数値差が出た変更を切り分け、既存基準を緩めない。

1. **8B**　受付範囲を固定し Registry のリンク対象を限定する。Codecs の型別所有を移してから H3Pipeline を共用する。通常・保存入力、cache、進捗、中断、再試行と全尺が一致し、旧 owner の参照が消えてから専用の Registry と Pipeline を削除する。
2. **8C**　重みの形式、予算と配置、実行バッファ、Refiner と50層の順序、sampler の進行、Qwen の配置を順に移す。payload、FP32 中間値、通知、NFE、音声倍率、転送量、常駐量を確認し、trajectory の重複する制御・重み管理を廃止する。
3. **8D**　共通 target と ISA 別のソース選択を整理する。clean build、install、ABI、対応範囲、全尺の数値・性能・資源検査を経て CMake の早期 return と重複 target を撤去し、再検査する。検証済みの Volta 演算は維持する。

**引き続き未達**　[Refiner strict](phase-3b.3-3.1-report.md)、Block49 の raw / row / LSE、[Video VAE Encoder 対 ComfyUI](phase-3b.3-5.1-report.md) の相対 L2 0.00264715（上限 0.002）。

**未確定・未実施**　[Qwen Vision / LM](phase-3b.3-6-report.md) の外部互換性判定基準、公式 golden の取得、全 Pipeline の完全な sanitizer 検証、Modern 全体のビルド・実機、Windows 実機、本人による音声の最終聴感評価。8A の一致判定はこれらの合否を更新しない。
