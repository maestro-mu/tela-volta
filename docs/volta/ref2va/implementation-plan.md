# Phase 3B.3以降 実装・検証計画

2026-12-14 JST 更新。sweet の V100 32 GiB で、通常 CLI / C ABI v5 から文章と静止画1枚を受け取れるようにした。Native Qwen3-VL と Video VAE の結果を共有 Request にまとめ、既存の DiT と映像・音声の復号に渡す。[3B.3-7 の報告](phase-3b.3-7-report.md)に短尺・全尺の比較条件と確認手順を記載した。固定 Request の過去の時間には Encoder の生成時間を含めない。

Phase 3B.3-0（`d240ed5`）の案C、-1 の規約と基準、[-2 の共有状態](phase-3b.3-2-report.md)、[-3 の固定 Request](phase-3b.3-3-report.md)、[-3.1 の数値調査](phase-3b.3-3.1-report.md)は依頼者承認済み。**Refiner strict は両入力で FAIL のまま承認済み保留**。演算、normal/diagnostic/strict の意味、閾値は維持する。独立 FP64 による局所精度の合格は測定した2入力に限る。W4A16・Spark-H3 では保存した比較手法を再利用し、新しい演算・入力分布を再検証する。

[3B.3-4](phase-3b.3-4-report.md) は依頼者承認済み。[本家取り込み台帳](upstream-integration.md)と [Video VAE Encoder 設計](video-vae-encoder-design.md)に従った [3B.3-5](phase-3b.3-5-report.md) は **精度条件未達**。合成入力と実画像の同一入力で全34層の Conv 単体は合格した。RGB24 と FP16 の両方で保存済み latent との相対 L2 は 0.00264715、上限は 0.002。両タイルの中間値も上限を超えた。[事前基準](evidence/phase-3b.3-5/limits.json)と指定の FP32 加算順を維持する。[3B.3-5.1 の原因調査](phase-3b.3-5.1-report.md)を含めて依頼者承認済み。演算を維持し、精度未達を保留する。

[3B.3-6](phase-3b.3-6-report.md) は依頼者承認済み。全 27 層と 4 個の Merger の同一入力 FP64 比較は事前上限内。画像特徴 60 行とタグ 62 行を区別し、初期置換と LM 0–2 層後の加算を全要素照合した。ComfyUI との最終文章状態の相対 L2 は 0.009929。外部互換性の合否は未定。既存の Refiner strict、Video VAE、Block49 の raw / row / LSE 未達と公式 golden 未取得を引き継ぐ。

**2026-12-13 の依頼者判断**　[3B.3-7](phase-3b.3-7-report.md) と [3B.3-7.1](phase-3b.3-7.1-report.md) の機能実装は承認済み。Native Ref2VA、res_multistep、性能・メモリ管理と従来の LCM 回帰を受け入れた。**音声の最終聴感評価は保留**。構造整理の開始条件から外し、[固定した比較基準](evidence/phase-3b.3-8a/baseline.json)を 8A に適用した。

**2026-12-14 の依頼者判断**　8A、[8B](phase-3b.3-8b-report.md)、[8C 前半](phase-3b.3-8c-front-report.md)は承認済み。450 秒規模の全尺で約 2 秒（約 0.44%）の増加を許容し、C1〜C3 の速度判定は合格とした。これは時間に限る。不要な評価・転送・同期・確保、stage 単位の劣化、メモリ増加を別に調べ、数値とリークの基準を維持する。

同日、[8C 後半](phase-3b.3-8c-back-report.md)の C4〜C6 も依頼者承認済み。[8D](phase-3b.3-8d-report.md) では [移行計画](refactor-migration-plan.md) に沿ってビルドと配布を統合した。速度は 8C 後半に対する直接差と 8B からの累積を示す。[統合設計](refactor-design.md)と[実装一覧](refactor-inventory.md)に制御、所有関係、ソース選択を記載した。**2026年12月14日、依頼者は 8D を承認した。** V100 32 GiB での Native の最終数値回帰、性能、メモリ管理は合格。Ref2VA の機能実装とアーキテクチャ整理が完了し、v0.1.0 の正式リリースが承認された。[完了報告](completion-report.md)に数値の未達、未検証の範囲、音声の最終聴感評価の保留を記録した。

## 1. 最初の対応範囲

| 項目 | 初期目標 / 条件 |
| --- | --- |
| 入力 | 参照画像1枚＋文章。通常のRef2VA。prompt-only referenceやfirst-frame固定生成とは区別 |
| checkpoint | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`を既存T2VAと同じものとして固定 |
| 文章Encoder | Qwen3-VL INT8 convrot、FP32状態/出力、W8A16の既存精度契約を維持 |
| DiT | Dense、CFG1、LCM 8 steps、INT8重み＋FP32状態、既存shift/scheduleを明示 |
| 出力 | Native映像＋新規生成ステレオ音声、既存FP16映像Decoder/FP32音声Decoder |
| hardware/build | V100 32 GiB、Linux、CUDA 12.9/GCC 14、SM70-only |
| 最初のmemory方針 | encodeをstage順に実行。VisionとLMの全重み同時常駐は要求しない。DiTは既存50 block常駐から開始 |
| LoRA | header metadata・配布元・追跡済み設定の照合から対象Erosに追加LoRAは初期必須としない。`--lora none`を明示。詳細はmodel-requirements.md |
| 初期対象外 | 動画/音声参照、複数画像、CFG2、別sampler、prefix/KV reuse、Spark、W4A16、inpaint、window、DWD、ControlNet、dials、画像専用モデル |

[モデル要件調査](model-requirements.md)はcheckpointのheaderと独立資料に基づく。対象checkpoint/presetを変更し必須LoRAが生じた場合は、共有policy/loaderと該当演算経路を初期必須へ昇格し計画を改訂する。32 GiBに収まらない場合は参照を黙って縮小/間引きせず、共有residencyへの接続を追加するか、初期目標未達と記録する。

## 2. 保存する回帰基準と出典

原資料・source/binary/model/hash・exact CLIは [baseline-manifest.md](baseline-manifest.md) と [JSON](baseline-manifest.json) を正本とする。前回未確認だった保存branchのmanifest/carryforwardを今回確認した。過去実測の復元であり、現在の文書commitでの再測定ではない。

| 基準 | 固定値・範囲 | 証拠の限界 |
| --- | --- | --- |
| Phase 3B.2 | 表示450.66秒、原値450.6637秒 | 保存38a2566。測定時未commit実装のsource file hashが正本 |
| API移行時T2VA | 表示451.267秒、原値451.2675秒、測定commit6b3d916 | 同条件old→newの事前固定1組。3桁丸め値とは区別 |
| 同stage内訳 | 文章2.682610513、DiT414.307326043、decode31.984818316秒 | 全process/CLI interval/各stageの計測範囲は別 |
| peak memory | process VRAM27,454 MiB、device total28,385.8 MiB、host RSS19,988.08 MiB | Ref2VAの測定値ではない。背景・仮想address・物理RAMを区別 |
| TE精度 | relative L2=0.0001254834359408357、cosine=0.9999999925699741 | Phase3B2の同一positive入力コンポーネント比較 |
| Video VAE精度 | global PSNR74.13001647395365 dB、平均SSIM0.9999875117563148 | 同一latentのDecoder比較で、DiT全体の一致ではない |
| Audio VAE精度 | relative L2=1.1310014948082037e-6 | node gain/時刻補正なしraw PCM、decoded AACとは別 |
| API移行のmedia | MP4/RGB24全141枚/decoded PCMのbit-exact、全hashをJSON保存 | 実メディアは今回閲覧せず、保存資料で再確認 |
| 生成fixture | native/tests/fixtures/volta_t2va.txt、seed702026、640×1152、141frames、LCM8/CFG1 | 公開toy-boat T2VA。canonical全体やRef2VA品質の代替ではない |
| 既存Oracle | A16正常relative≤0.004、attentionの行別/全体/絶対/near-zero条件、block既定0.0001、文章2層relative<0.003 | 実testの全assertionを保持。これらの要約をfull-model許容誤差に転用しない |
| 保留 | Block49独自bar Fail・承認済み保留、公式golden/full graph等未実施、Native全編本人視聴Pending | 過去のFAIL/未実施/承認状態を維持。設計承認は視聴承認ではない |

既存Oracleの許容誤差を緩和しない。純粋な制御・配置refactorは同じhardware/重み/入力でbit-exactを基本とし、差が出たら別の数値変更として審査する。品質値の測定時commit/binaryへの結び付きが不完全な部分はmanifestの未確認欄に残す。

## 3. Phase分割と依存

規模Sは局所変更、Mは複数関数/owner、Lは数値経路＋production検証、XLは複数の大境界を同時に含む規模。日数へ換算しない。Phase名は提案である。

| Phase | 実装対象・主な関数 | 依存 / 規模・不確実性 | 受入条件 / rollback |
| --- | --- | --- | --- |
| 3B.3-0 | 調査・設計・Git差分・rebase予測 | d240ed5、案C承認済み | 4文書と根拠を保存。実行コード変更なし |
| 3B.3-1（承認済）: 規約・基準固定 | fork運用規約、保存branch証拠、baseline manifest、モデル要件、完了条件 | 旧証拠を復元。S〜M。原binary/個別metric対応等の不足は明記 | 文書・JSON・source hash検査と監査。成果物を依頼者レビューへ提出しpush。GPU再生成なし |
| 3B.3-2（承認済）: 共有意味処理 | `assign_modulation`、segment traversal、Request文章型、pack/cache/request保存 | -1承認済。実装・検証結果はPhase 3B.3-2報告書。保存形式・cacheを型接続と併せて検査 | CPU mapping/serializationとT2VA bit-exact。新cache namespaceを隔離し旧版へ戻せる |
| 3B.3-3（承認済） | 固定 Request の FP32 DiT、複数時刻・行配置、IO・sampler・descriptor 共有 | -2。固定画像の短尺・全尺を生成 | normal で参照不変・反復一致、T2VA bit-exact。strict は -3.1 へ |
| 3B.3-3.1（承認済） | Refiner の最初の拒否、独立 FP64 比較 | -3。文章投影と V 変換を分離 | 局所基準内。strict FAIL を保留し数値変更なし |
| 3B.3-4（承認済） | 本家 #235 の Conv 部分と #285、共有 Encoder と前処理のビルド検査 | -3.1。固定本家 `86971e1` | SM70 製品バイナリ不変、前処理と短尺回帰を確認。当時は Conv 計算未接続 |
| 3B.3-5 / -5.1（未達保留で承認済み） | 共有重み準備・Encoder、SM70 Conv、既存 Request への接続 | -4。全34層、両タイル、決定性、解放、短尺と既存回帰を検査 | [判定](evidence/phase-3b.3-5/verdict.json)で対 ComfyUI 比較が FAIL。初層の丸め位置と後段の誤差拡大を調査済み。当時の通常入口は画像を拒否 |
| 3B.3-6（承認済み） | Vision と LM の順序を共有、D72、DeepStack、FP32 出力、段階的な重み転送 | -5.1 まで承認済み。単一画像、再利用と Graph は OFF | [証拠](evidence/phase-3b.3-6/README.md)。4 条件で短尺を比較。toy boat の文章、Request、全尺 RGB、PCM、MP4 は bit-exact |
| [3B.3-7（機能承認済み）](phase-3b.3-7-report.md) | 既存の DensePipeline で T2VA と Ref2VA を選択。画像前処理、Cache、geometry、pack を共有 | -3/-5/-6。画像1枚、INT8、FP16 映像 VAE、LCM8、CFG1、Graph OFF | [実機の証拠](evidence/phase-3b.3-7/README.md)。数値保留と本人による視聴確認を区別。共通 Pipeline への移行は -8 |
| [3B.3-7.1（機能承認済み）](phase-3b.3-7.1-report.md) | 既定の LCM を維持。T2VA と静止画1枚に共有 res_multistep と FP32 履歴を接続 | -7。INT8、Dense、CFG1、shift 12/3、Graph OFF。比較は同じ8段 | [数値・回帰・試聴手順](evidence/phase-3b.3-7.1/README.md)。本人の聴感評価と機能合格を区別 |
| [3B.3-8A（承認済み）](phase-3b.3-8a-report.md) | 構造と本家差分を再調査。probe と実行時の ModelSpec を共通化 | -7.1 機能承認済み | SM70 製品同一、短尺4条件、CPU・GPU・ABI、Modern の変更範囲を確認 |
| [3B.3-8B（承認済み）](phase-3b.3-8b-report.md) | H3Pipeline と Registry を一本化。精度ごとに Codecs の実装を選択 | 8A 承認済み | 通常・保存入力、cache の成功時確定、中断と解放、短尺・全尺の照合後に旧実装を削除 |
| [3B.3-8C 前半](phase-3b.3-8c-front-report.md) | C1〜C3 の形式検査、重み所有、配置、FP32 Buffers | 8B 承認済み | 全740件の重みと短尺・全尺が一致。改訂した時間条件を含め依頼者承認済み |
| [3B.3-8C 後半](phase-3b.3-8c-back-report.md) | C4 の DiT 実行、C5 の sampler・Result、C6 の Qwen | C1〜C3 承認済み | 実行順序と Qwen の配置を共有。未補正音声を復号入力で一度補正。依頼者承認済み |
| [3B.3-8D（承認済み）](phase-3b.3-8d-report.md) | ISA 別のソース選択、共通 target、install と最終回帰 | 8C 後半承認済み | SM70 早期 return と重複 target を撤去。最終回帰に合格し、正式リリース承認済み |
| 後続 | 複数参照/音声/動画、LoRA拡張、residency、W4A16、Spark | 個別の能力・予算・Oracleを追加 | 新Pipeline/新DiTを作らず共有境界へ追加 |

最短の技術検証経路は-2→-3で参照意味処理を先に試すこと。画像全体を使う生成には-5と-6も必須である。画像圧縮と画像の意味抽出は別経路なので、一方だけでRef2VA完成としない。全体規模はL〜XLで、既存独立エンジンを単純に延長してもVision/Conv/行配置の難所は消えない。

## 4. 関数・kernel別の変更リスト（初期計画）

| 優先 | 所有箇所 | 具体的な変更 |
| --- | --- | --- |
| 必須 | `dit.h::Request`、`stages.h::Prompt`、Qwen Prompt | 所有するFP32文章表現、dtype/shape/negative prompt契約 |
| 必須 | `pack.cpp`、`cache.cpp`、`request.cpp` | 行数・サイズ検査、保存形式/互換reader、precisionを含むcache identity |
| 必須 | `dit.cpp::assign_modulation/embed_layout_inputs/capture_head_outputs` | host意味処理の共有、可変時刻、FP32出力、engine_row適用 |
| 必須 | `trajectory.cpp::denoise`、`dit_sampler.cpp` | 固定offset・時刻2個制約を共有計画に置換。共有更新処理へ移し、参照latentを更新しない |
| 必須 | `dense::Block/Workspace`、`norm::f32::Rows` | 全参照行/可変modulationを検査し、同じ数値演算で実行。shape/graph keyを更新 |
| 必須 | `dit_weights.cpp::load`とtrajectory Upload | 共有形式検査/配置/ownershipへ接続。二重loaderを段階廃止 |
| 必須 | `kernels/conv/convolve.cu`または同ownerのSM70 leaf | SM70用half Conv3D、FP32集計、配置/padding/bias/residual保持。Uではmoments APIを追加しない |
| 必須 | `video_vae_encode.cpp` | 構造は再利用。新leaf選択、scratch/tiles/latent検査のみ |
| 必須 | `qwen3vl.cpp`のVision/LM実行、`qwen3vl/f32.cpp` | precision-aware linear/attention、画像特徴注入、FP32出力。Vision拒否を検証後に解除 |
| 必須 | `kernels/attn/compat` | D72のVision設定を接続・検証。segment/位置/正規化有無を明示。DiT初期Denseは既存部品を優先 |
| 必須 | `Codecs::Impl/encode_prompt/encode_sheets/decode` | typed Encoder/Decoder ownership、stage解放、shared condition処理 |
| 必須 | `gpu/capability/profile`、CMake/registry | 実装済み機能の集中判定、FP32 dispatch、ISA別source選別、標準targetの共有 |
| 条件付き | LoRA policy/load/f32 linear・head | checkpointに必須の追加LoRAがある場合、該当fold/bias/branchを先に実装 |
| 後続 | `linear::Path/quantize/multiply`、INT4 loader | W4A16経路。group/smooth/Hadamard/低ランク補正を保持 |
| 後続 | `plan::begin_block/finish`、attn Args、Spark各leaf | FP32 typed plan接続とSM70 routed演算 |

## 5. Encoderと独立した固定packed request試験（-3で実施）

1. 実装時に対象に適する公開・利用許可済み固定入力（canonical推奨）と既存共有encoderで作った固定Requestを用意し、参照asset、prompt、seed、resolution、checkpoint、dtype、packing revisionとcontent hashを記録する。-3 の [固定 manifest](evidence/phase-3b.3-3/fixture-manifest.json)を再利用する。
2. 既存BF16 requestも明示BF16として読む。別にFP32文章表現を持つfixtureを用意し、保存往復で値を保持することを確認する。
3. CPUで共有pack/layout/modulationを呼び、計算行へのmapping、参照の時刻、生成head行を照合する。
4. GPUでFP32 block/evaluateを実行し、独立FP64 Oracleと比較する。1step前後で`cond_video/cond_audio`の元配列がbit-exactに不変で、生成video/audioだけが更新されることを確認する。
5. 参照の隠れ状態はblock内で更新されることも確認する。参照を完全に凍結する誤実装を検出する。
6. Encoderは別途同じ入力からのlatent/画像特徴/文章状態を比較し、その後にE2Eを実行する。固定Request成功だけでEncoderや画質の成立とはしない。

小さい数学的入力によるOracle試験とrenderを区別する。render用のprompt/seed/ref/サイズは事前固定したmanifest値を使う。canonicalの使用時は登録値を維持する。

## 6. 回帰・受入test

| gate | 既存試験と追加すべき一般化された失敗クラス |
| --- | --- |
| CPU配置/意味 | `layout_regroup.cpp`の32組合せ、`model_modulation.cpp`、`engine_pack.cpp`を保持。非identity mapping、参照なし/あり、画像表現のtag、参照で増える時刻、部分warpに対応する行数 |
| 保存/cache | `engine_request.cpp`、`engine_cache.cpp`を拡張。BF16旧形式/FP32新形式、corrupt/truncated/未知dtype、hash不一致、並列writer、precision変更、fresh/cache hit一致 |
| capability/option | `test_volta_contract`、gpu_pick、engine_options。未対応GPU/build/quant/featureをload前に拒否。未知Request fieldの意味を捨てない |
| A16/Norm/attention | `test_volta_a16/component/integration/text/trajectory`。既存FP64基準を維持し、wide range、near-zero、NaN/Inf、range loss、D72 Vision segment、参照行modulationを追加 |
| Conv/Video Encoder | 共有conv prepare/convolve test＋新SM70 test。全production shape、単一frame、padding/tiling境界、bias/residual、FP32/FP64基準、最終latent正規化 |
| full-model数値 | 既存T2VA fixture、固定参照Request、fresh FP32文章Encoder。中間境界を比較し、数値変更と制御変更を区別 |
| ownership/繰返し | `test_volta_pipeline`、`test_volta_trajectory_api/repeat`。cancel→retry、短い/長いrequest交互、checkpoint/precision live reload、cache再利用、GPU/host/pin解放 |
| graph | `test_model_cuda_graph`を適切なFP32経路へ拡張。eager/graph一致、layout/precision/device/weight generation変更で無効化 |
| sanitizer | focused L0のみracecheck/synccheck、lifecycleはmemcheck。full lifecycleへracecheckを掛けない |
| 性能・容量 | `profile_mem.py --repeat 2`、stage wall/host RAM/page faults/warm SSD write/VRAM。27,454 MiBは比較資料で、新規Ref2VAは別測定 |

新Conv/Visionの許容誤差は独立したFP64/FP32 referenceと対象shapeに基づき、最適化前に固定する。既存A16/文章Encoderの閾値をそのまま流用せず、各境界と全モデルで根拠を記録する。

8D で SM70 の早期 return を撤去し、標準の登録関数を共用した。SM70 の CPU 13件、L0 10件、L1 1件と、Modern で選んだ CPU 25件を区別する。`test_volta_pipeline`とtrajectory API/repeatはasset依存で既定CTestに自動登録されていない。指定asset付きの明示実行を別gateとして記録する。

ソース変更時はrepo-local style/perf lintと該当CPU suitesを実施する。CUDA変更の必須実機はV100 SM70で、strict-hot spill/sanitizer/数値/回帰を通す。modern全arch/3090/4090は一律必須ではなく、共有ソース互換性を可能な限り維持する。各段階の実施範囲は個別報告を参照する。

ローカルbuildはdisk上の作業領域、RAMに応じた最大j4、利用可能なccache launchersを使う。GPU作業はsweetの既存`/tmp/tela-volta-phase2a.lock`を保持し、独立した既存サービスとの競合も別に確認する。本家固有tool/pathには依存しない。500超の無関係targetはbuildせず、CLIは実target名`--target tela-cli`（出力名`tela`）と変更対象の1〜2 testを中心に反復する。`--target tela`は共有library targetなのでCLI実行物のbuildと混同しない。

## 7. 性能と視覚・音声の受入

T2VAは同hardware、checkpoint/quant、fixture、resolution/frame数、schedule、cache状態、graph/常駐設定で前後比較する。451.267秒との比較を名乗る前に、その計測範囲と同条件manifestを確認する。差は反復測定のばらつきとstage内訳を付けて評価し、根拠のない一律の退行許容率を置かない。

初期Ref2VAはV100で参照画像1枚、既定のFP32状態、Native映像・音声出力、32 GiB適合が受入条件。品質は同じ公開入力を使う固定精度referenceと中間数値・最終映像/音声で評価する。本家modern GPUとの時間比較はhardware差を明示し、同GPUのspeedupとは呼ばない。

fork規約ではcanonicalを推奨し、全4本の生成は一律必須にしない。承認された固定入力で短いfail-fast→必要な全尺・複数場面・strip/native crop・映像音声確認を行い、実施範囲をPhase計画へ固定する。既存cached baselineは再生成しない。生成品質の本人承認は数値gateと分けて記録する。

本家 /gh-check への投稿要求は廃止する。v0.1.0 の公開対象はソースコードと文書。有料 GPU、新規モデル取得、生成媒体の公開は承認範囲に含めない。

## 8. 変更管理とrollback

- 資料/fixture、純粋host抽出、Request形式、loader接続、数値kernel、Codecs/Pipeline接続、build整理、fork README/CIを別の論理commitへ分ける。
- 実装時は作業ブランチで比較する。正式版では旧 main を `t2va-final` に保存し、承認済みの履歴を fast-forward で main に統合する。保存ブランチは維持する。既存T2VA tag/commitとbinary/manifestを保持する。履歴のreset/force pushをrollback手段にしない。
- 新形式cacheは新namespace/versionに隔離する。旧binaryへ戻す際は旧cacheだけを読む。共有データを破壊的に上書きしない。
- 失敗した数値変更はそのcommitをrevertする。古いPipelineは検証中だけ比較用に残し、新機能を増築せず、共有Pipelineが同じgateを通った段階で削除する。
- license/noticeは常に維持する。依存を削除・更新する場合も対応する根拠と配布noticeを同じ変更単位で扱う。

## 9. 調査依頼の7問への回答（-0時点）

| 問い | 回答 |
| --- | --- |
| 本家Engine/Pipelineをどこまで使えるか | CLI/C API/registry facade、入力意味処理を共有できる。Pipeline全体はModel/Codecs型境界を解けば再利用候補。無改変で即実行は不可 |
| Volta専用実装をどこまで廃止できるか | 8B で独立 Pipeline と Registry、8C で重複する DiT 実行制御・重み配置を撤去。FP32 の演算、検査と資源計画は維持。8D でビルドを統合 |
| FP32状態を維持した共有化は可能か | 設計上可能。所有文章型、Buffers/NN/evaluate、丸め/保存/cacheの契約を通す必要がある。GPU実証は未実施 |
| Ref2VAの具体的改修は何か | 本書§4のRequest/時刻/行/head/Conv3D/Vision/deepstack/Codecs/build。kernelのみの対応ではない |
| 差分とrebaseを局所化できるか | Precision/leafと共有意味処理へ分離し、fork CI/READMEを独立commit化。実際のrebaseは初回停止までで完走未確認 |
| T2VAを守る移行順序は何か | 基準固定→共有host/型→固定Request DiT→Encoder→共有Pipeline→重複廃止。段階ごとに同条件回帰とrollbackを持つ |
| W4A16/Sparkの負担を減らせるか | 共通Weight/Planを消費する境界を保てる。どちらも後続の型・SM70演算実装が必要で、無料で追加できるとはしない |

初期計画で挙げた Conv/Vision、32 GiB 適合、統合後の意味整合については上記の実測結果を参照する。新しいモデル、複数参照や大きい解像度への適用には別途検証が要る。

## 10. プロジェクト全体の完了条件

Phase 3B.3-7の機能的完了は、通常CLI/C APIからNative Ref2VAをV10032GiBで実行でき、数値・生成品質・性能・memoryとT2VA回帰が検証済みであること。

Phase 3B.3-8のアーキテクチャ的完了は、T2VA/Ref2VAが共有Pipelineを使い、不要なpipeline_dense/registry_dense、trajectoryの重複モデル制御/sampler/weight管理、Volta CMake早期分岐・重複targetを解消し、VoltaのFP32/A16/Attentionを明示backendへ配置すること。変更単位と所有境界が将来rebaseを考慮していることも確認する。

**両方の完了条件を満たし、2026年12月14日に Ref2VA プロジェクトは正式に完了した。** 検証済みの Volta 固有 kernel と既存の数値判定基準を維持する。
