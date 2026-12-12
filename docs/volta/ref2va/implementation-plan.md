# Phase 3B.3以降 実装・検証計画

現状はV100 32 GiBでT2VAが動作し、CLI/C APIとNative映像・音声出力を使える。画像参照はまだ使えず、対応には参照を含む行配置、可変の処理時刻、Vision、Video Encoderが必要になる。本計画は、既存FP32演算を先に固定し、共有Requestと制御へ順に接続する。工数は相対規模と不確実性で示す。Ref2VAの所要秒数、画質、ピークVRAMは測っていないため確定値を置かない。

本書は調査後の提案である。今回実施したのは文書作成・read-only調査・一時的なGit検証のみで、以下の実装、build、GPU実行、外部公開は開始していない。

## 1. 最初の対応範囲

| 項目 | 初期目標 / 条件 |
| --- | --- |
| 入力 | 参照画像1枚＋文章。通常のRef2VA。prompt-only referenceやfirst-frame固定生成とは区別 |
| checkpoint | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`を既存T2VAと同じものとして固定 |
| 文章Encoder | Qwen3-VL INT8 convrot、FP32状態/出力、W8A16の既存精度契約を維持 |
| DiT | Dense、CFG1、LCM、INT8重み＋FP32状態、既存shift/scheduleを明示 |
| 出力 | Native映像＋新規生成ステレオ音声、既存FP16映像Decoder/FP32音声Decoder |
| hardware/build | V100 32 GiB、Linux、CUDA 12.9/GCC 14、SM70-only |
| 最初のmemory方針 | encodeをstage順に実行。VisionとLMの全重み同時常駐は要求しない。DiTは既存50 block常駐から開始 |
| LoRA | 既存SM70手順は`--lora none`。Ref2VAに必要な追加LoRAがないことをcheckpoint metadata/presetで確認してから確定 |
| 初期対象外 | 動画/音声参照、複数画像、CFG2、別sampler、prefix/KV reuse、Spark、W4A16、inpaint、window、DWD、ControlNet、dials、画像専用モデル |

checkpointのファイル名と既存T2VA成功だけでRef2VAのLoRA不要を証明しない。必要なLoRAが判明した場合は共有policy/loaderと該当演算経路を初期必須へ昇格し、計画と工数を改訂する。32 GiBに収まらない場合は参照を黙って縮小/間引きせず、共有residencyへの接続を追加するか、初期目標未達と記録する。

## 2. 保存する回帰基準と出典

| 基準 | 値・出典 | 証拠の限界 |
| --- | --- | --- |
| Phase 3B.2 | 450.66秒。追跡済みREADME.md:30、旧commit `38a2566`、640×1152、141フレーム、8 step、warm OS cache | 今回再測定していない |
| 同stage内訳 | DiT 413.82秒、文章2.70秒、decode31.97秒。READMEに記載 | 合計とprocess wallには計測範囲の差がある |
| 最新検証済みT2VA | 451.267秒、commit `6b3d9166bce353e1746ba210826c9a701accc5b6`（依頼書） | 追跡済み文書・ログ内に独立した実測記録は見つからず、依頼書由来として保持 |
| peak VRAM | 27,454 MiB（依頼書） | 同上。Ref2VAの予算/測定値ではない |
| 生成fixture | `native/tests/fixtures/volta_t2va.txt`、`docs/SM70.md:87–105`の全CLI設定 | 公開toy-boat smoke。canonical showcaseの代替ではない |
| A16精度 | `tests/volta/a16.cpp:227`のFP64比較、正常系relative≤0.004、diagnostic一致、strict範囲検査 | 小演算testの定義。全モデルRef2VA品質の証明ではない |
| attention精度 | `component_oracle.h:174–192`の行別・全体・near-zero基準 | 前処理あり/なしで絶対誤差式が異なる。既存式をそのまま使う |
| block精度 | `integration_oracle.h:93`の既定誤差0.0001、およびintegration.cpp | 既存入力クラスの証明を参照追加へ自動外挿しない |
| 文章精度 | `tests/volta/text.cpp:129`、2層synthetic FP64比較relative L2<0.003 | full Qwen Vision/LMの検証とは別 |
| 映像/音声VAE | 既存video_ops/plan、pipeline fixture、FP16映像/FP32音声契約 | 今回全モデル精度ログを再検証していない。新Video Encoderを既存Decoder実績で認定しない |

既存Oracleの許容誤差を緩和しない。純粋な制御・配置refactorは同じhardware/重み/入力でbit-exactを目標とし、差が出たら原因を説明してから別の数値変更として審査する。

## 3. Phase分割と依存

規模Sは局所変更、Mは複数関数/owner、Lは数値経路＋production検証、XLは複数の大境界を同時に含む規模。日数へ換算しない。Phase名は提案である。

| Phase | 実装対象・主な関数 | 依存 / 規模・不確実性 | 受入条件 / rollback |
| --- | --- | --- | --- |
| 3B.3-0（今回） | 調査・設計・Git差分・rebase予測 | なし、完了文書のレビュー待ち | 4文書と根拠を保存。実行コード変更なし |
| 3B.3-1: 基準固定 | T2VA manifest、checkpoint/preset要件、fixture/hash、stage別時間/メモリ記録 | レビュー後。S〜M。既存実測logのprovenanceが未解決 | 現行binaryの再現条件を保存。数値コードは変更せず、資料commitを単独revert可能にする |
| 3B.3-2: 共有意味処理 | `assign_modulation`、segment traversal、Request文章型、pack/cache/request保存 | -1。M〜L。保存形式・cacheが主リスク | CPU mapping/serializationとT2VA bit-exact。新cache namespaceを隔離し旧版へ戻せる |
| 3B.3-3: 固定Request DiT | `prepare/evaluate/render`のFP32接続、可変時刻・row/head mapping、共有sampler、loader接続 | -2。L。全モデル＋参照行が難所 | Encoderと独立した参照付きpacked requestで固定参照不変、Oracle/T2VA合格。旧数値backendを残す |
| 3B.3-4: 本家API整合 | Uの必要変更を取り込み用branchで統合、特にConv統計API、build source集合 | -2と依存を確認して実施。M〜L。自動merge後の意味整合が不確定 | T2VA再現。Conv leaf着手前に基準APIを固定。実開発履歴を書換えない |
| 3B.3-5: Video Encoder | 共有`video_vae_encode`＋SM70 `conv::convolve` leaf、stats/prepare | -4。L。production Conv shape・数値・scratchが難所 | 画像1枚の全層FP32/FP64参照、latent差分、メモリ上限、sanitizer。新leaf単独revert可 |
| 3B.3-6: Vision/LM | patch投影、D72 attention、merger、deepstack、multimodal位置、共有sequencing、FP32出力 | -2/-4。L〜XL。未知の全モデル精度とVision/LM切替 | 同じ入力からのEncoder各境界比較、stage常駐切替、FP32出力/文章のみ無回帰 |
| 3B.3-7: 共有PipelineでRef2VA | Codecs typed owner、conditioning/cache、共有Pipeline→FP32 DiT→Native decode | -3/-5/-6。M〜L。全体memory・所有権が不確定 | 画像1枚のE2E、T2VA、cancel/retry、同条件性能/メモリ、canonical視聴gate |
| 3B.3-8: 重複廃止 | pipeline_dense/registry_dense、trajectoryのloader/control、CMake早期return | -7。M。modern buildとABI回帰に注意 | 共有target/registryで全対象合格、旧経路への暗黙依存なし。数値kernelは保持可 |
| 後続 | 複数参照/音声/動画、LoRA拡張、residency、W4A16、Spark | 個別の能力・予算・Oracleを追加 | 新Pipeline/新DiTを作らず共有境界へ追加 |

最短の技術検証経路は-2→-3で参照意味処理を先に試すこと。画像全体を使う生成には-5と-6も必須である。画像圧縮と画像の意味抽出は別経路なので、一方だけでRef2VA完成としない。全体規模はL〜XLで、既存独立エンジンを単純に延長してもVision/Conv/行配置の難所は消えない。

## 4. 関数・kernel別の変更リスト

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

## 5. Encoderと独立した固定packed request試験

1. 実装時に公開canonical入力と既存共有encoderで作った固定Requestを用意し、参照asset、prompt、seed、resolution、checkpoint、dtype、packing revisionとcontent hashを記録する。今回、そのfixtureの生成・取得・GPU実行は行っていない。
2. 既存BF16 requestも明示BF16として読む。別にFP32文章表現を持つfixtureを用意し、保存往復で値を保持することを確認する。
3. CPUで共有pack/layout/modulationを呼び、計算行へのmapping、参照の時刻、生成head行を照合する。
4. GPUでFP32 block/evaluateを実行し、独立FP64 Oracleと比較する。1step前後で`cond_video/cond_audio`の元配列がbit-exactに不変で、生成video/audioだけが更新されることを確認する。
5. 参照の隠れ状態はblock内で更新されることも確認する。参照を完全に凍結する誤実装を検出する。
6. Encoderは別途同じ入力からのlatent/画像特徴/文章状態を比較し、その後にE2Eを実行する。固定Request成功だけでEncoderや画質の成立とはしない。

小さい数学的入力によるOracle試験とrenderを区別する。render用のprompt/seed/ref/サイズは発明せず、canonical登録値を使う。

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

現行SM70 CMakeの早期returnは標準CPU testsの多くを登録しない。CPU配置/保存/意味処理の試験を「標準ソースにあるからSM70でも走った」と扱わず、必要なshared host testをSM70 closureにも登録する。`test_volta_pipeline`とtrajectory API/repeatはasset依存で既定CTestに自動登録されていない。指定asset付きの明示実行を別gateとして記録する。

ソース変更時はrepo-local `style_scan.py --strict`、`perf_lint.py --strict`、該当CPU suitesを実施する。CUDA変更の受入にはSM70 spill/sanitizerに加え、AGENTS指定のmodern全arch compile/spillとsm_86/sm_89 hardware回帰を別buildで行う。mixed fatbinにはしない。今回GPU禁止のため、これらは一切実施していない。

ローカルbuildと重いrunは指定`sfumato-guard`を使い、NVMe上の作業領域、最大j4、ccache launchersを指定する。tool/対象GPUが利用できなければ未実施gateとして明記する。500超の無関係targetはbuildせず、CLIは実target名`--target tela-cli`（出力名`tela`）と変更対象の1〜2 testを中心に反復する。`--target tela`は共有library targetなのでCLI実行物のbuildと混同しない。

## 7. 性能と視覚・音声の受入

T2VAは同hardware、checkpoint/quant、fixture、resolution/frame数、schedule、cache状態、graph/常駐設定で前後比較する。451.267秒との比較を名乗る前に、その計測範囲と同条件manifestを確認する。差は反復測定のばらつきとstage内訳を付けて評価し、根拠のない一律の退行許容率を置かない。

初期Ref2VAはV100で参照画像1枚、既定のFP32状態、Native映像・音声出力、32 GiB適合が受入条件。品質は同じ公開入力を使う固定精度referenceと中間数値・最終映像/音声で評価する。本家modern GPUとの時間比較はhardware差を明示し、同GPUのspeedupとは呼ばない。

AGENTSの動画feature gateでは、canonical sceneの25 frame smoke→5-frame strip/統計→合格後4本の全尺・native crop・視聴確認が必要。ただし初期画像1枚対応では、canonical4本の動画guide/I2V等をすべて実行できるとは限らない。sceneや入力modeを勝手に変えて「4本合格」としない。対応可能な公式sceneで初期受入を分け、未対応sceneは未通過として残す。全feature gateの完了を宣言するには、その対応範囲の拡張または明示的なgate方針のレビューが必要である。

既存cached INT8 baselineがあるなら再生成しない。公開/配布が別途作業範囲に入った段階で、確認済みplayable yuv420p/faststart MP4を個別に、実測wall/stage/quant/config付きで扱う。今回の依頼はpush/GPU実行を禁止し調査資料を求めているため、動画生成・`/gh-check`への公開は行わない。

## 8. 変更管理とrollback

- 資料/fixture、純粋host抽出、Request形式、loader接続、数値kernel、Codecs/Pipeline接続、build整理、fork README/CIを別の論理commitへ分ける。
- main/保存branchを変更せず、実装時は作業branchで比較する。既存T2VA tag/commitとbinary/manifestを保持する。履歴のreset/force pushをrollback手段にしない。
- 新形式cacheは新namespace/versionに隔離する。旧binaryへ戻す際は旧cacheだけを読む。共有データを破壊的に上書きしない。
- 失敗した数値変更はそのcommitをrevertする。古いPipelineは検証中だけ比較用に残し、新機能を増築せず、共有Pipelineが同じgateを通った段階で削除する。
- license/noticeは常に維持する。依存を削除・更新する場合も対応する根拠と配布noticeを同じ変更単位で扱う。

## 9. 調査依頼の7問への回答

| 問い | 回答 |
| --- | --- |
| 本家Engine/Pipelineをどこまで使えるか | CLI/C API/registry facade、入力意味処理を共有できる。Pipeline全体はModel/Codecs型境界を解けば再利用候補。無改変で即実行は不可 |
| Volta専用実装をどこまで廃止できるか | pipeline_dense/registry_dense、trajectoryのloader/行配置/時刻/sampler制御は段階廃止。検証済みFP32 kernelと必要なf32演算は保持 |
| FP32状態を維持した共有化は可能か | 設計上可能。所有文章型、Buffers/NN/evaluate、丸め/保存/cacheの契約を通す必要がある。GPU実証は未実施 |
| Ref2VAの具体的改修は何か | 本書§4のRequest/時刻/行/head/Conv3D/Vision/deepstack/Codecs/build。kernelのみの対応ではない |
| 差分とrebaseを局所化できるか | Precision/leafと共有意味処理へ分離し、fork CI/READMEを独立commit化。実際のrebaseは初回停止までで完走未確認 |
| T2VAを守る移行順序は何か | 基準固定→共有host/型→固定Request DiT→Encoder→共有Pipeline→重複廃止。段階ごとに同条件回帰とrollbackを持つ |
| W4A16/Sparkの負担を減らせるか | 共通Weight/Planを消費する境界を保てる。どちらも後続の型・SM70演算実装が必要で、無料で追加できるとはしない |

残る主要不確実性は、SM70 Conv/Visionの全モデル精度と速度、画像追加時の32 GiB適合、checkpoint/presetのLoRA要件、rebase後の意味整合である。これらを測定する順序と受入条件を先に固定することが、本設計の次の作業である。
