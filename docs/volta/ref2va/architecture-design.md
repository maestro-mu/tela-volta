# Phase 3B.3-0 アーキテクチャ設計

当初の Volta 版は、FP32の文章・DiT状態、FP16を使う行列演算、Native映像・音声DecoderでT2VAを実行できる。参照入力を加えるだけで独立Pipelineを伸ばすと、本家の入力処理や新機能を継続して二重実装することになる。採用案は、検証済み演算を残したままRequestとモデル制御を共有し、必要な型拡張を順に入れる案Cである（Phase3B.3-0、d240ed5について依頼者承認済み）。長期的には案Bへ近づけるが、全面書換えやFP32状態の低精度化を前提にしない。実装後の V100 32 GiB での測定結果と保留事項は[完了報告](completion-report.md)を参照。

対象revisionと関数根拠は[codebase-survey.md](codebase-survey.md)。本書の初版は設計提案である。Phase 3B.3-2では共有`TextStates`、Request/Promptの所有、dtype付き保存/cache、Layout/Modulationのhost処理、現行Volta T2VAへの接続を実装した。実装済みAPIと検証範囲は[Phase 3B.3-2報告](phase-3b.3-2-report.md)を正本とし、後続の共有Pipeline・参照付きGPU演算の提案と区別する。

## 1. 3案の比較

S/M/L/XLは相対的な開発規模。小変更、複数部品、数値経路＋全モデル検証、多数の型境界を同時変更、の順である。独立した担当者の稼働時間やカレンダー期間を表さない。

| 評価軸 | A: 独立Voltaエンジン拡張 | B: 共有エンジンへ一括統合 | C: 段階的共有化（採用） |
| --- | --- | --- | --- |
| 最初のRef2VAまで | L。固定offset・時刻・Vision・Convの新対応は避けられない | XL。NN/Model/Codecs/buildを同時に改修 | L〜XL。型と共有制御の先行投資あり |
| 再利用 | pack/layout/geometry、低水準部品中心 | Pipeline/Codecs/model/NN最大 | 同じ共有資産を段階接続 |
| 必要な新演算 | SM70 Conv3D、Vision接続、ref対応投影/head | 同左＋共有NNのFP32経路 | 同左。既存f32演算を初期は保持 |
| 数値精度 | 既存FP32を維持しやすいが意味処理の独自実装が増える | 真の型拡張なら維持可能。BF16への往復では不可 | 既存Oracleと演算を維持し、意味処理の差を分離検証 |
| VRAM | 参照・Visionの追加分が必要。32 GiB適合は未検証 | FP32状態の追加容量と共有scratch再計画が必要 | 同じ物理的追加分。stage単位常駐を順に共有 |
| 実行性能 | 現行演算速度の維持が比較的容易。重複した準備が残る | 本家BF16 fusionをFP32へそのまま使えず不明 | 段階ごとに同入力で比較。変換・準備の退行を検出可能 |
| T2VA回帰 | 初期は中。Ref用の分岐・固定offset変更が広がる | 高。原因が多層に及ぶ | 初期は低〜中。各段階で旧経路と比較して昇格 |
| 次機能の工数 | 高。LoRA/streaming/cache等の追従を繰り返す | 統合後は小さくしやすい | 共通境界の完成とともに縮小 |
| W4A16 | 独自loader/MLP拡張へ流れやすい | 共有Linearの新pathへ追加 | Weight metadata維持を先に契約化し、同じ新pathへ追加 |
| Spark | 別DiTを作る危険が大 | 共有planのFP32拡張が必要 | 同じplanを消費するbackendへの接続口を用意、実装は後続 |
| 本家との差分 | 上位の独立処理が増える | 一度の共有型変更は大、その後局所化可能 | 移行中は二重処理、削除条件を段階ごとに持つ |
| rebase | 上位機能の追従漏れが増える | 大きい初回解消とhardware検証が必要 | 取り込み元・型変更・演算変更を別commitで管理 |
| 長期保守 | 不利 | 有利だが一括移行の失敗費用が大 | 初期費用と継続費用の均衡が良い |

Aは短期比較の基準として残すが、Visionや参照意味処理まで独自実装するための既定案にはしない。Bは到達方向として有効だが、「kernelだけ替えれば本家Pipelineが動く」というBの簡略版は成立しない。

## 2. 共有化する境界

```mermaid
flowchart TD
  E[共有CLI / C API / registry] --> P[共有H3 Pipeline / Conditioning / Cache]
  P --> C[共有Codecsと入力組立]
  C --> R[所有するRequest / Layout / typed文章表現]
  R --> S[共有modulation / segment走査 / sampler制御]
  S --> D[型を明示したDiT評価]
  D --> M[既存modern演算]
  D --> V[FP32状態のVolta演算]
  C --> Q[共有Qwen sequencing + 精度別演算]
  C --> VE[共有Video Encoder + SM70 Conv]
  D --> O[共有Codec出力 + 既存Decoder]
```

所有関係は既存Model/Codecs/Arenaを中心に保ち、新しい汎用engine階層は作らない。GPUの違いをRequestの意味へ持ち込まない。Requestは「何を生成し、どの参照をどの行へ置くか」を表し、実行時Policyは「どの保存形式・計算型・演算経路で処理するか」を表す。

### 共有するもの

- CLI、C API、registry、option parser、media入出力、request検査。
- Geometry、Encoded、Layout、packing、位置情報、modulation割当、noise/schedule/samplerの意味。
- checkpointの解釈、共通Weight metadata、LoRA policy、residency計画、Arena/Ring/Heapの所有規則。
- Codecsのstage sequencing、Qwenのtoken/multimodal組立・deepstack schedule、VAEのモデル構造・tile処理。

### Volta backendに残すもの

- FP32状態を受けるLinear/Norm/attention、FP16 operandへの動的調整、FP32集計と数値status。
- SM70用Conv3D、現在のcompat Dense attentionと必要なweight準備。
- capabilityに基づく実装可否とビルド対象。未対応機能は1箇所の検査で拒否。

共有NNにない演算を本家全体のtemplate化で先取りしない。`Tensor<float>`は既にある。具体的な2つの利用箇所で必要なoverload・共通制御だけを抽出する。モデルの層順序をFP32用ファイルへコピーしない。

## 3. Requestを実行境界にする

`Request`は参照latentとLayoutを既に所有するため第一候補である。ただしBF16文章表現をFP32の代理にしない。

1. 文章データはBF16かFP32の**ちょうど一方を所有**する閉じた型にする。候補は既存2形式の`std::variant`と行数・幅のview。BF16用の関数entryは必要な互換overloadを残すが、vectorの直接field利用は内部C++呼出側の変更を伴うため、1つの型変更commitで揃える。C ABI v5の維持と内部C++ source互換を混同しない。空/両方/型とサイズの不一致を検査する。
2. `engine::Prompt`、Qwen出力、`Request.text/text_uncond`、packの行数計算へ同じ契約を通す。BF16の生vectorを想定する既存APIには、BF16のときだけ使える明示viewを残す。
3. cache keyへ文章状態のdtype、Encoderの演算経路、checkpoint/重み世代を含める。blobはdtype・shape・サイズを記録する。既存BF16 blobをFP32結果と誤認しない。
4. request read/writeは新しい型をversion付きで保存し、旧BF16 requestを読めるようにする。旧版readerが新形式を読めない場合は明示エラーとする。未知dtype/短いbuffer/overflow/NaN/Infを検査する。
5. 固定packed requestは、含まれる文章精度をそのまま実行する。BF16 fixtureをfloatへ広げた試験は、元のFP32 Encoder出力を使う試験の代用にならない。

`trajectory.h`のspan群に参照配列だけを追加する方式は採用しない。移行中もRequestを入力の基準とし、型付きviewの寿命はRequest/実行ownerより短くする。キャッシュを跨ぐ無所有sidecarは残さない。

## 4. Precision Policyの候補比較

以下のA〜Dは数値型の設計候補であり、冒頭のエンジン案A〜Cとは別の比較である。

| 観点 | A: BF16 interfaceのまま内部だけVolta | B: 共有NNを状態型/Policyで拡張 | C: f32部品を残しモデル制御を共有 | D: 粗い境界でadapter |
| --- | --- | --- | --- | --- |
| FP32契約 | block間やEncoder出力で丸めるため不適合 | 維持可能 | 維持可能 | 所有型/metadata adapterなら維持。各層変換は不適合 |
| overflow/underflow | BF16の指数範囲だけではhalf演算を保護しない | 動的調整を独立Policyで保持 | 既存調整・statusを保持 | 数値変換する境界は別の根拠が必要 |
| VRAM | 状態は小さくなるが精度条件を満たさない | FP32隠れ状態はBF16の2倍 | 現行FP32水準＋参照分 | コピーの同時生存をstage単位に制限 |
| activation変換 | 繰返し変換・丸めが発生 | float経路内では不要、operand準備は必要 | 現行A16準備が残る | dtype変換は要素ごとに少なくとも読書き6 byte/片道 |
| GEMM | 見かけのAPI維持に利点、数値は未検証 | A16 pathとscratch設計が必要 | 現行W8A16/W16A16を再利用 | loader/layout接続自体はGEMMを変えない |
| fusion | 本家BF16 fusionを呼べても精度契約が変わる | FP32版を必要箇所だけ実装 | 一部unfused、速度は測定が必要 | adapter自身では融合を保証しない |
| 本家変更量 | 小 | 大 | 中 | 小〜中。永続化/所有の変更は不可避 |
| rebase | テキスト競合は少なめ、品質負債あり | 初回広範囲、以後は型境界へ局所化 | 段階ごとの競合範囲が明確 | coarse seamに限れば小さい |

**数値設計はC＋DからBの必要部分へ移す。** FP32→BF16/FP16への状態変更を正当化する全モデルの数値証拠は今回ないため、採用しない。

提案するPolicyは保存形式・状態型・operand型・集計型・丸め規則を別々に明示する。Volta初期値はINT8/BF16保存、DiT/文章状態FP32、行列operand FP16、集計FP32、動的調整あり。VAEのhalf状態やAudioのfloat状態はそれぞれの既存契約に従う。単一の`fp32_state`だけで全コンポーネントを一括選択しない。

`gpu::Profile`のVolta経路にある`attn::Path::mma_int8`はcompat Denseの実際の演算精度を表していない。capability/dispatch/telemetryの意味を整理し、INT8保存をINT8 activation演算と誤認しない。

## 5. DiTとNNの接続設計

最初に純粋host処理を共有する。`assign_modulation()`、segmentから入出力行を選ぶ処理、既存Layout/positionsをcanonical ownerから使う。`assign_modulation`だけを使うためにBF16の`dit.cpp`全体とmodern kernelをSM70へリンクしない。独立した純粋phaseへの抽出はSeam Testを満たすが、私有classを巨大internal headerへ出す分割は不要である。

次に、共有のprepare/evaluate/renderの制御から、状態型を明示した演算を呼ぶ。選択はload/prepare時に一度行い、各層へGPU機種の`if`を散らさない。公開C ABIは維持し、H3内部の閉じたBF16/FP32状態storageとoverloadを使う。各kernelのためのvirtual interfaceや新plugin frameworkは作らない。

最初の接続では既存`dense::Block`と`Workspace`を維持できる。既に総行数と行別modulationを受けるためである。ただし参照追加後は次を共有意味処理に従って変更する。

- `rows`は`Layout.rows`、各入出力行は`engine_row`から計算。text/audio/video固定offsetは禁止。
- unique timestep数からcurve/modulation/head用領域を確保。参照画像・画像を表す文章行にも適切なmodalityを割り当てる。
- 参照を含む全行の隠れ状態をblockで更新し、head/samplerは生成行だけを処理する。
- FP32用の投影・patch/audio packing・出力更新に既存の非丸め指定を通す。
- 共有sampling loopを使い、LCM係数・noise・maskの定義を再実装しない。

共有`nn::Linear/Mlp`はBF16のcoded activation、hooks、LoRA、融合へ結合しているため、一括置換しない。既存f32 Linear/Normを数値backendとして使い、実際に共有先ができた演算から型overloadを統合する。f32 MLPにないactivation/branch/fusionを受け入れたふりはしない。

## 6. Model loading、LoRA、メモリ所有

`trajectory::Upload/BlockData`は共有`Weights/Block/Heap`へ寄せる。shared loaderを呼べることと、同じ数値配置・常駐量で動くことは別に検証する。重みの形式検査、adaln bias補正、source/version/generationの同一性を維持し、丸める変換を暗黙追加しない。

LoRAのparser・key policy・重み所有は共有する。量子化誤差を補正するlow-rank metadataと、ユーザーが追加するLoRAは別物である。現在のf32 Linearはどちらも未対応なので、無検査で通過させない。初期checkpointは既存SM70手順と同じEros-Max INT8 orthfixに固定する。[モデル要件調査](model-requirements.md)でheader metadata・配布元・追跡済み設定を照合し、追加LoRAは初期必須とせず`--lora none`を明示する。別モデルで必須adapterが生じた場合は必要なfold/bias/branch計算とtestを計画へ追加する。

stageごとに必要な重みだけを生かす。画像Vision→LM→Video Encoder→DiT→Decoderを基本順序とし、最初はencode overlapを無効にしてピークを予測可能にする。Qwenには既にVision/LM重みを切り替える構造があり、その所有規則を再利用する。全体を同時常駐させない。最初のDiTは現行と同じ50 block常駐とし、Ref2VAで収まらなければ「32 GiB対応」とは報告せず、共有residency計画への接続を追加必須作業にする。

stage切替で重み・Arenaを解放/再利用する前に、Ringの消費側、upload、computeの未完了処理を既存event/所有規則で完了させる。cancel/error時にもdrainしてから破棄し、他stageや次requestが参照中のbufferを再利用しない。

Arena/Scratchはdtype・参照行・時刻数を含む`measure()`と同じ経路で確保する。途中失敗でlive stateを半分更新しない。計画/新規資源をstagingし、準備成功後にcommitする。同GPUのcheckpoint切替では旧重みを先に解放する既存例外と、失敗時のnot-ready状態を守る。

### メモリの判断材料（実測ではない）

| 項目 | ソースから算出できる量 / 注意点 |
| --- | --- |
| FP32隠れ状態 | 1配列は`4 × rows × hidden` byte。BF16はこの半分 |
| H3の追加参照行 | hidden=5376、attention幅=7168。1行あたりhidden 21,504 byte＋QKV/attention出力114,688 byte＝136,192 byteの小計 |
| 参照1,024行の例 | 上記小計だけで133 MiB。**参照画像サイズの推奨値ではない**。正規化、operand、計画、重み等を含まない |
| A16 weight準備 | halfで`N×K`要素＋概ね`16N` byteのmetadata、alignment別。forward毎の準備が現状あり |
| A16 activation scratch | halfで`min(rows,chunk_rows)×K`要素＋行metadata＋workspace |
| attentionの時間 | 行数追加に伴い組合せ計算が増える。メモリ増分から速度を推定できない |

根拠は`V:dense.cpp:55–70`、`a16.cu:29–46`。133 MiBはfull peakの見積もりではない。測定時には全stageのweights/state/scratch/staging/cachesとhost RAMを集計する。

cache/graph keyはdtype、backend、device/stream、shape/chunk、Layout/row mapping/参照内容、timestep/head、重み・residency世代を区別する。pointerを含む実binding keyも更新し、形状・常駐量・精度変更時はgraph/cacheを無効化する。古いweight snapshotを再利用して準備コストを削る最適化は、この契約を満たしてから行う。

## 7. EncoderとCodecs

Video Encoderは本家のモデル構造・tile・padding・normalization・latent生成を維持し、SM70 Conv leafを加える。UへAPIを揃えるなら`finalize_moments`を新規実装しない。初期はhalf operand＋FP32集計のConvを対象にする。

Qwenは共有run_pass/run_lm_layersと入力組立を使い、Visionのlinear/attention、LMのW8A16演算とdeepstack注入を接続する。LMとVisionのfloat残差状態は既存資産である。BF16のintermediate/output/prefixは別の型契約なので、FP32状態対応済みと一括判断しない。初期はprefix/KV再利用を無効のままにし、必要なforwardとFP32出力を成立させる。

既存Codecs ownerへFP32 Encoder/FP16 Decoderの選択を追加し、画像入力処理やdecode後の処理は共有する。Audio Encoderは画像のみなら不要、Audio Decoderは現行float実装を継続する。

## 8. CMakeとruntime dispatch

[8D](phase-3b.3-8d-report.md) で以下の移行を実施した。設計時点では`Volta.cmake`→`VoltaDense.cmake`→`VoltaPipeline.cmake`で独立libraryとCLI/shared libraryを構築する。早期returnは安全なcompile closureを作った一方、共有ターゲットの進化を取り込めなくする。

1. CUDA 12.9、SM70-only、CUDA 13拒否、mixed fatbin拒否を維持する。
2. 純粋共有host処理を先に標準targetへ整理し、SM70側からも同じsourceを参照する。複製しない。
3. kernel source集合をmodern/SM70で明示選択する。Turingの`__CUDA_ARCH__ < 800`をSM70対応の証拠にしない。
4. `tela_nn/common/h3_dit/qwen3vl/h3_pipeline`等を標準の責務で一度だけ定義し、必要なleaf targetだけを選択してリンクする。未対応他モデルをSM70へ自動登録しない。
5. `registry_dense`の置換、engine/CLI target重複の削除を確認した後に早期returnを撤去する。

runtimeでは`gpu::Facts`＋ビルド済みbackend＋要求機能から一度計画する。CMakeのISA別source選別とruntimeのPolicy選択は役割が異なる。1Cat/CUTLASSの指定SHA・clean-tree検査、BUSL/第三者licenseのinstallは維持する。依存を解消するためだけの書換えは行わない。

## 9. W4A16とSpark-H3を妨げない条件

| 将来機能 | 先に残す共有契約 | 後続の新規作業 |
| --- | --- | --- |
| W4A16 | `linear::Format/Path/Weight/Coded`、INT4 loader、group/smooth/Hadamard/low-rank補正 | FP32入出力のA16 path、groupごとの復号・補正、scratch/融合/数値test |
| Spark | `plan::Settings/Layout/SparkTables`、engine_row、permutation、routing/Top-K/reblock cacheの意味 | BF16 Args/begin/finishの型拡張、SM70で同じPlanを消費するrouted演算 |

現在のINT4は単純な符号付き4bit重み以上のmetadataを持ち、generic quantize/dequantizeにも未対応がある。提案上の`Path::a16`は新規APIであり、既存`base/w4a8`へ名前を付け替えるものではない。全モデルをFP16へ展開・常駐させる設計はINT4の容量削減を失うため避ける。

現在のcompat DenseはSparkのroutingを持たない。共有Planを消費できる境界を確保してもSparkのSM70実装が完成したことにはならない。modern整数Tensor Coreのexact計算をそのまま呼べない。reblock/routing/Top-Kの意味、Uの並び替え基準とtestを維持し、将来も専用Pipeline/専用DiTを追加しない。

## 10. 段階的な廃止条件

| 現行の独立実装 | 廃止前に必要な証明 |
| --- | --- |
| trajectoryの固定offset/時刻処理 | Request/Layout/modulationを使うT2VAがbit-exact、参照付きOracleと固定参照不変性が合格 |
| trajectoryのloader/sampler制御 | 共有load/prepare/renderが同じ重み・noise・schedule・丸めで動作、cancel/retry/常駐量も一致 |
| `pipeline_dense.cpp` | 共有Pipelineから同じFP32演算/Decoderへ接続し、CLI/C API/full-model回帰を通過 |
| `registry_dense.cpp`、重複build定義 | 共有registryが実装済み機能だけを公開しSM70 closureが成立。modern側は可能な範囲でsource/build互換を確認し、未実施を記録 |
| `nn/f32`の個別部品 | 同じ数値契約の共有overloadに実利用があり、既存Oracleと性能を維持 |

検証済みbackendを削除する日付を先に決めない。一方、段階の受入条件に削除対象を明記し、互換経路が恒久的な第二Pipelineになることを防ぐ。

## 11. 承認と二つの完了条件

[baseline-manifest.md](baseline-manifest.md) / [JSON](baseline-manifest.json)で、検証済みT2VAのsource/binary/入力・歴史的精度を固定する。運用はroot AGENTS.mdを優先し、必須実機はV100 SM70、canonical4本・modern全arch実機・本家公開は一律の前提にしない。精度基準、spill、sanitizer、memory、回帰は保持する。

**機能的完了（3B.3-7）:** 通常CLI/C APIからNative Ref2VAをV10032GiBで実行し、数値品質・生成品質・性能・memoryを検証し、T2VA回帰を通過する。

**アーキテクチャ的完了（3B.3-8）:** T2VAとRef2VAを共有Pipelineから実行し、不要なpipeline_dense/registry_denseを廃止する。trajectoryの重複モデル制御/sampler/weight管理を共有機構へ移し、Volta CMakeの早期分岐・重複targetを解消する。FP32/A16/Attention固有演算は明示backendへ配置し、将来のrebaseで衝突しにくい所有境界とcommit構造を確認する。

検証済みの Volta 固有 kernel を保持したまま両条件を満たした。2026年12月14日、依頼者は [8D の最終回帰とアーキテクチャ整理](phase-3b.3-8d-report.md)を承認し、Ref2VA 開発を正式に完了とした。
