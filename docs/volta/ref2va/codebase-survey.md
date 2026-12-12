# Phase 3B.3-0 コードベース調査

調査日: 2026-12-13（Asia/Tokyo）。対象は独立forkのRef2VA設計であり、本家へのmergeを目的としない。

追補（Phase3B.3-1）: 本文の未確認・禁止事項はPhase3B.3-0当時の調査範囲。保存branchの過去実測とcheckpoint headerを後続調査で確認し、[baseline-manifest.md](baseline-manifest.md)と[model-requirements.md](model-requirements.md)に固定した。新しい運用規約はroot AGENTS.mdを優先する。

現状はV100 32 GiBで、文章から映像・ステレオ音声を生成できる。参照画像を使う経路はまだ接続されていない。既存の入力整理を再利用し、参照を含む行配置とFP32演算を接続すれば、上位処理の二重実装を減らせる。ただし本家のPipeline、DiT、Codecsには具体的な型への結び付きがあり、GPU kernelの置換だけでは成立しない。以下はソースからの判断で、速度・品質・追加メモリの実測結果ではない。

## 1. Revisionと証拠の読み方

| 略号 | 対象 | 完全SHA |
| --- | --- | --- |
| V | `maestro-mu/tela-volta`、`feature/volta-ref2va` | `9adff022b3fd896e2192d85ec11274dd936baa5a` |
| T | 最新検証済みNative T2VA | `6b3d9166bce353e1746ba210826c9a701accc5b6` |
| B | T2VA開発時の本家base | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| U | 作業開始時の`sfumato-ai/tela` main | `29465e3a71c4289c638d3b1a812a8c62c9c70913` |

`git ls-remote`で両リポジトリの対象ブランチを確認し、`git fetch --no-tags`で取得した。依頼書に記載されたSHAと一致した。BはVとUのmerge-baseでもある。VはTからREADMEとCIを変更した2コミット後である。

本文の`V:path:line`は上記固定revisionの行番号を示す。省略したパスは`native/src/`相対。ローカルの該当箇所は、例えば`git show 9adff022:native/src/models/h3/dit.h`で再確認できる。最新版の可変mainへのリンクを根拠に混ぜない。

機械集計は[evidence/revisions.json](evidence/revisions.json)、[全変更ファイル・分類](evidence/changed-files.tsv)、[共有blob比較](evidence/shared-blobs.tsv)に保存した。B→Vは115ファイル、10,086行追加・2,510行削除、B→Uは119ファイル、4,987行追加・1,294行削除。両者の変更ファイルの重なりは16、和集合は218。これはコード・文書・CIを含む集計で、必要な改修行数ではない。

## 2. 実行構造と既存の共有範囲

```mermaid
flowchart TD
  CLI[共有CLI / C API / engine facade] --> REG[registryでH3 Pipelineを選択]
  REG --> VP[現行Volta DensePipeline]
  REG --> UP[本家H3Pipeline]
  VP --> PACK[共有geometry / pack / Layout / Request]
  UP --> ENCODE[共有Conditioning / Codecs / Cache]
  ENCODE --> PACK
  VP --> FT[FP32文章Encoder]
  PACK --> TR[現行Volta trajectory]
  PACK --> MD[本家Model / prepare / render]
  TR --> FB[FP32 Dense block / A16演算]
  MD --> NN[BF16 DiT block / 共有NN / plan]
  FB --> VD[FP16映像Decoder / FP32音声Decoder]
  NN --> CD[共有Codecs decode]
```

Vの標準ビルドとSM70ビルドは同じCLI・C APIを使うが、別のregistry・Pipeline・モデル実行経路をリンクする。`V:native/CMakeLists.txt:158`の早期returnと`native/cmake/VoltaPipeline.cmake:2,24`が分岐点である。

`pack.cpp`、`layout.cpp`、`layout.h`、`geometry.cpp`はBとVでblobが一致する。`dit.cpp`、`video_vae_encode.cpp`、共有`nn/linear.cpp`もBとVで一致する。ただしSM70の実行ターゲットに含まれないものを「実行済みの共有処理」とは数えない。Uではprompt-only reference対応によりpackとgeometryが変わり、layoutは引き続き一致する。

### 主要関数・所有型の対応

| 現行Volta | 本家で同じ責務を持つ箇所 | 判定・必要な境界 |
| --- | --- | --- |
| `registry_dense.cpp::builtin_families()` | `engine/registry.cpp::builtin_families()` | Replace。共有entryに戻す。CLI/C ABIの追加forkは不要 |
| `pipeline_dense.cpp::checked()` | `pipeline.cpp::resolve_options()/validate_options()`、model options | Generalize。共有既定値を使い、実装済み機能の判定はcapabilityへ集約 |
| `DensePipeline::render()` | `H3Pipeline::render()`（V:542）、`run_conditioning_and_pack()` | Replace。ただしCodecsとModelの型境界を先に解く |
| DensePipelineのtokenize/`Fp32Encoder::encode` | `Codecs::encode_prompt()`、`prompt_format::encode()` | Generalize。入力組立を共有し、演算と出力精度を選択 |
| DensePipelineの`engine::pack()`呼出 | `pack_request_from_encoded()`→`engine::pack()` | packing算法はReuse、文章の入出力型はGeneralize。既存共有を維持 |
| `trajectory::denoise()`の検査・配置・step loop | `model::prepare()/render()/evaluate()`、`dit_sampler.cpp` | Replaceを段階実施。固定offsetと時刻2個の制約を共有意味処理に置換 |
| `trajectory.cpp::Upload/BlockData` | `dit_weights.cpp::load()`、`model::Weights/Block/Heap` | Adapter→Replace。checkpoint検査と重み配置の重複を廃止するが、常駐量・変換精度の一致が条件 |
| `dense::Block::run()`、`Workspace` | `dit.cpp::run_block()`、共有NN/attention | Backend。FP32数値演算は維持し、モデル制御を共有側へ移す |
| pipeline_denseの時刻・`row_mod`生成（V:224）、trajectoryの検査/消費 | `dit.cpp::assign_modulation()`（V:815） | Reuseする純粋host処理。単独コンパイル可能な所有ファイルへの抽出候補 |
| trajectoryの画像/音声投影 | `dit.cpp::embed_layout_inputs()`（V:401） | Generalize。segment走査と`engine_row`を共通化し、FP32出力overloadを使う |
| trajectoryの固定位置head | `capture_head_outputs()`（V:522） | Generalize。生成segmentだけを選び、行mappingを適用 |
| trajectoryのLCM更新 | `step_sampler()`、`models/common/sampler`、`steps::linear()` | Reuse。生成状態だけを更新する既存契約を維持 |
| `Fp16Decoder` / `audio_vae::Decoder`直接呼出 | `Codecs::decode()` | Adapter。Decoder ownerを精度別に所有できるようにして共有出力処理へ戻す |

### Pipelineをそのまま使えない理由

`H3Pipeline`は具体的な`model::Model`を所有し、`run_dit()`は`model::prepare()`、`model::render()`へ進む（V:pipeline.cpp:884,903）。`Model::Buffers`のDiT隠れ状態、attention出力、文章refiner出力はBF16である（V:dit.h:162）。`Codecs::Impl`も具体的な`text_encoder::Encoder`、Video VAE、Audio VAEを所有する（V:codecs.cpp:150）。現行FP32 EncoderやFP16 Decoderを代入する差し替え口はない。

既存の`engine::Encoders` callbackは有用な接続点である。`pipeline/encode.cpp::make_encoders()`（V:183）はprompt/sheets/guides/sound/keyframesをまとめる。ただしcallbackが`model::Model&`のarena・VRAM確保を捕捉するため、演算だけを置換する前に、stageのメモリ所有境界も明示する必要がある。

## 3. Ref2VAの入力から出力まで

以下は通常の参照画像・参照動画・参照音声を含む本家経路。初期対応は画像1枚に絞る。

| 段階 | 実装とデータの意味 | Voltaで必要な作業 |
| --- | --- | --- |
| 1. 入力検査・形状 | CLI/C API→`geometry()`、`input_sheets/guides/audios()`。入力を画像・動画・音声へ整理し、出力と参照のサイズを決定 | Reuse。Vの`checked()`とrender入口の参照拒否は、対応範囲だけ段階的に解除 |
| 2. 文章と画像の解釈 | `Codecs::encode_prompt()`→`prompt_format`→Qwen3-VL。画像を小領域に分け、文章と同じモデルに渡す | 入力組立・tokenizer・位置情報をReuse。Vision/LM演算経路とFP32出力をGeneralize |
| 3. 映像/音声の圧縮 | `encode_sheets/guides/sound()`→Video/Audio VAE Encoder | 画像にはVideo VAE Encoderを1フレームとして使う。SM70 Conv3Dを追加。画像のみならAudio Encoderは不要 |
| 4. 参照latent | `Sheet/Guide/Sound`のFP32配列。圧縮後の参照内容を保持 | 型を再利用し、生成領域の状態と所有を分離 |
| 5. Sequence packing | `pack.cpp::build_sequence()`（V:395）、`pack()`（V:764）。文章、conditioning、参照、生成音声・動画をsegmentとして構築 | Reuse。`cond_video/cond_audio`への参照投影入力の格納を維持 |
| 6. 行の再配置 | `layout::regroup()`（V:layout.cpp:82）。意味上の並びを計算上の並びに変換 | `engine_row`はsequence行→計算行。既存text/audio/video固定offsetを使わない |
| 7. 位置情報 | packで三軸positionを構築、regroupで計算行に並べ、DiTでRoPEを生成 | Reuse。画像/文章/音声ごとの意味を保持し、計算行の順序と一致させる |
| 8. 時刻・modulation | `assign_modulation()`。生成物と参照に異なる進捗時刻を与え、行ごとの処理を決定 | Reuse。参照で時刻の種類が増える。時刻2個・modulation 6組の固定確保を廃止 |
| 9. DiT入力投影 | `embed_layout_inputs()`がsegmentに応じた配列を投影して隠れ状態へ格納 | FP32出力に拡張。既存`embed::project`にはFP32出力overloadがある |
| 10. 情報の混合 | `run_block()`→NN→attention。文章・参照・生成領域の情報を混ぜる | 初期は既存FP32 Dense部品を使用。全行を含む未間引き参照の新規Oracleが必要 |
| 11. 出力head | `capture_head_outputs()`が生成動画・音声segmentを選び、予測値へ変換 | 参照行を出力対象に含めず、`engine_row`と時刻別headを適用 |
| 12. 状態更新 | `dit_sampler.cpp::render/step_sampler` | 更新する配列は生成動画・音声。固定参照latentは更新しない |
| 13. 復号・出力 | `Codecs::decode()`→Video/Audio Decoder→共有media処理 | 既存FP16映像/FP32音声Decoderを接続。Native MP4出力、cancel/retry所有権を維持 |

参照を固定するとは、元の参照latentをsamplingで変更しないという意味である。各DiT block内の参照の隠れ状態まで固定する設計は、本家と異なる。マスクは生成領域を部分編集する制約であり、独立した参照画像を固定するためだけに追加する必要はない。

### `TrajectoryInput`と`Request`の差

`V:trajectory.h:38`の入力は生成video/audio、文章、sigmas、times、noise、positions、row_modのspanのみ。参照latent、Layout、engine_row、編集mask、可変時刻群、head mappingを保持しない。`trajectory.cpp:223,228,242`は時刻2個とtext/audio/videoの並びを検査し、`:460,514`は同じ固定offsetを使う。

`model::Request`の実体は`dit.h:42`にあり、`request.h`はそのread/write宣言である。既に参照、Layout、mask、noise、scheduleを所有するので、共有PipelineとFP32実行の意味上の境界に適する。ただし次の修正が必要である。

- `Request.text`と`Prompt.states`はBF16。VのDensePipelineは共有packにBF16化した文章を渡し、実計算には別のFP32文章配列を渡す（pipeline_dense.cpp:191–237）。Requestだけへ切り替えると精度を失う。
- 所有する文章表現をBF16/FP32のどちらか一つにする加算的拡張が必要。行数検査、pack、cache、request保存、negative promptも整合させる。寿命不明なspanを付け足さない。
- `assign_modulation()`の時刻群・row_mod・head mappingを使い、確保量を測定する。参照画像の設定時刻が加わる場合、生成動画/音声の2種類では不足する。
- UのRequestには`dial_shift`も追加されている。未対応fieldは意味を捨てず、機能判定で明示拒否する。

## 4. FP32と共有NNの実態

| 部品 | 本家B/U | 現行V | 再利用の判断 |
| --- | --- | --- | --- |
| `nn::Tensor<T>` | 型は既にgeneric（tensor.h:20） | 同じ型を利用 | Reuse。新たなTensor階層は不要 |
| `CodedTensor`、LinearCall、Linear | BF16入出力と量子化/LoRA/hookに結合（nn/linear.cpp:14） | `nn/f32/Linear`がfloat入出力 | Generalize。ただし変換adapterを各層へ挟まない |
| MLP | BF16、複数activation・融合・hook（nn/mlp.cpp:28） | FP32 SwiGLU/AdaNorm/Gateの小実装 | Retainして必要な機能だけ順次共有。fusion同等性能は未検証 |
| Norm | LayerNormはfloat/BF16の実体化が一部既存（norm_layer.cpp:23） | f32 RMS/AdaNorm等 | 既存overloadを優先。共有float RMSNormは不足 |
| DiT状態 | latent更新はfloat、blockの隠れ状態はBF16 | 隠れ状態・block間状態もfloat | 型・確保・headまで一貫してGeneralize |
| Qwen LM/Vision | **両方の残差状態は既にfloat**。中間演算・attention・出力等にBF16/INT8 | W8A16、FP32状態/出力、限定された文章のみ | 残差型だけの置換では足りない。演算・出力・cache契約を個別確認 |
| 映像VAE | Encoderはhalf状態→float latent | Decoderはhalf状態、GEMM集計float | コンポーネント別の既存精度を維持。「全activationがfloat」とは記載しない |
| 音声VAE | floatが既定 | float Decoderを共有 | Reuse候補。画像のみの初期Ref2VAではEncoderは後回し |

`nn/f32/linear.cpp:12`はINT8/BF16 storage以外と、rank/group/Hadamard/smooth/低ランク補正等を拒否する。`a16.cu`は動的な大きさ調整を伴うFP16演算・FP32集計を提供し、NaN/Inf・range lossの状態を返す。これを維持して共有制御へ接続する。BF16がFP32相当の指数範囲を持つことは、FP32状態の丸め誤差をなくす根拠にならない。FP16演算中のoverflow/underflowは別途制御が必要である。

また、共有`patchify/pack_audio/denoise/denoise_audio`の既定は丸めありだが、trajectoryは明示的に`false`を渡す（V:trajectory.cpp:460,522,533）。関数名を共有するだけでこの違いを消してはならない。

## 5. Encoderの再利用とGPU依存

### Video VAE Encoder

`video_vae_encode.cpp`の`make_encode_plan`（V:93）、`carve_act`（113）、`prepare_device_weights`（342）、`forward_batch`（373）、`encode_impl`（437）を再利用候補とする。画像では時間方向の最後の重みだけを使う処理（356）、padding・tile stitching・channelごとの正規化（230–256）も維持する。出力latentはfloatである。

| 演算interface | B/V | U | SM70での判断 |
| --- | --- | --- | --- |
| `conv::stats()` | 入力の正規化統計 | 各正規化前に統計を計算 | generic GPU算術を再利用候補。コンパイル・精度確認は未実施 |
| `conv::prepare()` | 正規化・配置を用意 | 継続使用 | 再利用候補。NDHWC等の配置契約を保持 |
| `conv::convolve()` | half Conv3D、追加統計出力あり | 追加統計引数を削除 | SM70 leaf新設。padding/bias/residual/half出力とFP32集計を一致させる |
| `conv::finalize_moments()` | 生成統計を確定 | **削除済み**（`f8aa354`） | B基準なら対応を検討。U基準なら実装しない |

BのConv3DはSm80 CUTLASS依存。Uの[PR #235](https://github.com/sfumato-ai/tela/pull/235)ではSm75経路が加わったが、Voltaの命令セットではない。`U:kernels/conv/convolve.cu:60`のSm75/Sm80選択へSM70を混ぜない。SM70用half Conv3D leafを追加できればEncoderの構造全体を残せる、という条件付き結論である。コンパイル成立・全層精度・画像1枚のメモリ適合は未実証。INT8 Convやhalf集計の高速化は初期必須にしない。

### Qwen3-VL VisionとLM

`qwen3vl.cpp:194–311`はVisionのpatch投影、位置情報、Transformer、mergerを実装する。主状態はfloatだが、`tf32_linear_into()`、BF16 QKV/attention、BF16 merger出力に依存する。V100にTF32はないため、既存のW16A16動的調整経路または検証用FP32演算へ接続し、数値差を測る。

VisionのD72 attentionは1headが72成分の演算で、既存compat部品に利用余地がある。ただしVisionのsegment分離、36組の位置回転、Q/KのRMS正規化を行わない規則を守る。文章Encoder用の設定をそのままコピーしない。

共有`run_pass()`（V:qwen3vl.cpp:1247）はVisionを先に実行し、重みを切り替えてLMを実行する。`run_lm_layers()`（1108）はfloat残差状態とdeepstack特徴のscatterを持つ（1154）。画像のmerger出力だけでなく、途中層用の画像特徴を所定の文章行へ注入する。VisionとLMの重みを同時常駐させる必要はない。

Vの`Fp32Encoder::encode()`は`tokens.vision`を拒否する（f32.cpp:170）。全LM重み常駐の現行契約も共有側のstreamingとは異なる。入力組立、vision token配置、Multimodal RoPE、deepstack schedule、重み切替を共有し、LMの1層実行を検証済みW8A16へ接続する設計が妥当。BF16 prefix KV/Prompt出力をそのまま採用すると、FP32出力維持にはならない。

### Audio VAE Encoder

`audio_vae.cpp:153–212`はfloat Conv1D/LayerNorm/attention/linearを使用する。既存FP32実装を優先して再利用する。画像1枚＋新規音声生成では入力音声をencodeしないため初期目標には不要。ただし音声Decoderは必要で、現行共有FP32経路を保護する。音声参照の追加時には全経路のSM70コンパイルと精度を別途確認する。

## 6. ファイル単位の分類と影響

分類は初期Ref2VAへの移行で必要な扱いを示し、直ちに削除可能という意味ではない。`origin`はB→V/B→Uのどちらが変更したか、`classification`は設計上の扱いで、出自から分類を決めない。`future_role`はW4A16/Spark等の後続対応を別記する。全218変更ファイルはTSVで一行ずつ分類し、下表のreasonを付与した。同じreasonの依存・規模・リスク評価を各行へ適用する。削除されたファイルのRetainはfork側の削除方針を維持する意味。未変更の主要共有処理は次表に補う。

規模Sは局所的な設定/型/接続、Mは複数関数・所有関係の改修、Lは数値経路と全モデル検証を含む。工数の時間換算ではない。

| reason / 主対象 | 分類 | 理由・依存と規模 | 数値・性能 / rebaseへの影響 |
| --- | --- | --- | --- |
| P0: registry_dense、pipeline_dense、trajectory | Replace | 共有Pipeline/Request/意味処理へ段階置換。型・Codecs・loader接続に依存、L | 数値と所有権回帰が大。上位の恒久forkをなくす利益が大きい |
| K0: dense Block、compat attention/A16、f32 kernel | Backend | 検証済みFP32演算として保持。共有意味処理と別責務、M | 初期性能を保護。新しい参照形状は未検証。upstream leafとの接触が小さい |
| N0: nn/f32 | Retain | 数値契約を保持し、実利用のあるoverloadだけ共有NNへ移す、M | 融合不足・準備変換コストあり。最初から全NNをtemplate化しない |
| G0: gpu/capability、profile | Generalize | ビルド能力・保存形式・状態精度・実行経路を集中選択、M | 誤dispatchを防ぐ。共有Factsの新fieldは追従必要 |
| B0: CMake/Volta*.cmake | Generalize | 標準ターゲットを1回定義、leaf集合を選択、M | 実行値への直接影響は小。コンパイル不能を全体共有と混同しない |
| Q0: qwen3vl/f32 | Generalize | 共有run_pass/LM sequencingへ演算を接続、L | BF16境界・deepstack・Vision精度が難所。二重Encoderの拡張を抑える |
| C0: Codecs/stages/prompt組立/tokenizer | Generalize | 既存ownerに精度別演算と文章表現を追加、M〜L | cache形式・寿命が重要。pipeline側へ別loaderを増やさない |
| D0: dit.h/dit.cpp/dit_embed | Generalize | Request/Buffersの状態型、共有modulation、segment投影とhead、丸め方針を保持、M〜L | 型・row mappingで品質回帰。変更を型と意味処理の所有箇所へ局所化 |
| V0: video_vae_fp16/plan/blend | Retain | 動作済みDecoderをCodecsへ接続後に構造共有を評価、M | half VAEは既存契約。Ref2VAのための全面Decoder改修を避ける |
| A0: checkpoint/audio VAE/patch等 | Adapter | 既存検査・shape・変換処理を共通ownerから利用、S〜M | 重み型・bias補正を落とさない。小さな独立変更にする |
| S0: core Arena/Ring/Slots、NN bounds、options、plan/options、engine facade等 | Generalize | 既存共通helperの抽出成果を維持、S〜M | hostの確保/RAII/option意味を保護。抽出先と本家の追記を統合 |
| T0: tests、診断apps、racecheck | Retain | 既存FP64 Oracle、full-model fixture、cancel/retryを保存、S〜L | 既存許容誤差を維持。診断appを製品Pipelineにしない |
| F0: fork README/CI/SM70 docs | Retain | 独立forkの説明とSM70 CI、S | 演算に影響なし。fork固有commitで分離 |
| L0: notice | Retain | BUSL-1.1および第三者ライセンスを維持、S | 削除しない。配布ターゲット統合時にも同じlicense installを維持 |
| CV0: conv.h/convolve.cu | Generalize | 共有Conv interfaceにSM70 leafを接続、M〜L | 配置・数値・scratch・ISAを検証。最新統計APIへ固定 |
| LN0: linear.h/linear.cpp | Generalize | 共有Linearの型付きA16境界を拡張、M | BF16既存経路を保護。W4A16本体は後続 |
| NN0: 共有nn/mlp.cpp | Generalize | 必要な状態型overloadを段階追加、M | 最初はf32部品を維持。全融合の一括移植を約束しない |
| T1: 共有test | Generalize | 型・cache・graph・Conv等の一般化された失敗クラスを追加、M | 既存許容誤差を緩和せず、SM70 target登録も検査 |
| LR0: 共有LoRA policy/loader/branch | Retain | 既存責務を保持。checkpoint要件で初期必須へ昇格、S〜L | 現時点でf32実行可能とはしない。追加演算をpolicyから分離 |
| M0: SM75/modern専用leaf/header | Defer | 初期SM70 source closureでは使用しない、S | 他GPU向けには保持。SM75命令をVoltaへ流用しない |
| W0: INT4/W4A8 kernel | Defer | W4A16実装は後続。保存metadata/loader契約は維持、L | 新typed pathとVolta演算が必要。未来の役割は別列 |
| SP0: Spark/plan typed境界 | Defer | 初期Denseでは不使用。将来は同じPlanへ接続、L | FP32型拡張とSM70 routed演算が必要。未来の役割は別列 |
| U0: 無改変再利用できる本家更新 | Reuse | CLI/facade/geometry/config/観測・検査tool等の既存責務を使用、S | SM70固有処理をこれらへ増やさない。非対応optionは集中検査で拒否 |
| X0: Uのみの他モデル/保守文書等 | Defer | Ref2VA初期実装の対象外 | 後日取り込む権利を残す。大規模な無関係編集を混ぜない |

| 未変更だが重要な対象 | 分類 | 理由・追加対応 |
| --- | --- | --- |
| geometry/layout | Reuse | B/V同一。Uではgeometryのprompt-onlyの意味も取り込む |
| packの算法 / pack.cppの型境界 | Reuse / Generalize | B/V同一のpacking算法を維持し、FP32文章の代入・行数検査を拡張。Uのprompt-only処理も保持 |
| Request、cache、request serialization | Generalize | 所有FP32文章表現・version/identity/サイズ検査。単純span追加では不可 |
| sampler/noise/schedule | Reuse | 同じschedule/noise、生成領域だけの更新を共有 |
| model load / residency / Arena / Scratch | Adapter/Generalize | low-level資源は共有済み。Modelとtrajectoryに重複する配置・予算を順次統合 |
| LoRA管理 | Reuse/Generalize | parser/policy/loaderを再利用。f32実行・bias/branchは未対応。必要checkpointで必須化 |
| video_vae_encode / conv | Reuse + Backend | 構造を残しSM70 Conv leaf追加。B/U API差を固定してから着手 |
| Qwen token/multimodal構築 | Reuse | token配置・RoPE・deepstack scheduleを再実装しない |
| plan/Spark | Reuse + Generalize、実装Defer | host planは再利用。BF16型境界とVolta routed演算は別の将来開発 |
| INT4 loader / Weight metadata | Reuse、W4A16実装Defer | 保存形式の意味を維持。新A16経路は別途必要 |

## 7. 今回確認できたこと・できなかったこと

ソース・Git履歴・blob同一性・差分集計・一時worktreeでのrebase初回停止を確認した。`style_scan.py . --include-tests --strict`は終了0だが、変更なしのソースを省略する増分走査で、既存重複も報告された。`perf_lint.py --strict`は0違反だった。新しいソースの品質証明や全体監査合格には読み替えない。

GPU実行、build、モデル取得、checkpoint実体/私的生成物/ComfyUI履歴/認証情報の閲覧、pushは行っていない。したがってSM70 Conv3DやVisionの実行成立、Ref2VA画質・音質、追加メモリ・速度、LoRA要否のcheckpoint実体確認は未検証。過去の実測とテスト定義の出典、今後の受入条件は[implementation-plan.md](implementation-plan.md)に記す。
