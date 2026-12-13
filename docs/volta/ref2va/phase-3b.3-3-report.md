# Phase 3B.3-3 — 固定Requestによる参照付きFP32 DiT

2026-12-13 JST。Phase 3B.3-2の承認と、本Phaseのソース変更・sweet V100検証・commit/pushの依頼に基づく。

共有Requestの参照画像conditioning、非identity行配置、Vision tag、可変timestepを、既存FP32 Dense DiTへ接続した。Embedding、生成Headの行選択、Sampler更新、Linear descriptorはmodern/Voltaで同じH3実装を使う。新しいRef2VA PipelineやDiTは作っていない。

normal policyの固定Request実行とNative復号は短尺・全尺で成立した。全尺の2回のMP4、全141フレームのRGB、decoded PCMはbit-exactだった。一方、strict policyの実モデル検査はrefinerで停止した。保存済みT2VA文章状態と旧backendでも再現するが、未達gateとして残す。Native Vision/Video Encoder、通常のraw画像入力、共有Model全体への移行は後続である。

## 1. 起点と実装範囲

開始commit: `d8f6a881d3737e7121e4ec2030d1df9315ce708f`。前Phase実装終端: `2ea9a9153b7849f5d9bf6f87fed842fe4bd18fd5`。対象branch: `feature/volta-ref2va`、repository: `maestro-mu/tela-volta`。

共有IO/Sampler/descriptorの抽出commitは`33287a0`。実測に用いたRef2VA接続・試験は`007e7ed`。実装・試験の終端は`3fc3ed9`で、最後の変更はtestのbyte比較強化だけである。測定用binaryと最終test binaryは別のhashで記録し、報告・証拠のcommitを実測source commitと混同しない。

- `dit_io.cpp::embed_layout_inputs<State>()`: 元の共有Segment走査を抽出。`cond_video`はpack済みrowとして読み、出力先だけ`engine_row`で選ぶ。再patchifyや独自packingを加えていない。
- `dit_io.cpp::project_output<State>()`: `layout::output_segment()`による生成Video/Audio行と、head timestepの選択を共有。返されたbegin/endを二重にmappingしない。
- `dit_step.cpp::step_sampler()`: 本家のnoise stagingと更新本体を移動。LCM係数・noise・scheduleの式を追加定義していない。dense側のflattenしたnoise副配列を削除。
- `dit_linears.cpp::linears_for()`: 同じLinear descriptor本体を抽出し、denseのBlock寸法・stemsへ接続。condition・IO/headは`model::Weights`へbindする。
- `trajectory.cpp::check_request()/run_trajectory()`: 共有Layoutの総行数、参照buffer、最大固有時刻数、共有Modulationを使う。対応範囲の検査を入口へ集約。参照を含む全hiddenが各Blockで更新され、Samplerの対象は生成latentだけ。

FP32は非丸めpatch/audio packingとraw sigmaによるcarry、BF16は既存丸めと`max(sigma,1e-6)`を維持する。状態型からこの既存契約を決定する。FP32→BF16への中間状態変換は追加していない。旧BF16 RequestはPipeline入口で所有FP32状態へ明示展開してからadmissionを行う。

初期対応は、画像参照最大1枚、非疎segment、FP32、Dense/W8A16、LCM、CFG1、生成Audio、LoRAなし。音声/動画参照、mask、特殊sampler、CFG2等は拒否する。参照付きGraphは未認定として入口で拒否し、既存T2VA Graphと区別する。

## 2. 固定fixtureとreference精度

専用の手続き生成画像（赤いmug、320×192）と6-section promptを使用した。画像生成元はsweet repositoryの追跡済み`create-h3-test-input.py`であり、私的な入力・出力・履歴・workflowは利用していない。

既存ComfyUIのVideo VAEとQwen3-VLを専用processから直接呼び、Reference LatentとVision付き文章状態を取得した。既存サービスへ生成要求・`/free`・設定変更は送っていない。新規モデル取得もない。

| 境界 | 生成元・精度 |
| --- | --- |
| 文章状態 | ComfyUI Qwen3-VL INT8 convrot、FP32入力embedding/residual、`mixed_precision_ops(full_precision_mm=True)`。返却F32 `[180,5120]` |
| Vision tag | 同じEncoderの62行。全180行のtagを保持 |
| Reference Video Latent | 既存Video VAE FP16 Encoderの正規化済みF32 `[1,24,1,12,20]` |
| packed conditioning | 共有`engine::pack()`。参照60行、augmentationとnoiseも既存packで生成 |
| 初期生成状態/noise/schedule | seed703033、LCM8、shift12/3、CFG1、LoRAなし、保存済み8-step scheduleを再利用 |

文章921,600要素中921,542要素はBF16に丸めると変わる。BF16を広げただけのfixtureではない。ただし、これは既存ComfyUI referenceの出力であり、未実装のNative FP32 Vision Encoderの証明とはしない。

短尺320×192・22 framesと全尺640×1152・141 framesを先に固定した。短尺の成功を全尺・production shapeの代用にしない。全尺はtext180、reference60、generated video30,240、generated audio470、total30,950 rowsである。共有`assign_modulation()`による固有timestep数はstep0が2、step1〜7が3で、Arenaは最大3へ計画した。

生成手順・保存先・revision・file/payload hashは[evidence](evidence/phase-3b.3-3/README.md)とfixture manifestへ記録する。大型モデル・latent・動画・音声はGitへ追加しない。

判定の機械可読indexは[verification.json](evidence/phase-3b.3-3/verification.json)、実測source/binaryの識別は[measurement-provenance.json](evidence/phase-3b.3-3/measurement-provenance.json)、性能の原数値は[performance.json](evidence/phase-3b.3-3/performance.json)を参照する。

## 3. Oracle・受入gate

新規L0は実productionの共有IOを呼び、T2VA相当/参照付きLayout、非identity mapping、非zero text offset、Vision tag、複数時刻、FP16上限付近と小さい値を含む入力を検査する。投影は独立FP64積和に対してFP32 forward-error boundを使い、Headは既存の`absolute*3e-6+1e-6`を維持する。微小sigmaのaudio packingはFP32積へbit-exact照合する。

既存Block Oracleへ共有Modulationと参照行を加え、参照の変更による生成行の変化、参照hiddenの更新、eager/graph、strict/diagnostic statusを検査する。参照bufferの不変性とは別の検査である。既存閾値は変更しない。

CPUの参照admissionはshape、NaN/Inf、augmentation、不正mapping、参照kind/数/疎形式、noiseのmodality境界等を拒否する。変更前のproduction libraryに新CPU testを接続すると参照fixtureで失敗した。行mappingとtiny-sigma carryを壊したproduction IOでも新L0がそれぞれ失敗した。

| 検査 | 結果・範囲 |
| --- | --- |
| SM70 Release | CLI/shared library、変更対象・既存CPU/L0 targetをCUDA12.9/GCC14でbuild。実測CMakeは`TELA_WARNINGS_AS_ERRORS=OFF` |
| CPU | 11/11 PASS、skipなし |
| ASan/UBSan/LSan | 新CPU admissionとproduction trajectory/layout/timestepをinstrument、PASS |
| modern source | Debugの共通変更5 cppをcompile、5/5 PASS。modern full link/実機・Windowsは未実施 |
| 変更Volta host source | 実compile flagsに`-Werror -fsyntax-only`を追加し、9/9 PASS。実測binaryを置換しない |
| style / perf / diff | strict rule違反0、perf違反0、whitespace error0。既存informational clone/duplicateはlogへ保持 |
| spill | SM70 200項目、hot0、既存cold allowlist1。読取不能をPASSにしない |
| L0 | 7/7 PASS、skipなし。既存6 suiteと新規Ref2VA IO |
| focused sanitizer | 参照IO/Blockのmemcheck・initcheck・racecheck・synccheck、error/hazard0 |
| C API Request互換 | BF16/FP32の実cancel/retry PASS。memcheckもerror0、leak0 bytes/0 allocations |
| 参照Request lifecycle | cancel/retry、Graph拒否、VRAM/pin解放、再実行一致、PASS。memcheckもerror/leak0 |
| trace path memcheck | 新Event計測・参照保存を含む実モデル1-step、error/leak0 |
| 失敗検出の実証 | 変更前production library、mapping破壊、tiny-sigma carry破壊で新試験が期待どおりFAIL |

最初の新Block試験はGPU完了前に結果を読み、memcheck実行中に数値比較が失敗した。`Block::finish()`を入れて再検証した。既存のOracle閾値や当初のmodulation gate値は維持した。初期FAILと修正後PASSのlogを両方残す。

## 4. 固定Requestの実モデル結果

短尺は1-step、8-step、通常/diagnostic、参照Latentだけを0へ変える比較、Native Video/Audio復号を実行した。通常とdiagnosticの最終Latent、trace計測追加前後のLatentとMP4はbit-exactだった。通常CLIの固定Request出力も直接APIのVideo Latent payloadへ一致した（CLIはbatch次元を省く既存形式）。

元のpacked conditioningはCPU所有値だけでなく、実行後のdevice bufferを保存してhashへ照合する。shortの`cond_video` payload SHA256は`7cd4fcb5b3d2adeaf041d0d48dd06c00f344acb2f0d6af294e99ae3ab7598ba7`。1/8-step後も一致した。参照を含むhidden全行はBlockで更新され、元のconditioningはSamplerの対象外である。

参照Latentだけを0へ変える1-step比較では、Video予測40,320要素すべて、Audio予測2,368要素すべてが変化した。denoised predictionの相対L2差はVideo約0.299、Audio約0.0654、両方finiteだった。これはconditioningを無視していないことの検査であり、人物同一性やRef2VAの意味的品質を単独で証明する値ではない。

全尺1-stepは30,950行で成功した。50 BlockのCUDA Event区間は約51.015秒、step wallは約51.030秒、normal fatal statusは全channel0だった。scratchは7,564,058,112 bytes、Arenaは732,975,884 bytes、重みArenaは20,207,000,320 bytes。初期weight payload転送は20,206,999,648 bytesで、50/50常駐のため各stepのweight streamingは0だった。全尺8-stepとNative復号を2回実施し、両方成功した。

全尺反復の25保存fileはすべて同じbytesで、保存tensorはすべてfiniteだった。1-stepと8-stepのstep0 prediction/latent、Embedding・Refiner、Head/Block/scalesのstep0 sampleも一致した。実行後のdevice参照bufferは入力のhashへ一致し、8件の固定fixture fileもmanifestから変化していない。最終testをbyte比較へ強化した後の短尺one/eightの全保存fileとcancel/retryも一致した。これらは再現性と接続の検査であり、未取得の外部Ref2VA full-model goldenを代替しない。

| 比較境界 | Referenceと実証範囲 |
| --- | --- |
| 入力Embedding / Head | syntheticの独立FP64/FP32 Oracle。実モデルは保存traceの反復比較 |
| Position / RoPE / Modulation | 共有Layout/timestepのCPU試験と既存GPU Block Oracle。全尺Ref2VAの外部golden比較は未実施 |
| Attention / Block | 参照を含む既存Block Oracle、参照hidden更新と生成行への影響。実モデルtraceはBlock 0/24/49の17行sampleとscalesを保存 |
| 各step予測 / Latent | 全尺8-stepを保存し同条件反復、1-stepとのstep0比較。異なる実装の全尺Ref2VA goldenではない |
| 最終映像 / 音声 | 既存Native Decoderの出力と実MP4。2回の全141 RGB frame、decoded PCM、MP4 bytesが一致 |

### strict policyの未達

実モデルのstrictはrefinerで停止する。ComfyUI由来の固定文章ではlinear9/attention124/epilogue2、保存済みNative T2VA文章でもlinear11/attention124/epilogue2だった。旧backendへ同じ文章状態を渡す参照なしの分離probeでも停止した。新しい参照row mappingを実行する前に再現する問題である。

diagnosticではrefinerと全8-stepの出力はfiniteで、fatal channelは0、warningは82だった。これはA16 `range_loss=2`、Attention `conversion_loss=16`と`precision_loss=64`のORである。strictが拒否すると後段へpoisonが伝わり、nonfinite/overflow等のfatalも立つ。normalのwarning0はこの追加精度検査の合格を意味しない。

今回、既存のconversion/error-budget閾値やkernelは変更していない。normal policyでの生成成功とstrict gateの未達を分け、無条件のPhase完了とはしない。次の数値作業では、Refinerのどの演算・行・headで予算を超えるかを特定し、独立FP64/FP32 referenceに対する実誤差と、保守的な予算検査を分けて調査する。

## 5. 性能・memory

全尺Ref2VAと通常T2VA CLIを`profile_mem.py --repeat 2`で計測した。各run前に4モデルをfull-file hash/prewarmし、全pageのresidencyを`fincore`で検査した。prewarm時間はtarget process wallの外側。GPU clock/power・サービス・driver・CUDAは変更していない。

Ref2VAのprocess wallは449.8042 / 449.9380秒、peak process VRAMは27,508 MiB、peak RSSは19,893.66 / 19,893.56 MiBだった。swap、VRAM leak、孤児process、OOM、major faultは0。2回目のwriteは211.16 MiBで、保存を指定した各step予測・Latent等を含む。1回目は417.01 MiBである。通常CLIのwrite量と同じ条件ではない。profilerの`cold`は初回processのlabelで、file cacheは両runともprewarmしている。

通常T2VAの同条件比較は以下のとおり。秒・MiBで表す。今回もswap、VRAM leak、孤児process、OOM、major faultは0で、writeは両runとも4.72 MiBだった。

| 項目 | Phase 3B.3-2 Run 1 / 2 | 今回 Run 1 / 2 |
| --- | ---: | ---: |
| process wall（秒） | 449.1026 / 449.1359 | 448.9132 / 449.1740 |
| DiT sample（秒） | 412.496223 / 412.432943 | 412.123754 / 412.572955 |
| Encode（秒） | 2.667218 / 2.668714 | 2.619104 / 2.643506 |
| Decode（秒） | 31.857429 / 31.927307 | 32.099933 / 31.861902 |
| process peak VRAM（MiB） | 27,454 / 27,454 | 27,454 / 27,454 |
| peak RSS（MiB） | 19,986.84 / 19,987.59 | 19,913.47 / 19,915.00 |

既存の451.2675秒の保存基準も維持する。観測した2runの範囲で性能・memoryの退行は認めない。履歴と今回の少数sampleから統計的な高速化は主張しない。

Ref2VAの全時間は、固定packed RequestからDiT processと既存Native復号processを順に実行するwrapperを測る。Encoder fixture生成時間は含めない。T2VAの通常CLIは文章Encoderを含むため、全時間の差を参照tokenだけの費用としない。T2VAの30,801行との差149行は、文章89行と画像参照60行である。

Attention/QKV・out/MLPは既存Trace境界のEvent区間である。Attentionにはstatus集計、outには残差Gate、MLPには正規化・A16準備・残差更新を含み、pure GEMM時間とは呼ばない。追加Eventsはtrace指定時にcold pathで確保し、既存のstep完了後に読む。通常pathへ新しい同期・allocationを追加していない。

全尺Ref2VAの8-step平均は以下のとおり（ms/step）。Sampler区間は初回が187.314 / 191.111 ms、step1〜6は約1.08 ms、最終stepは約0.062 msであり、平均だけで一定の費用とは扱わない。

| 計測項目 | Run 1 | Run 2 |
| --- | ---: | ---: |
| Embedding | 4.176 | 4.221 |
| 50 Blocks全体 | 51,405.475 | 51,423.775 |
| Attention | 31,644.175 | 31,652.150 |
| QKV / out | 7,367.148 | 7,372.417 |
| MLP | 12,125.638 | 12,130.650 |
| Head | 9.318 | 9.327 |
| Sampler | 24.234 | 24.709 |
| step wall（host wall） | 51,442.975 | 51,461.725 |

各stepの原数値と16stepすべてのnormal statusは`performance.json`に保存する。weight転送量はDiT重みpayloadだけで、入力・Modulation・Sampler noiseのuploadを含めない。

## 6. T2VA回帰・視覚確認

保存済みの同条件baselineを再生成せず、最終Video/Audio Latent、2runの全141枚のRGB24、decoded PCM、MP4を比較し、すべてbit-exactだった。Video Latent payloadは`27b3c806bba93feaf399063962ec830cdbb7b5b83aacce945cbc6c368f68b77f`、Audioは`65c6ae9d26405e5a47a5e7727cec06dace74f3fa6f2eeef953fd84e0dd2c5404`。MP4は両runとも`616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`だった。照合には前Phaseの保存Latent・媒体hashを使い、今回の文書commitでbaselineを再測定していない。

短尺Ref2VAは5-frame strip（0/5/10/16/21）とframe10の等倍160×160 crop、全尺は0/35/70/105/140のstripとframe70の等倍320×320 cropを表示確認した。赤いmugと背景を保持し、湯気が変化している。これは本人による全尺の映像再生・音声視聴承認ではない。

T2VAも同じ全尺5-frame位置と等倍cropを表示し、青いtoy boatの移動を確認した。baseline/candidateのPNG bytesも一致した。MP4からdecodeしたPCMは全sample finiteである。Ref2VAのpeak/RMSは約0.291/0.00850、T2VAは約0.00603/0.00110で、Native Decoderがcodec投入前に記録するPCM hashとは境界を区別する。本人の映像再生・音声視聴承認は両方とも未実施である。


## 7. 共有化と残る移行

共有`model::load()`はcondition/refinerをBF16へ変換する。一方、既存denseは保存INT8をW8A16で実行するため、そのまま置換すると純粋な共有化ではなく数値変更になる。今回はdescriptor、`model::Block`、`Weights`のIO/head/condition、既存checkpoint/ConvRot/AdaLN補正を再利用し、所有全体の置換を分離した。

残る`trajectory::Upload/BlockData`、Arena/residency、refinerと50 Blockの外側制御、render loopは既存実装を保持する。`Weights::blocks/refiner`、`Model/Buffers`の型付き所有、保存形式を保つloader policyを順に接続することが削除条件である。Samplerの数式/staging、IO・modulation・descriptorは共有ownerへ移っており、これらを再びVolta側へコピーする必要はない。

本家側の変更はH3の純粋host/IO抽出とcaller/CMake配線に局所化した。共通上位ファイルの競合点は残るが、モデル層構造・入力算法・SamplerをVolta向けに複製していない。modern/Windows未実施gateは合格扱いしない。実際のupstream rebaseは行わない。

## 8. 保留・引き継ぎ

通常CLI/C APIによるraw参照画像のNative Ref2VA、Native Vision/Video Encoder、共有Pipeline/registryの最終統合は後続である。今回の固定Request生成は人物同一性やRef2VA全体の品質認定ではない。映像・音声の本人視聴承認も別gateとする。

数値面では実モデルstrictのほか、過去のBlock49 custom raw row/LSEのFAILを今回解決したとはしない。official golden/full-model CFG Graph、modern full link/実機、Windows実機、無関係な全SM70 engine suiteも未実施として機械可読indexへ継続記録した。focused sanitizerの成功をfull pipeline racecheckの成功とは扱わない。

Phase3B.3-4は本成果物の依頼者レビュー・承認後に開始する。Ref2VAプロジェクト全体の完了にはPhase3B.3-7と3B.3-8の両方を要する。
