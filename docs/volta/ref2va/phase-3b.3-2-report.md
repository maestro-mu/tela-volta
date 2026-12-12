# Phase 3B.3-2 — 共有Request・文章状態・host意味処理

依頼日: 2026-12-13 JST。Phase 3B.3-1の承認と、本Phaseの実装・sweet実機検証・commit/pushの依頼に基づく。

共有Request/PromptがFP32またはBF16の文章状態を直接所有するようにし、Volta T2VAをFP32 viewへ接続した。pack用BF16配列と実演算用FP32 sidecarの併用を解消した。LayoutとModulation、Request保存、Prompt cacheも同じ型・意味処理を利用する。

CPU・V100実機・全尺T2VAの検証を通過し、本Phaseの完了候補とする。通常CLIの2回とも、保存済み基準のMP4・RGB全141フレーム・decoded PCMがbit-exactで一致した。性能・memoryにも今回の測定で退行は認められなかった。Ref2VAのGPU演算、Vision/Video Encoder、共有Pipeline全体への移行は後続Phaseである。

## 1. Commitと測定対象

| 対象 | commit / 範囲 |
| --- | --- |
| 開始 | `23016efa5856ddcca410337f5c7411fc2c48338d` |
| 所有型 | `0c9c4f7` |
| 純粋host処理の抽出 | `190e802` |
| Request/Prompt/Qwen、保存/cache | `8c4b5b0` |
| Volta Request接続 | `e41cfae` |
| 実装・caller検査の終了 | `2ea9a9153b7849f5d9bf6f87fed842fe4bd18fd5` |
| 比較するNative T2VA | `6b3d9166bce353e1746ba210826c9a701accc5b6` |

終了commitは実装・テストsourceの終端で、報告書・証拠資料の文書commitとは区別する。実機の候補CLIは`e41cfae`の推論sourceをbuildし、最後のCLIテストの名前空間修正には推論変更がない。

比較用trajectoryは開始時native treeから再buildした。`git diff 6b3d916 23016ef -- native`が空であることを確認し、比較sourceの同一性を固定した。この再buildを過去の451.2675秒の測定binaryと同一だとは扱わない。保存済みMP4/RGB/decoded PCM hashは、元の6b3d916の実測証拠をそのまま利用する。

依存のため、Request/Promptのcaller移行と保存/cacheを同じcommitへまとめた。所有型、host抽出、精度接続、Volta接続は独立snapshotで検査できる境界とした。

## 2. 所有型とAPI

[TextStates](../../../native/src/models/common/text_states.h)は`variant<vector<__nv_bfloat16>, vector<float>>`による閉じた値型である。dtypeはvariantから導出し、feature dimensionだけを保持する。rowsは検査済み要素数から求める。

- constructorはvectorの所有権と`rows, features`を受け、shape、byte数のoverflow、NaN/Infを検査する。
- `dtype()/rows()/features()/size()/empty()`で状態を取得する。
- `bf16()/fp32()/bytes()`はconst spanを返す。dtype不一致は例外となり、rvalueからのview取得はコンパイル時に拒否する。
- copyは独立した所有値、moveは元を空にする。copy/move代入は一時所有値を作ってからswapする。
- defaultはBF16空状態`[0,0]`。明示的なFP32空状態`[0,features]`も表現できる。非空Promptには別途行数・tagの契約を適用する。

`Request.text/text_uncond`、engine/Qwenの両`Prompt.states`、`PackedWindow.text`、`ContextWindow.text`に適用した。Qwen内部のBF16 Prefix/KVとPassOutは既存契約を維持し、Promptを組み立てた出力境界で所有型へmoveする。`Fp32Encoder::encode()`はFP32 `TextStates`を返す。

modernのuploadは明示的な`.bf16()`を使い、`prepare()`とwindow検査でdtype・feature dimensionを拒否検査する。Voltaは`.fp32()`をそのまま既存A16へ渡す。旧BF16 RequestをVoltaで使う場合だけ、入口で明示的にFP32へ広げてRequestの所有値を置換する。元のFP32 Encoder出力と同じ精度であるとは扱わず、Encoder cacheへ流用しない。

C++内部APIのvector直接操作は更新した。公開C ABIのheader・struct・version・exportは変更していない。旧installed libraryと候補libraryの`nm -D --defined-only`による`tela_*` export一覧も一致した。既存ABI v5を維持し、新しいABI layout検査を実行したとは扱わない。

## 3. 保存とcache

### Request

[request.cpp](../../../native/src/models/h3/request.cpp)は既存Safetensorsを継続利用し、文章tensorにBF16/F32のdtypeを記録する。従来のBF16主文章形式は維持する。FP32主文章は同じ`text` tensorをF32で保存し、旧readerのBF16検査で明示エラーとなる。

negative stateを保存する拡張では、`request_version=2`と必須主文章key `text_v2`を使う。`text_uncond/segments_uncond/positions_uncond/tags_uncond/cfg_scale`は全項目必須とする。旧readerは必須`text`がないため拒否し、新readerも未知version・field欠落・孤立したnegative fieldを拒否する。旧writerがnegative stateを保存しなかった不完全なデータから、negative conditioningを復元することはできない。

型・shape・短いbuffer・非有限値を拒否し、FP32の往復でsigned zeroを含むbitを保持する。独自serialization frameworkは追加していない。

### Prompt cache

[cache.cpp](../../../native/src/models/h3/cache.cpp)のblob versionを2にし、dtype、rows、features、tag/keep長とSHA256 checksumを保存する。復元は一時Promptで検査し、成功後だけ出力を更新する。

`PromptEncoding`をkeyへ含め、状態dtype、feature dimension、既知のrows、backend、重み世代を区別する。既存のversion、checkpoint、重み精度、Tokenizer、入力内容も保持し、checkpoint stampに絶対pathを含めた。Voltaのconfigure成功時に重み世代を進め、cacheを切り替える。

modern Codecsのdisk cacheは`prompts/v2/`へ隔離する。旧`prompts/`のversion1を読み替えたり上書きしたりせず、旧binaryのLRUも新namespaceへ入らない。Voltaの通常renderは従来どおりmemory cacheを使い、型とkeyを更新した。共通FP32 blobのdisk読み書きは共有cache testで検査した。

`validate_prompt()`をmemory cache commit前とblob保存・復元で共用する。不正なrow metadataをcacheへcommitして、同じ入力のretryが壊れたhitを繰り返す問題を防ぐ。破損negative Requestとこのcache問題は、検査を外したproduction sourceで回帰テストがFAIL、修正後にPASSとなることも確認した。

## 4. 共有した意味処理と残す境界

| source / 関数 | 共有する責務 |
| --- | --- |
| `layout.cpp::regroup/validate/output_segment` | segment順序、総行数、行mapping、position、生成head行選択 |
| `timestep.cpp::assign_modulation/diff_threshold_for_step` | modality、固有時刻、行ごとのmodulation、生成headの時刻 |
| `dit_window_request.cpp::make_window_request`等 | windowのRequest、mask、文章所有、共通host slicing |
| `audio_splice.cpp::splice_audio_window` | 共有Engine pack testから使うhost音声window処理 |
| `quantize_cache.cpp::sweep_stale_temps` | 既存BlobStoreのhost cleanup。量子化GPU実装全体をSM70へリンクしない |
| `pack.cpp::assemble/pack` | 同じpacking本体に対するconst copyとrvalue moveの所有境界 |

抽出した本体は移動元から削除し、modern/SM70で同一sourceをリンクする。GPU演算を抽出先へコピーしていない。

mappingは`regroup()`が作る、segment内連続・segment間非identityの契約とした。サイズ、範囲、重複、segment内の不連続を拒否する。任意の行permutationに対応したとは扱わない。

Voltaでは全stepの共有Modulationをcold pathで作り、最大固有時刻数でcurve/modulation/head領域を計画する。最初のstepは固有時刻1個、通常の後続T2VA stepは2個となる。step loopにallocationや同期を追加していない。

既存の`TrajectoryInput`は診断fixtureのadapterとして残す。過去fixtureの2列の時刻にはFP32丸め差があるため、従来の`1e-6` admission検査と値を維持し、共有意味処理とmappingを照合する。通常renderはRequestから直接計画する。これはOracle閾値の変更ではない。

| 残る実装 | 理由 / 後続Phase |
| --- | --- |
| `pipeline_dense/registry_dense` | Codecs/Model全体の型境界は未統合。機能的・アーキテクチャ的完了のPhaseへ継続 |
| trajectoryのloader・residency・sampler loop | 既存数値backendを保持する。共有prepare/evaluate/renderへの移行はPhase3B.3-3以降 |
| GPUのT2VA・identity mapping制限 | 参照付きFP32投影/head・gather/scatterが未実装。Ref2VA、Vision tag、未対応制御を明示拒否 |
| Qwen Prefix/KVのBF16、modern DiTのBF16 buffer | コンポーネント別契約を維持。共有化だけを理由にFP32を狭めない |

参照latentをsamplerで変更しない契約と、各blockで参照tokenの隠れ状態を更新する契約は別である。本PhaseのCPU検査は前者の入力意味・行選択を扱い、参照付きDiT全演算の成立は後続gateとする。

## 5. 検証範囲

実機はsweetのTesla V100 PCIe 32 GB、SM70-only、CUDA12.9/GCC14。disk上の専用source/build/tmpを使い、ccache、build最大4並列で実施した。既存の`/tmp/tela-volta-phase2a.lock`をGPU実行からcleanupまで保持し、依頼者による独立サービスとの専有確保と開始時の稼働照会を併用した。サービス・driver・CUDA・clock/power設定の変更は行っていない。

| 検査 | 結果 / 計測範囲 |
| --- | --- |
| SM70 Release build | CLI、shared library、変更した共有CPU/L0対象。CXX warnings-as-errors |
| CPU CTest | 11/11 PASS、skipなし |
| focused inpaint pack | 既存test sourceをincludeするharnessから該当host testを実行、PASS |
| host ASan/UBSan/LSan | 7/7 PASS。新しいhost保存・cache・mappingと型をinstrument |
| 修正前の失敗クラス | Request/cacheの検査を外した2実装で期待どおりFAIL |
| modern source互換 | Debug、SM86の変更caller 38/38 compile PASS、2 CUDA callerを含む |
| modern Release | GCC14の`build_h3_modes`警告で`-Werror`停止。開始commitでも同じ警告を再現。合格扱いしない |
| style / perf / diff | strict rule違反0 / perf違反0 / whitespace error0。既存informational clone/duplicate一覧はlogに保持 |
| SM70 spill | 200 kernel/arch項目、hot0、既存cold allowlist1。主要binaryのresource/SASS読取も別検査 |
| L0 | A16、component、integration、text、trajectory、video_opsの6/6 PASS、skipなし |
| focused GPU sanitizer | 上記6 suite × memcheck/initcheck/racecheck/synccheckの24実行、全てexit0・error/hazard0 |
| 実モデルRequest lifecycle | BF16/FP32それぞれのcancel/retry PASS。通常16.802秒、memcheck209.640秒、leak0 bytes/0 allocations |
| full T2VA | 2/2 PASS。MP4/RGB全141枚/decoded PCM一致、最終Video/Audio latentも同入力の旧新版で一致 |
| 性能・memory | process449.1026/449.1359秒、VRAM27454 MiB、RSS19986.84/19987.59 MiB、swap/leak/orphans0 |
| 実fresh状態のcache | Native FP32 `[91,5120]`、disk hit/memory hitともbit-exact、Encoder callback1回 |
| 旧reader拒否 | 既存installed `6b3d916` CLIがFP32 Requestを`text has another dtype`で拒否、出力なし |

`model_modulation/engine_pack/engine_request/engine_cache/layout_regroup`は共有test sourceをSM70へ直接登録した。追加CPU suiteは`text_states/text_precision/model_blob_store/engine_geometry`、既存Volta CPUは`volta_contract/volta_video_plan`である。

外部p01 captureの任意分岐は実行していない。full `engine_inpaint/engine_codecopsd/engine_modalities_samplers`はSM70に必要なcanvas/Spark/DWD実装がないため全面実行していない。変更callerのcompileと、今回必要なinpaint pack関数の実行を区別する。modern full link/実機、Windows実機も未実施である。

既存baselineの未完了gateも繰り越す。Block49の旧custom raw/row/LSE barはFAIL・承認済み保留であり、今回のT2VA一致で合格へ変更しない。official golden、full-model CFG/graph、modern実機、Windows、本人による全尺映像・音声の視聴承認は未実施または保留のままである。今回のfocused sanitizerをfull pipelineのracecheck完了とは扱わない。

## 6. 全尺回帰と計測結果

保存済み媒体基準の再生成は行わず、最終latentの既存hashがない境界だけ、fresh FP32文章状態を持つ同一fixtureで旧版と候補版を比較した。機械可読の[verification.json](evidence/phase-3b.3-2/verification.json)と個別logは[evidence](evidence/phase-3b.3-2/README.md)に保存した。

全尺条件は[baseline-manifest.md](baseline-manifest.md)のEros-Max INT8 orthfix、640×1152、141 frames、24 fps、seed702026、LCM8、CFG1、shift12/3、Dense、Spark/reuse OFF、LoRAなし、Graph OFF、固定toy boatである。

### 数値と生成物

実Native EncoderでFP32 `[91,5120]`を生成し、共有packからRequestと旧版用診断fixtureを保存した。465,920要素中465,892要素にBF16では保持できない下位bitがあり、BF16をFP32へ広げた代用品ではない。文章payload SHA256は`8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770`。Request保存とdisk/memory cache hitも同一payloadを保持した。

旧新版の8-step最終latentは、dtype・shape・全payload・Safetensors file bytesが一致した。通常CLIの2回は、それぞれ異なる実出力`native.mp4`と`native_00001.mp4`をlogから特定し、両方を保存済み基準へ照合した。

| 比較境界 | SHA256（旧新版・両renderで該当する値が一致） |
| --- | --- |
| Video latent F32 `[1,24,42,72,40]` payload | `27b3c806bba93feaf399063962ec830cdbb7b5b83aacce945cbc6c368f68b77f` |
| Audio latent F32 `[1,32,2,235]` payload | `65c6ae9d26405e5a47a5e7727cec06dace74f3fa6f2eeef953fd84e0dd2c5404` |
| RGB24全141フレーム連結 | `6605f4ba14a5463067799ce5a15946313f9a63b8de012512dff7adc6af52ed28` |
| decoded PCM f32le | `258c6fec92a6c0176e14aab7288fff63f6c4d3549e2b9393e8c4a2d386124b30` |
| MP4 container | `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92` |

[media-comparison.json](evidence/phase-3b.3-2/media-comparison.json)には各141枚の個別hash、latent file hash、媒体stream情報も記録した。両renderとも全frameが非blank、動きがあり、PCMは376,832 float全てfinite、peak0.006031676、RMS0.001095091である。decoded AACのpaddingを含むPCM長と、Native Decoderの188,000 stereo samplesは区別する。

frame0/35/70/105/140のstripとframe70の等倍320×320 cropを旧新版から抽出し、PNGもbit-exactで一致した。候補のstrip/cropを表示確認し、青いtoy boatの移動と細部、画像欠損がないことを確認した。これは本人による全尺の再生・音声視聴承認ではない。画像hash・抽出argvは[visual-evidence.json](evidence/phase-3b.3-2/visual-evidence.json)に保存し、大型媒体・PNGはGitへ追加していない。

### 性能・memory

| 計測項目 | 保存済み基準 | 候補run1 | 候補run2 |
| --- | ---: | ---: | ---: |
| full process wall（秒） | 451.2675 | 449.1026 | 449.1359 |
| CLI interval（秒） | 450.637071 | 448.471360 | 448.538440 |
| encode（秒） | 2.682611 | 2.667218 | 2.668714 |
| DiT/sample（秒） | 414.307326 | 412.496223 | 412.432943 |
| decode（秒） | 31.984818 | 31.857429 | 31.927307 |
| host peak RSS（MiB） | 19988.08 | 19986.84 | 19987.59 |
| process peak VRAM（MiB） | 27454.0 | 27454.0 | 27454.0 |
| background VRAM（MiB） | 931.8 | 585.8 | 585.8 |
| device total peak VRAM（MiB） | 28385.8 | 28039.8 | 28039.8 |
| swap（MiB） / VRAM leak（MiB） / orphans | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| physical read / write（MiB） | 0 / 7.98 | 0 / 7.99 | 0 / 4.72 |

両runとも全4モデルをhash/prewarmし、全pageのresidencyを`fincore`で確認した。prewarmの38.8057/37.7287秒と出力copyはprocess wallの外側。major faultは両run0、warm writeは4.72 MiBで、モデル・cacheの大規模再書込はない。終了時に候補processは残っていない。背景VRAMの差は既存サービスの状態によるもので、device totalの減少を推論側の節約とは扱わない。

noise flattenとModulationのhost準備がpackからsampleの計測区間へ移った。stage時間はkernel単独時間ではない。共有化の前後で既存数値kernelを変更せず、cold planning後のstep loopにallocation・同期・追加転送を導入していない。FP32/BF16二重保持を除いた効果を、約20 GiBのprocess RSS差から定量推定しない。

今回の2回のprocess wallは基準より2.13〜2.16秒短く、DiTも約1.81〜1.87秒短かった。異なる日の保存済み1基準と今回2回の比較であり、統計的な高速化や構造変更による速度改善は主張しない。RSSとprocess VRAMの計測も合わせ、許容できない退行の兆候は認められなかった。一律の許容率は設定していない。診断用旧新版latent比較の412.800/413.135秒は別commandのwallであり、このCLI benchmarkへ混在させない。

## 7. 次Phaseへの引き継ぎ

Phase3B.3-3では共有Requestを基準に、参照を含むFP32投影、出力head、可変時刻、row mapping、共有sampler/loaderの接続を進める。新しい独立RequestやRef2VA専用engineを追加する必要はない。

本Phaseの最終成果物は依頼者レビューへ提出する。Phase3B.3-3はレビュー・承認後に開始する。Phase3B.3-7と3B.3-8の両方を満たすプロジェクト完了条件を維持する。
