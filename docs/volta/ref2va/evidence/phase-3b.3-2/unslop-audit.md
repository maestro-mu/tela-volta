# Phase 3B.3-2 Unslop source audit

**APPROVE（ソース監査）**。共有所有型・保存/cache・host意味処理への変更は必要な責務に収まり、新しい独立engineや数値kernelの複製はない。最終追記時点で削除必須・任意とも残る不要コードは **0 LOC（0%）**。

対象は `23016efa5856ddcca410337f5c7411fc2c48338d` から監査時点のHEAD＋作業tree。`.vscode/` と私的生成物は対象外。追加の報告書・GPU実測資料はまだ作業中であり、本監査はそれらの最終承認や実機gate合格を意味しない。

## LOC breakdown

| 分類 | files | + | - | net | +比率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production kernels | 0 | 0 | 0 | +0 | 0.0% |
| Models / nn / apps | 29 | 1015 | 657 | +358 | 68.2% |
| Loaders/exporters | 0 | 0 | 0 | +0 | 0.0% |
| Wiring/core/CMake | 3 | 24 | 1 | +23 | 1.6% |
| Tests | 27 | 449 | 80 | +369 | 30.2% |
| Docs/CI | 0 | 0 | 0 | +0 | 0.0% |
| Total | 59 | 1488 | 738 | +750 | 100% |

host抽出は移動元から本体を削除し、modern/SM70双方が同一sourceを使う。移動による`+/-`を独立した重複実装の増加と数えない。

## Structural and bug audit

1. `native/tests/l1/model_sampler.cpp:166`（CODING_STYLE §6）: 新しいshift検査に対して既存BF16 scratch fixtureのshiftが0だった。正の明示shiftを追加した修正を再確認した。**解消済み**。cut 0 LOC。
2. `native/src/models/h3/trajectory.cpp:189`（§1/§6）: packed Vision tagを受けると新しい共有modulationによって旧経路と異なる意味になり得る。T2VA能力検査へ非text tagと未対応制御hintの拒否を追加した修正を確認した。**解消済み**。cut 0 LOC。
3. `native/src/models/h3/pipeline_dense.cpp:195`（PERF_ENGINEERING）: noise flatten/Modulation planがpackからsample計測区間へ移った。stage比較にはこの計測境界差を注記する。**報告事項**でありprocess wall比較を妨げない。

4. `native/src/models/h3/request.cpp:59`（CODING_STYLE §1）: 共有`layout::validate(lay)`の直後のengine_row/positions size検査は同じ不変条件を再検査する到達不能なfail分岐。**解消済み（2 LOC削除）**。先行validateへ一本化した最終sourceを再確認した。

TextStatesはvariantからdtypeを導出し、const typed viewとmove元の空状態を保つ。Request旧BF16形式はdtype検査で継承し、新FP32を旧readerが誤読しない。negative拡張は必須`text_v2`/versionとfield集合で欠落を拒否する。cacheはv2 directory、checksumとtyped keyを共有し、Prompt shapeの検査後にcommitする。CUDA kernel、A16/Attention/Decoderの演算本体と既存Oracle閾値は変更されていない。

## File coverage

**59/59 source/CMake/test files inspected.**

| File | Verdict | Note |
| --- | --- | --- |
| `native/CMakeLists.txt` | CLEAN | modern targetに同一hostソースと新CPUテストを登録。 |
| `native/apps/volta/text.cpp` | CLEAN | FP32出力を所有型で受け、bytes viewで保存。 |
| `native/cmake/Volta.cmake` | CLEAN | 同じLayout/ModulationをSM70 closureへ追加。 |
| `native/cmake/VoltaPipeline.cmake` | CLEAN | host closureと既存CPU testソースを共有。 |
| `native/src/models/common/quantize.cpp` | CLEAN | stale-temp処理を重複なく抽出。 |
| `native/src/models/common/text_states.h` | CLEAN | closed variantと所有・shape・finite不変条件。 |
| `native/src/models/h3/cache.cpp` | CLEAN | typed identity、checksum、commit前のPrompt検査。 |
| `native/src/models/h3/cache.h` | CLEAN | 精度・backend・shape・世代を明示。 |
| `native/src/models/h3/codecs.cpp` | CLEAN | v2 cache namespace隔離とBF16 hit検査。 |
| `native/src/models/h3/dit.cpp` | CLEAN | host意味処理を削除し共有head選択を使用。 |
| `native/src/models/h3/dit.h` | CLEAN | Requestのprimary/negative状態を所有型へ移行。 |
| `native/src/models/h3/dit_sampler.cpp` | CLEAN | modern境界でBF16/featuresを検査。 |
| `native/src/models/h3/dit_sampler.h` | CLEAN | ContextWindowも同じ文章所有型。 |
| `native/src/models/h3/dit_sampler_internal.h` | CLEAN | 既存private境界を再利用しtyped uploadを提供。 |
| `native/src/models/h3/dit_windowed.cpp` | CLEAN | host抽出後も同じ関数を利用しwindow状態を検査。 |
| `native/src/models/h3/layout.cpp` | CLEAN | segment内連続mapping、範囲、重複、finiteとhead行を検査。 |
| `native/src/models/h3/layout.h` | CLEAN | 共有Layout検査と生成head選択を宣言。 |
| `native/src/models/h3/pack.cpp` | CLEAN | const copy/rvalue moveを所有権境界へ限定。 |
| `native/src/models/h3/pack.h` | CLEAN | PackedWindowの精度型を保持。 |
| `native/src/models/h3/pipeline_dense.cpp` | CLEAN | BF16 sidecarと独自時刻生成を削除。 |
| `native/src/models/h3/request.cpp` | CLEAN | 既存Safetensors dtype、必須v2 field、legacy BF16読込。 |
| `native/src/models/h3/stages.h` | CLEAN | Promptとpack move overloadを接続。 |
| `native/src/models/h3/trajectory.cpp` | CLEAN | Request入力、cold Modulation plan、可変時刻数、生成head行。 |
| `native/src/models/h3/trajectory.h` | CLEAN | canonical Request入口を追加し旧診断adapterを保持。 |
| `native/src/models/qwen3vl/f32.cpp` | CLEAN | FP32配列を丸めずmove返却。 |
| `native/src/models/qwen3vl/f32.h` | CLEAN | FP32 Encoderの返却型を明示。 |
| `native/src/models/qwen3vl/qwen3vl.cpp` | CLEAN | BF16の組立完了後に型へmove。 |
| `native/src/models/qwen3vl/qwen3vl.h` | CLEAN | Prompt出力のみ型を変更しPrefix/KVは維持。 |
| `native/tests/cpu/cli_combinations.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/engine_cache.cpp` | CLEAN | 型接続と有効なgaze tag fixture。 |
| `native/tests/cpu/engine_codecopsd.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/engine_geometry.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/engine_inpaint.cpp` | CLEAN | 型接続と実寸に合うwindow Layout fixture。 |
| `native/tests/cpu/engine_modalities_samplers.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/engine_pack.cpp` | CLEAN | 既存Oracleを保持しwindow fixtureを整合。 |
| `native/tests/cpu/engine_request.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/model_blob_store.cpp` | CLEAN | 有限BF16 fixtureとv2 roundtripへ更新。 |
| `native/tests/cpu/model_modulation.cpp` | CLEAN | 参照・非identity mapping・可変時刻・head選択・不正境界。 |
| `native/tests/cpu/model_refmod.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/cpu/text_states.cpp` | CLEAN | 所有、move、typed view、bit保持、shape/finite回帰。 |
| `native/tests/l0/model_cuda_graph.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/branch_heap_lifecycle.cu` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/controlnet_stream_parity.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/engine_render.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/model_controlnet_oracle.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/model_sampler.cpp` | CLEAN | 型接続と正の明示shift fixture。 |
| `native/tests/l1/qwen3vl_prefix_hotswap.cu` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/text_encoder_encode.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/text_encoder_nvfp4_parity.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/l1/text_encoder_w4a8_parity.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/text_encoder_test.h` | CLEAN | 同一Oracleをvector/spanから実行。 |
| `native/tests/volta/contract.cpp` | CLEAN | packed Vision/未対応hintと不正feature dimensionの拒否回帰。 |
| `native/tests/volta/pipeline.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/tests/volta/text.cpp` | CLEAN | 既存fixture/callerを明示所有型・typed viewへ移行。Oracleの閾値と期待値は保持。 |
| `native/src/models/common/quantize_cache.cpp` | CLEAN | 既存stale-temp算法を唯一のhost実装として配置。 |
| `native/src/models/h3/audio_splice.cpp` | CLEAN | 既存PCM spliceを一度だけ抽出。 |
| `native/src/models/h3/dit_window_request.cpp` | CLEAN | 既存window組立を共有しpaddingはdtype保持。 |
| `native/src/models/h3/timestep.cpp` | CLEAN | 本家Modulationの唯一実装と入力境界検査。 |
| `native/tests/cpu/text_precision.cpp` | CLEAN | FP32 pack/save/cache、破損、世代、並列writer、retry回帰。 |

## Before / after LOC target

| 対象 | Before | Current | Target |
| --- | ---: | ---: | ---: |
| `native/src/models/h3/dit.cpp` | 1234 | 1033 | 1033 |
| `native/src/models/h3/dit_windowed.cpp` | 1254 | 1095 | 1095 |
| `native/src/models/h3/codecs.cpp` | 1221 | 1176 | 1176 |
| `native/src/models/h3/pipeline_dense.cpp` | 320 | 281 | 281 |
| `native/src/models/common/text_states.h` | 0 | 76 | 76 |
| `native/src/models/h3/timestep.cpp` | 0 | 232 | 232 |
| `native/src/models/h3/dit_window_request.cpp` | 0 | 200 | 200 |
| `native/src/models/h3/request.cpp` | 297 | 345 | 343 |

## Validation scope

監査内で実施: `git diff --check` 成功、`style_scan.py . --include-tests --strict` exit 0/rule hit 0、`perf_lint.py --strict` exit 0。styleの「0 dirty files」は違反file数であり、全fileを走査した結果。既存clone/duplicate一覧は別の情報出力である。

本監査ではCPU suite、modern compile、V100 L0/sanitizer、full T2VA bit-exact、性能・メモリを実行していない。親agentが記録するgate結果と照合してからPhase完了候補を判断する。

## Final source and draft recheck — 2026-12-13 JST

**APPROVE（追加source・草稿の監査）**。実装終端は `2ea9a9153b7849f5d9bf6f87fed842fe4bd18fd5`。上記の初回スナップショット以降の追加差分を確認し、新たなblocking findingはない。

開始commitから最終実装までのsource/CMake/test差分は **59 files、+1492/-740、net +752 LOC**。初回LOC表は監査開始時の作業treeの値で、最終実装の集計とは区別する。


再確認した追加挙動:

- 旧 `TrajectoryInput` の丸め差は、従来の`1e-6` admission範囲で共有Modulationとの意味・mappingを照合し、実際に選択する提供時刻を保持する。通常Request経路にはこの診断fixture用の値は混入しない。
- 実モデルの小さいRequest lifecycle testはBF16とFP32を別入力として保存し、双方でcancel/retryと解放を検査する。全尺品質・速度の代替とはしていない。
- 最後のCLI combination修正は`TextStates`のnamespace修飾のみで、推論処理を変更しない。
- Requestの重複shape検査は削除され、前報の任意CUTは解消した。

草稿 `phase-3b.3-2-report.md` とAGENTS/architecture/implementation-planの更新、evidenceの10個の検証script/harnessおよび`audits.md`を読んだ。FP32 ownership、BF16互換、cache namespace、未対応Ref2VA、modern Release既存warning、非実行suite、計測stage境界を区別しており、現在の草稿に過剰主張は見つからない。`Phase 3B.3-3`の依頼者承認gateも維持されている。

GPU・buildを実行せず、専用evidence directory内の既存logをread-onlyで確認した結果:

| 記録 | 確認内容 |
| --- | --- |
| `gpu-commands.json` / `l0.log` | L0 6/6 exit 0、skipなし |
| `gpu-commands.json` | focused 6 suite × memcheck/initcheck/racecheck/synccheck の24実行がexit 0 |
| `memcheck-request-lifecycle.log` | `volta_pipeline ok`、ERROR SUMMARY 0、leak 0 bytes |
| `host-sanitizers.json` | 7 suite exit 0、2 mutant exit 1 |
| mutation logs | Requestは欠落conditioning拒否assert、cacheはcommit前row metadata拒否assertで意図どおりFAIL |
| `modern-callers.json` | 38対象、失敗0 |
| `spill-read-check.json` | 8 binaryのresource/SASSが読め、全てSM70のみ |

草稿のfull latent/CLI repeat2欄は作業中placeholderとして扱った。最終提出前に、確定したhash・stage時間・memory manifest・比較結果・未実施/本人視聴待ちの状態へ置換する必要がある。本追記はfull T2VA gateの完了を代わりに宣言しない。


## Final report/evidence hygiene — 2026-12-13 JST

**APPROVE（完成した報告書・証拠・承認境界）**。完成版 `phase-3b.3-2-report.md`、evidenceの `README.md/verification.json/media-comparison.json/native-memory.json/post-commands.json/old-reader.json/visual-evidence.json` と関連script/log、AGENTS/architecture/implementation-plan差分をread-onlyで再確認した。過剰主張、記録間の矛盾、次Phase承認gateの脱落は見つからない。前節のfull latent/CLI repeat2 placeholder指摘は、今回の確定値への置換により解消した。

- `native` は実装終端 `2ea9a915` から変更0。最終source範囲は59 files、+1492/-740。前掲LOC targetのRequestは345行から343行となり、重複検査CUTも達成済み。
- 21 JSONをparseし、通常CLI logが示す異なる実出力 `native.mp4/native_00001.mp4` と各repeatの対応を照合した。両方のMP4/RGB/decoded PCMおよび個別141 frame hashは、変更していないbaseline manifestの保存値と一致する。
- old/new Video/Audio latentはdtype・shape・payload・file hashが一致する。`verification.json`の集約値は個別比較JSONおよび元profiler全項目と一致する。449.1026/449.1359秒、process VRAM27454 MiB、RSS19986.84/19987.59 MiB、swap/leak/orphan0の記載に不整合はない。prewarmは両runで4モデル全page residentを示し、ページ端の丸めも含めて確認した。
- 実行wrapperのalias収集bugは明示され、実行原本 `profile-repeat-executed.py` を保持する。修正した `media-compare.py` はlogの異なる2実出力を読み直す。再現用wrapperとの差、prewarm/copyのtimed区間外という説明はコードと整合する。
- post commandは全てexit0。旧reader自体のexit1は期待されたFP32 dtype拒否で、出力なし。PNG strip/cropの旧新版hashは一致する。部分画像確認と本人全尺再生・音声視聴承認は区別されている。
- modern Release既存FAIL、未実行full suite/modern GPU/Windows、Block49保留、official golden/full-model CFG/graph、full pipeline racecheck、本人全尺視聴待ちは合格に置換されていない。全体完了にPhase3B.3-7と-8の両方を要し、Phase3B.3-3は依頼者レビュー・承認後とする条件も維持される。
- READMEのlog末尾空白1 byte正規化の記載と `log-normalization.json` を確認し、保存後SHA256が一致した。remote原本のSHAは記録値として扱い、本監査がremote原本を再取得したとは主張しない。文書の相対link、working/staged双方の `git diff --check` は成功した。

この最終確認ではbuild・GPU・推論・source編集を行っていない。既存evidenceの内部整合と資料の実証範囲を確認したもので、監査自身によるruntime再実測や依頼者のPhase承認を意味しない。新規blocking finding 0、追加CUT提案0 LOC。
