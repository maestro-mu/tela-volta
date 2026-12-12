# T2VA Baseline Manifest — Phase 3B.3-1

2026-12-13 JST。今後の共有化で、既に動く「文章から映像・生成音声」の挙動を比較するための基準。保存branchの追跡済みmanifestを読み直して固定したもので、今回GPUで再測定した結果ではない。機械可読の完全な値・出典・141枚のframe hashは [baseline-manifest.json](baseline-manifest.json) に保存した。

## 1. Identityと証拠の範囲

| 対象 | 固定identity |
| --- | --- |
| 測定済みNative T2VA | `6b3d9166bce353e1746ba210826c9a701accc5b6`、当時の`pr/volta-sm70-t2va` |
| 保存tag | `baseline/t2va-native` → 上記commit |
| API移行前の比較対象 | `1c02110bad18a7e6bd49c61b697b4c7642a7779b` |
| 当時の本家base | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| API移行資料の保存branch | `archive/volta-t2va-pr` → `e17d5b3a811f12083a70fa0b858fef33de36a622` |
| Phase 3B.2保存branch/tag | `archive/volta-sm70` / `baseline/phase-3b2` → `38a2566ca4577f383fe3019eaaa85592d1e5df2f` |
| 今回の開発起点 | `feature/volta-ref2va`、設計承認済み`d240ed5b636604ec6d0da3f10eb98e7d4a5e1c88` |

保存branchのHEADは資料の保存先であり、そのSHAで全結果を測定したという意味ではない。Phase 3B.2 identityは`source_commit=b5fbd1f47ae7a19151413438a41989c668f4a4f9`と、**未commit実装を含むためsource file hashが正本**と明記している。`38a2566`をそのまま全測定のclean worktree identityへ置き換えない。

主な元資料は [API移行報告](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-api-migration-report.md)、[API英語証拠](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-evidence-en.md)、[Phase 3B.2 identity](https://github.com/maestro-mu/tela-volta/blob/38a2566ca4577f383fe3019eaaa85592d1e5df2f/docs/volta/benchmarks/phase-3b.2-identity.json)。JSONの`sources`に原資料のGit blob、SHA256、byte数、固定commit URLを記録した。

## 2. モデルと入力

以下の全file SHA256は**過去のfull-file hashを保存manifestで再確認した値**。今回モデル本体の再hashは行っていない。

| 役割 / モデルrootからの相対path | bytes | SHA256 |
| --- | ---: | --- |
| `diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | 20,197,375,632 | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |

出典: [model-identity.json](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-api-migration-results/model-identity.json)。Eros-Maxの追加LoRA要件は [model-requirements.md](model-requirements.md) に分けて記載する。

| 入力・設定 | 固定値 |
| --- | --- |
| Prompt | `native/tests/fixtures/volta_t2va.txt`、424 bytes、青い木製toy boatの公開6-section fixture |
| Prompt SHA256 | `c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5` |
| Seed / 出力 | `702026`、640×1152、141 frames、24 fps |
| sampling | LCM、8 steps、CFG1、shift video/audio=`12/3` |
| noise schedule | 下記exact knots。8区間を指定し、別のdefault scheduleへ置換しない |
| attention / reuse | Dense compatibility、Spark OFF、reuse OFF |
| precision | DiT/text INT8保存＋W8A16、文章/DiT状態FP32、映像Decoder FP16、音声Decoder FP32 |
| audio / refs / LoRA / graph | generated stereo / 参照なし / none / OFF |

このfixtureは本家canonical4本の代替品質証明ではない。T2VAの既存挙動を固定するためにそのまま保持する。

## 3. 再現用CLI（記録用。今回未実行）

repository rootから、既存の`TELA_BIN`、`MODELS`、disk上の`OUTPUT_MP4`を指定する。元のargvからbinary/model/outputのrootだけを置き換えたtemplateで、GPU実行の許可を追加するものではない。実行時は [AGENTS.md](../../../AGENTS.md) のsweet共通lock・資源規則を適用する。

```bash
flock /tmp/tela-volta-phase2a.lock "$TELA_BIN" render \
  --checkpoint "$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors" \
  --models "$MODELS" --prompt @native/tests/fixtures/volta_t2va.txt \
  --size 640x1152 --frames 141 --seed 702026 --sampler lcm \
  --knots 1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0 \
  --cfg 1 --shift 12/3 --spark off --reuse off --audio generate --lora none \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 \
  --cuda-graph off -o "$OUTPUT_MP4"
```

元argvと測定条件は [matched-pair.json](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-api-migration-results/matched-pair.json) の`/runs/1`。wallは`profile_mem.py`がrender process全体を測定し、prewarmの約39.69秒は含まない。両run前に同じ4モデル・既知binary/library/tokenizer/presetをprewarmし、fincoreで全model page常駐を確認した。build/sanitizerとの並行計測は行っていないという記録である。

## 4. Buildとbinary

測定hostはsweet、Tesla V100-PCIE-32GB、driver 580.196.07。保存記録はNVCC 12.9.86、GCC 14.3.0（Ubuntu 14.3.0-14ubuntu1）、CMake 4.2.3。Ninja、Release、`TELA_TESTS=ON`、`CMAKE_CUDA_ARCHITECTURES=70`、CUDA/CXX host compiler=`g++-14`、両launcher=`ccache`。詳細はJSONの`build`と元commandsの`candidate-sm70-configure`に固定した。現在のtoolを同versionと再測定したという主張ではない。

| 依存 | revision |
| --- | --- |
| 1Cat-vLLM | `d02a050666497ba88c9c048f656f46ae544fc170`、当時tracked clean |
| CUTLASS | `da5e086dab31d63815acafdac9a9c5893b1c69e2`、当時tracked clean |

| API移行後のinstalled artifact | bytes / SHA256 |
| --- | --- |
| `bin/tela` | 9,003,800 / `c78549a477c61a5d84f2a594849ed6c0784933c4151cd24de5f0cb62a7e8680b` |
| `lib/libtela.so` | 7,212,072 / `00d20e61fb400020def05dcd448772083f66ace862a90d3547e915ef54aa7eb5` |

出典: [final-source-identity.json](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-api-migration-results/final-source-identity.json)。build-treeとinstalled binaryのhashは別であり、混ぜない。Phase 3B.2のfrozen `build-final/tela` は`c47ca4b2a43bbf7f40ce9bed514fc1b514530e2c80555745d2774543164f497a`、`libh3.so`は`738a5e412b7cd91706b8ff872cc956181e64741369ff8cc75aef137bc5b000b8`。旧API名を現在のAPI証明に使わない。

## 5. 時間・memory基準

| 指標 | Phase 3B.2 | API移行後T2VA |
| --- | ---: | ---: |
| process wallの原値 | 450.6637 s | 451.2675 s |
| 過去の表示値 | 450.66 s | 451.267 s |
| 文章encode | 2.699181547 s | 2.682610513 s |
| DiT | 413.815436282 s | 414.307326043 s |
| 映像＋音声decode | 31.974964033 s | 31.984818316 s |
| CLI render/output interval | 450.103821 s | 450.637071 s |

451.267は元報告の省略表記を維持したもの。原値451.2675を通常小数3桁へ丸めると451.268である。各stageとprocess wallは範囲が異なり、合計値の一致を要求しない。Phase 3B.2原値は [performance.json](https://github.com/maestro-mu/tela-volta/blob/38a2566ca4577f383fe3019eaaa85592d1e5df2f/docs/volta/benchmarks/phase-3b.2-performance.json) の`/frozen_cli_profile/runs/0/wall_s`。

API移行後のprocess peak VRAMは**27,454 MiB**、背景込みのdevice全体peakは**28,385.8 MiB**、測定baselineは931.8 MiB。host peak RSSは19,988.08 MiB、PSSは19,970.07 MiB、swap/VRAM leak/orphan processは0。仮想address size約79,119 MiBを物理RAM消費と混同しない。このmatched pairにはRAM capを設定していない。

warm read I/Oは0、writeは7.98 MiB。別の過去repeat2試験の64 GiB cap、warm write 12.68/12.71 MiBをこのrunの値にしない。同条件old→newは451.4941→451.2675秒の**事前固定1組だけ**で、統計的なspeedupや原因を主張しない。最初のcache未統制463.621秒という別sampleも元資料に残っており、都合よく差し替えない。

## 6. 数値品質の出典

| 指標 | 原値 | 測定対象 |
| --- | ---: | --- |
| TE relative L2 | 0.0001254834359408357 | 同一INT8 checkpoint・同一positive入力、91×5120状態 |
| TE cosine similarity | 0.9999999925699741 | 同上 |
| Video VAE global PSNR | 74.13001647395365 dB | **同一の最終latent**からのstock FP16 vs Native FP16 float RGB、141 frames |
| Video VAE平均SSIM | 0.9999875117563148 | 同上。Gaussian sigma1.5、truncate3.5、5px valid crop |
| Audio VAE relative L2 | 1.1310014948082037e-6 | node gain前のstock PCM vs Native FP32 PCM、時刻/gain合わせなし、1×2×188000 |

これらは [Phase 3B.2 quality.json](https://github.com/maestro-mu/tela-volta/blob/38a2566ca4577f383fe3019eaaa85592d1e5df2f/docs/volta/benchmarks/phase-3b.2-quality.json) のコンポーネント比較で、生成pipeline全体のpaired画質ではない。特に高いVAE一致度は、DiTの出力が公式referenceと一致する証明ではない。

証拠継承はPhase 3B.2→PR1 verification→final-sync carryforward（`55bb9b5`→`1c02110`）→API carryforward（`1c02110`→`6b3d916`）。元source/binary/test/hostの歴史的証拠のまま維持する。各quality metricに使った個別実行binaryのhashは、保存identityのbuild/frozen binary一覧から一対一に確定できない部分があるため未確認とした。source file hash・入力・model・manifestでの関連付けを、架空のbinary identityで補わない。

## 7. API移行前後のbit-exact

| 対象 | 旧候補と新候補で等しいSHA256 |
| --- | --- |
| MP4 container | `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92` |
| RGB24全141 framesの連続byte列 | `6605f4ba14a5463067799ce5a15946313f9a63b8de012512dff7adc6af52ed28` |
| decoded PCM f32le | `258c6fec92a6c0176e14aab7288fff63f6c4d3549e2b9393e8c4a2d386124b30` |

出典: [media-comparison.json](https://github.com/maestro-mu/tela-volta/blob/e17d5b3a811f12083a70fa0b858fef33de36a622/docs/volta/pr1-api-migration-results/media-comparison.json)、identitiesは`1c02110`と`6b3d916`。全141枚それぞれのSHAもJSONへ転記した。AACをdecodeしたPCMはpadding込み376,832 floatsで、上記quality比較のraw PCM 376,000 floatsとは別。今回は実MP4/RGB/PCMにアクセスせず、保存manifestの一致記録とhashだけを再確認した。

## 8. 受入基準と未完了事項

純粋な共有化は同じV100・重み・入力・noise/schedule・precision・graph/cache条件で、生成配列のbit-exactを基本とする。保存済みmedia hashも同じcodec環境で比較する。codec version変更によるcontainer差は別に説明し、decoded内容の不一致を隠さない。数値変更は既存Oracle閾値を緩和せず独立referenceで評価する。既存testと条件の一覧はJSONの`acceptance`と [implementation-plan.md](implementation-plan.md) に固定した。

保存されたAPI移行時の結果には、SM70 default tests 8/8、hot spill 0/cold allowlist 1、focused6 suitesの4 sanitizerでerror/hazard 0、実requestのcancel/retry/所有権検査、CPU sanitizerの選択suiteがある。モデルを実行しないadmission harnessの成功を全モデルrace証明とは扱わない。

未完了・制約は次のまま維持する。

- 旧Block49独自raw/row/LSE barは**Fail・承認済み保留**。Phase 3Aの17行samplingでは誤差増加の記録があり、全行gateの合格にしない。
- 公式Oracle/quantized VAE fixture、full-model CFG1/2 graph、Windows/MSVC、Nsight等は元記録で未実施。modern strict spillは両revisionともhot17/cold18でFail、追加なしという結果。forkの必須hardware変更で歴史的Failを消さない。
- full-request racecheckは過去exit9で未完了。focused L0とlifecycle memcheckを区別する。
- Native全編の**本人による映像・音声視聴承認はPending**。Phase 3B.1の旧出力承認や今回の設計承認で代用しない。
- tokenizer/FFmpegの完全なartifact hash対応、quality各実行binaryとの一対一対応など不足分は未確認。今回取得・再生成しない。
- 画像1枚・LCM8・Dense・Native Ref2VAの品質、性能、32 GiB適合はまだ未検証。
