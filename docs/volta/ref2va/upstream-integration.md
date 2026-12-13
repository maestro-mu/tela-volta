# Phase 3B.3-4　本家 Conv API の取り込み台帳

2026-12-13 JST。対象は `maestro-mu/tela-volta` の `feature/volta-ref2va`。本家は `sfumato-ai/tela`。実装の終了点を `e9ae94e94eb4313dc6b3e5c1a34ab2fa9ac01f50` とする。[報告書](phase-3b.3-4-report.md)と[接続設計](video-vae-encoder-design.md)に実行範囲と次の変更を分けて記載した。

## 固定点と採用理由

| 役割 | Git commit |
| --- | --- |
| fork の起点、作業開始時の origin | `51c7ede7b7ef3ee358580bf748cc99a063b4b7bb` |
| 固定 Request の検証資料 | `12c579ffcb021507ab6011cbe0459727612b161f` |
| T2VA 開発時の本家、今回の merge-base | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| Phase 3B.3-0 の調査時点 | `29465e3a71c4289c638d3b1a812a8c62c9c70913` |
| 今回の本家 main | `86971e180abe7de497b12c3e2086f2e1e2c603c0` |

[remote 照会](evidence/phase-3b.3-4/remote.txt)で PR の head と main へ取り込まれた commit を区別した。#235 と #285 はともに単親。履歴調査には main の commit を用いた。`git fetch --no-tags upstream 86971e180abe7de497b12c3e2086f2e1e2c603c0` 後、起点から専用 worktree と `integration/volta-ref2va-3b3-4` を作った。

#285 の親は既に #235 の Conv を含む。起点の `convolve.cu` に #285 だけを適用すると、変更前提にある Turing の tile と dispatch が欠ける。#235 丸ごとの cherry-pick は33ファイルに及び、既存の Linear や Attention も置換する。ファイル内の両側に独自変更があれば限定 3-way が候補になる。今回は対象 blob の適用前後が一致したので、手作業の競合解消は不要だった。

| 本家と親 | 対象と依存 | fork での処理 |
| --- | --- | --- |
| [#235](https://github.com/sfumato-ai/tela/pull/235) `80547041130b4d0a8996d3c33c3dfafcc9d53ff1`、親 `4b0961de35ddcc9cab3e7d0e5d5af551aca4e00c` | `native/src/kernels/conv/convolve.cu` と `native/tests/l0/kernels_conv_convolve.cpp`。既存 `common/launch.cuh` の `device_cc`、`device_sm_count`、`configure_smem` と同梱 CUTLASS で成立 | `c57767bf352f6d3c0db9695576ab3b54bd207ca8`。2ファイル分の diff をそのまま port。テスト下限を CC 7.5 に合わせた。残り31ファイルは未採用 |
| [#285](https://github.com/sfumato-ai/tela/pull/285) `f8aa354426492a48785a423faf310f2978a8ec86`、親 `d4e6a798111512fd921f68e8589aaefc1d6f9ae6` | `native/src/kernels/conv/{conv.h,convolve.cu}`、`native/src/models/h3/video_vae_encode.cpp`、`native/tests/l0/kernels_conv_prepare.cpp`。既存の `prepare.cu` が集計・前処理を所有 | `2a0d09afb3d206b14c15ac03e5492d2e0fd12eed`。`git cherry-pick -x` で全体を適用。4ファイルに fork 独自修正なし |
| fork 専用 | `native/cmake/Volta.cmake`、`native/tests/volta/video_plan.cpp` | `d608126`、`e9ae94e`。テスト用に共有 Encoder をコンパイルし、実前処理をホストと V100 で検査。製品の source 一覧は不変 |

[機械可読の対応表](evidence/phase-3b.3-4/integration.json)に親、対象、blob ID、patch ID、変更7ファイルの SHA-256 を保存した。#285 の4ファイルに `prepare.cu` と畳み込みテストを加えた6ファイルが両調査時点と一致する。#319 で畳み込みテストは `tests/l1/` へ移動しており、旧パスの blob を新パスと比較した。`launch.cuh` は後の `device_l2_bytes` と include 追加分が異なる。今回の Conv が参照する関数には差がない。

## 統計 API と caller

旧実装では一部の層が出力の和と二乗和を FP32 `atomicAdd` でブロック間集計したため、完了順により丸めが変動し得た。#285 では出力の再読込と引き換えに、GroupNorm を使う全層が同じ順序で統計を求める。

- `conv.h` と実装から `moments_bytes`、`finalize_moments`、`finalize_moments_kernel`、`out_moments`、`out_groups`、`EmitMoments` を削除。Encoder の `EncodeAct::moments`、`has_stats`、`emit_next_stats` と先読み判断も消えた。旧8識別子の `git grep` は `native/` で39行から0行になった。
- `prepare.cu::partial_kernel` は NDHWC の連続8成分ずつを読み、FP32 Welford と固定のチャネル順で各 (frame, chunk, group) に `float2(mean,M2)` を書く。`finalize_kernel` は chunk を slice ごとに昇順で併合し、slice 番号順の FP64 Welford merge を行う。最後に FP32 の平均と `1/sqrt(M2/n+eps)` を格納する。全段 FP64 という解釈は誤り。
- `run_conv` は `norm != nullptr` なら同一 stream で `stats(Path::base, …)` を先行させ、`prepare` に `act.stats`、gamma、beta を渡す。正規化なしでは3ポインタとも null。必要な padding 等もないときは元入力を直接使う。
- `convolve(Path, Format, const Input&, const Weight&, int stride_t, int stride_hw, const __half* residual, __half* y, cudaStream_t)` が新しい9引数の契約。`forward_batch` の7か所のうち conv_in、conv1、shortcut、conv2、downsample だけが既存の `use_int8_path` を高速化フラグへ渡す。conv_out (1024→48) と quant_conv (48→48) は常に既定の base。bool 削除で最終投影が半精度集計へずれる事故を防いでいる。
- `kernels_conv_convolve.cpp` の3呼出しは旧末尾引数を省略しており既に適合する。`kernels_conv_prepare.cpp` は統計を別バッファに2回生成し、比較本体で `memcmp` を使う。Audio のローカル `convolve` と `conv3d_bf16` は別 API。

## Turing から利用できる境界

本家 #235 の CMake 変更は独立 `tela_w4a4` への `blas_sm75.cu` 追加。通常の `tela_kernels` は再帰列挙と `_120a` 別選択を使う。#235 は CPU の pick 試験へ SM75 を追加し、`gpu::Facts` 本体は変更しない。`persisting_l2_max` は後の #308。fork は `gpu::compiled_backends` と `capability` で cubin/PTX と実機を照合し、modern model は CC 8.0 以上、Volta は CC 7.0 と専用 build フラグ群を要求する。今回のテスト下限変更から SM75 全モデルの利用可否は判定できない。

| `convolve.cu` | Sm75 | Sm80 系 |
| --- | --- | --- |
| host / device 選択 | `device_cc() < 80`、`__CUDA_ARCH__ < 800` | それ以外。種類が合わない tile の device 本体は空 |
| CUTLASS | `DefaultConv3dFprop`、TensorNDHWC、optimized iterator、2 stages | 同じテンプレート。形状ごとに stages を選択 |
| FP16 / INT8 の命令形状 M×N×K | 16×8×8 / 8×8×16 | 16×8×16 / 16×8×32 |
| operand と accumulator | FP16 base は float、fast は half、INT8 は int32 | 同左 |

K partition は1。warp の accumulator を16行×8列単位、lane ごとに2列×2行として解釈する。bias と scale を適用し、main loop 後の shared memory を `16 × (warp_n+4)` の FP32 スライスとして再利用する。必要量は main と epilogue の大きい方。residual 加算後に8要素ずつ half を格納する。Volta の MMA fragment が同じ並びという保証はなく、`<80` に SM70 が入ること自体が危険。SM70 の source 集合からこの翻訳単位全体を除いた。SM75 PTX だけを新しい GPU へ JIT する運用も認定していない。

## 29465e3 から 86971e1 の全14件

[完全 SHA と関連ファイル差分](evidence/phase-3b.3-4/revisions.txt)。この区間に Encoder 用 Conv API の追加依存はなく、今回採用した2件は区間より前にある。

| 順 | commit | 判断と理由 |
| --- | --- | --- |
| 1 | `3873aac` #312 | 保留。PDL 待機、perf lint、NCU 計測。現行 SM70 の同期条件は維持 |
| 2 | `1a512fa` #314 | 対象外。本家 HOUSE と運用資料 |
| 3 | `5d65806` #315 | 対象外。ffmpeg 探索、render/serve の事前確認 |
| 4 | `4b83424` #316 | 保留。PvFp8、Graph 自動選択と同期延期、NVFP4、Audio Snake、codec 保持。演算と寿命が変わる |
| 5 | `1b58e61` #317 | 対象外。seppia 照合用資料の廃止 |
| 6 | `02520b5` #319 | 保留。共通テスト整理、L1 移動、skip と警告対策は将来の CMake 統合時に再評価 |
| 7 | `cb591b3` #318 | 対象外。RenderSpec、metadata と再実行 CLI |
| 8 | `ee0e458` #321 | 対象外。他 GPU の roofline 資料・NCU 設定 |
| 9 | `8eb6633` #320 | 保留。SM120a FP4 dense、3 CTA、queue、PDL。SM70 で利用しない |
| 10 | `e7b17b9` #322 | 保留。teardown、DWD 解放、FP8、MSVC。共有 Codecs 移行前に drain 順を再点検 |
| 11 | `4397cdc` #299 | Ideogram 4.6 は対象外。共通 Qwen、INT8、online softmax の変更は保留 |
| 12 | `0eb1679` #323 | 保留。graph/PDL と量子化の異常系試験、INT32 scale 修正。本家 CI は対象外 |
| 13 | `efcda80` #329 | 対象外。少ステップ window と Spark reuse の CLI 文書 |
| 14 | `86971e1` #330 | 対象外。latent upscaler の CLI 文書 |

### 後続で見直す単位

**Vision/LM。** #299 の `qwen3vl.{cpp,h}` は `TapBatch`、`encode_taps`、指定最終層までの streaming と LM の任意 VRAM cache を追加する。tap は画像のない入力、3軸位置、昇順の層、任意の最終 norm、BF16 出力を前提とする。通常 pass の全層実行と、Vision patch、D72、merger、DeepStack、FP32 文章状態は別途維持する。`qwen3vl_weights.cpp` は INT8 embedding の scalar/行 scale と `comfy_quant` の型・長さ・JSON、ConvRot 256 を検査する。逆変換には `models/common/quantize` が必要で、reader、writer、再量子化を一緒に扱う。

3B.3-6 の前に checkpoint の入力契約を固定する。指定モデルは [header](evidence/phase-3b.3-4/shapes.json) 上 `model.embed_tokens.weight` が BF16 [151936,5120]。LM の INT8 と区別でき、上記 INT8 embedding 対応は今回の必須依存に入らない。異なる embedding を受け付ける前に reader と検査を一括移植する。それまでは明示拒否する。常駐切替を共有するときは層範囲、device、予算縮小時の解放、upload の drain と再試行を先に検証する。

**Attention。** #299 の `online_softmax.{cu,h}` は FP32 score と running max/sum/alpha、BF16 確率、FP32 PV 累積、BF16 最終出力を扱う。`models/common/tile.cpp::run_mid_attn_core` から参照されるため、tile.cpp を丸ごと更新すると `split_tiles` のみを必要とする SM70 でも GEMM/softmax 依存が増え得る。#316 の `rows.cuh` は key/slot 置換、INT8 reuse KV と scale、Norm/RoPE を整理し、`dense.cu` と `prepare.cu` は FP8 の tile と V scale・転置等を更新する。Spark-H3 では行順、可視 key、ブロック間再スケール、空集合と LSE を独立検証する。いずれも現行 compat FP32 の精度や疎な経路の実証には使えない。

**Linear。** #299 の INT8 QKV/RoPE 融合は D256・FP16 出力。#316 の INT4 共通ヘッダは grid constant の条件、NVFP4 は専用 GEMM と quant を更新する。#322 の FP8 fast accumulation は SM89 以上。#323 は INT32 計算かつ INT32 出力の alpha/beta と descriptor の型を直す。W4A16 は group scale、回転、low rank、FP16 operand と FP32 復元を別検証する。既存 A16 の変更理由にはならない。

**Audio と寿命。** #316 は FP32 の upsample、Snake、downsample を融合し、`buf_up` と `post_up` を削減する。採用時は raw PCM と scratch の両方を照合する。`can_preload` と保持の判断を分離し、host が disk tier なら保持せず、非 preload では usable VRAM が `2 × 512 MiB` 未満なら保持しない。#322 は device を合わせ prompt stream を drain 後に text を解放する。3B.3-7 の stage 所有と cancel/retry で再検討する。

## 将来の rebase

`git merge-tree --write-tree --messages` を起点と実装終端から固定 main に対して行った。ともに終了1。[変更前](evidence/phase-3b.3-4/conflicts-before.txt)と[変更後](evidence/phase-3b.3-4/merge-tree.txt)のテキスト競合は同じ10ファイル。CI、AGENTS、README、HOUSE の Professor、PERF 文書、`dit_sampler.cpp`、`dit_windowed.cpp`、`plan/make.cpp`、`engine_pack.cpp`、`model_modulation.cpp`。今回の7ファイルは含まれない。これは endpoint 比較であり、履歴 replay、ビルド、精度の保証はない。

将来の専用 worktree でまず [integration.py](evidence/phase-3b.3-4/integration.py) を再実行し、`git merge-base --is-ancestor`、上流側の変更履歴、blob と `git patch-id --stable` を照合する。#285 は全体、#235 は上記2パスに限定した patch ID を使う。今回どちらの本家 commit も fork の祖先には入っていない。両変更が新 base に存在すれば `c57767b` と `2a0d09a` の再適用を省き、#235 の他31ファイルを適用済みと誤認しない。上流でさらに編集された場合は各 hunk と test の新パスを確認する。`d608126` と `e9ae94e` の試験用構成だけを新しい source 選択と突き合わせ、CPU、SM70、modern の再検証を行う。
