# Spark-H3 を SM70 に載せる設計

対象は本家 main `2ec10aadba0d95899f587c38952504ca92bfe151`、受け側は v0.1.0 `3a664079bd522853fb722d61335f62cb15504358`。最初の比較器には固定 1Cat の 64 行 sparse iterator を使う。製品候補は同じ iterator と Volta の FP16 QK/PV、FP32 online softmax、未選択タイルの要約を組み合わせる。単純な block mask だけの結果は Spark の品質評価には使えない。[本家 plan](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/plan)・[本家 kernel 一式](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark)・[固定 1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3)

## 行の意味と適用範囲

`layout::regroup` は論理行から engine 行への写像を作る。plan の sparse 印は生成映像と複数時刻の画像参照（guide）に付く。静止画 sheet、文章、生成音声、参照音声、cond はこの判定では sink 側にある。fixture では文章180、sheet 60、音声470、映像30,240。sheet の論理 [180,240) は engine [30,890,30,950)。`spark::order` は sparse 行を先頭、他を後方へ移し、head ごとの並べ替えをその上に適用する。RoPE、mask、bias、出力の復元先は元の engine 行で引く。Sink query は全 key に、映像 query は全 sink key に attend する。映像の端32行を含む混合タイルも sink 扱い。複数参照や guide を静止画と一括扱いするとこの契約が変わる。[本家 layout.cpp](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/models/h3/layout.cpp)・[固定入力](../ref2va/evidence/phase-3b.3-7/request.json)

`Settings` の初期値は Dense、本家 CLI の default preset は Spark on。warmup=0.2（ceil）、min_rows=12,288、topk=0.2、tau=1、reblock_reuse=true。topk は開区間 (0,1)、warmup は [0,1]。tau は正の有限値で plan に渡されるが、この revision の非 chunked `SparkArgs` には渡らない。閾値を学習可能な routing parameter と解釈しない。step-cache、ref-cache、reblock の再利用は別設定。通常の全尺は自動 chunk 閾値32,768行以下。明示 Dense、warmup、min_rows 未満、sparse 行 <1,088、全行 >65,535×64 は plan で Dense。生の Spark 呼出しには引数検査もある。734行では閾値を下げても映像420行が最小値に届かない。現 fork の SM70 の明示 Spark 要求は未対応で拒否される。将来の明示要求では能力不足と、対応モードで予定された Dense step を別の理由として表示する。[make.cpp](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/plan/make.cpp)・[本家 default preset](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/presets/default.txt)・[fork の能力表](../../SM70.md)

## モジュールごとの移植判断

| 本家モジュール・入口 | 読み書き・依存・演算 | SM70 での判断 |
|---|---|---|
| plan/spark.cpp の order, sparse_rows, reuse_permutation | layout と step/block から行表、Hilbert 標本、置換の再利用時期を決定 | Reuse。begin/tables は同じ行表を使用。make の BF16 幅による overlap 検査は FP32 stride で Adapt |
| reblock.h の Domain, hilbert_samples | row/sample table、video_tokens、heads。各 head の並べ替え領域を限定 | Reuse。fit_factor/reblock の入力型を Adapt |
| reblock_project.{h,cu} の factor_kernel, project_kernel | sample Q の中心化 Gram、ridge と Cholesky、K の因子射影・norm。三角領域と project の workspace 契約 | 因子の数学と packed 下三角は Adapt。BF16 load/store と project の MMA を Replace。初版は FP32 factor、scaled FP16 operands/FP32 積。factor と projected K の型別丸めを oracle に記録 |
| reblock.cu の execute, root_kernel, score_tile, radix_route | 射影 K を方向別に採点、段階的な定員付き分割で64行の葉を作り permutation を返す。SMEM に応じて node/chunk を決める | radix/分割容量・範囲検査を Adapt、warp fragment に依存する score を Replace。Q/K 共通置換、末尾と一対一性を検査 |
| buffers.h と spark.cu の make_dims, count_topk, validate, carve, run_spark_ordered | 行数→tile数、64境界 padded、bitset、score/ID兼用。順に量子化・要約、route、exact を同 stream で発行 | 寸法・整数上限の計算は Reuse、workspace のサイズと型、device dispatch は Adapt。既存 Slots で寿命に応じて共有 |
| layout.cuh の map_row, summarize_tile_keys, tile_qk | permutation と元行の対応、anchor に基づく tile softmax、INT8 swizzle と MMA fragments | 行写像と統計式は Adapt。SM75+ lane 配置、cp.async/ldmatrix 等を前提とする primitive は Replace |
| quantize.cu の quantize, quantize_qkv_fast | Q/K 正規化・RoPE、Q centroid と anchor、K 中心化、行 scale、V channel scale 等を構築 | Replace。既存 compat の FP32 staging、Q/K 行指数、V head 指数を使用。router の丸めは exact operands の型と別途規定 |
| summarize.cu の quantize_and_summarize_kv | key permutation に従い K/V を pack。pool K と別に anchor 重み付き summary K/V、log-mass 補正を保存。端は有効行だけで正規化 | 数式 Adapt、INT8/FP8 用転置・量子化は Replace。FP32 統計から FP16 summary と補正を生成、非有限は policy で検出 |
| route.cu の score_keys, select_keys | query centroid と pooled K の積を scale 後 half score にする。上位・下位8 bit histogram、同点は小さい key ID 順。選択 ID と補集合 bitmap を生成 | select_keys の順序と tie 規則は Reuse 候補（PDL hook は通常 launch）。score_keys は Replace。INT8 centroid を維持する対照は SM70 DP4A/整数参照で可能。FP16 score との mask 差を測る |
| exact.cu の run_exact, exact_sparse_int8_kernel | 選択 key は全行、未選択は bitmap に従い summary を一度ずつ同じ softmax に統合。sink query は Dense。FP8 は別 dispatch | Replace。固定 1Cat の SM70 QK/PV と compat の FP32 出力/LSE を組合せる。head ごとの指数補正を softmax 前と PV 後に適用 |
| fp4_exact_120a.cu | SM120a 用 FP4 pack、block scale、exact | Unsupported（native FP4）。chunked、FP8、split-KV、跨 step cache の初期統合は Not required |

本家の原理を FP64 で書くと、head の anchor を a、tile 内の logits を zᵢ=a·kᵢ/√d、pᵢ=softmax(z) とする。summary key/value は Σpᵢkᵢ、Σpᵢvᵢ。summary の加算 bias は logsumexp(z)−a·k_summary/√d（本家内部は base 2 と量子化・中心化を使用）。q=a で要約前の質量を再現する。任意 q での一致は保証されない。選択済み tile の summary を重ねると分母が二重になるので、ID と補集合を対で検証する。[要約と layout](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark/layout.cuh)

初版の exact は中心化前の K、FP16 operands と元座標の自然対数 LSE を使う。本家に合わせ K を中心化する方式では共通行シフトは softmax 出力には相殺されるが、LSE は q·mean(K)/√d の復元と log2 単位の換算が必要。Q centroid の順位、summary の丸め、LSE を別に照合する。本家の tile_softmax_pv_int8 は warp 内で tile maximum が running maximum＋pv_tau を超える有効行がなければ、分母更新と PV を省く。k_pv_tau は log2 単位で −11、CLI の spark-tau とは別。SM70 初版と FLOP モデルはこの省略を無効とし、原版への近さを比較する際は別条件として記録する。

fork の Spark 12ファイルのうち10ファイルは本家と Git blob が一致した。まず異なる layout.cuh の同期 copy と reblock_project.cu の Gram packing を精査し、同じ exact.cu の再取り込みは省ける。共通 PTX ヘッダー経由の ISA 依存は残る。[ファイル別照合](evidence/phase-4b/source-blobs.csv)

## Turing の証拠と移せる境界

- #235（80547041130b4d0a8996d3c33c3dfafcc9d53ff1）。RTX 2060、CUDA 12.8 で L0。BF16 を scale 付き FP16 にする経路、SM75 の INT8 m8n8k16 と FP16 m16n8k8 への分解、同期 copy、64 KiB の guard と tile 段数変更を追加した。SM70 の HMMA.884 は別の lane/fragment 配置で、INT8/INT4 Tensor Core は使えない。移せるのは guard・fallback の設計と同期 copy の意味。 [PR 235](https://github.com/sfumato-ai/tela/pull/235)
- #361（9c46cb8faa1bf39dd9e7acdecb03151b45c050b4）。Gram を対角までの4-float群で pack、16,512→8,448 floats、動的 SMEM 82,944→50,688 B。50,688 は 64 KiB に収まる。RTX 2080 Ti、CUDA 13.0.88、640×352、39 frames、音声なし、FL2VA INT4、8 steps、min_rows=1,088。cold/cached wall 38.093/23.206秒。修正前は launch 不能で、同条件の高速化倍率はない。Volta でも packed 配列は使えるが、SM70 向けに型幅を変えたら必要量を再計算する。 [PR 361](https://github.com/sfumato-ai/tela/pull/361)
- #365 の T4 初回は 86971e18 で Spark reblock が 64 KiB 超過。d36f9f8a で同じ 1024²、73 frames、24 fps、Ref2VA＋音声、6 steps、seed 42、12 GB budget を再試。Spark on の DiT 280.8秒、旧 off 340.5秒、on のピーク11,645 MiB。wall 384.4/388.0秒は prompt cache 条件が異なる。#371 は gpu::pick とテスト・文書の「自前 build で tested」への更新で、配布 fatbin は86/89/120。T4 の観測値を V100 の期待倍率にしない。 [Issue 365 と追試](https://github.com/sfumato-ai/tela/issues/365)・[PR 371](https://github.com/sfumato-ai/tela/pull/371)

## 実装候補と scratch

| 方式 | exact / route / reblock | 工数・品質・容量 |
|---|---|---|
| 固定 1Cat の mask-only 対照 | 64×64 QK、64×128 PV、既知 mask。routing と reblock は事前作成 | 3–5人日で L0。Tensor Core 利用を単独測定。元 wrapper は torch、FP16 出力、padding と block_sizes 必須。summary、指数補正、LSE、Ref2VA の意味は追加が必要 |
| **推奨。共有 planner＋SM70 用 exact と summary** | plan の選択規則、reblock 分割を移し、FP16 TC＋FP32 累積。選択 ID を直接走査。まず reblock 毎回、次に本家相当の block 別再利用 | 全工程18–31人日。route/reblock を個別計測可能。参照写像と summary bias を検証できる。新しい leaf は小さく保つ |
| 本家整数 router を忠実再現し exact だけ置換 | INT8 score を DP4A、FP16 による同じ code/tie、factor 中間 BF16 丸めを明示。exact は上と共通 | 推奨案に＋3–6人日目安。順位差の切分けに向く。二系統の staging と converter の費用増。INT8 exact のソフトエミュレーションは性能上不利 |

全尺では FP16 Q/K/V 各 30950×56×128×2 B ≈423 MiB。三つを既存 scratch に重ねず複製すると約1.24 GiB増える。484²×56×2 B の score/ID 約25.0 MiB、bitmap 約1.65 MiB、head ごとの 30,240 行 int32 置換約6.46 MiB/枚。per-block で50枚 GPU に複製すると約323 MiB。summary K/V が各 head×512×128 の FP16 なら合計14 MiB。このほか factor・projected K・分割作業領域がある。plan::spark の state/scratch と reblock_bytes を生存区間で計画し、reuse コピーを含む peak を実測する。片側の書き込み中に同じ領域から gather しない。初版は permutation を間接参照、帯域が支配的なら head 群単位の contiguous staging を A/B 比較する。

dynamic range は q/k 行指数を掛け戻して score と bias の単位を揃え、v の head 指数は全 contribution で共通にする。補正・異なる可視範囲・診断を表現できない head は元の Dense へ明示的に送る。sink で単純要約できない weighted/partial/causal segment は初版対象外。通常の Ref2VA、全体 Dense、混在 head の順に検証する。置換 cache はリクエスト・device・layout/engine 行・計算方式ごとに所有し、再計画・cancel 時に破棄する。block/step/頭数・sparse 行数を照合し、置換に依存しない後段の top-k は cache key に含めない。

本家 reblock の carve は projected K を 56×30,240×128×2 B（約413 MiB）、15方向の scores を 56×15×30,240×4 B（約97 MiB）確保する。さらに norms、factor、directions がある。FP32 化する中間だけ幅を差し替えたサイズを算出し、exact と同時に生きない領域を再利用する。cache.cu の can_reuse 条件は同 block の直前 step で store したかどうか。load は step を更新しないので、既定の疎6 step、全50 block、他の cache 無効なら150回 fit/reblock＋150回 reuse。GPU 常駐で全50枚を積まず、pinned host slot と device stage を使う本家方式では D2H と H2D が各約0.95 GiB/生成。計画なしなら再計算300回、転送0。host pin 上限と transfer/compute の実際の重なりも比較する。[cache.cu](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/plan/cache.cu)

## 30,950 行での性能モデル

本体の論理演算は F=4R²HD×400=10.986 PFLOP。64行 tile は484（末尾26行 padding）、完全な映像 tile は472、既定 K=nearbyint(0.2×472)=94。sink は12。選択 exact の実行比率は [472×(94+12)+12×484]×64²/R²=23.88%。未選択 tile を64 summary ずつ処理すると、映像 query ごとに最大8 group、追加1.61%。疎 step の演算比約25.49%、実効削減約74.51%。最初の2 stepを含む8 stepでは約4.847 PFLOP。route の tile score、要約生成・データ移動・softmax 等はこの FLOP に含めない。[再計算コードと出力](evidence/phase-4b/model.json)

通常と trace の denoise 比を掛けた本体 A=231.926秒、他 F₀=221.412秒。全尺推定は F₀＋A×[0.25＋0.75×0.25492×47.29/P]＋H。P は padded QK/PV の疎 kernel 実効 TFLOP/s、H は基準との差分秒。H は summary **生成**＋routing(score/select)＋reblock（初回・再利用）＋配置/変換＋同期/転送−置換した旧前処理、summary **適用**は P 側で数える。特殊 head を Dense に戻す際は、元の Dense 時間で重み付けした割合 f に対し、疎 step の相対時間を f＋(1−f)×ρ×47.29/P とする。各 head の速度差は block 別積算で更新する。

| 仮定 P（公称112に対する割合） | H=0 | H=10秒 | H=25秒 |
|---|---:|---:|---:|
| 30（27%） | 349.3 | 359.3 | 374.3 |
| 47.29（42%、Dense 実測と同じ） | 323.7 | 333.7 | 348.7 |
| 65（58%） | 311.7 | 321.7 | 336.7 |

P・H は感度分析の軸。P を Dense 実測から上げても gather、tail、softmax が効くため達成値は未確定。H=10秒は疎化300 block あたり33 ms の予算であり、配分例は reblock 12、summary 7、route 6、変換8 ms/block。reuse の cache miss/hit を分けて実測する。短尺は Dense 本体実測0.195秒、既定 Spark の削減は0。

300秒には全 step 平均の Attention 本体を78.588秒以下（H 込み2.95倍）、225秒には3.588秒以下（64.63倍）にする必要がある。通常換算なしに trace の232.311秒を引く簡便値は2.94倍／58.47倍。225秒の分母が小さいため trace の取り扱いで倍率が変わる。既定 warmup だけで約58秒、他を固定した下限は279.39秒。300秒でも疎 step 全体に残るのは20.61秒。H=0で P≃102 TFLOP/s、H=10なら約198 TFLOP/s が必要。既定のまま300秒を設計するなら Dense warmup、V、GEMM 前後処理、Video VAE の併用が必要になる。225秒は別段階で再審査する。[Phase 4A](phase-4a-report.md)・[数値受入と実装順序](implementation-plan.md)
