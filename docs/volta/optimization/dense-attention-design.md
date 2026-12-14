# V100 の Dense Attention と固定依存

対象は v0.1.0 `3a664079bd522853fb722d61335f62cb15504358`。[既存 kernel](../../../native/src/kernels/attn/compat/kernel.cuh) は CUTLASS Sm70 の H3FMHA を使い、出力 iterator を FP32 とし、タイルの最大値と正規化分母から自然対数の LSE を書く。全尺で Q/K/V 各 [1,30950,56,128]、64 query×128 keys、128 threads、34,304 B dynamic shared、255 registers/thread、実効47.29 TFLOP/s。[Phase 4A の SASS](evidence/phase-4a/sass.json)・[GPU 区間](evidence/phase-4a/full-kernels.csv)

## 資源制約と優先する比較

4 warp が QK の 32×64 warp tile を受け持ち、online softmax の row max、sum と既存 PV の rescale を挟んで全128出力 channel を FP32 accumulator に保持する。score と PV では lane→row 写像が異なる。P の FP16 丸め、最後の部分 tile の predication、`mi*ln2+log(s_prime)` を比較点にする。P を global に書く O(R²) scratch は不要。単一 CTA は1 head の64 query に対して全 K/V を巡回。各 query tile が K/V を繰り返し要求し、head interleaved 配置で同一 head の次行まで 56×128 要素離れる。head 内では連続した channel を読む。L2 6 MiB のどの程度を共有できるかは grid 順、実行中の CTA と再利用距離に依存する。

SM の 65,536 registers / (255×128) と 96 KiB / 34,304 B はいずれも最大2 CTA。上限8/64 warp=12.5%。仮に register を減らしても shared を32 KiB以下にし、register 割付の丸めも満たして初めて3 CTA が可能。register 制限の強制や spill は逆効果になり得る。1Cat が記録した K64 の210 registers でもそれだけでは3 CTAにならない。公称112 TFLOP/sで同じ演算を処理する理想時間は98.1秒、通常換算で全体は約319.5秒が下限。K/V 全再読モデルの論理742 GB/s と、1回読取りモデルを区別する。stall、DRAM 実バイト、achieved occupancy は未取得。[固定版の warp 配置](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/UPSTREAM.md)・[カウンタ計画](profiler-environment.md)

| 順 | 比較（独立 L0） | 採否を左右する測定 |
|---|---|---|
| 1 | 同じ K128 loop・同じ head 内順序で CTA の線形番号を head 優先／query の小群優先に変更。Q/PV と out/LSE scatter、mixed の scale 判定にも同じ論理 tile 座標を渡す | FP32 out/LSE bit-exact、同じ SASS の主要演算、L2/DRAM と wall。短尺・全尺、通常／補正を分ける |
| 2 | K64 対 K128、および V fragment prefetch の寿命短縮。128 channel の PV accumulator を維持。read-only K/V を head-major に pack する方式も pack 込みで比較 | K64 はループ回数・softmax と丸め順が増える。ptxas registers/SMEM、STL/LDL、HMMA、同期、DRAM bytes。bit差があれば同値レーンの gate から外し事前に oracle 許容を審査 |
| 3 | mixed_full/semantic は既に device predicate を使う。まず active head と early return を計測し、空 CTA が支配する場合だけ head ID のリストに詰めて dispatch | リスト作成と launch を含む差を計測。fast/strict、head 別 scale、prefix/causal/weighted、無効 row の結果を比較 |

`full` は Q/K 補正があると早く戻り、`mixed_full` は通常 head、`semantic<false>` は補正 head を処理する。semantic は QK/PV の 64-key tile、scale を反映した logits と可視性を使う。45/48/49 の24回は平均761.39 ms、他376回は569.25 ms。差を全回消しても4.61秒。特殊 head 数は trace からは推定できない。まず全 block 共通で、75%の演算が速くなるといった仮定は置かず、全尺で 55/65 TFLOP/s を実現した場合の感度（32.5/63.2秒短縮、前後処理一定）を測定値と比較する。[dispatch と補正](../../../native/src/kernels/attn/compat/leaf.cu)

## 先行実装の適合性

| 対象と固定点 | ライセンス・環境 | H3 に使用できる範囲 |
|---|---|---|
| [1Cat H3 forward / forward_sparse](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3) | 対象 subtree BSD-3-Clause。sweet 固定 checkout を読取、SHA と clean を確認。Dense は CUDA 12.9.86 V100 で4A実測 | noncausal D128、FP16 operands/FP32 Acc。sparse_forward は SM70 guard、64境界の padding、bool [B,H,T,T] を index/count に pack、長さ [T]、元の出力は half。torch wrapper の同期 validation は hot path に取り込まない。sparse の製品条件は未実測 |
| [CUTLASS v4.4.2 の固定点](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2/examples/41_fused_multi_head_attention) | BSD-3-Clause、sweet 上で SHA と clean を確認。既存 build は include と example 41 を使用 | Sm70 TensorOp と shared iterator は確認済み。二つの固定 subtree の notice を保つ。CUTLASS の構造化 2:4 sparse GEMM は Spark の動的 block list とは異なる |
| [FlashAttention upstream](https://github.com/Dao-AILab/flash-attention/tree/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0) | BSD-3-Clause。FA2 CUDA 12 系、主対象 Ampere/Ada/Hopper、Turing は別実装。FA3 は Hopper | online softmax の参考。FA2/3 の通常配布に V100 を委譲できる根拠はない。FP16/BF16 の表記だけでは ISA の証明にならない |
| [FastVideo H3](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/docs/cookbook/minimax-h3.md) | コード Apache-2.0、重みは別条件。CUDA 12.6/13 系、BF16 VSA、Blackwell 固有経路もある | H3 T2VA/Ref2VA、蒸留・VSA 学習済み checkpoint の比較対象。VSA mask-only、別 schedule/精度。固定 Eros・V100 に同じ速度や品質を仮定しない |
| [FastAttention 論文](https://arxiv.org/abs/2410.16663) | 2024、Volta 実機で shared layout を再設計。論文評価対象は LLM。対象コード revision・利用ライセンス・当環境の CUDA 適合は未確認 | タイル・shared の検討材料。外部コード採用は保留 |

実装先は [compat](../../../native/src/kernels/attn/compat) と既存 dispatch。固定 checkout の書換えや新しい Torch 製品依存は不要。Dense 原版を保持し、実行時の明示選択を試験条件にして切り戻す。受入は [開発計画](implementation-plan.md) に従う。
