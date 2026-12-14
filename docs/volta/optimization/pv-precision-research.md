# Attention の PV 精度に関する先行研究

2026年12月15日　[4C.2E-0B の実測報告](phase-4c.2e-0b-report.md) ・ [検証コード](evidence/phase-4c.2e-0b/README.md)

## どこで値が消えるか

最大値を引いた重みを P、分母を D とする。P の丸め前に D を求めると、出力が消えても log-sum-exp は正しく見える。特に最大 logit の V が 0 のとき、ごく小さな P が出力の全てを担う。確率質量だけで合否を決めることはできない。

この調査では P の**表現範囲**、積和での**桁落ち**、既存の **Q/K/V 変換誤差**を分ける。以下は論文と公開ソースで確認した内容である。SM70 の測定値は別の[実測報告](phase-4c.2e-0b-report.md)に示す。

## 文献と適用範囲

| 文献 | 対象と根拠 | SM70 で試すこと、転用しない前提 |
|---|---|---|
| [Lau, P-Cast Precision in FP8 Attention, §§3–6](https://arxiv.org/pdf/2606.06521) | FP8 E4M3、Hopper / Blackwell 系の kernel に合わせたシミュレーション。Q/K/V を FP32 にして P-cast を分離。分母は変換前。先頭の大きな logit が後続の P を消す。固定倍率 256 と逆順走査を検討 | 定数倍率は採用候補。256 の導出は E4M3 固有の刻みと上限に依存する。sink が末尾なら逆順が不利になりうる。同じ tile 内の差は走査順を変えても残る |
| [Ootomo & Yokota, Recovering single precision accuracy…, §§4–6](https://arxiv.org/pdf/2203.03341) | 主な性能実験は A100。FP16 / TF32 Tensor Core と FP32 による SGEMM の精度回復。FP16 の差分に 2¹¹ を掛けて gradual underflow を減らし、小さい補正項の加算も検討 | V は契約上すでに half。今回は P の一方だけを分解するので両行列の交差項は不要。符号付き残差を再び丸める。2¹¹ を全条件に固定すると今回の微小項自体が消えうる。TF32 は使用しない |
| [Fasi, Higham, Mikaitis & Pranesh, Numerical behavior of NVIDIA tensor cores](https://pmc.ncbi.nlm.nih.gov/articles/PMC7959640/) | V100、T4、A100 の binary16 入力、binary16 / binary32 累積などを実験。subnormal 入力の保持、部分和の非正規化、仮数の整列や最終正規化でのゼロ方向丸めを調査 | FP16 入力の最近接偶数丸めと HMMA 内部の丸めを別に測る。FP32 accumulator という型だけでは逐次 FP32 FMA との同一性を保証できない。特定の命令系列の観察を全実装の仕様にはしない |
| [Shah ほか, FlashAttention-3](https://arxiv.org/pdf/2407.08608) | Hopper H100、FP16 / BF16 / FP8。FP8 用 block quantization、外れ値対策、演算と転送の重畳 | 最大値の更新と分母の扱いを参照。Q/K/V の block 量子化と PV の P 変換は異なる。TMA、WGMMA、FP8 の性能を V100 の見積りに入れない |
| [Zhang ほか, SageAttention2, Algorithm 1](https://arxiv.org/html/2411.10958v2) | RTX 4090、L20 など。QK に INT4、P/V に FP8 E4M3、P に 448 倍、V に channel 別倍率。短い積和から FP32 buffer へ加える | tile ごとに部分和の桁を分ける案を参照。論文の FP8 積和の有効精度を Volta の FP16 積和に当てはめない |
| [Markidis ほか, NVIDIA Tensor Core Programmability, Performance & Precision](https://arxiv.org/pdf/1803.04014) | Tesla V100、WMMA、FP16 入力と FP32 累積。単精度入力を主項と低精度残差へ分割し、複数の行列積で補正 | 主項を残しながら追加の積で補う対照の起点。P が既に FP32 の exp で 0 になった場合は差分を取れない |
| [Ye ほか, BAPS, Algorithm 1 と Appendix A](https://arxiv.org/html/2602.02071v1) | BF16 入力、HiF8 の演算を FP16 で模擬。最初の block と後続を区別し、基準値を更新する条件付き再計算を提案。特定 GPU 上のネイティブ HiF8 実測ではない | 再計算の頻度と最悪時の費用を分ける考え方を参照。整数への最大値丸めや softmax 本体の低精度化は現契約の対象外 |

## 公開実装との照合

- [Tencent hpc-ops の SM90 prefill](https://github.com/Tencent/hpc-ops/blob/main/src/attention/prefill/sm90/kernels.cuh#L1345-L1428) の確認時 blob は `18adf2dcc1b47b29573342f88e23a6d15f2aeae8`。定数 `kFp8PrefillPScale` は 256。P を変換する前に掛け、最後に V の倍率に逆数を組み込む。P と V の復元を数え分ける参考になる。
- FlashAttention の [Hopper kernel](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_kernel_sm90.h) は FP8 時に `Max_offset=8` を指定する。[softmax.h](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h) では exp2 の引数に反映し、最終 LSE の和の座標を戻す。[本家 Spark の固定点](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark/exact.cu#L151-L211) も FP8 部で底 2 の 8 を使い、和にも反映する。今回の実験は分母を変更しないため、既存の和の更新が完了してから P のみを変換する。本家の `pv_tau` による省略も使わない。
- [SageAttention の dispatch](https://github.com/thu-ml/SageAttention/blob/main/sageattention/core.py) には QK INT8 もあり、機種で PV FP16 / FP8 と蓄積方式を選ぶ。論文の INT4 条件とリポジトリの既定経路は区別した。[cuMpSGEMM](https://github.com/enp1s0/cuMpSGEMM) は FP16TCEC と倍率付きのモードを公開している。[Fasi らのテスト](https://github.com/mfasi/tensor-cores-numerical-behavior) は V100 専用 target を持つ。これらは読解に限定し、実験 binary には取り込んでいない。
- 実験の土台は [1Cat の固定 h3](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L663-L839)、[CUTLASS の固定 epilogue](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/examples/41_fused_multi_head_attention/epilogue/epilogue_rescale_output.h) と [4C.2C の selected](evidence/phase-4c.2c/scaled.cuh)。実験時に作業領域で派生させる。外部ソースの原著作権、ライセンス、checkout、製品の呼び出し先は維持する。

## FP16 と Online Softmax への写像

各 tile の logits を z、局所最大を m、直前の全体最大を M とする。更新後は M′=max(M,m)、α=exp(M−M′)。P=exp(z−M′) は有限の有効列で 0〜1、無効列は 0。先頭の旧質量は 0。既存の更新は D′=αD+ΣP、N′=αN+ΣPV である。固定 S のとき A=SN とおくと A′=αA+ΣRN16(SP)V。D と M はそのまま、最後に A/S を使う。

| k | S | P がゼロになる上端（含む） | 正規域に入る P の目安 | logit 差のゼロ境界 (ln) |
|---:|---:|---:|---:|---:|
| 0 | 1 | 2⁻²⁵ | 2⁻¹⁴ | 17.329 |
| 8 | 256 | 2⁻³³ | 2⁻²² | 22.874 |
| 12 | 4096 | 2⁻³⁷ | 2⁻²⁶ | 25.646 |
| 14 | 16384 | 2⁻³⁹ | 2⁻²⁸ | 27.033 |
| 15 | 32768 | 2⁻⁴⁰ | 2⁻²⁹ | 27.726 |

最小 subnormal は 2⁻²⁴。中点は偶数のゼロに丸まる。k=15 は P=1 で 65504 を超えない最大の 2 冪倍率。正規域の相対刻みは改善しない。subnormal 域では P 座標の絶対誤差上限が 2⁻²⁵⁻ᵏ となり、単一項の相対誤差が 0.002 以下と保証できる十分条件は P ≥ 500 × 2⁻²⁵⁻ᵏ。k=15 で約 4.55×10⁻¹⁰。出力の相殺や HMMA の誤差はこの不等式に含まれない。

### 次の対照の意味

局所法では B=exp(z−m)、d=ΣB、n=ΣBV を先に作る。β=exp(m−M′) を使って D′=αD+βd、N′=αN+βn とすれば実数上で同じ更新になる。tile 間の差を FP32 側に移せるが、同一 tile 内の差には作用しない。Summary もその代表群の局所最大で統合できる。共有分母は M′+ln D′ で検算する。実装すると旧分子と局所分子が同時に必要になり、既存の 64 要素/thread の分子をもう一つレジスタに持つ費用がある。

残差法は P₀=RN16(SP)、R=P−P₀/S、P₁=RN16(TR)。負の R を保持し、補正項を別の部分和にする。T は最大 |R| が 32768 以下に収まる 2 冪を選ぶ。非常に小さな R では T 自体を FP32 に作れないので指数操作が必要になる。丸め損失の上限による選別と FP32 の再計算は[独立対照](evidence/phase-4c.2e-0b/sweep.py)で区別する。いずれも分母、出力契約、strict の変更を前提にしない。
