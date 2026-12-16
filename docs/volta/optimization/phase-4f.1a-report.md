# Phase 4F.1A　SM70 での W4A16 独立検証

2026年12月16日 JST　[実装計画](implementation-plan.md) ・ [方式Aの設計](w4a16-design.md) ・ [コードと再現手順](evidence/phase-4f.1a/README.md) ・ [測定表](evidence/phase-4f.1a/summary.csv)

## 判断

**方式Aは4F.1Bで製品統合を試す候補に残す。** V100 で合成 INT4 を1射影ずつ FP16 に展開し、既存の cuBLASLt で FP32 に累積した。H3 の4射影と2通りの行数で、W4 の全 388,355,072 出力を同じ packed 重みの FP64 参照と照合した。形状別相対 L2 の最大は **0.00027411**。演算を再現できても、同一 Eros-Max を W4 化したときの品質は未確定である。

| 4F.1 の暫定目標 | 今回分かったこと | 判定に必要な実測 |
|---|---|---|
| DiT 常駐重みを 8 GiB 以上削減 | 200 射影の格納差は **8.563 GiB** | 同一モデルの全配置、alignment、常駐 cache |
| プロセスのピークを 3 GiB 以上削減 | Qwen がピークを決める場合の試算は **3.820 GiB** | 起動から解放までの全 stage と一時的な重複 |
| 全尺生成時間の増加を 10% 以内に抑える | Dense への加算推定は **+11.28 秒、+2.59%**。再測定からは **+9.83 秒、+2.26%** | 同一条件で W8 と W4 の通常 CLI を交互測定 |
| 他プロセスと共存 | 4 GiB 最低、6 GiB 実用、8 GiB 挑戦 | 各予約量での実割付、生成と解放、失敗後の回復 |

**4F.1全体の受入判定は保留。** 今回の実測範囲は独立した射影まで。全尺生成、モデル変換、共存試験、製品組込みは行っていない。4E は技術レビュー、CI、依頼者承認済み。基点は `maestro-mu/tela-volta` の `feature/volta-optimization`、`fc27a8bf1c3ce30438bc68283c04e31ccad1c685`。4F.1A の技術レビューと依頼者の次段階承認を待つ。

## 形式と座標

[4Bで保存した公開ヘッダー](evidence/phase-4b/int4-header.json) は [sfumato-ai/MiniMax-H3-INT4](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/tree/7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b) の Ref2VA、revision `7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b`。ヘッダーは 146,368 B。既存の集計と [固定版の loader](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/models/h3/dit_quantize.cpp#L192-L212) を照合した。本家コードの基点は `2ec10aadba0d95899f587c38952504ca92bfe151`。公開モデルの実データは取得していない。

| disk の項目 | dtype と shape | 今回の解釈 |
|---|---|---|
| q_weight | U8 [N,K/2] | 偶数 k は下位、奇数 k は上位。4 bit の補数表現で 8..15 は −8..−1 |
| w_scale | F16 [N,K/256] | 正の有限値。各 code に同じ行の k÷256 の整数商で選んだ scale を乗算 |
| smooth_scale | BF16 [K] | 入力の各列を正の有限値で割る。主枝と補正枝で各1回 |
| lora_down | BF16 [32,K] | 保存時は未折込み。量子化残差の下射影 D |
| lora_up | BF16 [N,32] | 量子化残差の上射影 U。個人 LoRA の有無と無関係に必須 |

`0x80 → (0,−8)`、`0x7f → (−1,7)`、`0xf1 → (1,−1)`。[本家の復元](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_quant.cu#L86-L116) と [Walsh 実装](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_common.cuh#L186-L216) に従い、H は各 256 列内の正規直交行列とする。行ベクトル表記で、S は smooth の対角行列、Q は scale 適用済みの実数行列。

```text
H[i,j] = (−1)^popcount(i & j) / 16
Z      = X S⁻¹
Y      = (Z H) Qᵀ + (Z Dᵀ) Uᵀ + bias
W_eff  = (Q Hᵀ + U D) S⁻¹
```

本家 [prepare_weight](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_quant.cu#L1316-L1341) は scale を [K/256,N] に転置し、D/S を BF16 に丸める。独立実装では disk 配列を保持し、D/S を一時 FP32 で作る。元の X から下射影を計算し、Walsh を通さず上射影を1回加える。FP64 では Z と未折込み D を使う。この精度選択は本家 W4A8 とのビット一致を意図していない。H の正規化 1/16 は必要である。[整数版が signed nibble を16倍する処理](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_common.cuh#L519-L526) の補償係数、A8 の量子化 scale、整数累積は使わない。

### Eros-Max の同一モデルをどう作るか

[既存 Eros のヘッダー](evidence/phase-4b/eros-header.json)、[実行時の台帳](../ref2va/evidence/phase-3b.3-8c-front/views.tsv)、[ConvRot 検査](../../../native/src/models/common/checkpoint.cpp)、[実カーネル](../../../native/src/kernels/linear/convrot.cuh)、[既存の独立行列](../../../native/tests/int8_oracle.h) を参照した。W8 は X の各 256 列を C で回転し、INT8 code と掛けてから FP32 行 scale を戻す。C は逆対角だけが −1 の 4×4 符号行列を 1/2 倍して4回 Kronecker 積にしたもの。C と H は別の直交行列である。

1. 原本を読取り専用にし、各射影の `.comfy_quant`、ConvRot 256、I8 [N,K]、正の FP32 [N,1] を照合する。行 scale を掛けた W8 を B とし、元座標へ `W₀ = B Cᵀ` で戻す。既存 W8 の量子化で消えた精度は復元できない。
2. 同一モデルの入力統計と W₀ から S を決め、`W₀ S` の rank 32 成分 U D を求める。保存する BF16 因子に丸めてから残り `(W₀ S − U D) H` を group 単位で再量子化する。推論時は ConvRot を外す。FP16 scale を先に丸め、code を −8..7 に丸めて low nibble から詰める。ゼロ group にも正の scale を付ける。
3. 同じ Eros の Refiner・condition・その他の tensor を維持し、別ファイルに source hash、変換条件、校正入力の識別子を記録する。1射影ごとに作業を終え、保存後の再読込みと W₀ に対する誤差を検証する。校正と反復最適化は [本家 calibrate_int4](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/calibrate_int4.cu) の検討対象。

[合成変換](evidence/phase-4f.1a/oracle.py) は M=67、N=96、K=512 の既知 W8 を使用。C の逆写像を FP64 で検算し、固定乱数の正の smooth、1回の SVD、`max(positive_peak/7, negative_magnitude/8)` と最近偶数丸めを用いた。校正済み GPTQ の再現は範囲外。

| 比較 | 相対 L2 | 意味 |
|---|---:|---|
| 合成 W₀ と復元 W_eff | 0.0905928 | [再量子化した重みの近似誤差](evidence/phase-4f.1a/cpu.json) |
| 同じ X、bias に対する W8 と W4 の FP64 出力 | 0.0857807 | 再量子化による出力の近似誤差 |
| 変換後の同じ W4 に対する GPU と FP64 出力 | 0.0001937 | [演算誤差](evidence/phase-4f.1a/small.json)。FP16 operand への丸めを含む |

この例で変換手順は成立した。Eros 原本の変更、実重みの再量子化、公開 INT4 を代用した品質比較は行っていない。実サイズの速度試験も共通の X と各形式で独立に作った合成重みを使うため、W4 と W8 の出力差をモデル品質と解釈できない。

## 実装と数値試験

[検証カーネル](evidence/phase-4f.1a/w4.cuh) は X/smooth の行 peak から `ex = frexp_exp(peak) − 11`、各出力列の group scale 最大値から `ew = frexp_exp(max_scale) − 12` を決める。主枝は変換前に X/smooth を 2⁻ᵉˣ 倍し、Walsh を FP32 で実行する。重みは signed code × scale × 2⁻ᵉʷ。双方を FP16 最近偶数丸めし、既存 [dense_gemm](../../../native/src/kernels/linear/blas.cpp) に CUDA_R_16F、CUBLAS_COMPUTE_32F、FP32 出力を渡す。主積を 2^(ex+ew) 倍してから補正する。GEMM への dequant 融合はない。

低rank枝の2回の SGEMM は FP32。中間 [M,32] から上射影を `beta=1` で主積の同じ領域に加算し、最後に bias と finite 検査を行う。製品の FP32 hidden とブロック残差はこの試験に接続していない。

**途中で見つけた誤り。** 入力、down、up の1要素を順に 2⁻¹⁰⁰、2⁻¹⁰⁰、2¹⁰⁰ とすると、初版の下射影は 2⁻²⁰⁰ を 0 に丸めた。実機で status=0、出力 0、参照 7.888609×10⁻³¹ を確認した。修正版は rank ごとに D/S の最大絶対値を [1,2) に移す2のべき乗を選び、U の対応列に逆数を掛ける。非ゼロの最小絶対値から積が FP32 の正規化範囲を下回り得る場合は保守的に range_loss とする。上記と符号を反転した指数の両例で出力誤差は 0。大小混在の下射影・上射影は status=2 で拒否した。最小値を別位置から取るため過剰拒否はあり得る。相殺を含む任意の和の無損失性は保証しない。

### 検査の順序と結果

1. [CPU](evidence/phase-4f.1a/cpu.json) で全 256 byte、符号、ゼロ、k=255/256 を確認した。明示的な FP64 符号行列で入力側と重み側の変換を照合し、最大差 3.11×10⁻¹⁵。補正枝の折込み前後は 4.17×10⁻¹⁷。nibble 反転、余分な 1/16、低rank 欠落・重複、smooth 二重適用、ConvRot 追加の6対照は全て閾値を超えた。
2. [GPU 小規模](evidence/phase-4f.1a/small.json) では M=17、N=31、K=512 を中心に展開した全 FP16 値を検算した。主枝のみ、補正のみ、bias のみ、全零、±90 の指数、最大・最小正の half scale、境界への正負の単位入力を含む。正常14件、異常30件。X、group scale、smooth、down、up、bias の NaN/±Inf、不正 scale、除算・復元・補正の overflow、入力・重み・出力の underflow を検査した。status は nonfinite=1、range_loss=2、invalid_scale=4、overflow=8 の OR。非ゼロなら出力を採用しない。
3. [代表 QKV](evidence/phase-4f.1a/first.json) の M=4096 を先行し、4射影 × 2形状 × 2形式を測定した。計測時の即時照合は 630 または 639 点。別起動の [全要素 FP64 照合](evidence/phase-4f.1a/exhaustive.json) は各形式 388,355,072 点。GPU の展開値や部分和を FP64 参照に流用していない。Graph で同じ入力を1回再生し、各計測組の eager 出力と全ビットが一致した。
4. 各点で `|誤差| ≤ 0.002 A + 10⁻⁶ |参照| + 10⁻⁴⁰`。A は両枝の各積の絶対値和と絶対 bias の和で、低rank は下・上とも絶対値を使う。[既存 A16 検査](../../../native/tests/volta/a16.cpp) を基に相対 L2 < 0.001 も要求した。実サイズでは追加で行別相対 L2 < 0.001、行別 cosine ≥ 0.99999、最大絶対誤差 ≤ 0.01 を確認。W4 の最悪行は相対 L2 **0.00029106 以下**、cosine **0.9999999576 以上**。点別上限の最大使用率は 1.335%。全零は絶対誤差 0。これらは今回の演算検査条件である。

| 射影 | M | N | K | W8 相対 L2 | W4 相対 L2 | W4 最大絶対誤差 |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 4096 | 21504 | 5376 | 0.00020768 | 0.00027411 | 0.001826 |
| QKV | 2278 | 21504 | 5376 | 0.00020768 | 0.00027360 | 0.001788 |
| out | 4096 | 5376 | 7168 | 0.00020776 | 0.00027321 | 0.002214 |
| out | 2278 | 5376 | 7168 | 0.00020758 | 0.00027356 | 0.002001 |
| FC1 | 4096 | 28672 | 5376 | 0.00020774 | 0.00027322 | 0.001739 |
| FC1 | 2278 | 28672 | 5376 | 0.00020786 | 0.00027402 | 0.001883 |
| FC2 | 4096 | 5376 | 14336 | 0.00020763 | 0.00027366 | 0.002593 |
| FC2 | 2278 | 5376 | 14336 | 0.00020759 | 0.00027324 | 0.002539 |

## 射影の時間と VRAM

sweet の Tesla V100 PCIe 32 GiB、SM70 のみ、driver 580.196.07、CUDA 12.9.86、cuBLASLt 12.9.2.10、GCC 14.3。既存 lock の下で前後の idle を確認した。初期の GPU 全体使用量は 764 MiB。clock、電力、環境設定は変更していない。

[CUDA Event の個票](evidence/phase-4f.1a/bench.json) を各形式30回ずつ集計した。単位は **ms、各区間の中央値**。合計は最初から最後までを直接計時した中央値で、各列の和とずれる。W8 は [製品の prepare/multiply](../../../native/src/kernels/linear/compat/a16.cu) の通常 policy で、binding 検査を含む。W4 は独立実装で half の相対損失 0.001 超を常時検査し、製品の binding 検査は未接続。実サイズの4射影に bias はない。転送、確保、初期探索は含めない。

| 射影 | M | 重み | 入力 | 展開 | TC GEMM | 低rank | FP32 出力 | 合計 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| QKV | 4096 | W8 | 0.886 | 0.655 | 11.408 | 0 | 1.274 | 14.222 |
| | | W4 | 0.444 | 0.442 | 11.514 | 1.388 | 1.824 | 15.613 |
| QKV | 2278 | W8 | 0.507 | 0.654 | 6.319 | 0 | 0.666 | 8.147 |
| | | W4 | 0.249 | 0.441 | 6.399 | 0.813 | 1.020 | 8.924 |
| out | 4096 | W8 | 1.145 | 0.224 | 3.780 | 0 | 0.263 | 5.407 |
| | | W4 | 0.599 | 0.152 | 3.870 | 0.602 | 0.465 | 5.689 |
| out | 2278 | W8 | 0.649 | 0.220 | 2.195 | 0 | 0.146 | 3.213 |
| | | W4 | 0.335 | 0.151 | 2.210 | 0.355 | 0.262 | 3.313 |
| FC1 | 4096 | W8 | 0.897 | 0.878 | 15.355 | 0 | 1.711 | 18.830 |
| | | W4 | 0.445 | 0.586 | 15.317 | 1.711 | 2.428 | 20.485 |
| FC1 | 2278 | W8 | 0.508 | 0.872 | 8.635 | 0 | 0.928 | 10.940 |
| | | W4 | 0.249 | 0.586 | 8.699 | 1.009 | 1.355 | 11.897 |
| FC2 | 4096 | W8 | 2.260 | 0.423 | 7.817 | 0 | 0.261 | 10.759 |
| | | W4 | 1.147 | 0.282 | 8.125 | 0.897 | 0.465 | 10.913 |
| FC2 | 2278 | W8 | 1.321 | 0.423 | 4.292 | 0 | 0.146 | 6.190 |
| | | W4 | 0.634 | 0.282 | 4.443 | 0.546 | 0.264 | 6.172 |

W4 は入力変換と展開の全8条件で短縮した。補正には因子の変換、指数判定、FP32 の下射影・上射影を含む。出力には主積の指数復元と、補正後の最終検査を含む。FC2 の端数での合計差 0.018 ms は [p10–p90 の変動](evidence/phase-4f.1a/summary.csv) より小さい。主積の論理速度は W4 が 77.70–82.44 TFLOP/s、W8 が 79.99–83.52 TFLOP/s。

[実行 symbol と SASS](evidence/phase-4f.1a/audit.json) は両形式の主積16件で `cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8` または `volta_s884gemm_fp16_256x128_ldg8_tn`。それぞれ 236、250 registers/thread。双方の SM70 機械語に `HMMA.884.F32.F32.STEP0..3` がある。FP32 補正の SGEMM 4種類を含め6種類で STL/LDL は 0。静的命令と起動記録の照合であり、実行命令数や利用率カウンタではない。[strict-hot](evidence/phase-4f.1a/build.log) は独立7、既存 A16 13 の計20 entry、spill 0。独立実装の最大は pack の48 registers/thread。小規模の [memcheck](evidence/phase-4f.1a/memcheck.log)、[initcheck](evidence/phase-4f.1a/initcheck.log)、[synccheck](evidence/phase-4f.1a/synccheck.log)、[racecheck](evidence/phase-4f.1a/racecheck.log) は errors、hazards とも 0。

### メモリの内訳

単位は MiB。対は **W8 → W4**。常駐は射影の実 payload、括弧内は重み確保直後の GPU 空き減少量。scratch は確保した一時領域の byte 数から換算した。右端は重み、入出力、status、scratch の全てを確保した時点の `cudaMemGetInfo` 差で、各区間の allocator 丸めを含む。測定点と確保サイズの違いに注意する。

| 射影 | 常駐（確保差） | 展開先共通 | scratch 4096 | scratch 2278 | 全確保差 4096 | 全確保差 2278 |
|---|---|---:|---|---|---|---|
| QKV | 110.33 → 57.64（112 → 58） | 220.5 | 294.86 → 298.39 | 276.20 → 279.52 | 830 → 780 | 624 → 572 |
| out | 36.77 → 19.44（38 → 20） | 73.5 | 161.61 → 163.58 | 136.74 → 138.49 | 398 → 382 | 286 → 270 |
| FC1 | 147.11 → 76.74（148 → 78） | 294 | 368.47 → 372.80 | 349.81 → 353.92 | 1052 → 986 | 794 → 728 |
| FC2 | 73.52 → 38.55（74 → 40） | 147 | 291.11 → 293.96 | 241.39 → 244.01 | 676 → 644 | 488 → 458 |

W4 の主要 scratch は FP16 [N,K]、FP16 [M,K]、共通の cuBLASLt 32 MiB 予約、FP32 因子 4×32×(N+K) B、FP32 [M,32] 最大 0.5 MiB、行指数・最小値と rank 指数。FC1 の M=4096 で追加は **4.33 MiB**。出力 [M,N] は1枚。FP16 展開先は1射影で破棄し、全層分を保持しない。W4 の全確保差が最大の条件は 986 MiB。これは独立試験の値である。

### 全尺への外挿

[4A の実行回数](phase-4a-report.md) は 30,950 行 = 4096×7 + 2278、50 block × 8 step。単独時間を T、展開区間を P とすると、1 block の各射影は `7 T4096 + T2278`。QKV と out だけ `6 P4096 + P2278` を引いて、展開を初回の1回にする。FC1 と FC2 は8回ずつ。合計 7,200 展開、12,800 主積。W4 の補正と最終処理は毎回含めた。

[集計コード](evidence/phase-4f.1a/summarize.py) と [外挿結果](evidence/phase-4f.1a/estimate.json) では、4射影合計が W8 **146.744 秒**、W4 **158.021 秒**。差分は入力 −7.75 秒、展開 −1.50 秒、主積 +1.43 秒、補正 +13.96 秒、出力 +5.09 秒程度。区間別中央値と合計の独立集計で差が出る。[4E の Dense 実測 435.748 秒](phase-4e-report.md) に合計の差を足すと **447.024 秒**。他の処理、同期、キャッシュ、ロード時間が変わらない場合の推定である。端数だけの速度を全体に使わず、Spark の実効時間にも適用していない。

重みの置換は `NK + 4N` B から `NK/2 + 2(NK/256 + K + 32K + 32N)` B。50 block 合算で 19,279,769,600 → 10,085,734,400 B、差は 9,194,035,200 B。その他を維持する仮定で [4B の台帳](w4a16-design.md) と一致する。[4E の Dense ピーク](phase-4e-report.md) 27,494 MiB と [4A 由来の Qwen 推定](w4a16-design.md) 23,582 MiB の差が 3.820 GiB。DiT・ロード・解放時の重複がこの Qwen 水準を超えれば削減量は小さくなる。8 GiB 予約時の余裕は4Aの背景負荷で約62 MiBしかなく、成功を予断できない。

### 再実行と回帰

別の作業ディレクトリで [run.sh](evidence/phase-4f.1a/run.sh) を通し、[2回目の実測](evidence/phase-4f.1a/replay/summary.csv) を採った。[CPU・小規模・全要素の数値、SASS、Sanitizer の8ファイル](evidence/phase-4f.1a/replay/identical.sha256) は初回と一致した。[再外挿](evidence/phase-4f.1a/replay/estimate.json) は W8 146.807 秒、W4 156.634 秒、Dense 増加 **9.83 秒、2.26%**。初回との差の大半は主積の時間差が +1.43 秒から +0.11 秒に動いたことによる。2試行の推定値は信頼区間を表さない。

基点と同じ製品ソースに対し、[CPU CTest 13/13](evidence/phase-4f.1a/cpu-tests.log) と [volta_a16 1/1](evidence/phase-4f.1a/a16.log) を実行し、skip なし。既存 W8A16、W16A16、C API、CLI、build 設定の変更はない。製品の全 GPU 回帰と生成品質の判定は対象外。4E 以前からの既知の精度課題も継続扱いとする。

製品ビルド全体の [strict-hot 再検査](evidence/phase-4f.1a/base-spills.log) は 277 entry で hot 0、既存の cold 許可2件。style_scan（tests 含む strict）と perf_lint（strict）の規則違反は 0。既存の同名 helper 等の参考出力は残る。

## 4F.1B の製品統合案

共通の H3 Pipeline、Request、sampler、Block、配置計画、Arena を使う。独立試験の Python、ctypes 用入口や GPU 計時は製品に取り込まない。最初は同一 Eros 由来の main 50 block、group 256、rank 32 を対象とし、Refiner は従来の W8、condition は W16 とする。

1. **入口と検証**　[stored_formats](../../../native/src/models/h3/checkpoint.cpp) で unprefixed root と block index を検査し、共通の `.weight` 判定より先に self-contained W4 schema を識別する。`tela_w4a4_v1`、`self_contained=true`、`hadamard=walsh`、`symmetric_7=False`、group と rank を検査する。[本家の rank は最大値](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/models/h3/dit_quantize.cpp#L380-L393) なので実 tensor 200 組の dtype、N/K、実 rank、group、byte 範囲、重複、finite、scale 正値も確認する。対応する5項だけを許可し、余分な LoRA・basis・ConvRot・旧 weight/scale・欠損・混在は配置前に拒否する。モデル系統と変換 manifest も照合し、公開 Ref2VA と Eros を取り違えない。
2. **保存と配置**　[ProjectionFormats と WeightStorage](../../../native/src/models/h3/dit.h) に紐付けた検証済み layout で main、refiner、condition を区別する。形状、disk scale の向き、D の未折込みを明示する。[stored_bytes](../../../native/src/kernels/linear/linear.h) は現在 W8/W16 専用。[dit_store.cpp](../../../native/src/models/h3/dit_store.cpp) の load_stored_linear、upload_linear_stored、borrow の各入口を `.weight` 解決前に分岐し、plan_blocks、plan_dit_residency と実配置で同じ Bump の measure/place、256 B alignment、overflow 検査を共有する。既存 rebase_linear は5ポインタを移せる。ring は別 slot に5領域を揃え、upload 完了後にのみ公開する。部分確保・転送失敗は drain 後に破棄する。
3. **dispatch と scratch**　[profile](../../../native/src/gpu/profile.cpp) と [pick_block](../../../native/src/gpu/capability.cpp) で SM70 の認定済み `Format::int4` と新しい `Path::w4a16` の組だけを許す。modern 側の汎用判定から新 Path を除き、既存 W4A8・W8・W16 を維持する。[dense.cpp](../../../native/src/models/h3/dense.cpp) の scratch_bytes は現在空の backend で寸法を測り、Block は非 I8 を 2NK B としている。[prepare_dit_plan](../../../native/src/models/h3/dit_fp32.cpp) から [実行時の Workspace](../../../native/src/models/h3/dit_render_fp32.cpp)、Block、[nn::f32::Linear](../../../native/src/nn/f32/linear.cpp) まで同じ layout を渡し、5領域と出力、scratch、status の範囲・非重複を検証する。外部 branch は拒否を維持。[slice_rows](../../../native/src/kernels/linear/linear.cpp) は転置済み scale を前提にするため、そのまま適用しない。初期は非分割で扱い、必要時に disk の行 offset を `row_begin × K/256` とする。
4. **一時領域と cache**　展開は1回の Linear 内のみ。QKV/out は同じ snapshot を全 chunk で使い、FC1/FC2 の切替時は出力確定まで slot を保護する。補正用因子と中間は同一 stream の上射影完了後に再利用する。永続 cache は packed と検証済み metadata まで。既存 cuBLASLt の計画 cache を共有し、重みの識別には checkpoint hash、層・射影、layout、group/rank、座標、数値 policy、device、owner、version、arena generation、ring slot 世代を含める。同じアドレスの再利用を hit としない。再読込み、切替、cancel、再計画で binding と Graph を無効化する。
5. **公開面と切戻し**　[engine/options.cpp](../../../native/src/engine/options.cpp) で `--quant dit=w4a16` を明示選択にする案。[C API](../../../native/include/tela/engine.h) は既存の文字列 option を共有し、公開構造体や関数は追加しない。open と set の検証、[実行メタデータ](../../../native/src/models/h3/pipeline.cpp) の W16 表示分岐、[raw と保存 Request](../../../native/src/models/h3/pipeline/volta.cpp) の check_sampler、check_weights、check_inputs、prepare_request を揃える。CFG1、対象の text INT8、Ref2VA の Graph off など既存制約を維持する。不整合は明示エラー。切戻しは処理を drain してエンジンを開き直し、元の Eros INT8 と従来の `--quant dit=int8` を対で復元する。W16 は対応する元 checkpoint と設定を使う。
6. **段階判定**　schema 破損試験、同一 Eros の1射影、1 block、全 block の順に進める。既存 normal/diagnostic/strict の status、警告、異常出力、同じ binding での失敗後再試行、cache 失効と stale pointer、resident/ring、OOM、cancel を確認する。今回の retry は再確保後であり同じ lease の復旧は未検証。Eros 変換前後の層別誤差と GPU 演算誤差を分け、同一条件の全尺で latent、映像、音声、速度、プロセスピークと共存を評価する。品質基準は依頼者と確定する。新規モデル取得や環境変更が必要なら目的と容量を提示して個別承認を得る。

4F.1B の実装、4F.2 以降の作業は未着手。
