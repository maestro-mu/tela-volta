# Phase 4C.2C　Spark-H3 の指数補正と数値 policy

2026年12月14日 JST、sweet、Tesla V100 PCIe 32 GiB、SM70、CUDA 12.9.86、driver 580.196.07、GCC 14.3。開始時の feature/volta-optimization と GitHub は [4C.2B 完了点 eda0e6b](https://github.com/maestro-mu/tela-volta/tree/eda0e6b020d75bfccc6d31ce266ce5380551b147) で一致。専用 worktree の変更を docs/volta/optimization に限定した。[再現手順](evidence/phase-4c.2c/README.md) ・ [監査結果](evidence/phase-4c.2c/audit.log) ・ [計画](implementation-plan.md)

**実モデルの 36 組すべてが normal で Sparse を実行し、同一 operand の局所条件に合格した。strict は全 36 組を拒否した。** 変換前の FP32 に対する精度を、変換後の GPU と Oracle の一致だけでは保証できない。しきい値は変えていない。診断のコスト、実入力の変換損失、選択による近似誤差を以下で分ける。製品の共有 DiT、TextStates、Dense、loader、pipeline、外部依存、ビルド定義は変更していない。

## 1　復元する時点と出力の所有者

[compat.h](../../../native/src/kernels/attn/compat.h) と [component.cpp](../../../native/src/kernels/attn/compat/component.cpp) は shape、scale、policy、診断先、入力・出力・scratch の契約を持つ。[component.h](../../../native/src/kernels/attn/compat/component.h) の Execution と Buffers、[numeric.cuh](../../../native/src/kernels/attn/compat/numeric.cuh) の scaled、scale_summary、quality をそのまま用いた。[share.py](evidence/phase-4c.2c/share.py) は固定 Git blob から [prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) の exponent、narrow、quantize_rows、quantize_values、error_budget、finish と [leaf.cu](../../../native/src/kernels/attn/compat/leaf.cu) の Softmax を切り出し、独立した [l0.cu](evidence/phase-4c.2c/l0.cu) と同じ翻訳単位でコンパイルする。

- 入力は変換済みの有効な FP32 行。Q/K は行・head、V は head ごとに、有限 peak が 32 超または 0 より大きく 2⁻¹⁰ 未満のときだけ e = frexp の指数 − 5 とする。ldexpf(x,−e) を half 最近接偶数に丸める。0 と両閾値そのものは e=0。非有限は bit 4 を立ててから該当要素を中立化する。
- Dense の full は全 Q/K 指数 0、mixed_full は補正不要 head を担当する。semantic は scale の仮数と指数で各内積を復元し、必要なときに診断も行う。V 指数は Q/K の補正判定に入らない。Dense の check_output は既に semantic 側で V を復元した head を除外する。Spark では全 head の V 復元を統合後にそろえるため [restore_values と check_result](evidence/phase-4c.2c/scaled.cuh) に分けた。
- 一つの CTA は 64 query × 1 head。Q/K 指数 0 では [4C.2A の FloatSparse](evidence/phase-4c.2a/mask.cuh) と同じ K64 演算、FP32 出力、mi × ln 2 + log(s_prime) を使用する。V だけの補正でも同じ。Q/K 補正 head の selected は count と昇順 ID の選択先だけを読み、末尾の有効長を使う。各有効 score に ldexpf(dot × mantissa, eQ + eK + scale_e) を適用し、その後に online Softmax と FP16 確率 × FP16 V の FP32 積和を行う。
- CPU が事前に作った指数表は不要な起動を省くためのヒントと照合用。実際の計算は GPU が決めた指数を使う。全 Q/K、V、使用時の KS を照合し、不一致は bit 1。fast と selected の書込み担当は device 上で排他とし、head 別の担当 CTA 数を検査する。diagnostic と strict では高速 head も確率誤差の測定のために selected を再計算するが、O と LSE を書く担当は 1 経路だけである。
- 入力は Batch 1、Q/K/V が同数の 1～56 heads、d=128、1～30,950 有効行、連続した末尾 padding、既知の CPU mask に限る。空 mask、不正 ID・補集合、範囲外 shape は host で拒否する。任意 segment、重み、causal、GQA、先頭以外の batch は本試験の API に含めない。Dense fallback は実装しておらず、発生 0 head、計時対象なし。

### Summary の指数と bias

[4C.1 の FP64 生成](evidence/phase-4c.1/oracle.py) と [4C.2B の定義](phase-4c.2b-report.md) を維持した。タイル内の有効行だけで uᵢ=a·kᵢ/√128、Lₜ=logsumexp(u)、pᵢ=exp(uᵢ−Lₜ) とし、K̄ と V̄ は p による加重平均。自然対数 bias は Lₜ−a·K̄/√128 を丸める前の K̄ で求めてから FP32 にする。CPU で生成した FP64 代表を GPU で operand に変換する。

1. K̄ は代表・head ごとに独自の peak と指数 eKS を求め、2⁻ᵉᴷˢ 倍して FP16 に丸める。V̄ は元の V と同じ eV を使う。padding の代表は読み飛ばし、PV 用の無効列は 0 にする。
2. [merge_scaled](evidence/phase-4c.2c/merge.cuh) は zₜ=dot(Qₕ,K̄ₕ)×2^(eQ+eKS)/√128 + bias を計算する。指数和 0 では従来の fmaf を維持する。元 K の指数は K̄ へ転用せず、bias に指数を掛けない。補正・診断とも不要なら [4C.2B の add_summary](evidence/phase-4c.2b/summary.cuh) を直接呼ぶ。
3. Exact の自然対数 LSE と未選択代表の z の最大値を m とする。w=exp(LSE_exact−m)、sₜ=exp(zₜ−m)、D=w+Σsₜ として、O=(w O_exact + Σsₜ V̄_scaled)/D、LSE=m+log(D)。分母は FP32、代表の PV 入力のみ s を half に丸める。O の全成分に最後に一度だけ 2^eV を復元し、LSE はそのまま保持する。全選択行は統合を飛ばし、全選択ジョブでは代表の転送・変換・診断・統合を起動しない。
4. 129 行の [KS 単独対照](evidence/phase-4c.2c/controls.py) では Q の符号を反転させて anchor を 0 に保ち、K の相殺で 2 代表だけ eKS≠0 とした。eKS を省く誤実装の FP64 対照では LSE 差 42.9771。正しい GPU は 4.01×10⁻⁷。強い正負の logit で Exact と Summary がそれぞれ支配的になる対照も合格した。[個票](evidence/phase-4c.2c/controls-error.csv)

## 2　数値 policy と異常時の契約

[Dense の上限評価](../../../native/src/kernels/attn/compat/prepare.cu) は Q/K の復元ノルムと変換誤差、128 項の FP32 丸めを使い、logit 誤差 > 0.01 またはその V peak 倍 > 0.05 を precision_loss とする。Spark も元 K 全行の保守的な評価を継続する。追加の summary_budget は K̄ の復元ノルムと誤差の最大、FP64→FP32 bias の絶対誤差、加算の丸め上限を同じ単位で評価する。計算前の上限が FLT_MAX を超える場合は Dense と同様に strict で arithmetic_overflow、diagnostic で precision_loss。実際の overflow は全 policy で致命的である。

V と V̄ は復元値の相対差 > 2⁻¹⁰ を conversion_loss、最大絶対差 > 0.001 を precision_loss とする。Exact は元の online 再スケール付き P16 丸めと exp の誤差評価を使う。統合時は Exact 相対誤差 × w と代表側の未正規化丸め誤差を足し、D で割って元の V peak を掛け、0.01 超を検出する。高速 head の診断は Dense と同様、別の演算順で行う推定である。近似による B−A はこれらの診断に加えない。

| 条件 | normal | diagnostic | strict |
|---|---|---|---|
| 正常 | 0 | 0 | 0 |
| 不正指数、非有限入力、実 overflow | admission 1、4、32 | 同左 | 同左 |
| 変換損失、精度損失 | 品質 bit 省略 | warnings 16、64 | admission 16、64 |
| 失敗時 | 全有効出力と LSE を NaN に置換 | 同左 | 同左 |

ビットは OR 合成。invalid_weight=2、transform_overflow=8 は既存定義を保持し、重みと前段変換を受けない本体では生成しない。有効 LSE は ±Inf も拒否する。padding は番兵を保つ。失敗時もこの計測版は診断を最後まで継続し、finish が結果を無効化する。拒否時の時間は有効な Attention の速度に数えない。

[事前定義](evidence/phase-4c.2c/jobs.py) の 24 条件 × 3 policy と同一 scratch 再試行 3 件の [計 75 件](evidence/phase-4c.2c/policy.csv) は期待値に一致した。Q/K/V の NaN・±Inf、代表と bias の異常、指数、underflow、QK と代表の復元 overflow、最終復元時の overflow、P16 単独損失、出力と LSE への異常注入を含む。さらに [faults.cu](evidence/phase-4c.2c/faults.cu) で壊れた Exact LSE による分母異常、変換後の代表 V への Inf 注入、正常値への復帰を各 policy で実行し [9 件一致](evidence/phase-4c.2c/faults.csv)。正常な scaled V の範囲で PV の自然な overflow が発生したという意味ではない。

## 3　独立参照とビット回帰

[比較プログラム](evidence/phase-4c.2c/compare_scaled.py) の A は FP32 入力を元の engine 順へ戻した FP64 Dense、B は元の FP32 行と FP64 代表・bias を使う Spark。C は GPU から回収した FP16 Q/K/V、代表 K/V、指数、FP32 bias を FP64 で復元し、選択行と未選択代表を連結した一括 Softmax。Q/K/V だけを置換した中間参照も計算した。4C.2B の B は Mask-only、C は今回の B を指すので、比較名を明記した。

| 同一 operand 比較 | 群数 | 最大相対 L2 | 最小 cosine | 最大絶対差 | 最大 LSE 差 |
|---|---:|---:|---:|---:|---:|
| 合成、全零・subnormal 別枠 | 2,912 | 0.00059206 | 0.999999965 | 0.004224 | 0.002483 |
| 実モデル、従来 4 modality | 144 | 0.00081860 | 0.999999951 | 0.093249 | 0.001630 |
| 実モデル、映像分割 2 群を含む合計 | 216 | 0.00081860 | 0.999999892 | 0.093249 | 0.001630 |

[集計](evidence/phase-4c.2c/numeric.json) の未達は 0。相対 L2 ≤ 0.002、cosine ≥ 0.99999、最大絶対差 ≤ 0.01 × max(1, 参照ピーク)、自然対数 LSE 最大絶対差 ≤ 0.01 を群ごとに適用した。最大絶対差の群は step 7、block 49、head 55 の映像、参照ピーク 89.033。全零 2 群は出力 0 と LSE、subnormal 2 群は別集計で合格。非有限の正常出力、ID・指数・担当 head の不一致、sink 欠落、補集合の重複・欠落は 0。条件により重なる行を含み、群の総数を独立な標本数とは扱わない。

手計算、63/64/65、127/128/129、全零、734、1,140、4,097、30,950 行の [旧 12 fixture](evidence/phase-4c.2c/synth-coverage.csv) は 4C.2B の保存済み S と O・LSE が延べ **10,463,424 行すべてビット一致**。全試験の normal 有効行 21,979,404 件を有限性検査し、padding 21,748 行で出力の上書きなし。全尺相当は head あたり層化抽出 24 行、その他は全行を全有効 key で比較した。境界 fixture は ±0、閾値の隣接 float、Q のみ、K のみ、V のみ、行間の正負指数、head 間の指数差を含む。[合成個票](evidence/phase-4c.2c/synth-error.csv) ・ [全 Q/K 補正](evidence/phase-4c.2c/pair-error.csv)

## 4　実モデル 36 組の結果

赤いマグカップ Ref2VA、Eros-Max v1.0 orthfix INT8、640×1152、141 frames、24 fps、LCM 8、CFG 1、Shift 12/3。[4C.2B の保存入力](evidence/phase-4c.2b/capture.json) を sweet 内で再使用し、全尺生成は行っていない。step 2/7、block 0/24/40/45/48/49、head 0/27/55 は 0 始まり。[行写像のハッシュ、抽出行、指数分布](evidence/phase-4c.2b/quality.json) と原データの行別指数を照合した。各組を独立に実行し、CPU で Top-K 20% の同じ規則から mask と代表を生成した。映像 472 タイルから 94 個を選択し、混合を含む 12 sink タイルを追加する。sink query は全 484 タイルを参照する。末尾は有効 38 行。

| 出力担当 | 組数 | 確認結果 |
|---|---:|---|
| A　Q/K=0、V=0 | 6 | block 0 |
| B　Q/K=0、V≠0 | 25 | block 24、40 各 6、45 の 3、48 の 6、49 の 4。step 7 block 48 head 55 の eV=5 |
| C　Q/K≠0、V=0 | 0 | 合成で検証 |
| D　Q/K≠0、V≠0 | 5 | block 45 head 27 の両 step は Q が各 25,996 / 28,612 行、K が全行、KS が全 484 代表で補正。step 2 block 45 head 0 は K 2 行。block 49 head 55 は K が各 2 / 3 行 |

[実行 status](evidence/phase-4c.2c/numeric.csv) と [担当・変換誤差](evidence/phase-4c.2c/diagnostics.csv) で normal は 36/36 実行、未達 0、拒否 0、fallback 0。diagnostic は 36/36 で warnings=80、normal と全出力・LSE 一致。strict は 36/36 で admission=80、出力無効、成功 0。全組で元の V に相対差の超過があり合計 681 要素、各組の最大絶対差も 0.001 超であった。この二つだけで 16|64 の十分な原因になる。代表 V でも 14 組計 18 要素の相対差超過を確認した。0 へ丸められた要素は双方 0。これらは選んだ 36 組に限り、全 50 blocks・56 heads の率には換算しない。

### 数値実装と近似を分けた結果

[実モデル個票](evidence/phase-4c.2c/real-error.csv) の Q/K/V 変換だけの最大相対 L2 は 0.003178、最大 LSE 差は 0.40910。代表と bias の追加変換はそれぞれ 0.0001160、0.000834。特に block 45 head 27 の変換差が大きい。これは異なる operand の比較であり、同一 operand の合格で解消されない。[確率丸め対照](evidence/phase-4c.2c/real-rounding.csv) では全 864 抽出 query の C を分母にして Exact P16 が 3.041×10⁻⁵、代表 P16 が 1.681×10⁻⁶、合計 3.045×10⁻⁵、GPU−C が 1.009×10⁻⁴、P16 差を引いた残差が 9.686×10⁻⁵。残差には積和、指数復元、exp、還元順、分割統合、丸めの相互作用を含む。

| 1 組あたりの抽出行 | Mask-only 相対 L2 中央値 | Spark 相対 L2 中央値 | Spark cosine 中央値 | 選択質量中央値 |
|---|---:|---:|---:|---:|
| 映像全 9 行、旧集計と一致 | 0.044270 | 0.017169 | 0.999870 | 92.58% |
| 純 Sparse 映像 7 行 | 0.050551 | 0.019385 | 0.999829 | 90.46% |
| 混合 sink 内映像 2 行 | 5.83×10⁻¹⁵ | 5.83×10⁻¹⁵ | 1 | 100% |
| Text 5 行 | 6.84×10⁻¹⁵ | 6.84×10⁻¹⁵ | 1 | 100% |
| Sheet 5 行 | 4.78×10⁻¹⁵ | 4.78×10⁻¹⁵ | 1 | 100% |
| Audio 5 行 | 8.19×10⁻¹⁵ | 8.19×10⁻¹⁵ | 1 | 100% |

[36 組の個票](evidence/phase-4c.2c/real-quality.csv) と [集計](evidence/phase-4c.2c/quality.json)。FP64 Dense に対し純映像は 33/36 組で改善。最大は step 2 block 40 head 0 の 0.261915。全尺生成の受入基準は設定していない。

## 5　通常計時とメモリ

全尺相当、Batch 1、30,950 × 56 × 128、Top-K 20%＋sink。2 回 warm-up 後 11 回の CUDA Event 中央値、単位 ms。[全 13 条件](evidence/phase-4c.2c/performance.csv) の各列は独立の中央値。本体は Exact と Summary。合計は GPU 上の初期化、入力検査・量子化・指数照合、選択と統合、V 復元、有限性と出力担当検査、finish を含む。CPU での並べ替え・選択・代表生成、転送、割当、検査用の読戻しと保存は含めない。

| 条件 | fast / semantic | kernel | 変換等 | Exact | Summary | V 復元 | 検査 | finish | 本体 | 合計 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 指数 0 | 56 / 0 | 10 | 29.040 | 220.217 | 35.669 | 0 | 1.457 | 3.686 | 255.883 | 290.096 |
| V のみ | 56 / 0 | 11 | 30.021 | 220.524 | 35.672 | 2.423 | 1.459 | 3.687 | 256.195 | 293.797 |
| Q 行補正 | 0 / 56 | 11 | 29.263 | 516.863 | 48.005 | 0 | 1.461 | 3.683 | 564.868 | 599.202 |
| Q/K 全行と全 KS | 0 / 56 | 11 | 29.591 | 515.514 | 48.109 | 0 | 1.457 | 3.703 | 563.635 | 598.437 |
| A/B/C/D 各 14 | 28 / 28 | 12 | 29.946 | 368.564 | 45.339 | 1.230 | 1.457 | 3.684 | 413.933 | 450.204 |
| 同じ混在、diagnostic | 28 / 28 | 14 | 40.336 | 633.740 | 46.896 | 1.230 | 1.459 | 3.685 | 680.626 | 727.382 |
| 同じ混在、strict 拒否 | 28 / 28 | 14 | 40.282 | 633.051 | 46.886 | 1.230 | 1.458 | 3.019 | 679.903 | 725.722 |

[通常計時](evidence/phase-4c.2c/bench.csv) の指数 0 本体は前回 255.580 ms 比 +0.303 ms（+0.12%）。Exact は 219.941 ms 比 +0.276 ms。V のみは入力 V を 32 倍、Q 行補正は Q を 32 倍、K を 1/32 倍した。追加の [pair](evidence/phase-4c.2c/timed.csv) は Q を 2¹⁴ 倍、K を 2⁻¹⁴ 倍し、元の mask と一致することを確認した。Q/K の指数復元は各 score の Softmax 前に組み込まれるため、単独 kernel 時間はない。経路差には K/V の読出しや Softmax 実装の違いも入る。kernel 数は明示的な起動数で、memset や Event を除く。

全 head 高速の二進分数対照 clean は V̄ の小さい成分で strict=16 となった。V に 0.5 を加えた [positive 対照](evidence/phase-4c.2c/accepted.csv) では全 policy が受理し、合計は normal 289.663、diagnostic 835.114、strict 834.109 ms。診断用の高速 head 再計算が大きい。基準を緩める高速化は行っていない。

[割当](evidence/phase-4c.2c/bench.memory) は入力等を含め normal 5,656.57 MiB、診断時 5,716.92 MiB。cudaMemGetInfo の割当前後差は 5,670 / 5,732 MiB。scratch は 2,196.30 / 2,256.65 MiB で、FP16 Q/K/V 1,270.50 MiB、反復のため入力 Q を保持する独立 FP32 出力 stage、ID 等 50.15 MiB、代表・bias・bitmap・KS 指数 15.43 MiB を含む。診断用に約 60.35 MiB 増える。前回の代表領域 15.32 MiB から KS 指数分が増えた。CPU 作成の FP64 代表とヒントは総割当に含め、scratch 外とした。製品での Q 再利用やピーク削減は未検証。

## 6　命令、性能カウンタ、回帰

[build](evidence/phase-4c.2c/build.log) ・ [SASS](evidence/phase-4c.2c/sass.log) ・ [strict-hot](evidence/phase-4c.2c/spills.json)。20 kernel の hot/cold spill と LDL/STL は 0。Attention の 6 実体で HMMA.884.F32 を確認した。fast は 222 registers/thread、selected は通常 201、診断 203、動的 shared は各 26,112 B、診断のみ静的 256 B を追加。add_summary と merge_scaled 両版は 224 registers/thread、静的 47,744 B。いずれも 128 threads、2 CTA/SM、理論 occupancy 12.5%。nvcc の旧 arch 将来廃止警告あり。

[実行ファイル確認](evidence/phase-4c.2c/provenance.log) 後に [限定 sudo](evidence/phase-4c.2c/counters.sh) で Nsight Compute 2025.2.1 の kernel replay を実行した。[72 指標](evidence/phase-4c.2c/counters.csv) の抜粋。各 1 起動。clock-control none、cache-control all。通常計時とは分離した。

| 対象 | Tensor % | HMMA 百万 | occupancy % | eligible / cycle | long scoreboard % | DRAM 読 / 書 GB | L2 hit % | shared % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 指数 0 Exact | 26.28 | 12,808 | 12.48 | 0.39 | 44.66 | 85.686 / 0.897 | 38.51 | 34.38 |
| V のみ Exact | 26.48 | 12,808 | 12.48 | 0.40 | 44.24 | 86.028 / 0.897 | 38.04 | 34.64 |
| V 復元 | 0 | 0 | 98.15 | 0.30 | 93.99 | 0.887 / 0.886 | 50.02 | 0.17 |
| Q 行補正 selected | 11.26 | 12,808 | 12.49 | 0.28 | 50.23 | 142.047 / 1.102 | 19.79 | 14.49 |
| 指数 0 代表 | 10.61 | 839 | 12.44 | 0.20 | 43.30 | 1.322 / 0.872 | 94.82 | 10.17 |
| Q 行補正 代表 | 7.88 | 839 | 12.45 | 0.21 | 37.50 | 1.431 / 0.872 | 94.85 | 7.56 |

全対象で local 命令は 0。V のみでは高速経路の HMMA 数を維持した。selected は同じ HMMA 数で DRAM 読出しが約 1.66 倍、L2 hit と eligible が低下した。指数補正自体の時間とメモリ待ちをこの表だけで分離できない。局所性改善は 4C.2F 以降に残す。

[Sanitizer](evidence/phase-4c.2c/sanitize.log) は境界・部分 tile、normal と診断、指数不正、overflow、非有限、再試行で memcheck、initcheck、synccheck 各 0 errors、racecheck 0 hazards。[追加異常試験](evidence/phase-4c.2c/faults.log) も memcheck 0。[Oracle 8 件](evidence/phase-4c.2c/oracle.log) と [Summary 4 件](evidence/phase-4c.2c/summary.log)、既設の 4C.2B SM70 Release ビルドで [CPU 13 件](evidence/phase-4c.2c/cpu.log) と [volta_component](evidence/phase-4c.2c/focused.log) を再実行し合格。独立ベンチは新規ビルド、製品の再ビルドはしていない。[perf_lint](evidence/phase-4c.2c/perf.log) は違反 0。[style_scan](evidence/phase-4c.2c/style.log) は増分対象 0 で新規コードの全面検査には数えない。共通 lock 下で実行し、[終了確認](evidence/phase-4c.2c/final.log) は使用 736 MiB、GPU 使用率 0%、実験プロセスなし。開始時の常駐ジョブを停止していない。

## 7　未達と次の判断

- 実モデルの strict 受理は 0/36。既存の V 変換だけでも超過する。block 45 の Q/K 変換差と併せ、表現方式や許容条件を変える場合は独立した提案と承認が必要。normal の成功を strict の成功に置き換えない。
- 4C.2D が承認された場合は、今回の固定 CPU mask・FP64 代表・丸め前 bias を比較対象にして GPU 生成との差を測る。KS 単独対照、V 共通指数、純映像と混合 sink の別集計を残す。製品側の寿命設計、任意入力の dispatch、診断再計算の削減、局所性、全尺の生成品質と時間は未解決。
- 本家調査基準は [2ec10aa](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark)。[従来の優先順位](implementation-plan.md) を維持する。GPU Routing、GPU Summary 生成、GPU Reblock、CUDA Graph、DiT 統合には進んでいない。ChatGPT による技術レビューと依頼者の承認を待つ。
