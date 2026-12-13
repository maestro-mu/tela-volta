# Phase 3B.3-3.1　Refiner が strict で停止する原因

2026-12-13 JST。対象は `maestro-mu/tela-volta` の `feature/volta-ref2va`、測定起点は `12c579ffcb021507ab6011cbe0459727612b161f`。[再現手順と証拠一覧](evidence/phase-3b.3-3.1/README.md)

## 結論と判断案

**最初の拒否は入力によって異なる。** Native T2VA は Block 0 より前の文章投影、Ref2VA は Block 0 の Attention の V 変換で停止条件が成立した。どちらも有限値を FP16 に丸めたときの精度検査が起点だった。strict が無効な出力に書く NaN が後続演算にも渡り、終了時には非有限値や overflow のビットも立った。

| 固定入力 | 最初の演算と観測値 | strict の最終値（Linear / Attention / Epilogue） |
| --- | --- | --- |
| A　Native T2VA | `condition_proj` の行 0、入力列 2837。A16 の `range_loss=2`。この段階に head はない | 11 / 124 / 2 |
| B　Ref2VA | `token_refiner.blocks.0` の `quantize_values`。V の相対誤差超過 5 要素、絶対誤差超過が全 56 head。admission は 0 → 80 | 9 / 124 / 2 |

**今回の 2 入力の局所演算は分類 B（保守的な拒否）** と判断する。実際の丸め誤差はある。独立 FP64 に対する最大行相対 L2 は Linear で 0.0003961 未満、Attention で 0.000975 未満。いずれも従来の 0.004 以内で、要素別・head 別・LSE の基準にも違反はなかった。集計の OR と poison はソースどおりで、分類 C を示す不整合は見つからなかった。

**strict は両入力とも不合格のまま。** 製品コード、閾値、通常経路は変更していない。局所精度については数値演算の変更を急ぐ根拠が弱い。拒否理由を記録する改善を優先し、strict の扱いを明示して保留する案を推す。全尺の画質・音質への影響は未判定（分類 E）。Phase 3B.3-4 への移行には依頼者の判断を要する。

## 1. 入力と再現範囲

[前々回の Native 状態](phase-3b.3-2-report.md)と[前回の固定入力](evidence/phase-3b.3-3/fixture-manifest.json)を使用した。今回 sweet で実ファイル全体・文章 payload・形状・finite を照合した。[identity.json](evidence/phase-3b.3-3.1/identity.json)にモデル各 tensor の型・形状、tag の hash と行番号も記録した。

| 対象 | SHA256 |
| --- | --- |
| Eros-Max INT8 orthfix、20,197,375,632 bytes | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| A　保存済み probe ファイル | `98469d40b56d269aa5368a75168b19d7343db9eedb314772e8cdff273c144da3` |
| A　FP32 [91,5120] | `8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770` |
| B　保存済み conditioning ファイル | `a17cbc8a7e9e4672049374b328579e7ef92a2452c586bcfdb702e97f134fd5b6` |
| B　FP32 [180,5120] | `d1f96b324d4aecb90daef8244369ca0848174384b17af6a9686c25765e8ceece` |

A は toy boat、B は既存の赤い mug の ComfyUI 由来状態で Vision tag は行 6〜67 の 62 行。番号はすべて 0 起点。元の生成条件は [T2VA 基準](baseline-manifest.md)と[前回報告](phase-3b.3-3-report.md)に従う。今回は Encoder、画像入力、ノイズ生成を実行していない。

sweet の Tesla V100 PCIe 32 GB、SM70、CUDA 12.9、GCC 14 で、[前回の probe](evidence/phase-3b.3-3/refiner-probe.cpp)から実際の `denoise → run_trajectory` を呼んだ。調査用コピーでは DiT の常駐 block 数を 0 にし、Refiner の最終 norm と status 検査までで終了する。文章の行順を維持し、参照画像の行配置は使わない。B の通常出力は前回の[全尺 Request の refined payload](evidence/phase-3b.3-3/full-tensor-comparison.json)と SHA256 が一致した。

以前の [A 旧版](evidence/phase-3b.3-3/t2va-refiner-old-strict.log)・[B 旧版](evidence/phase-3b.3-3/refiner-old-strict.log)も Refiner で停止した。旧版ログから個別ビットまでは確定できない。今回の終了値は [A 現行](evidence/phase-3b.3-3/t2va-refiner-current-strict.log)・[B 現行](evidence/phase-3b.3-3/refiner-current-strict.log)・[B 短尺 strict](evidence/phase-3b.3-3/short-final-strict.log)と整合する。[B diagnostic](evidence/phase-3b.3-3/refiner-current-diagnostic.log)と[短尺 diagnostic](evidence/phase-3b.3-3/short-final-diagnostic.log)の 82 も再現した。検証済み T2VA `6b3d916`、Phase 3B.3-2 終端 `d8f6a88` と今回の間で `dense.{h,cpp}`、`nn/f32`、A16・Attention compat と FP32 Norm の対象ソースに差分はない。新しい Ref2VA 行配置に起因する証拠はない。

## 2. Status の読み方と最初の異常

[trajectory.cpp](../../../native/src/models/h3/trajectory.cpp) が [Workspace](../../../native/src/models/h3/dense.h) を共有する。[dense.cpp](../../../native/src/models/h3/dense.cpp) と [Linear](../../../native/src/nn/f32/linear.cpp) で使う device 上の 6 個の unsigned は次の順序を持つ。[capture.log](evidence/phase-3b.3-3.1/capture.log) の `state` 行も同じ順序である。

| 添字 | 内容 | 寿命 |
| --- | --- | --- |
| 0 / 1 / 2 | `Status.linear / attention / epilogue` | Refiner 内で各系統を OR。いずれか非 0 なら `Status::ok()` が偽 |
| 3 | `Status.warnings` | Linear と Attention の quality bit の OR |
| 4 / 5 | `Execution.operation / diagnostic`、Attention では `Request.admission / warnings` | Linear または Attention の開始時にゼロ化。終了後に `norm::f32::accumulate` で対応先へ OR。Norm 中には直前の値が残る |

`Workspace::finish` は先頭 4 個を回収する。Epilogue は直接添字 2 に書く。[Policy](../../../native/src/kernels/common/numeric.h) の normal は追加精度検査を省略し、diagnostic は精度ビットを警告へ送って計算を続ける。strict は精度ビットも拒否に使う。無効な入力や実 overflow などは全モードで検査する。normal の警告 0 は精度検査の合格を表さない。

| 系統・定義 | ビットと symbol | 発生条件 |
| --- | --- | --- |
| [A16 Status](../../../native/src/kernels/linear/compat/a16.h) | 1 `nonfinite` | 入力、BF16 重みの pack または bias が非有限 |
| [A16 pack / finish](../../../native/src/kernels/linear/compat/a16.cu) | 2 `range_loss` | 非ゼロが scale 時に 0、または有限値の half 化で非有限・相対誤差 > 0.001。行と重み列を OR |
| 同上 | 4 `invalid_scale` / 8 `overflow` | 重み scale が非正・非有限 / scale、変換、復元、出力丸めで非有限。NaN でも 8 が立つ |
| [Attention Admission](../../../native/src/kernels/attn/compat.h) | 0 `success`、1 `invalid_metadata`、2 `invalid_weight` | 正常、系列長が範囲外、key の重みが負・非有限。host の shape 検査は別経路 |
| [transform_rows](../../../native/src/kernels/attn/compat/prepare.cu) | 4 `nonfinite_input` / 8 `transform_overflow` | 有効入力・Norm 重み・RoPE が非有限 / 変換後に非有限 |
| 同上 `narrow` | 16 `conversion_loss` | 有限非ゼロで復元不能、または V の相対復元誤差 > 2⁻¹⁰。Q/K の相対判定は無効 |
| 同上、[leaf](../../../native/src/kernels/attn/compat/leaf.cu) | 32 `arithmetic_overflow` | half・復元値・score・出力が非有限、LSE が NaN/+Inf 等。strict の QK 範囲上界 > FLT_MAX も含む |
| 同上 | 64 `precision_loss` | V の最大絶対誤差、QK の誤差上界、semantic の確率誤差のいずれかが超過。diagnostic での QK 範囲上界超過も含む |
| [FP32 Norm](../../../native/src/kernels/norm/f32.cu) | 1u / 2u（名前付き enum なし） | `apply` の modulation index 不正 / `apply`、`activate`、`finite_values` の非有限結果 |

[A16 finish](../../../native/src/kernels/linear/compat/a16.cu) は問題のある行・列の出力を NaN にする。[Attention の quality](../../../native/src/kernels/attn/compat/numeric.cuh) は strict で admission、diagnostic で warnings を更新する。admission が立つと leaf の計算が抑止され、`finish` は Attention 全出力と全 LSE を NaN にする。Refiner の最後で初めて host が例外にするため、途中の NaN が後続の status に影響する。

### strict の時系列

- **A**　`l0` のローカル値 2 で行 0 の 5,376 出力が NaN。Block 0 の RMSNorm と modulation 後に Epilogue 2。QKV で 9 = 1 | 8 が増え、Linear 累積は 11 = 2 | 9。Attention 内は Q/K/V の transform 後 12 = 4 | 8、Q/K 変換後 44 = 12 | 32、V 変換後 124 = 44 | 16 | 64。Block 1 の Attention 単独は 44。
- **B**　入口、Block 0 の RMSNorm、QKV、transform、Q/K 変換まで 0。V 変換で初めて 80 = 16 | 64。直後の QK 予算判定を待たずに成立する。全 1,290,240 出力と全 10,080 LSE が NaN。出力投影で 9、残差更新で Epilogue 2、Block 1 の Attention で 44。Attention の累積は 124 = 80 | 44。
- **diagnostic**　両方とも fatal は 0 / 0 / 0、警告 82 = 2 | 16 | 64。A の入口、両入力の両 Block の Attention、両入力の Block 1 の FC2 が発生源。B の 2 は最後の FC2 で初めて立つ。strict の同じ箇所には既に NaN が到達している。82 は件数ではない。

後段の 1・4・8・32 は channel ごとに意味が異なる。今回、非有限となった入力について観測した二次的な拒否から、元の有限入力で FP32 演算が発散したとは推定できない。[propagation.json](evidence/phase-3b.3-3.1/propagation.json) に NaN/Inf 数と最初の拒否直前までの照合項目を保存した。

## 3. A16 の変換と実際の積和への影響

### 計算と検証方法

入口は BF16 重みと BF16 bias の W16A16。2 Block の QKV、出力、FC1、FC2 はすべて INT8 と FP32 の列別 `weight_scale`、bias なしの W8A16 だった。checkpoint 名から入口も INT8 と仮定すると reference を誤る。

`a16::pack` は入力行の絶対最大値から `e = frexp(peak).exp − 11` を選び、2⁻ᵉ 倍する。INT8 投影では続いて [ConvRot](../../../native/src/kernels/linear/convrot.cuh) を 256 要素ごとに FP32 で適用し、FP16 最近接偶数丸めを行う。FP16 の最小正規数は 2⁻¹⁴、最小正 subnormal は 2⁻²⁴。INT8 code は half で正確に表せる。重み scale は `metadata` で仮数と指数に分ける。BF16 重みは出力列別に pack し、今回の重みは復元後すべて元の値に一致した。

[DenseGemm](../../../native/src/kernels/linear/blas.h) は FP16 operand、FP32 accumulation。積和に重みの仮数を掛け、行と重みの指数の和で復元し、bias を加える。状態と出力は FP32 を維持する。

[独立 Oracle](evidence/phase-3b.3-3.1/oracle.py) は元の FP32 行を FP64 に広げ、INT8 では [int8_oracle.h](../../../native/tests/int8_oracle.h) と同じ直交行列 H₄ の 4 重 Kronecker 積を直接掛ける。元ファイルの符号付き code と scale を FP64 で乗算して全 K・全出力列の dot をとる。入口は BF16 を正確に展開して dot と bias を計算する。実際の half から始める第 2 の dot は誤差の分解だけに使う。

[linear.py](evidence/phase-3b.3-3.1/linear.py) は別に FP32 の加算順を再現し、全入力の half ビット、行フラグ、指数を device と照合した。検査範囲は A の 11,578,112 出力、B の 22,901,760 出力。基準は [保存版の数値契約](https://github.com/maestro-mu/tela-volta/blob/38a2566ca4577f383fe3019eaaa85592d1e5df2f/docs/volta/numeric-contract.md)と [A16 test](../../../native/tests/volta/a16.cpp) に従う。相対 L2 は各投影全体 0.002、各行 0.004 以下、各出力の絶対誤差は `0.002 × Σ|xⱼwⱼ| + 1e-6 × |reference|` 以下で照合した。

### range_loss の全件

| 入力・投影 | 該当数 / 入力要素数 | subnormal 数 | 行ごとの e の範囲 | 入力絶対最大 / 最小非ゼロ絶対値 |
| --- | ---: | ---: | --- | --- |
| A 入口 | 1 / 465,920（2.15 ppm） | 2 | −4〜4 | 17,096.83 / 6.56e-7 |
| B 入口 | 0 / 921,600 | 6 | −5〜4 | 20,755.67 / 3.87e-7 |
| A Block 1 FC2 | 1 / 1,304,576（0.77 ppm） | 42 | −2〜4 | 29,019.82 / 4.59e-27 |
| B Block 1 FC2 | 9 / 2,580,480（3.49 ppm） | 80 | −3〜4 | 28,075.27 / 2.54e-27 |

残りの投影はすべて 0 件。全 9 投影の合計は A が 2 / 6,336,512、B が 9 / 12,533,760。11 件とも非ゼロの subnormal に丸めた際の相対誤差超過で、scale 時のゼロ化、half への丸めによるゼロ化、overflow、重み側のフラグはいずれも 0。FC2 の最小値は ConvRot 前の値で、判定するのは回転後の channel である。

- A 入口の行 0・列 2837 は `2.6937574e-5`。行の peak 17,096.83 により e=4、1/16 倍後 `1.6835984e-6`、half で `1.6689301e-6`、復元後 `2.6702881e-5`。相対誤差 0.0087125 が 0.001 を超える。
- A Block 1 FC2 は（行, 回転後 channel）= (53,5759)。B は (26,5336), (28,7537), (42,7310), (58,11958), (59,12323), (77,860), (86,2334), (89,11257), (175,5477)。Vision 以外の行にも生じた。両入力のこの重み scale は 0.00139917〜0.00454225。

### 変換警告と出力誤差の関係

| 対象 | 相対 L2 | 最大絶対誤差 | RMS | cosine | 対照の非警告行の相対 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 入口の警告行 | 3.96027e-4 | 33.3021 | 1.14333 | 0.9999999983 | 1.90863e-4 |
| A Block 1 FC2 の警告行 | 8.80235e-5 | 0.05722 | 0.01598 | 0.9999999962 | 8.75443e-5 |
| B Block 1 FC2 の警告 9 行 | 7.11629e-5 | 0.08925 | 0.01656 | 0.9999999975 | 1.01752e-4 |

A 入口の 33.3021 は行全体を変換した結果である。列 2837 の丸めだけによる dot の差を `(復元値 − 変換前の値) × 重み列` で分離すると、最大 1.21e-7、行 reference に対する相対 L2 は 1.04e-11。FC2 でも該当 channel 単独の最大は 6.15e-9 未満だった。警告要素の大きな相対誤差は、行全体の出力誤差の主要因ではない。

A 入口の全行で、実 half を使う FP64 dot と元入力の FP64 dot の相対 L2 は 3.925e-4、native と実 half の FP64 dot の差は 1.49e-6。全出力で絶対誤差を各要素の許容上限で割ると、その最大は 0.20094 未満だった。相殺で reference が小さい要素にも注意が要る。例えば A の FC2（Block 1）で `|reference| < 0.001` の 1 要素は絶対誤差 0.02814 である。既存の積の絶対値和に基づく検査は、ゼロ近傍の小さな相対誤差を保証しない。

[linear.json](evidence/phase-3b.3-3.1/linear.json) に各投影・各警告の値、誤差の中央値・95/99 パーセンタイル、ゼロ近傍の件数・最大誤差、[linear-rows.csv](evidence/phase-3b.3-3.1/linear-rows.csv) に全 2,439 行の対照、scale、誤差を保存した。

## 4. Attention の変換、誤差上界、実測

[Block::Block](../../../native/src/models/h3/dense.cpp) は 56 head × 128 次元、全行可視、非 causal、prefix なし、scale は FP32 の `1 / sqrt(128)`。Q/K は投影後に重み付き RMSNorm（ε=1e-5）、V は恒等。Refiner 入力の `rope` は null で、RoPE 回転はない。変換後 Q/K と独立 FP64 norm の相対 L2 は最大 6.01e-8、V は QKV の該当スライスと一致した。

### 最初の Attention 拒否

`exponent` は peak が 32 超または 0 より大きく 2⁻¹⁰ 未満なら `frexp(peak).exp − 5`、それ以外は 0。Q/K は行・head 別、V は head 別に決めて 2⁻ᵉ 倍後に half 化する。今回の Q/K 指数はすべて 0。V の e=0/1/2 の head 数は A0 が 24/31/1、A1 が 52/4/0、B0 が 26/28/2、B1 が 47/9/0。以下 A0 は入力 A の Block 0 を表す。

B0 では `quantize_values` 内で 16 と 64 が立った。例えば head 33・行 98・channel 81 の V は 66.46855 から 66.4375 に復元され、絶対誤差 0.03105 で 64 の条件を満たした。**同じ kernel の複数 CTA が atomicOr するため、時刻順に一つの head や channel を「最初」とは特定できない。** 拒否条件を満たす演算と座標集合は確定できる。以下は poison のない diagnostic での全件。B0 の元 V、half、指数は strict とバイト一致した。

| 対象 | bit 16 の全座標（head, key 行, channel） | bit 64 の V 絶対誤差 > 0.001 の要素数 | 最大絶対誤差と座標 |
| --- | --- | ---: | --- |
| A0 | (2,12,58), (8,53,77), (16,48,120), (23,44,38), (52,87,97) | 219,325 / 652,288（33.62%） | 0.015621 (33,22,83) |
| A1 | (47,41,66), (47,79,111) | 117,464 / 652,288（18.01%） | 0.013042 (22,71,18) |
| B0 | (6,108,13), (33,162,55), (38,36,111), (46,165,28), (49,107,103) | 413,236 / 1,290,240（32.03%） | 0.031052 (33,98,81) |
| B1 | (23,128,91), (27,73,62) | 272,950 / 1,290,240（21.15%） | 0.015526 (38,64,64) |

bit 16 は 14 要素すべて subnormal。例えば B0 の Vision 行 36、head 38、channel 111 は `6.863454e-6 → 6.914139e-6`（復元値）、相対誤差 0.007385。Q/K/V とも非ゼロからゼロへの丸めは 0。元の FP64 softmax を固定し、bit 16 の V 要素だけを丸めた場合の出力最大差は 2.74e-8 未満だった。

一方、bit 64 の V 判定は各 head の最大値で決まる。2 入力 × 2 Block × 56 head の全 224 組で超過し、超過がある head・key 行の組は A0 で 5,094/5,096、B0 で 10,078/10,080。極端な 1 要素に限らず、通常の FP16 丸めで絶対誤差 0.001 を超える値が広く分布する。V の相対 L2 は 2.07〜2.08e-4 に収まった。

### bit 64 に重なる別の条件

`error_budget` は復元した Q の L2 ノルムを nq、変換差のノルムを eq、key 全行での `||復元 K|| + ||変換差||` の最大を nk、K の変換差ノルムの最大を ek とする。D=128、γ=D·2⁻²⁴/(1−D·2⁻²⁴) として、次の上界 U を計算する。

```text
U = (eq × nk + nq × ek + (γ + 2⁻²²) × nq × nk) × scale
```

U > 0.01 または U × Vpeak > 0.05 で 64。実際の内積方向、各 key の重み、相殺を使わず、異なる行の最大値も組み合わせる。device の norm/error を読んで FP64 で式を再評価した。V 判定で既に 64 が立つため、後の OR に変化がなくても条件の成立を検査できる。

| 対象 | U 最大 | U > 0.01 の query × head 数 | U × Vpeak 最大 | 積 > 0.05 の数 | P 判定値の最大 / 0.01 超の数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.012519 | 4,771 | 0.77021 | 5,096 / 5,096 | 0.013527 / 12 |
| A1 | 0.012634 | 5,039 | 0.48577 | 5,096 / 5,096 | 0.007707 / 0 |
| B0 | 0.012364 | 9,703 | 0.85020 | 10,080 / 10,080 | 0.014028 / 69 |
| B1 | 0.012855 | 10,038 | 0.57061 | 10,080 / 10,080 | 0.008591 / 0 |

[dispatch / semantic](../../../native/src/kernels/attn/compat/leaf.cu) の P 判定値は、online softmax で最大値を更新するときの再スケールを含む `probability_error / sum_p × Vpeak`。分子に half 丸めの絶対差と有限・非ゼロの delta で正の P に対する `P × 2⁻²²` を累積する。今回 Q/K は無スケール、V は一部スケールあり。出力と LSE は full（Q64/K128）が書き、diagnostic では semantic（Q64/K64）が追加検査を行う。**この P 判定は full の内部確率を直接測った値ではない。** 別の観測用 binary で分子・分母を回収し、full の出力は元の probe と照合した。strict は前処理で既に拒否されており、P が初発ではない。

### 元入力、変換後、native の 3 者比較

R は変換直前の FP32 Q/K/V、H は採取した実 half と指数から復元した Q/K/V を使う。どちらも全行・全 key に FP64 で `S=QKᵀ × scale`、行最大値を引いた exp、正規化した P、自然対数の LSE、PV を計算する。N は実際の Volta 出力。H−R は入力変換、N−H は kernel 本体と復元・出力丸め、N−R は両方の影響を含む。相対 L2 は各比較の後者を分母とする。各差のノルムに加法性はない。

| 対象 | 最大絶対差 S / P / LSE（H−R） | PV 相対 L2（H−R） | PV 相対 L2（N−H） | PV 相対 L2（N−R） |
| --- | --- | ---: | ---: | ---: |
| A0 | 0.003616 / 0.000561 / 0.003093 | 1.868e-4 | 4.890e-5 | 1.929e-4 |
| A1 | 0.003492 / 0.000470 / 0.002974 | 1.982e-4 | 5.450e-5 | 2.049e-4 |
| B0 | 0.003967 / 0.000574 / 0.003942 | 1.714e-4 | 4.384e-5 | 1.770e-4 |
| B1 | 0.003782 / 0.000498 / 0.002809 | 1.923e-4 | 5.111e-5 | 1.993e-4 |

各 query について最大の score 変換差を同じ query の U で割ると全体最大は 0.371 未満。semantic で直接記録した score と H の差は最大 4.45e-5 未満、その score を FP64 で再正規化した P と H の差は最大 5.30e-6 未満。full 内部の一時 score や P は抽出していない。full の精度は実出力と LSE で検証した。

| 対象 | N−R 最大行相対 L2（head, query） | N−H 最大行相対 L2 | 最大絶対差 PV（N−R / N−H） | 最大絶対差 LSE（N−R / N−H） |
| --- | --- | ---: | --- | --- |
| A0 | 0.0008812 (32,9) | 0.0003014 | 0.02223 / 0.00762 | 0.003070 / 4.43e-5 |
| A1 | 0.0008188 (39,45) | 0.0001864 | 0.01778 / 0.00394 | 0.002996 / 2.98e-5 |
| B0 | 0.0009749 (13,117) | 0.0002593 | 0.02482 / 0.00852 | 0.003915 / 4.20e-5 |
| B1 | 0.0008290 (23,128) | 0.0002069 | 0.01399 / 0.00386 | 0.002814 / 3.15e-5 |

[保存版 criterion](https://github.com/maestro-mu/tela-volta/blob/38a2566ca4577f383fe3019eaaa85592d1e5df2f/scripts/volta/benchmarks/numeric_attention.py) に従い、head と各行で相対 L2 ≤ 0.004 または最大絶対差 ≤ 1e-6。head ごとの絶対差上限は R で `0.004 × max(1,Vpeak)`、H で `0.002 × max(1,Vpeak)`。ともに元の V の peak を使う。LSE は R で `0.005 + 0.002 × |ref|`、H で `0.0001 + 2⁻²⁰ × |ref|`。両基準とも 30,352 組の head・query で違反 0。独立した [C++ Reference::compare](../../../native/tests/volta/component_oracle.h) でも 8 比較を実行し、全体相対 L2・最大絶対差・LSE 最大差は NumPy 版と絶対差 1e-12 以内で一致した。

bit 64 のない head は存在しないため、bit 16 の有無で対照をとった。B0 の該当 5 head と残り 51 head の N−R 相対 L2 は 1.904e-4 / 1.754e-4、最大行相対 L2 は 5.881e-4 / 9.749e-4。B1 は該当 2 head の方が全体相対 L2 が小さい。警告の有無だけで誤差の大きな head を選べない。[head 別の全記録](evidence/phase-3b.3-3.1/heads.csv)と[変換誤差・予算・対照統計](evidence/phase-3b.3-3.1/attention.json)を参照。

## 5. Refiner 内での伝播と品質への含意

通常と diagnostic で各入力の 74 配列を比較し、すべてバイト一致した。最終 FP32 [行数,5376] の SHA256 は A が `be4a2beeb825cd8cfef2e7dcefe3a7a4919e9721ccb3fe478e8f38ec8c9f9204`、B が `2a2d74f1cd5f287c680387eafabbd040123fa84522c75e26081585e536a6ab62`。final norm 単体も実際の入力から独立 FP64 RMSNorm で照合し、相対 L2 は A/B で 5.46e-8 / 5.87e-8 だった。

[置換実験](evidence/phase-3b.3-3.1/replay.log) では元の diagnostic で特定した位置を固定した。各実行でその時点の入力を読み直して FP64 計算し、出力を FP32 に一度丸め、直後の実演算に戻す。元の演算と status 検査も実行し、対象外の重み・演算・残差更新は元のままとした。上流の置換で下流の入力は変わり得る。

- 初発のみは A の入口行 0、B の Block 0 Attention 全 head。B は全 head が V 判定を超える。
- Linear は入口と FC2 の該当行だけ。Attention は両 Block の全 head。両方はその和集合である。
- 下表は通常出力と各置換出力の差。分母は置換出力の L2。全 8 実験と通常・diagnostic の最終出力の非有限数は 0。

| 入力・置換 | Block 0 後 相対 L2 | Block 1 後 相対 L2 | 最終相対 L2 | 最終 cosine | 最終最大絶対差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 初発のみ | 3.261e-4 | 2.108e-4 | 2.319e-4 | 0.9999999731 | 0.01475 |
| A Linear | 3.261e-4 | 2.108e-4 | 2.320e-4 | 0.9999999731 | 0.01475 |
| A Attention | 8.693e-5 | 1.238e-4 | 2.543e-4 | 0.9999999677 | 0.01339 |
| A 両方 | 3.305e-4 | 2.191e-4 | 2.724e-4 | 0.9999999629 | 0.01431 |
| B 初発のみ | 1.546e-4 | 1.647e-4 | 3.124e-4 | 0.9999999512 | 0.02153 |
| B Linear | 0 | 5.734e-6 | 1.838e-5 | 0.9999999998 | 0.00131 |
| B Attention | 1.546e-4 | 1.641e-4 | 3.103e-4 | 0.9999999519 | 0.02033 |
| B 両方 | 1.546e-4 | 1.641e-4 | 3.101e-4 | 0.9999999519 | 0.01802 |

A の行 0 の投影を丸ごと置換すると Attention 経由で他行にも差が出る。B では Attention 置換の影響が FC2 の行置換より大きい。両方を置換したとき、最終出力の A 489,158 / 489,216 要素、B 967,556 / 967,680 要素で値が変わった。差の大きさが小さくても、演算変更後の T2VA bit-exact 維持を仮定できない。

これは警告箇所の高精度化に対する感度である。微小値だけを直した結果でも、全 Refiner FP64 の誤差上限でもない。後続の DiT と sampler による増幅、知覚可能な差、別の prompt への一般化は評価できない。局所基準に違反がなく、初発も特定できたため 1-step 追加実験や全尺再生成は行わなかった。従来の再現性・finite・視覚確認はこの精度比較を代替しない。

## 6. 修正候補とレビュー事項

**優先するのは発生源の可視化。** 開始位置の特定には status の累積だけでは情報が足りない。数値演算を変更する前に、希望時だけ既存 Trace へ演算別の発生箇所を記録し、今回の 2 入力を固定した局所 Oracle と併読する案が最小である。結果の回収を既存の完了境界にまとめれば、通常の hot loop への同期・確保は不要になる。strict が要求する入力表現の精度そのものは実際に一部で失われているので、拒否を隠したり通過扱いしたりしない。

[保存値を使った試算](evidence/phase-3b.3-3.1/propagation.json) で、half 化直前の A16 行や元の V head を、peak が 65,504 以下となる最大の 2 冪倍に変更し、half 化後に逆変換した。A16 の 11 件と V の相対誤差 14 件は 0 になったが、V の絶対誤差超過数は 4 集合とも不変。正規数の範囲では 2 冪倍しても有効桁数は増えない。この試算は回転後の peak を既知とする CPU 上の再丸めだけで、実機で新しい scale を採用した証拠ではない。QK の上界判定も残る。

以下は将来の比較案。時間と VRAM は処理内容からの見積もりで、今回の同期を含む probe から性能を推定していない。

| 候補・規模 | 数学的効果と制約 | 性能・VRAM / T2VA | 共有化・将来機能への影響 |
| --- | --- | --- | --- |
| `Trace`、`Linear::forward`、`execute_component` で集計前の値を保存（小） | OR 前の演算と原因を保持。必要時のみ行・head の mask を追加。精度は同じ | 診断時のみ小さな status 配列と転送。通常経路の bit 維持を検証 | 既存 backend の診断境界に限定。W4A16・Spark-H3 も記録方法を再利用可能、ビットの意味は別途定義 |
| `a16::pack` の scale と変換（小〜中） | subnormal 低減。ConvRot の増幅余裕が必要。最近接偶数丸めを別方式に変える根拠は乏しい | 回転後 peak を取るなら再走査か一時 FP32 行が必要。出力 bit が変わり得る | A16 内で局所化可能。W4A16 の group scale と復元式は再検証。Spark の投影にも波及し得る |
| `quantize_values`、`narrow` の V scale 改善（中） | 小値は救えるが絶対差と QK の両判定が残る。half の上限と復元を再検証 | head 単位なら指数領域は同じ。細分化は metadata・PV 復元負荷増。bit 変化の可能性 | compat 内。W4 から来る分布、Spark の疎な key 集合に同じ peak を流用できるか未検証 |
| `error_budget` と V・P 判定を出力寄与で検証（中〜大） | 例えば V は `Σ pᵢ × |Δvᵢ|`、QK は softmax の共通シフト不変性を使う余地がある。全丸めを含む保証と adversarial 入力検証を先に要する | 追加 reduction、場合により score 再走査と scratch。判定専用なら通常の出力 bit は維持可能。拒否意味は変わる | Attention 内で完結。W4 入力で再評価し、Spark では実際の可視集合を考慮。上流共通の閾値にしない |
| 問題行・head だけ高精度化（大） | FP32 以上で再計算し該当出力を置換。今回は V 判定だけで全 head が該当する | 再計算、重み展開・一時領域、graph 再計画が必要になり得る。bit-exact のリスク最大 | dispatch・所有・計画にまたがり rebase 負荷が高い。W4 復号と Spark の疎性を保つ別検証が必要 |

同じ primitive を使う別の caller にも類似の拒否は起こり得る。今回の実証範囲はこの Refiner と 2 入力まで。既存 Block 49 の保留、50 Block の全面監査、official golden、W4A16、Spark-H3、modern/Windows 実機、本人の視聴承認には変更がない。

依頼者には、**strict 未達を記録したまま後続へ進むか、先に診断と判定式の検証を行うか**の判断をお願いする。後者では今回の正常行を含む全件の比較に加え、過小値・相殺・極端なスケール・非有限入力の拒否、同一条件の T2VA 回帰を維持する。正式な変更と次 Phase は未着手である。
