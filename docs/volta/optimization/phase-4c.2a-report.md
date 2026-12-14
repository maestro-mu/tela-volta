# Phase 4C.2A　SM70 Mask-only Attention の FP32 出力と自然対数 LSE

2026-12-14 JST、sweet、Tesla V100 PCIe 32 GB。基準は [4d2193b](https://github.com/maestro-mu/tela-volta/tree/4d2193befd98a40e27db5574420d0a8eaf445c2f)。[再現手順と証拠](evidence/phase-4c.2a/README.md) ・ [4C.1](phase-4c.1-report.md) ・ [開発計画](implementation-plan.md)

**独立カーネルの数値条件は全件合格。** 全尺相当の合成入力、Top-K 20%＋sink で新しい FP32＋LSE は **219.434 ms**、従来 FP16 は 215.722 ms、Dense は 569.142 ms。従来比で時間は1.72%増え、同じ入力・マスクの FP64 参照に対する抽出行の誤差ノルムは30.76%減った。Dense に対する本体の速度比は2.59倍。選択外の寄与を省く近似は残る。共有 DiT、通常 CLI、既存 Dense、固定依存のソースには変更を加えていない。

## 1　出力までの経路

[独立実行ファイル](evidence/phase-4c.2a/l0.cu) の4経路は同一の FP16 Q/K/V を読む。A は既存 K128 Dense、B は固定 1Cat の K64 Sparse・FP16 出力、F は K64 Sparse・FP32 出力のみ、C は F に自然対数 LSE を追加。D は GPU と独立した [CPU FP64 masked Dense](evidence/phase-4c.1/oracle.py) を指す。本報告の記号は 4C.1 の近似方式の記号とは別に定義した。

| 境界 | 確認した処理と実装判断 |
|---|---|
| 入口と行写像 | [1Cat forward_sparse.cu](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/forward_sparse.cu) に合わせて、CPU で mask から昇順 int32 ID と count を構成し再走査。B/F/C は同じ配列を使う。バッチ数1で grid.x は64行単位、y は head、行 stride は H×128。block_sizes で query と選択 key の有効数を別々に制限する |
| QK | [default_fmha.h](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/default_fmha.h) の MM0 は FP16 入力・FP32 FragmentC。[fmha.h の sparse ループ](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L460-L597) は head ごとの選択 ID から K/V の開始位置を引く。Tensor Core で 64×64 の score を計算 |
| Online softmax | [同ヘッダーの行更新](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L845-L990) で FP32 score に (1/√128)×log₂(e) を掛け、無効列を除いて行最大 mi を更新。exp2f で旧分母 s_prime と PV の旧累積を新しい基準に合わせる。分母には FP32 で合算。QK と PV の lane 配置にそれぞれ既存の iterator を使用 |
| PV と出力 | P は MM0::B2bGemm::accumToSmem で FP16 に丸めて V と乗算し、MM1 の accum_o を FP32 レジスタに保持。[最終 epilogue](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L806-L842) が [CUTLASS の変換](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/examples/41_fused_multi_head_attention/epilogue/epilogue_rescale_output.h#L178-L203) で 1/s_prime を掛ける。B の出力変換先は half。F/C はここから float のまま直接格納 |
| LSE | 最終 CTA 同期後、先頭64 thread の t が行 64×blockIdx.x＋t を担当。行番号 < R の場合だけ [H,R] に **mi[t]×ln(2)＋logf(s_prime[t])** を書く。mi は既に scale 済みの底2表現、分母は通常の正数。分母に底変換を重ねない |

[mask.cuh](evidence/phase-4c.2a/mask.cuh) で [既存 Dense の TileOutput::OutputTileIterator](../../../native/src/kernels/attn/compat/kernel.cuh) を再利用し、K64 の FP32 iterator との型一致を静的に検査した。MM1 は P の共有メモリ幅に依存するため K64 のものを維持した。既存 full_attention は K128 非 sparse 起動と LSE 書込みが一体で、queries が LSE の stride も兼ねる。K64 は padded 長を渡し、LSE は実長で詰める。この違いと製品コードの保全のため、短い行判定と上式だけを独立実装した。

製品の [component.cpp](../../../native/src/kernels/attn/compat/component.cpp) は形状、scale、出力と LSE の領域・重なりを検査する。[prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) の変換、指数選択、出力検査、[leaf.cu](../../../native/src/kernels/attn/compat/leaf.cu) の full / mixed_full / semantic 分岐は従来どおり。semantic の自然指数の最大値と fast 経路の底2の最大値を区別した。今回の L0 は準備済みの有限な指数0入力に限定。生成時と比較時に元の FP32 から指数を検査し、実行ファイルは空 mask 行、非有限値、絶対値32超を拒否する。[拒否試験](evidence/phase-4c.2a/smoke.log) は空 mask、NaN、±Inf、33 を含む。生の half ファイルから元の指数を復元する機能はない。任意の無効 query、causal、prefix、重み付き、非ゼロ指数、製品 policy の統合は対象外。

## 2　局所数値検証

[4C.1 の入力生成](evidence/phase-4c.1/fixtures.py) を seed 703033 で再実行し、[全11形状の記録](evidence/phase-4c.2a/fixtures.json) が以前のファイルと一致した。手計算3行、63/64/65、127/128/129、全零65、734、強制1,140は全 query。30,950 行は **各 head 24行×56＝1,344行**。4C.1 の sample_rows に従い、packed 行の先頭・タイル境界・sink 境界・末尾と、text/sheet/audio/video ごとの両端および固定乱数の3行を重複除去。D はその行で選択された全有効 key を FP64 で走査し、同じ行の出力と自然対数 LSE を照合した。

全選択、対角1タイル、1＋sink、Top-K 10/20/50%＋sink、強制形状の同点選択を含む。対角は sink 規則を外した制御条件。全尺は484タイル中先頭472個が完全な映像タイル。混合タイルからの12個が sink、最終タイルは有効38行、padding 26行。20% は94＋12、sink query は全484個。生成時の再配置、engine への逆写像、ID、count、非連続選択、mask、sink、padding の検査で不一致0。無効入力領域には19を入れ、無効出力領域の全バイトが事前の 0xff のままか検査した。LSE は有効行だけを確保した。

[検証コード](evidence/phase-4c.2a/numeric.py) ・ [各 head と modality の個票](evidence/phase-4c.2a/numeric.csv) ・ [集計と誤差二乗和](evidence/phase-4c.2a/numeric.json)

| 比較 | 判定数 | 最大相対 L2 | 最小 cosine | 最大絶対差 | LSE 最大絶対差 |
|---|---:|---:|---:|---:|---:|
| C 対 D、同じ mask | 1,547 | 0.0002313811 | 0.9999999732 | 0.000237560 | 0.0000020493 |
| B 対 D | 1,547 | 0.0003265371 | 0.9999999470 | 0.000514944 | 取得なし |
| C を half に丸めた値 対 B | 1,547 | 0 | ≈1 | 0 | 対象外 |
| A 対 D、全選択 | 266 | 0.0002321535 | 0.9999999731 | 0.000153378 | 0.0000018314 |
| C 対 A、全選択 | 266 | 0.0001269630 | 0.9999999919 | 0.000132248 | 0.0000019074 |

事前基準は各群の相対 L2 ≤0.002、cosine ≥0.99999、最大絶対差 ≤0.01×max(1,参照ピーク)、LSE 差 ≤0.01。通常 **5,165件** と全零 **8件** が合格、失敗0。全零は出力差0と取得可能な LSE で判定し、相対 L2 と cosine は未定義。全選択 C/A の LSE は抽出外も含めて別途比較し、最大差 2.8611×10⁻⁶。K 幅による加算順の違いを許容している。

- A/B/F/C の全有効出力と A/C の全有効 LSE に非有限値0。C だけで全マスク合算 **1,336,696,192 要素、LSE 10,442,939 行**。F と C の出力 bit 差0、C を half RN へ戻した結果と B の bit 差0。全尺20%の1条件は 221,849,600 要素、LSE 1,733,200 行。
- 全尺20%の抽出行を連結した相対 L2 は B が0.000287711、C が0.000199225。最終丸め単独の ‖C−B‖/‖D‖ は0.000207922。誤差低減率 1−‖C−D‖/‖B−D‖ は30.76%。全 fixture・mask の抽出行をまとめると37.14%減。二乗和から再計算できる。P の half 丸めや加算誤差が残り、各誤差のノルムを単純には加算できない。

## 3　通常実行の速度と容量

バッチ数1、R=30,950、H=56、d=128。2回 warm-up、開始順を回転して11回ずつ。CUDA Event は単一 kernel の範囲で、転送、初期化、保存、routing、reblock、製品側の変換や検査を含まない。[全1,177個票](evidence/phase-4c.2a/events.csv) ・ [107条件の集計](evidence/phase-4c.2a/performance.csv) ・ [計算式](evidence/phase-4c.2a/performance.py) ・ [JSON](evidence/phase-4c.2a/performance.json)

| 経路 | 実行タイル対 | 中央値 ms | 最小–最大 ms | 有効 / padding 込み TFLOP/s |
|---|---:|---:|---:|---:|
| A Dense K128 | 6,559,168 | 569.142 | 565.038–576.088 | 48.26 / 48.34 |
| B K64 20% FP16 | 3,127,040 | 215.722 | 214.911–216.479 | 30.19 / 30.40 |
| F K64 20% FP32 | 3,127,040 | 219.575 | 218.831–220.335 | 29.66 / 29.87 |
| C K64 20% FP32＋LSE | 3,127,040 | **219.434** | 218.676–220.118 | **29.68 / 29.89** |
| C K64 全選択 | 13,118,336 | 649.701 | 643.034–651.334 | 42.27 / 42.34 |

QK と PV で有効行対×4×128 FLOP。padding 込みはタイル対×64×K幅×4×128。全尺 Dense は27.511 TFLOP、20% は6.558 TFLOP。小形状の PV 最終32列単位の差は mma_flop に別記。4C.1 の 565.747 / 215.851 ms、30.38 TFLOP/s は過去値。今回の同一 run では B→F が＋3.853 ms、F→C が−0.141 ms。後者は範囲が重なり、LSE 単体の有意な差は分離できない。B→C は＋3.712 ms。出力の書込み増と epilogue が候補で、追加バイトだけで全差を説明できない。

| [実行時資源](evidence/phase-4c.2a/memory.log) | A | B | F | C |
|---|---:|---:|---:|---:|
| registers/thread | 255 | 216 | 216 | 216 |
| dynamic shared B/CTA、静的は全て0 | 34,304 | 26,112 | 26,112 | 26,112 |
| 常駐 CTA/SM、理論 occupancy | 2、12.5% | 2、12.5% | 2、12.5% | 2、12.5% |
| 確保出力 MiB | 847 | 423.5 | 847 | 847 |
| 使用 LSE MiB | 6.61 | 0 | 0 | 6.61 |
| ID・count・有効長 MiB | 0 | 50.15 | 50.15 | 50.15 |

A/F/C は同じ FP32 出力領域を順番に使う。A/C の LSE も共有。L0 全体の同時確保は padded FP16 QKV 1,270.50 MiB、両出力、LSE、scratch 52,583,696 B で合計2,597.76 MiB。cudaMemGetInfo の差は2,606 MiB。[通常計測前後](evidence/phase-4c.2a/bench.log) とも空き31,837 MiB、[200 ms ごとの記録](evidence/phase-4c.2a/telemetry.csv) の最小空き28,921 MiB、SM clock 1,230–1,380 MHz、最高76℃。単独製品のピークは未測定。[全 profile 終了後](evidence/phase-4c.2a/final.log) は空き31,735 MiB、常駐2件の報告量は同じ。差102 MiB の帰属は未確認。

[製品の carve_buffers](../../../native/src/kernels/attn/compat/component.h) は条件により staged_q を out と共用する。[Dense Block](../../../native/src/models/h3/dense.cpp) は有効長の FP32 出力846.29 MiB と LSE 6.61 MiB を確保する。今回の余分な26行は書かれなかったため、将来は実長の作業出力と LSE を再利用できる可能性が高い。packed 順から元の head 別行順へ戻す scatter、Q の最終読出し、診断・異常値判定との寿命、出力先の alias 条件を確認してから採用する。

## 4　GPU Performance Counter と律速

Nsight Compute 2025.2.1.0。対象の [配布元・SHA-256](evidence/phase-4c.2a/provenance.log) と [リンク先](evidence/phase-4c.2a/build.log) を検査した。一般ユーザーは ERR_NVGPUCTRPERM。sudo で起動するも [初回](evidence/phase-4c.2a/access.log) は /tmp/nsight-compute-lock で InterprocessLockFailed。ほかの ncu がないことを確認し、[NVIDIA の手順](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#faq) に従い専用 TMPDIR を指定した。[1,140行の単一試験](evidence/phase-4c.2a/probe.log) は sm__ctas_launched.sum が18×3＝54。通常権限のスクリプトで共通 GPU lock を保持し、sudo は検証済み l0 を引数とする /usr/local/bin/ncu だけに使用した。root 所有の一時 lock は終了後に削除し、作業領域の root 所有残存0。権限設定・driver・clock の変更なし。

[計測条件](evidence/phase-4c.2a/counters.sh) は clock-control none、cache-control all、replay-mode kernel、各1 launch。GV100 のサフィックスまで照合し、compute、memory、stall に分けた。[起動ログ](evidence/phase-4c.2a/counters.log) ・ [実測 CSV、全151値](evidence/phase-4c.2a/counters.csv)。各指標群は別起動で replay を含み得る。通常時間には使わない。[Nsight Systems](evidence/phase-4c.2a/trace.log) は1,140行 C の timeline で1起動を確認した。

| 全尺、各27,104 CTA | A Dense | B 20% | C 20% | C 全選択 |
|---|---:|---:|---:|---:|
| Tensor pipe active / SM throughput、% of peak sustained elapsed | 46.26 / 49.89 | 27.03 / 33.90 | 26.35 / 33.05 | 39.16 / 48.97 |
| HMMA 命令、十億 | 53.733 | 12.808 | 12.808 | 53.733 |
| 実 occupancy % | 12.49 | 12.48 | 12.48 | 12.50 |
| active / eligible warps、SMSP あたり | 2.00 / 0.67 | 2.00 / 0.41 | 2.00 / 0.40 | 2.00 / 0.64 |
| long scoreboard / barrier、active warp 比 % | 9.42 / 4.33 | 42.76 / 4.41 | 44.08 / 4.39 | 12.16 / 6.58 |
| DRAM read / write、十進 GB | 108.045 / 0.896 | 85.728 / 0.445 | 85.520 / 0.897 | 10.607 / 0.895 |
| DRAM throughput % | 21.26 | 44.31 | 43.59 | 1.97 |
| L2 sector hit / throughput % | 77.67 / 30.28 | 38.26 / 24.24 | 38.63 / 23.78 | 96.07 / 21.69 |
| Shared LSU wavefront throughput % | 50.32 | 35.52 | 34.73 | 51.02 |
| SASS local 命令、動的 | 0 | 0 | 0 | 0 |

**20% では、選択先が散ることで生じるメモリ依存待ちが主要な制約。** C は Dense の約24%の HMMA で、DRAM 読出しは約79%残る。最大の stall は long scoreboard。DRAM はピーク比43.59%、Tensor は26.35%で、単純な帯域飽和や演算飽和の証拠はない。128 threads と216 registers/thread では3 CTA 分で82,944 registers を要し、[V100 の SM 当たり65,536](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html#occupancy)を超える。常駐2 CTA で SMSP ごとの eligible が0.40に留まり、待ちを隠しにくい。各値は個別の指標で、stall 比率をそのまま経過時間の割合には換算できない。

### 同じ演算量で選択先だけを変える対照

[追加合成試験](evidence/phase-4c.2a/locality.py) は、各 head の先頭 query tile の選択 ID を同じ head の全472非 sink tile に複製した。sink 行・列、QKV、処理タイル数、有効行対、間接参照形式は同じ。隣接する非 sink query の共通 ID は平均30.74→106個。[交互11回](evidence/phase-4c.2a/locality.csv) と [追加計測](evidence/phase-4c.2a/locality-ncu.log) で、C の HMMA はどちらも12,808,355,840命令だった。

| C | 通常の20% | 同じ ID を共有 |
|---|---:|---:|
| Event 中央値 ms、追加対照内 | 219.598 | 158.710 |
| DRAM read GB | 85.520 | 5.683 |
| L2 hit % | 38.63 | 98.10 |
| long scoreboard % | 44.08 | 12.04 |
| eligible warps / SMSP | 0.40 | 0.64 |
| Tensor pipe active % | 26.35 | 38.49 |

通常20%列の counter は上表の測定。参照先が揃うと時間は27.73%減った。スコアに基づく選択結果は変わるため、品質維持の候補としては採用しない。DRAM 値は kernel 全体で、K/V だけの読出しや ID ロード単独のコストは未分離。K64 全選択は Dense と同数の HMMA でも全命令が約15.9%多く、時間は約14.2%長い。K ループ、softmax 更新、同期が倍の頻度になり、間接参照も残る。Dense は short scoreboard 11.61%、wait 21.19%、shared 指標50.32%。各処理の単独寄与や Dense の唯一の律速は確定していない。

## 5　回帰、安全性、未達事項

- [4C.1 Oracle 8件](evidence/phase-4c.2a/cpu.log)、基準 commit から再ビルドした [CPU 13件](evidence/phase-4c.2a/cpu-tests.log)、[volta_component](evidence/phase-4c.2a/focused.log) が合格。既存 Dense の3 policy、範囲異常、head 選択と graph replay を含む。新規 Sparse の Graph 対応は未実施。
- [SM70 のみのビルド](evidence/phase-4c.2a/build.log)、[SASS](evidence/phase-4c.2a/sass.log)、[strict-hot](evidence/phase-4c.2a/spills.json) は4 entry、HMMA.884.F32.F32 を確認。静的 HMMA 行数 A 512、B/F/C 各384。LDL/STL、stack、spill は全て0。CUDA 12.9 の旧 arch 廃止予告あり。[Sanitizer](evidence/phase-4c.2a/sanitize.log) は C の129全選択、1,140の20%、F の65対角に各4 tool。エラー・hazard・警告0。全尺 Sanitizer は未実施。
- [perf_lint](evidence/phase-4c.2a/perf.log) は違反0。[style_scan](evidence/phase-4c.2a/style.log) は終了0だが clean 扱いで検査省略と既存類似箇所の表示があり、全面合格には含めない。いずれも sweet のローカル確認。

### 実モデルの Q/K/V 取得案

実測は4C.2Bの審査対象に延期した。[4A の観測版](evidence/phase-4a/README.md) が記録するのは GEMM 形状・時間等で、既存の dense::Trace.values[1] は RMS/RoPE 前の射影値。変換後・量子化前の全 Q/K/V を選択 head だけ取り出すには、独立観測版の追加と赤いマグの固定 Ref2VA 実行が必要になる。通常版を触らずに実施できる取得点を確認し、今回の単体検証から分けた。合成入力の数値誤差をモデル近似精度には外挿しない。

1. [4A の固定条件](phase-4a-report.md) で、0始まり step 2 と7、block 0/24/40/45/48/49、head 0/27/55 を事前固定。Refiner は除外。観測版だけで prepare.cu の stage 完了後、prepare と dispatch が領域を再利用する前に、同じ stream で変換済み FP32 Q/K/V の対象列を抽出する。step、block、head、行写像、指数、status を対応付ける。
2. Reblock、centroid、anchor には選択 head の全 Q が必要。全有効 K/V を含め1組 30,950×128×3×4＝47,539,200 B。36組で約1.59 GiB、1組ずつ処理すれば生の保持は約45.34 MiB。sweet のディスクは試験前342 GiB、追加対照後320 GiB 空き。開始時に再確認し、私有ディスク領域だけを使う。
3. 同一置換と20% mask を作り、各 head で今回と同じ24行を抽出し全 key を走査。FP64 Dense、Mask-only、Summary 付き Spark の出力と LSE を modality・block・step ごとに比較し、sink は全選択で照合する。非ゼロ指数の head は区別し、指数0限定の今回の GPU へは渡さない。集計だけを残し、Q/K/V、latent、生成媒体は登録しない。

**次の判断**。4C.2B では固定の補集合と CPU 生成 summary を用い、選択行と未選択側の質量を同じ softmax に各一度だけ加える。C を比較対照に残し、sink、部分タイル、自然対数補正、レジスタと spill を再検査する。速度面では選択 ID を変えず近い参照先の query をまとめられるかを後続の設計課題とする。GPU routing、再配置、指数・数値 policy、共有 DiT 統合、実生成の品質・時間は未検証。4C.2B 以降の実装は ChatGPT の技術レビューと依頼者の承認を待つ。
