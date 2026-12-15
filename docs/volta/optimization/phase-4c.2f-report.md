# Phase 4C.2F　SM70 Spark Attention 統合経路の最適化

2026年12月15日 JST　[手順と証拠](evidence/phase-4c.2f/README.md) ・ [開発計画](implementation-plan.md) ・ [4C.2E](phase-4c.2e-report.md) ・ [数値受入条件](phase-4c.2e-restart.md)

**独立経路の直接転送 Cache 込み平均は 340.591 → 293.556 ms/block（−47.035 ms、−13.81%）。プロセスのピークは 11,216 → 6,594 MiB。** 固定 k15、FP64 射影、Pinned host 直接転送を第一候補とする。承認範囲の新規未達は 0。**4C.3 で明示 opt-in の統合試験に進むことを推薦する。** ChatGPT の技術レビューと依頼者の次の承認を待つ。

## 比較範囲と実効性能

開始時の GitHub `maestro-mu/tela-volta`、`feature/volta-optimization` は [40c70ca](https://github.com/maestro-mu/tela-volta/tree/40c70caf52c4e38b5f0dfc97a2b21408621506a2)。sweet、Tesla V100 PCIe 32 GiB、SM70、driver 580.196.07、CUDA 12.9.86、GCC 14.3。従来の 1Cat と CUTLASS の固定 revision と clean 検査、ccache、共通 GPU lock、稼働確認を維持した。既存 2 context を変更せず、新規 capture、動画生成、製品・Dense・共有 DiT の変更はない。

全尺相当の合成入力は batch 1、30,950 行、Sparse 30,240 行、56 heads、d=128。完全な映像 472 tile に対し 20% の 94 tile と sink 12 tile を選択し、混合 tile を含む sink query は全選択。各反復で Reblock、逆写像、配置、検査、Routing、代表生成・変換、Attention、復元と出力配置を計測した。確保・初回入力 H2D・計測用番兵初期化・比較用の保存と読戻しは除外した。下表は CUDA Event の各区間の中央値、単位 ms。旧値は 4C.2E 実測。新値は [全反復](evidence/phase-4c.2f/samples.csv) と [範囲・平均](evidence/phase-4c.2f/summary.json) に対応する。

| 方式 | Reblock / load | 本体 | 前後処理込み | 接続全体 | 接続最小～最大 |
|---|---:|---:|---:|---:|---:|
| 旧 FP64 再計算 | 47.260 | 262.734 | 306.316 | 363.961 | [旧個票](evidence/phase-4c.2e/reblock/timing.csv) |
| FP64 再計算 | 37.854 | 244.898 | 274.338 | 312.305 | 311.266～312.545 |
| FP32 再計算 | 26.494 | 244.662 | 274.180 | 300.780 | 299.964～301.115 |
| 直接転送 miss | 37.856 | 244.702 | 274.233 | 312.221 | 311.392～313.050 |
| 直接転送 hit | 0.526 | 244.808 | 274.284 | 274.919 | 274.440～275.429 |
| FP64、領域共用なし | 37.834 | 243.929 | 273.361 | 311.294 | 310.680～311.967 |
| FP64、補正 28 / 高速 28 | 37.847 | 318.957 | 348.439 | 386.391 | 385.945～387.188 |

本体は Exact と Summary 適用。前後処理込みは times[0]～[15]。新経路の gather は入力参照と変換へ、scatter は復元へ移ったので、**採否には処理範囲が共通の接続全体**を使う。旧版の gather / scatter を新しい時間に足さない。再計算は warm-up 4 回後 11 回。直接転送は 2 block で miss 2、hit 2 を繰り返し、各 22 回の算術平均で Reblock 19.191、接続全体 293.556。別プロセスの再測定は 293.618、293.584 ms。計 132 回の平均は 293.586 ms。

### P と H

[4B の定義](spark-design.md) に合わせ、実装で実際に処理した padded 行列積を数えた。Exact は 64 行粒度、Summary は全 484 列を 16 の倍数 496 へ pad し、補集合を適用する。1 block は `4×128×56×((472×106+12×484)×64²+472×64×496)` = 6,987,475,582,976 FLOP。softmax・Routing・代表生成は演算数に含めない。

- 直接転送 44 回の平均本体 244.735 ms で **P = 28.55 TFLOP/s**。旧 FP64 本体中央値からは 26.60 TFLOP/s。補正 28 head の再計算では平均本体 319.064 ms、P = 21.90 TFLOP/s。診断の重複計算を有効 FLOP に上乗せしていない。
- 平均付帯時間は接続全体から本体を引いた **48.821 ms/block**。300 sparse block に外挿した総付帯は **14.646 秒**。[4A のトレース](evidence/phase-4a/full-blocks.csv) の step 3～8（1 始まり）の Q/K・V FP16 化 8.532 秒と出力検査・復元 3.235 秒を差し引き、**差分 H は約 2.879 秒**。別計測の status 読戻し平均 0.021 ms まで直列加算すると約 +0.006 秒。Event を待つ host 時間は GPU 処理と重なる。推定 H は 10 秒の目安内。Reblock の 12 ms/block に対しては 7.191 ms 超過した。
- 同じ 300 回の独立経路で約 102.18 → 88.07 秒、差は約 14.11 秒。旧変換費の控除は H を算出する際の一度だけ。実モデルでの head 分布、製品の layout・同期、Dense warm-up、他の層を含む生成時間は未測定。

## 候補別の判断

[各候補の確保量](evidence/phase-4c.2f/allocation.json) ・ [一致検査](evidence/phase-4c.2f/checks.log)。A と B を同一プロセスで交互に各 11 回。各値は接続全体中央値、短縮は A−B、単位 ms。build ごとにコード生成が異なるため、短縮値同士は加算しない。VRAM は A/B 共通で予約した要求量 MiB。各行の B は全尺の O と自然対数 LSE で旧 k15 とのビット一致を確認した。FP32 射影と領域共用は別途比較した。

| 候補 | A → B | 短縮 | VRAM | 判断と理由 |
|---|---:|---:|---:|---|
| overlap | 364.330 → 356.798 | 7.532 | 10,866.06 | 採用。選択の重なる query を近づける費用は約 0.06 |
| striped | 364.040 → 414.605 | −50.565 | 10,865.96 | 不採用。同じ query 番号で head を先に進めると Exact が悪化 |
| sinks | 364.088 → 363.546 | 0.542 | 10,865.96 | 不採用。全 head の sink CTA を先頭へ集める効果が小さい |
| compact | 364.412 → 358.623 | 5.789 | 10,865.96 | 採用。選択 ID 列を CTA 内共有メモリに先読み |
| limited | 364.216 → 509.139 | −144.923 | 10,865.96 | 棄却。3 CTA を狙うレジスタ制限で spill |
| bench-ids | 356.192 → 350.600 | 5.592 | 10,866.06 | 採用。overlap に ID 共有を追加しても有効 |
| f_few-tile | 682.763 → 491.663 | 191.100 | 10,866.06 | 採用。全 head のごく少数の行に補正 |
| f_mixed-tile | 521.012 → 427.341 | 93.671 | 10,866.06 | 採用。半数の head に同じ補正 |
| f_scaled-tile | 688.506 → 562.659 | 125.847 | 10,866.06 | 採用。全 head の全 tile に補正がある場合も改善 |
| bench-reuse | 356.469 → 358.076 | −1.607 | 10,866.06 | 単独不採用。bias 共有・確率領域共用だけでは遅い |
| bench-fuse | 356.053 → 350.654 | 5.399 | 10,866.06 | 採用。Exact と Summary を同じ CTA で適用 |
| test-fuse | 350.992 → 345.937 | 5.055 | 10,866.09 | 採用。ID 共有との併用も有効 |
| bench-shadow | 903.552 → 775.570 | 127.982 | 10,926.42 | 採用。diagnostic の非担当 PV を省略し警告 80 を維持 |
| test-dual | 345.328 → 337.598 | 7.730 | 10,866.09 | 採用。親子の score を同じ K 読出しから計算 |
| test-balance | 345.419 → 343.503 | 1.916 | 10,866.09 | 採用。landmark の最遠対探索を 16 warp に分担 |
| test-values | 345.593 → 330.369 | 15.224 | 10,866.09 | 採用。V peak 還元を並列化し、変換を行ごとに実行 |
| test-mapped | 330.743 → 324.415 | 6.328 | 10,866.09 | 採用。並列 V を共通にして直接 gather・変換。再読込み費を含む |
| test-scatter | 331.471 → 327.768 | 3.703 | 10,866.09 | 採用。並列 V を共通にして V 復元と出力配置を一括処理 |

### 局所性と Summary

[CTA 配置](evidence/phase-4c.2f/locality.cuh) は head 内に等間隔の基準 query を 16 枚置き、選択 bit の共通数が最大の基準、共通数の降順、元 ID の順で起動番号を割り当てる。毎回 GPU で作る表は 108,416 B。[隣り合う要求](evidence/phase-4c.2f/neighbors.json) 26,376 対で共通の Sparse key は平均 18.744 → 23.480 枚。K/V の再利用を狙う論理配置であり、実際の SM 割当順は保証されない。K/V の物理順、sink の扱い、ID の昇順、tile 内の積和順を維持した。別の head-major 配列への転置は試していない。

[指数と統合処理](evidence/phase-4c.2f/attention.patch) では補正 head の Q 行指数を CTA 内に保持し、K の各 64 行分を共有する。両方が 0 の組だけ通常の scale 乗算を使い、非ゼロの組は元の仮数・指数復元を通す。[合成入力](evidence/phase-4c.2f/f_shapes.py) は Q/K の一部を 2⁻²⁵ 倍、V を 2¹⁶ 倍した。few と mixed は 8,192 行間隔、scaled は Q 全行と K の先頭以外の全行。実モデルの発生頻度を表す値ではない。

normal の高速 head では、Exact の完了後に CTA 内で 16 行ずつ 4 回、同じ代表 K/V と bias を参照する。bias を共有し、読み終えた score 行に確率を置き、PV 後に分子へ再利用する。Exact の FP32 出力と LSE は同じ丸め境界を保つため一旦書く。K/V の CTA 間再利用はキャッシュに依存し、書込み自体はほぼ減っていない。補正 head と診断は別の適用 kernel を使う。診断の高速 head は QK と確率誤差計算を維持し、出力を担当しない PV だけ省いた。

### Reblock と配置変換

[二段処理](evidence/phase-4c.2f/dual.cuh) は、全 node で分割後の子が再標本化せず、左右とも 2 leaf 以上となる段に限定した。親の landmark 更新後に両子の方向を先に求める。1 回の projected K 読出しで親と左右両方の内積を同じ FP64 還元順で計算し、安定分割後に該当する子の値だけを使う。余分な内積、score 対の保存・再読込みを含めた。K pack 終了後の領域を利用した。後段の最遠対は軽い行と重い行を組み、同点は従来の小さい組番号を優先する。

FP64 再計算の段階別中央値は K pack 3.670、射影 8.841、norm 2.201、全段の score 13.284、landmark 5.166、境界選択と置換 3.177 ms。最終 landmark は旧 4.210 → 3.015 ms。FP32 は pack 2.724、射影 4.451、norm 1.145、全段 score 8.359 ms。再計算は旧 FP32 の 31.728 → 26.494 ms。新 FP64 より 11.360 ms 速いが、同点差があるため比較専用に留めた。

[入出力処理](evidence/phase-4c.2f/io.cuh) は V peak を head 当たり 128 CTA に分割し、最終的な head 指数を一度決める。Q/K と V の half 化、平均と代表の FP64 計算は engine の元行を直接参照する。V 並列化単独で QKV 変換は約 25.0 → 9.8 ms。直接参照時は約 11.2 ms に増えるが約 7.3 ms の独立 gather が消える。逆写像に従う最終配置で V 指数を一度だけ戻し、非有限の検査、全体 status 合算、拒否時の O・LSE 無効化を維持した。

### 実機カウンタ

[Nsight Compute 2025.2.1](evidence/phase-4c.2f/counters.csv)、[旧カウンタ](evidence/phase-4c.2e/reblock/counters.csv)。単独 replay、FP64 再計算、全 head 高速。DRAM は十進 MB、stall は long scoreboard。下表の counter と Event は別計測。

| kernel | DRAM 読 / 書 MB | L2 hit % | occupancy % | stall % |
|---|---:|---:|---:|---:|
| 旧 fast | 86,611.9 / 897.5 | 37.68 | 12.48 | 44.60 |
| 旧 merge_scaled | 1,430.5 / 871.6 | 94.24 | 12.45 | 42.07 |
| cluster | 1.7 / 0.0 | 64.78 | 24.62 | 9.81 |
| fused | 81,699.6 / 1,771.0 | 54.74 | 12.48 | 38.81 |
| apply（担当なし） | 0.002 / 0.0 | 96.36 | 9.54 | 11.42 |
| dual（root） | 1,752.9 / 42.5 | 7.50 | 70.77 | 68.97 |
| reuse_scores（次段） | 33.9 / 12.7 | 53.65 | 91.15 | 93.09 |
| landmarks（最終段） | 414.9 / 18.1 | 5.54 | 49.58 | 9.49 |
| quantize_rows（Q） | 894.3 / 450.3 | 38.15 | 88.37 | 40.63 |
| pack_values | 894.3 / 443.0 | 35.73 | 76.97 | 79.93 |
| restore_scatter | 902.8 / 894.3 | 53.55 | 79.83 | 86.88 |

旧 2 kernel と fused の HMMA はともに 13,647,413,248。読出し差は約 6.34 GB。L2 hit は統合後の値で、グループ化単独への帰属はできない。occupancy は改善しなかった。[棄却した制限版](evidence/phase-4c.2f/trial.build.log) は 168 registers、spill stores 168 / loads 204 B。[最終版](evidence/phase-4c.2f/rb.ptxas.log) の fused は 254 registers、共有領域は動的 31,744 + 静的 4,160 B。landmarks は 512 threads、47 registers、36,960 B。

## メモリ、Cache、共存

[要求量](evidence/phase-4c.2f/allocation.json) ・ [プロセス監視](evidence/phase-4c.2f/memory.json)。単位 MiB。物理要求量は入力・出力の独立検証用複製を含む。プロセスと GPU 全体のピークは別の起動で旧 full 合成を identity 表、直接転送にして各 2 回測った。

| 構成 | 物理要求 | 空き容量差 | プロセスピーク | GPU 全体ピーク |
|---|---:|---:|---:|---:|
| 元の配置相当 | 10,865.96（4C.2E） | 10,908 | 11,216 | 12,247.8 |
| 直接参照・復元融合、共用なし | 9,172.80 | 9,214 | 9,522 | 10,553.8 |
| 同、領域共用 | 6,250.69 | 6,286 | 6,594 | 7,625.8 |

**領域共用を採用する。** 同じ再計算の接続中央値で +1.011 ms、ピークは共用だけで 2,928 MiB、従来配置から 4,622 MiB 減った。前後の実行順とばらつきがあるため +1.011 ms は観測差として扱う。論理 Attention scratch 2,303.886、FP64 Reblock scratch 1,758.156、表と置換 19.803。共用時は物理要求から engine 入出力 3,391.768 を除くと 2,858.918 MiB。FP32 射影は論理 Reblock scratch 934.781 だが、同じ最大形状の領域を予約したため総要求は変換した因子の分だけ増え、6,254.19 MiB だった。

- [生存区間の実装](evidence/phase-4c.2f/movement.patch) は single stream の順序で 3,388 MiB を共用する。padded FP32 1 面 S = 847 MiB。K pack が [0,2S)、projected K が [2S,4S)。射影後、pack の一部を子の方向と score 対へ貸し出す。分割後は half Q/K/V を [0,1.5S)、中間 O を [1.5S,2.5S)、engine 出力を [2.5S,3.5S) に置く。padding は再初期化する。非同期保存する置換・逆写像・結果 status は別に維持する。
- [Cache 単体](evidence/phase-4c.2f/cache.csv) は 50 block で direct / stage 各 150 store、150 hit。Pinned は 323.000 MiB、2 block の接続計時では 12.922 MiB。direct の staging VRAM は 0。[合成連続入力](evidence/phase-4c.2f/pair.csv) の両 hit は保存置換の対照と各 18 項目一致。所有条件 11 種、cancel/retry/replan、pin 上限、stage 確保失敗も再確認した。先読みの接続時間は今回再計測していない。
- RSS 最大約 2,863 MiB、swap・warm write・孤児・終了後 VRAM リークは 0。[GPU 状態](evidence/phase-4c.2f/gpu.log) は profiler 前後で 758 → 740 MiB。−18 MiB の原因は未確定。2 context は残り、実験プロセスは残っていない。既存の W4A16 計画や他アプリとの共存に使える余地を増やしたが、重みを同時常駐させた測定や他アプリの実負荷試験はしていない。

## 数値と回帰

[独立監査](evidence/phase-4c.2f/audit.log) ・ [4C.2D 追補](phase-4c.2d-acceptance-addendum.md) ・ [0C の FP64 / Decimal 参照](phase-4c.2e-0c-report.md)

- 固定 k15、FP16 Tensor Core operand、FP32 累積、確率の 2¹⁵ 倍と分子の逆スケール、FP32 分母、自然対数 LSE を維持した。通常域の相対 L2 ≤ 0.002、cosine ≥ 0.99999、最大絶対差 ≤ 0.01 × max(1, ‖参照‖∞)、LSE 最大差 ≤ 0.01 と、全成分が RN32 でゼロになる例外を変更していない。
- [固定置換](evidence/phase-4c.2f/corpus.csv) は最適化後の変換・Attention 起動を使い、合成 1,628/1,628、実モデル 20% と全選択で各 216/216。[Dense 保存結果](evidence/phase-4c.2f/dense.csv) は 216/216。[当初の対照](evidence/phase-4c.2f/attention.csv) は k15 12/12、旧 Dense 4/6 未達を維持。[tiny / unit](evidence/phase-4c.2f/limits.csv) は 6/6。
- [広域](evidence/phase-4c.2f/wide.csv) では同一 operand 参照で 123/334 未達、GPU logit 固定で 124/334 未達。[追加](evidence/phase-4c.2f/extra.csv) は 14/14 未達。旧表と全行比較し新規未達 0。k0、全面 FP32 PV、補償付き FP64 と Decimal の既存対照を保存し、通常経路で高精度補正を自動発動しない。
- [全尺合成](evidence/phase-4c.2f/full.csv) は全 56 heads の CPU FP64 所属差 0。[旧 GPU の 27 配列](evidence/phase-4c.2f/full-parity.json) と score、置換、sink、順・逆写像、指数、代表、bias、ID、補集合、出力、LSE がビット一致した。検証 dump は中間値を保持するため共用を外す。実際に共用した check でも全尺通常・少数補正・全 tile 補正・mixed の O/LSE、通常の engine 順 O/LSE と置換が一致した。
- [射影の合成比較](evidence/phase-4c.2f/compare-structure.csv) は各 12 heads。FP32 の同点対照で FP64 Oracle と 68 位置、8 行の tile 所属差が残り、FP64 では 0。実モデルは既存 Eros-Max v1.0 orthfix INT8、赤いマグカップ、640×1152、141 frames、24 fps、LCM 8 step、CFG1、Shift 12/3。保存済み step 2・7 × block 0・24・40・45・48・49 × head 0・27・55 を各 1 head で再実行した。
- [実モデルの構造](evidence/phase-4c.2f/real-structure.csv) は両射影の置換・所属差 0。[同一論理行の局所比較](evidence/phase-4c.2f/real-groups.csv) は各 216/216、最大相対 L2 0.000818596、最小 cosine 0.999999892、最大 LSE 差 0.00162978。各群の最大絶対差も契約内。6 分類は映像全体・純 Sparse 映像・混合 sink 映像・Text・Sheet・Audio。独立 Attention 参照は各組 24 行、計 864 query。実際の純 Sparse 映像の対 Dense 相対 L2 中央値 0.019394 は近似差を含む。連続 step の画質保証には使えない。
- [policy](evidence/phase-4c.2f/corpus-policy.csv) は normal と diagnostic の受理出力一致、実モデル診断警告 80、strict 受理 0/36 のまま。strict の拒否、half 変換損失、相殺・未使用代表の診断問題を残す。実モデルの step 2 と 7 の間で Cache は使っていない。

### 検査と修正履歴

[ビルド](evidence/phase-4c.2f/build.log) ・ [CPU](evidence/phase-4c.2f/cpu.log) ・ [SASS](evidence/phase-4c.2f/rb.sass.log) ・ [strict-hot](evidence/phase-4c.2f/rb.spills.json) ・ [Sanitizer](evidence/phase-4c.2f/sanitizer.log)

直接参照版の監査で、検証用の入力コピー中の NaN をゼロにした後、次の反復が受理され得ることを発見した。V NaN の単発は admission 4、修正前は warm-up 後の 2 反復とも 0 を再現。[修正](evidence/phase-4c.2f/guard.patch) は既存の status 読戻しで入力異常なら次の反復前に終了する。修正後の normal / strict / diagnostic はすべて 4 で O/LSE を無効化し、反復試験は計測行を返す前に停止した。固定 corpus と小形の比較はこの host 検査追加前の検証版、実モデルの GPU 置換、全尺、最終速度・資源は追加後の版。変更前後の SASS 命令集計の一致を確認した。初期の試験バイナリ名と C++ ヘッダー名、合成生成スクリプト名と既存 Python module 名の衝突は解消し、該当作業を再実行した。

CPU CTest 13、FP64 Oracle 8、Summary 4、境界 45、volta_component 合格。perf_lint と style_scan の strict は終了 0。既存の重複報告と増分走査の省略があり、パッチ全体のスタイル保証には使わない。SM70 接続 64、Cache 3 entry は hot / cold spill 0、LDL / STL 0。動的 cuBLAS 内部は静的検査の対象外。Compute Sanitizer は memcheck、initcheck、racecheck、synccheck で FP64 全零、FP32 端数、mixed diagnostic、Cache 小形の計 16 実行、エラー・競合 0。全尺への適用はしていない。

## レビューで決めること

1. 既知の k15 未達と strict の制限を明示したまま、FP64 射影・直接転送・一時領域共用を次の opt-in 試験候補とするか。製品既定は Dense を維持する。
2. 今回は RMS/RoPE 済みの連続 3 面。製品 [Dense の呼出し](../../../native/src/models/h3/dense.cpp) は 3×width の行 stride を持つ。接続時には transform、配置変換費、非同期寿命、予算不足と再計画、無効入力、off 時の回帰を改めて検証する必要がある。
3. 実モデルでの連続 step の再利用品質は未検証。新規観測が必要になった場合は範囲を事前に提示し、別途承認を得る。4C.3 以降の開発は未着手。
