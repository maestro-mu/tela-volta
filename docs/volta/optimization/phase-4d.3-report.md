# Phase 4D.3　Dense Attention の K/V 配置と変換費用

2026年12月15日 JST　[個票・再現手順](evidence/phase-4d.3/README.md) ・ [独立ベンチマーク](../../../scripts/volta/dense/layout/) ・ [計画](implementation-plan.md) ・ [4D.2](phase-4d.2-report.md)

## 結論

**全尺の統合候補は K128 demand に B（K だけ Head-major）を組み合わせ、FP16 変換時に直接格納する方式。** 追加 scratch は 0 B。全尺通常の前後処理込みで同一セッションの demand 569.780 → 565.005 ms、15 head 補正ありで 971.174 → 958.185 ms。対応する 16 試行でそれぞれ 15 勝、16 勝。効果は通常で 1% 弱にとどまる。短尺には適用を推さない。

- 4D.4 でまず検証すべき対照は、現行と、V の先読みだけをやめる demand + A。B は全尺の追加候補とし、実モデルの既存バッファ共有や維持費に見合わなければ A に戻す。現行の query 優先 CTA と K128 を維持する。
- K128 direct（4D.2 の demand + compact）は第二候補のまま。ここでいう「直接格納」は変換先の変更であり、direct とは別。direct との組合せは未測定。K64、独立複製、C、D の製品採用は推奨しない。
- 基準は `maestro-mu/tela-volta` の `feature/volta-optimization`、`b84422442124edd6375eca9899407040766f27d2`。4D.2 承認後の独立 L0 のみ。製品、Spark、数値契約、固定依存、環境の変更はない。全尺動画は生成せず、製品の短縮量は未測定。

## 比較した処理

[設計](dense-attention-design.md) と [既存の leaf](../../../native/src/kernels/attn/compat/leaf.cu) に合わせて、D=128、64 query × 128 key、128 threads、grid=(⌈R/64⌉, B×H, 1)。Q と出力は [B,R,H,D]、自然対数 LSE は [B,H,R]。変更対象の FP16 平面だけを [B,R,H,D] から [B,H,R,D] へ移す。H=56 では同じ head の行間が 14,336 B から 256 B に縮まる。各行内の連続性と 16 B 単位の読出しは元からある。K/V の走査順、softmax 更新、P の丸め、MMA と FP32 累積順序は固定した。

| CSV の variant | 方式 | K | V |
|---|---|---|---|
| current | 現行 K128、V 先読みあり | 現行 | 現行 |
| demand | A、V は PV で読み始める | 現行 | 現行 |
| head_k | B、demand | Head-major | 現行 |
| head_v | C、demand | 現行 | Head-major |
| head_kv | D、demand | Head-major | Head-major |

1. **独立変換**　[pack_rows](../../../scripts/volta/dense/layout/pack.cu) は 1 CTA で同じ batch/head の 16 行、各行を 16 個の uint4 でコピーする。B/C は 1 起動、D は K、V の順に 2 起動。指数は動かさない。fast は別領域を読み、補正 head や診断の semantic は元の operand を読む。使い切りのコピーなので逆変換は不要。
2. **直接格納**　全尺通常で有望だった B と D のみ。[生成処理](../../../scripts/volta/dense/layout/store_layout.py) は既存 quantize_rows の K、D ではさらに quantize_values の最終 half 書込みだけを変更する。元の領域を使い、指数・フラグ・誤差計算は元の添字を維持する。補正 head と診断の semantic も同じ論理値を読むように、対応する K/V iterator の開始位置と行幅を変える。ここを変えないと、混在時に別 head の値を読んでしまう。両方式とも元の fast 判定が偽なら変換も特殊化も行わず、従来の semantic 経路を使う。

## CUDA Event による比較

sweet の Tesla V100 PCIe 32 GiB、SM70 のみ、CUDA 12.9.86、GCC 14.3、Release。B=1、H=56、D=128、Normal、Q 作業域を再利用。4D.1 と同じ決定的な合成入力。混在は 4C.4 A の step 0、block 49 のマスクで通常 41、指数補正 15 head。各条件で全方式を 2 周 warm-up 後、先頭を 3 つずつ動かして 16 回ずつ交互測定した。2 セッションの基準は独立に採り直した。

単位は ms。各時間はそれぞれの中央値。差と勝数は同じ round の **候補 − demand** で計算し、負が短縮。中央値同士の差とは一致しない。本体は変換終了から早期 return を含む 3 起動の完了まで。総時間は attend の直前から出力完了までで、入力変換、指数、検査、独立コピー、V 復元を含む。plan 作成、確保、転送、検算、profiler は除く。直接格納の書込み費用は準備に含まれる。

### 方式 1　既存 FP16 からのコピー

[320 試行](evidence/phase-4d.3/samples.csv) ・ [集計](evidence/phase-4d.3/summary.csv)

| 全尺 | 通常 本体 | コピー | 総時間 | 対応差・勝数 | 混在 本体 | コピー | 総時間 | 対応差・勝数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 現行 | 541.142 | 0 | 584.504 | +11.655・0 | 937.191 | 0 | 981.755 | +12.033・0 |
| A | 529.525 | 0 | 573.340 | — | 924.739 | 0 | 969.376 | — |
| B | 521.142 | 1.118 | 565.510 | −6.108・16 | 920.055 | 1.103 | 965.844 | −3.839・14 |
| C | 529.681 | 1.104 | 574.008 | +2.595・3 | 921.908 | 1.103 | 967.809 | −1.633・14 |
| D | 517.527 | 2.222 | 563.009 | −9.440・14 | 930.937 | 2.206 | 977.744 | +9.238・0 |

通常では D の本体が最短で 53.07 TFLOP/s。混在は 16 回とも総時間が悪化した。B は両条件でコピー費を回収できた。C は多数を占める通常で本体も総時間も改善せず、追加開発を止めた。

### 方式 2　FP16 変換先の変更

[256 試行](evidence/phase-4d.3/store/samples.csv) ・ [集計](evidence/phase-4d.3/store/summary.csv)

| 全尺 | 通常 準備 | 本体 | 総時間 | 対応差・勝数 | 混在 準備 | 本体 | 総時間 | 対応差・勝数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 現行 | 36.414 | 540.193 | 583.614 | +13.195・0 | 36.273 | 936.107 | 980.674 | +9.162・0 |
| A | 36.720 | 526.431 | 569.780 | — | 36.295 | 926.589 | 971.174 | — |
| B | 36.705 | 521.161 | **565.005** | −5.303・15 | 36.988 | 912.944 | **958.185** | −12.653・16 |
| D | 36.066 | 523.861 | 566.993 | −2.090・9 | 36.151 | 920.118 | 964.699 | −6.080・16 |

4D.2 追加試験の通常は現行 539.449、A 529.107 ms。今回の A は 2 回のセッションで本体が約 3.1 ms 異なる。異なるセッションの最速値を引き算しない。方式 2 の B は 52.70 TFLOP/s、現行との総時間の対応差は通常 −20.303、混在 −21.193 ms。A に対する総時間の両側符号検定は通常 p=0.00052、混在 p=0.000031。D の通常は p=0.804。反復の独立性や多重比較を補正していない探索的な指標で、実生成で同じ差が出る保証はない。D には V 書込みと semantic の V 読出しも変えるだけの一貫した利点がない。

### 734 行

| 方式 | 通常 本体 / コピー / 総時間 | 混在 本体 / コピー / 総時間 |
|---|---:|---:|
| 1 現行 | 0.491 / 0 / 1.605 | 1.027 / 0 / 2.130 |
| 1 A | 0.494 / 0 / 1.613 | 1.035 / 0 / 2.138 |
| 1 B | 0.487 / 0.031 / 1.635 | 1.027 / 0.031 / 2.162 |
| 1 C | 0.500 / 0.030 / 1.648 | 1.035 / 0.031 / 2.170 |
| 1 D | 0.478 / 0.061 / 1.658 | 1.020 / 0.061 / 2.184 |
| 2 現行 | 0.455 / 0 / 1.485 | 1.029 / 0 / 2.127 |
| 2 A | 0.463 / 0 / 1.495 | 1.035 / 0 / 2.134 |
| 2 B | 0.451 / 0 / 1.500 | 1.013 / 0 / 2.132 |
| 2 D | 0.439 / 0 / 1.472 | 1.004 / 0 / 2.104 |

独立コピーは全候補で総時間が悪化。直接格納 B の総時間の対応差は通常 +0.00256、混在 −0.00256 ms。D の短縮も 0.023～0.030 ms 程度で、短尺専用の実装は見送る。734 と 30,950 の間の切替点は調べていない。

## Nsight Compute での内訳

[独立コピーの 114 起動](evidence/phase-4d.3/counters.csv) ・ [集計](evidence/phase-4d.3/counter-summary.csv) ・ [直接格納の 72 起動](evidence/phase-4d.3/store/counters.csv) ・ [集計](evidence/phase-4d.3/store/counter-summary.csv)。Nsight Compute 2025.2.1.0、kernel replay、clock-control none、cache-control all。全尺通常 full の 3 回の指標別中央値。DRAM は十進 GB、Tensor は elapsed 基準。Long と Short は各 scoreboard stall の割合。時間はプロファイル中の値で Event とは別。

| 方式 | ms | DRAM 読 / 書 GB | L2 % | Tensor % | Long % | Short % | warp 命令 十億 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 現行 | 545.60 | 74.02 / 0.896 | 82.66 | 47.54 | 7.97 | 12.13 | 115.90 |
| 1 A | 526.55 | 9.91 / 0.897 | 97.30 | 48.05 | 8.54 | 11.92 | 115.82 |
| 1 B | 522.90 | 15.33 / 0.896 | 96.00 | 48.49 | 9.02 | 10.96 | 115.25 |
| 1 C | 528.14 | 17.42 / 0.895 | 94.68 | 47.46 | 8.40 | 11.48 | 115.93 |
| 1 D | 519.70 | 45.47 / 0.897 | 87.37 | 48.10 | 8.97 | 12.20 | 111.74 |
| 2 現行 | 544.32 | 71.62 / 0.896 | 81.96 | 47.01 | 7.91 | 12.11 | 115.90 |
| 2 A | 529.17 | 13.72 / 0.897 | 96.57 | 47.96 | 8.57 | 11.97 | 115.82 |
| 2 B | 522.04 | 15.46 / 0.897 | 94.25 | 48.47 | 9.04 | 10.95 | 115.25 |
| 2 D | 526.78 | 72.17 / 0.897 | 79.77 | 49.33 | 9.74 | 12.04 | 111.74 |

4D.2 の現行 / A は L2 84.01 / 95.59%、DRAM 読出し 64.74 / 10.97 GB だった。今回も A で大きく減る。B は A より少し速いが、両セッションで L2 は下がり DRAM 読出しは増えた。全尺通常の HMMA はすべて 53,732,704,256。B では動的 warp 命令が A より約 0.50% 少なく、Short が約 1 ポイント下がる一方で Long は増えた。行幅を定数化したアドレス計算や発行順の変化もあり得る。どれか一つを短縮の原因とは断定できない。

上表の full に含まない独立コピーは通常 B で読 / 書 0.444 / 0.442 GB。D の 2 本は計 0.887 / 0.956 GB。キャッシュ制御を伴う別起動の値で、各起動を合算して製品の DRAM 転送量とはみなさない。方式 2 は独立コピーを起動しない。既存の変換全体の費用は Event で測り、準備や finish のハードウェアカウンタは採っていない。

### 全尺混在

各 1 回。処理を担当した 2 起動を分けて示す。semantic は補正 15 head のみ。空の full も個票と Event 本体に含む。

| 方式 | mixed_full ms | L2 % | DRAM 読 GB | Long % | semantic ms | semantic Long % |
|---|---:|---:|---:|---:|---:|---:|
| 1 現行 | 396.01 | 84.96 | 49.77 | 7.83 | 533.26 | 35.07 |
| 1 A | 386.66 | 95.02 | 13.84 | 8.87 | 533.50 | 35.10 |
| 1 B | 381.16 | 95.18 | 15.15 | 10.02 | 533.63 | 35.11 |
| 1 C | 390.11 | 90.51 | 28.85 | 10.69 | 533.56 | 35.10 |
| 1 D | 391.35 | 74.86 | 73.29 | 11.58 | 533.60 | 35.09 |
| 2 現行 | 396.68 | 85.43 | 48.47 | 7.80 | 533.28 | 35.06 |
| 2 A | 386.21 | 96.05 | 9.36 | 8.65 | 533.44 | 35.11 |
| 2 B | 380.57 | 92.94 | 7.87 | 9.83 | 525.14 | 33.65 |
| 2 D | 395.52 | 68.68 | 85.10 | 12.31 | 523.90 | 33.35 |

独立コピーの semantic は同じ元配置を使い、約 533 ms のまま。直接 B では semantic も約 8 ms 短くなった。D は両方式で mixed_full の L2 が落ち、DRAM 読出しと Long が増えた。単発の replay だけで速さの順位は決めず、採否には通常の交互測定を使った。

### Global memory transaction 効率

[方式 1 の 76 起動](evidence/phase-4d.3/transactions.csv) と [方式 2 の 48 起動](evidence/phase-4d.3/store/transactions.csv) はそれぞれ別の SASS 測定。各条件 1 回で、下表は担当した起動の global load / store の効率（%）。Nsight の smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct と st.pct を使い、同じ測定のデータバイト数 ÷（セクター数 × 32 B）と照合した。

| 起動 | 734 行 | 30,950 行 |
|---|---:|---:|
| full | 99.95 / 99.85 | 100.00 / 99.85 |
| mixed_full | 99.88 / 99.87 | 100.00 / 99.87 |
| semantic（混在） | 47.87 / 25.13 | 47.27 / 25.13 |
| 独立コピー | 100 / 100 | 100 / 100 |

各起動で配置間の表示値は同じ。100.00 は丸め後の値。全尺 full の SASS 上の読出し量は約 536.88 GB で、キャッシュを通過した DRAM 読出し量と区別する。通常の L1TEX カウンタからは方式 2 の A / B で load が 15.82 / 15.63 セクター／要求。命令の転送幅、マスク、集計の違いがある。理論バイト数をこの L1TEX セクター数で割ると 100% を超える例があり、その推定を効率には使わなかった。今回、行間を詰めても既に高い fast 側のセクター効率は改善しなかった。

## メモリと資源

[独立変換](evidence/phase-4d.3/memory.csv) ・ [直接格納](evidence/phase-4d.3/store/memory.csv) ・ [プロセス単位](evidence/phase-4d.3/residency.csv) ・ [直接格納のプロセス](evidence/phase-4d.3/store/residency.csv)

| 比較 | 734 行の追加 B | 30,950 行の追加 B | 全尺 GPU 全体の使用量 MiB |
|---|---:|---:|---:|
| 現行 / A | 0 | 0 | 8,222 |
| 独立 B / C | 10,522,624 | 443,699,200 | 8,646 |
| 独立 D | 21,045,248 | 887,398,400 | 9,070 |
| 直接 B / D | 0 | 0 | 8,222 |

plan の scratch は Normal・Q 再利用で短尺 95,042,816 B、全尺 4,007,531,264 B。全尺の独立 D はこれに 846.29 MiB、合計 4,894,929,664 B。CUDA の確保単位を含む使用量の差は 848 MiB。計時では交互測定中の確保を避け、方式 1 は 2 面、方式 2 は 0 面を確保して全候補で共用した。上表は別の測定で候補ごとに必要分だけを確保し、確保直後と実行完了時の cudaMemGetInfo の大きい方を採った。両尺・通常混在それぞれ 2 回、全 72 件で解放後の増加 0 B。

[計時中の標本](evidence/phase-4d.3/environment.json) と [直接格納の標本](evidence/phase-4d.3/store/environment.json) は約 500 ms 間隔、289 / 233 件。SM 1,230～1,380 MHz、メモリ 877 MHz、54～73 ℃。GPU 全体の観測ピークも 9,070 / 8,222 MiB。これらは常駐クライアントを含む L0 の標本で、製品の瞬間最大値や W4A16 との同時動作の保証には使えない。

別途 [profile_mem.py](../../../scripts/profile_mem.py) を 20 ms 間隔で使い、全尺通常を各 2 プロセス、合計 18 回測定した。対象 PID のピークは現行・A・直接 B/D が 7,534 MiB、独立 B/C が 7,958 MiB、独立 D が 8,382 MiB。直接 B では実測でも増加しない。ホスト RSS は最大 997.87 MiB、swap、ディスク書込み、残存プロセスと終了後の VRAM 増加は全件 0。

GPU 全体の値は測定時点と API により異なる。profile_mem の全体基準値は 1,037.8 MiB、直接 B の全体ピークは 8,571.8 MiB。nvidia-smi の使用量は計時前後が 688 MiB、[Profiler の各区間](evidence/phase-4d.3/store/transactions.log) では変動し、最後の [プロセス測定](evidence/phase-4d.3/store/residency.log) 前後はともに 764 MiB。異なる測定の全体値を引き算せず、同じ測定内の差と PID 使用量を優先した。

[独立変換の属性](evidence/phase-4d.3/occupancy.csv) ・ [直接格納の属性](evidence/phase-4d.3/store/occupancy.csv) ・ [ptxas](evidence/phase-4d.3/ptxas.csv) ・ [直接格納の ptxas](evidence/phase-4d.3/store/ptxas.csv)。full は全て 255 registers/thread、動的 shared 34,304 B、静的 0 B、2 CTA/SM。mixed_full は B のみ 254 registers。semantic の動的 shared は 26,112 B、診断時は別に静的 256 B。通常 / 診断のレジスタ数は元の 247 / 250 に対し直接 B は 243 / 244、D は 244 / 248。独立コピーは ptxas / cuobjdump で 14 registers、Nsight の launch__registers_per_thread では 16。両方の値を区別して保存した。shared は 0 B。

[予備コンパイル](evidence/phase-4d.3/pilot.csv) では C の V 行幅を定数にした full、mixed_full とも stack 32 B、spill store/load 各 28 B。積の 32 bit 化では解消せず、iterator だけを引数化すると各 52 B。64 bit のままアドレスと iterator の双方に起動引数 128 を渡すと解消した。失敗版で性能計測はしていない。最終版は check_spills.py --strict-hot --all で SM70 の 34 / 39 エントリに spill なし。強制レジスタ制限は使っていない。直接格納用の独立ホストコードでは、追加バイト数を常に 0 と返す関数の未使用引数 2 個に GCC の警告が出た。数値 policy の warnings とは別。

## 数値と回帰

[独立変換](evidence/phase-4d.3/edges.csv) ・ [直接格納](evidence/phase-4d.3/store/edges.csv) ・ [短尺と全尺](evidence/phase-4d.3/store/shapes.csv) ・ [保存済み入力](evidence/phase-4d.3/store/real.csv)

各セッション内で現行を基準とし、Normal / Strict / Diagnostic 全てでビット一致を要求。方式 1 は 4 通り、方式 2 は 3 通りを現行と比較した。合計 **1,008 比較で不一致 0**。同じ合成条件の反復と実入力を区別する。

| 対象 | 独立コピー | 直接格納 | 確認内容 |
|---|---:|---:|---|
| 境界など 30 ケース | 360 | 270 | 0/1/63/64/65/127/128/129、B=2、Q 領域再利用、GQA 6:2、prefix 有無、segment、causal、重み、mask、NaN/Inf、微小値、変換損失、PV 相殺など。GQA・causal・weighted はそれぞれ単独の対照も追加 |
| 734 / 30,950 × 通常 / 混在 | 48 | 36 | 56 head。通常で status 0、混在で Strict admission 64、Diagnostic warnings 64、Normal は両方 0 |
| 実モデル 12 ケース | 144 | 108 | step 2/7 × block 0/24/40/45/48/49、各 head 0/27/55 の 3 head 組、全 30,950 行。保存指数も全行一致。既存の Strict 80、Diagnostic 80、Normal 0 を維持。56 head 一括の実入力ではない |
| focused 65 行 2 ケース | 24 | 18 | 通常と混在、3 policy。Sanitizer の対象にも使用 |

FP16 Q/K/V の全論理値、Q/K 行指数、V head 指数、スケールフラグ、admission と warnings、内部 FP32 出力、V 復元後の最終 FP32 出力、自然対数 LSE を照合した。物理配置を変えた K/V は、元の線形順から独立に変換先を引いて 16 bit ずつ比較する。拒否時は未定義の内部出力を除き、公開出力の NaN、全 mask の −∞ もビットで比較。別の [復元前照合](evidence/phase-4d.3/before.csv) と [直接格納の照合](evidence/phase-4d.3/store/before.csv) は、同じ GPU オブジェクトを使い、dispatch 直後の FP32 を退避した。境界・短尺・全尺・実入力で、拒否時を除く計 10,022,988,416 個の FP32 値は V の倍率を掛ける前にもビット一致した。

[初回の観測失敗](evidence/phase-4d.3/observer.log) を記録した。独立コピーでは既存 Graph テストが prepared の 2 起動後を読み、コピー分だけ早く LSE を検査した。直接格納ではテストが half の K/V を元の物理順で取り出し、prepared の FP64 参照で失敗した。[試験側のみ](../../../scripts/volta/dense/layout/observer.py) で前者は full と mixed_full が両方終わる位置へ、後者は half 取得を論理順へ修正した。指数の添字、参照計算、判定閾値、GPU オブジェクトは維持。再検査で [5 × 49 行](evidence/phase-4d.3/oracle.csv) と [4 × 49 行](evidence/phase-4d.3/store/oracle.csv) の全行が eager / Graph 一致。再計画、policy 切替、head 所有権を含む各 component ログも 4D.2 の current と SHA-256 一致。

[検査](evidence/phase-4d.3/checks.log) ・ [直接格納](evidence/phase-4d.3/store/checks.log)。共通の既存 CPU CTest は 13/13。両バイナリで focused memcheck、initcheck、racecheck、synccheck は各エラー・hazard 0。全尺に Sanitizer は適用していない。4D.2 の大規模な FP64 品質分布は再計算しておらず、既存の raw 入力の精度未達を解決したという意味ではない。

4D.1 と 4D.2 の証跡検算、今回の両ソースの再展開検査、perf_lint --strict と style_scan --include-tests --strict は成功。style_scan は変更なしと判定したファイルを省略する。Windows の CRLF checkout では verify_seppia_sync の 3 件が不一致となり、同じ基準 commit の LF 原文を sweet で検査して 3 件とも一致した。test_profile_mem は Linux の /proc に依存し、Windows 上では実行に失敗したため Linux CI で確認する。

## 4D.4 への申し送り

4C.4 の [実行内訳](evidence/phase-4d.2/semantic.csv) では主 seed の Dense 400 回中 376 回、Spark 併用の Dense 100 回中 94 回が通常だった。方式 2 の B と A の通常時の対応差 5.303 ms をその通常回だけに掛けると約 1.99 秒 / 0.50 秒。残り 24 / 6 回にも今回の混在差 12.653 ms を一律に使う感度試算は約 2.30 秒 / 0.57 秒。実際の補正 head 数は毎回 15 ではない。現行から demand 自体の改善はこの試算に含まない。

1. 承認後の 4D.4 では query 優先 K128 demand を基本に、全尺の対象 Dense で K のストア先、QK の K iterator、補正・診断時の K iterator を一組で切り替える B を比較する。V、Q、出力、指数配置は維持する。fast 非対応なら元の準備と semantic にそろえて戻す。独立試験のグローバル選択変数やリンク置換を製品に持ち込まない。
2. 直接 B は全尺のみの条件付き候補。実モデルの通常 CLI、Graph、既存 scratch 共有、W4A16 に残る余裕と、固定 1Cat を書き換えずに保守できるかを確認する。小さな追加利得が再現しなければ demand + A を選ぶ。独立コピーで 423～846 MiB を使い続ける案は採らない。
3. **4D.3 で停止。** 4D.4 の着手と製品統合は ChatGPT による技術レビューと依頼者の承認を待つ。
