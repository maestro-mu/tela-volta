# Phase 4D.1　V100 Dense Attention の CTA 配置と L2 局所性

2026年12月15日 JST ・ [計測個票と再現手順](evidence/phase-4d.1/README.md) ・ [独立ベンチマーク](../../../scripts/volta/cta/) ・ [設計](dense-attention-design.md) ・ [実装計画](implementation-plan.md)

## 判断

**全尺では現行の query 優先配置を維持する。** 30,950 行の通常 head で 539.75 ms、指数補正 15 head 混在で 935.49 ms。いずれも 8 配置中の最短中央値だった。head 優先は通常で 1,046.20 ms まで延びた。同じ head の K/V を近接した query tile が共有しやすい現行配置が、すでに有効に働いている。4D.1 からの製品採用はなく、今回の変更による生成時間の短縮は Dense 単独、Spark 併用とも 0 秒。

[4C.4](phase-4c.4-report.md) の動画を依頼者が視聴し、今回の生成物の実用性を承認した。これをもって **Phase 4C は承認済み・完了**。Spark の最終 latent は暫定基準未達のまま。主 seed の Dense 比で video / audio の相対 L2 は全再計算 0.1397 / 0.0837、Cache 有効 0.2164 / 0.1089。cos も未達。局所演算の数値契約は維持し、他の入力・モデル・動きの大きい場面への一般化は未検証とする。Dense を既定とする仕様、Spark と Reblock Cache の既定値、アルゴリズム、安定版 v0.1.0 に変更はない。

## CTA 座標の監査

対象は `maestro-mu/tela-volta` の `feature/volta-optimization`、基準 `a93f81700cacb721a50968dae4902e1a657b8152`。sweet にある 4C.4 用の native と scripts/profile_mem.py 計 1,070 ファイルを基準の Git blob と照合した。CRLF は LF に正規化した。固定 1Cat と CUTLASS は作業の前後で差分なし。

物理座標を (x,y,z)、論理座標を (t,g) と書く。現行は grid=(T,BH,1)、T=⌈segment の query 数 / 64⌉、t=x、g=y。batch=⌊g/H⌋、head=g mod H、最初の query は segment.query_begin + 64t。論理順は x を最速として記述する。CUDA の実際の発行順や SM 割当、複数 CTA の進み方を保証するものではない。

| 読取り箇所 | 論理座標の用途 |
|---|---|
| [component.cpp](../../../native/src/kernels/attn/compat/component.cpp) と [prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) | 単一全区間、H=KV heads、非 causal、prefix・重み・長さ指定なし等の条件で fast を選ぶ。変換、指数、検査、V 復元と最終出力は既存処理。これらの blockIdx は固有の grid に属する |
| [leaf.cu](../../../native/src/kernels/attn/compat/leaf.cu) の full / mixed_full | 先に admission を確認。Q/K 補正が全体で 0 なら full、有りなら mixed_full が g に対応する Q/K フラグで通常 head を選ぶ。V 単独の補正で semantic への切替は起きない |
| [1Cat fmha.h L461–536](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L461-L536) | DirectParams の演算子内で blockIdx.x が threadblock_idx、y が group。Q/K/V の batch・head 基点、query の開始・端、出力 iterator に同じ (t,g) が必要。Dense は key_tile を昇順に走査。別の vsa_layout.h の x はこの呼出しでは使わない |
| [kernel.cuh](../../../native/src/kernels/attn/compat/kernel.cuh) の full_attention | 出力は [B,Q,H,128]、自然対数 LSE は [B,H,Q]。行 64t+threadIdx.x を境界検査し g×Q+行へ mi×ln2+log(s_prime) を格納 |
| leaf.cu の semantic | g から batch、head、GQA の KV head を導出。t は各 segment 内の相対番号。prefix→本体の順、causal、重み、指数補正、出力、LSE、診断を共通座標で扱う。fast の通常 head を診断のため再計算しても結果を上書きしない |

固定 CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2` では [example 41 の kernel_forward.h](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/examples/41_fused_multi_head_attention/kernel_forward.h#L234-L236) が z/y/x を batch/head/query に使う。他にも kernel_backward.h の split、fmha_grouped.h の visitor、debug_utils.h、[index_remat.h](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/threadblock/index_remat.h#L68-L80) の再読取り、mma_multistage_blockwise.h の scale 用参照がある。今回の経路は 1Cat の直接呼出しと Sm70 MMA、渡されたポインタと範囲を使う PredicatedTileIterator であり、これらの別エントリや swizzle を経由しない。blockIdx の一括置換を避けた。

[generate.py](../../../scripts/volta/cta/generate.py) が固定ファイルを照合し、作業ディレクトリにだけ別名の 1Cat クラスと leaf を作る。CTA の入口で (t,g) を算出し、端の余剰 CTA は全スレッドが同期前に戻る。原版の leaf は別途そのままコンパイル。[route.cpp](../../../scripts/volta/cta/route.cpp) で dispatch の呼出しだけを切り替える。K/V は [B,R,H,128] のまま、fast の 64×128 と **既存** semantic の 64×64 を維持。softmax、K/V 走査、FP16 operand、FP32 累積・出力、精度、同期、データ変換に変更はない。

## 比較の組み立て

[写像](../../../scripts/volta/cta/layout.cuh) は次の 8 通り。G=min(指定幅,T)、C=⌈T/G⌉。全尺は T=484、BH=56。物理 CTA 数は current / query / head / g4 が 27,104、g16 が 27,776、g64 / g128 / q64 が 28,672。論理 CTA 数は全候補 27,104。

| 名称 | grid | (t,g) | 用途 |
|---|---|---|---|
| current | (T,BH,1) | (x,y) | 現行そのもの |
| query | (T,BH,1) | (x,y) | 変換版の同順対照 |
| head | (BH,T,1) | (y,x) | 同じ query の別 head を隣接 |
| g4 / g16 / g64 / g128 | (G,BH,C) | (x+Gz,y) | G 個の query tile ごとに head を変更 |
| q64 | (G,C,BH) | (x+Gy,z) | g64 と同じ余剰数で head 内の query を連続 |

候補 7 通りは共通バイナリに起動時の係数を渡す。配置決定のためのリスト、デバイス側の並べ替え、pack、逆変換、追加バッファは不要。混在条件は [4C.4 の A、step 0、block 49](evidence/phase-4c.4/routes.csv) の Q/K マスクに合わせた合成入力で、41 head が fast、15 head が semantic。V の指数補正も含む。通常条件は補正なし。実際の 400 block の平均分布とは異なる。

## 通常計測

[環境](evidence/phase-4d.1/environment.json) は sweet の Tesla V100 PCIe 32 GiB、SM70 のみ、driver 580.196.07、CUDA 12.9.86、GCC 14.3、Release。B=1、H=56、D=128、Normal。既存 GPU lock と前後の稼働検査を使用した。タイミング期間の 514 標本で SM 1,230～1,380 MHz、メモリ 877 MHz、55～73 ℃、GPU 全体の最大使用量 8,274 MiB。クロックや電力設定は変更していない。

[512 個票](evidence/phase-4d.1/samples.csv) は各条件で全候補を 2 周 warm-up、先頭を 3 つずつ動かして各 16 反復。各位置に各候補が 2 回ずつ現れる。既存 Trace の prepared→attended の CUDA Event 差で、早期 return を含む 3 kernel を計時。前処理、復元、検査、転送、プロファイル再生は区間外。[平均、範囲、対応する反復の差](evidence/phase-4d.1/summary.csv)。実効 TFLOP/s は QKᵀ と PV の 4R²HD を時間で割る。下表の時間は中央値、単位 ms。

| 配置 | 734 通常 | 734 混在 | 30,950 通常 | 通常 TFLOP/s | 30,950 混在 | 混在 TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| current | 0.486 | 1.028 | **539.75** | **50.88** | **935.49** | **29.36** |
| query | 0.487 | 1.026 | 551.97 | 49.76 | 941.50 | 29.17 |
| head | 0.503 | 1.089 | 1,046.20 | 26.25 | 1,304.18 | 21.06 |
| g4 | 0.476 | 1.032 | 700.06 | 39.23 | 1,042.32 | 26.35 |
| g16 | 0.466 | 1.027 | 633.25 | 43.37 | 996.71 | 27.56 |
| g64 | 0.467 | 1.025 | 609.42 | 45.07 | 991.36 | 27.70 |
| g128 | 0.466 | 1.027 | 580.90 | 47.28 | 960.47 | 28.60 |
| q64 | 0.465 | 1.027 | 553.28 | 49.64 | 943.07 | 29.12 |

短尺は T=12 なので g16、g64、g128 は全く同じ写像と grid になる。query も同一 grid で z=0。q64 も線形順が同じ。通常で約 0.02 ms の差が観測されたが、同じ写像の対照間にも差が出る。先行 kernel やクロック等を独立制御しておらず、短尺専用の分岐を設ける根拠にはしない。

## 局所性と座標計算の切り分け

[Nsight Compute 2025.2.1 の 126 kernel 個票](evidence/phase-4d.1/counters.csv)。全尺通常の full を示す。n=3 は追加の逆順・正順計測を含む指標ごとの中央値。n=1 の値には再生間のばらつきが含まれる。単位は ms、十進 GB、%。Long は long scoreboard stall、eligible は active cycle 当たりの scheduler 別 warp 数、Tensor は Tensor pipe の elapsed 基準。通常 Event と profiler の時間は分けて扱う。

| 配置 | n | ms | L2 hit | DRAM 読 / 書 GB | Long | eligible | Tensor | 実効 occupancy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 3 | 536.99 | 83.06 | 65.28 / 0.896 | 7.66 | 0.69 | 47.36 | 12.50 |
| query | 3 | 550.80 | 74.74 | 93.88 / 0.896 | 9.00 | 0.67 | 46.59 | 12.50 |
| head | 3 | 1,044.39 | 0.50 | 535.00 / 0.898 | 52.65 | 0.29 | 23.28 | 12.50 |
| g4 | 1 | 703.52 | 41.38 | 310.23 / 0.897 | 28.98 | 0.48 | 35.99 | 12.49 |
| g16 | 1 | 637.46 | 54.73 | 229.11 / 0.897 | 19.78 | 0.56 | 40.67 | 12.49 |
| g64 | 3 | 618.10 | 61.63 | 185.34 / 0.897 | 17.58 | 0.58 | 41.69 | 12.49 |
| g128 | 1 | 602.83 | 66.33 | 168.81 / 0.897 | 15.50 | 0.60 | 42.85 | 12.49 |
| q64 | 3 | 550.10 | 76.36 | 92.22 / 0.897 | 8.96 | 0.67 | 46.59 | 12.50 |

**配置の効果。** 全尺通常の query と head は同じ変換版コード、CTA 数、HMMA 数、動的命令数で、同一 round の差の中央値は head が 494.52 ms 遅い。さらに物理 CTA 数と端の余剰 1,568 CTA をそろえた g64 と q64 でも前者が 53.56 ms 遅い。head の L2 は 3 回とも 0.49～0.53%、current は 82.93～83.76%。差は書込みや occupancy にほとんど見られず、読出し、依存待ち、発行可能な warp、Tensor 稼働率に現れた。

1 head の全 K/V は 15.85 MB で 6 MiB の L2 に収まらない。一方、同じ 128 key の K/V は計 64 KiB。複数の query CTA が同じ head の近い範囲を走査できれば、全列を保持せずに再利用できる。head を頻繁に切り替えるほど再利用が減るという説明と実測は整合する。全 CTA が K/V を一度ずつ読む論理量は 429.50 GB。DRAM のカウンタはすべてのアクセスと実トランザクションを含むため、例えば head の 535 GB と論理量の比をそのままミス率とは扱えない。各 SM の CTA 開始順や個別 K/V の再利用距離は追跡していない。

**変換の費用。** current と query は同一 grid・論理順。full の動的命令数は 115,898,847,324 → 115,901,232,476、差は 1 warp 当たり平均 22 命令、全体の 0.0021%。一方、同一 round の Event 差の中央値は通常 +13.08 ms、混在 +3.82 ms。通常の DRAM 読出しも current 59.86～71.84 GB、query 92.16～112.32 GB と離れた。アドレス計算と端判定に伴うコード生成や進行の変化が局所性にも影響し得る。この時間差すべてを整数演算単体の費用とは断定できない。全尺通常では 7 候補とも現行に勝った round は 0/16。

**混在時の内訳。** 全尺で各 1 回の replay。混在時は full が早期に戻る。下表は 41 / 15 head を処理する 2 本の時間とヒット率。semantic の処理は可視性、指数復元や自然対数の計算を含む。高い L2 hit だけではこの処理時間は解消しない。

| 配置 | mixed_full ms / L2 % | semantic ms / L2 % |
|---|---:|---:|
| current | 393.65 / 83.79 | 533.66 / 98.14 |
| query | 404.15 / 77.92 | 532.83 / 98.65 |
| head | 778.69 / 0.68 | 524.37 / 93.07 |
| g4 | 515.43 / 42.29 | 524.96 / 93.28 |
| g16 | 470.23 / 54.75 | 528.31 / 95.23 |
| g64 | 447.73 / 62.93 | 530.92 / 97.60 |
| g128 | 417.07 / 72.62 | 530.43 / 94.02 |
| q64 | 400.87 / 79.51 | 532.66 / 97.67 |

current の semantic は long scoreboard 35.08%、eligible 0.36、Tensor 12.23%。mixed_full は 7.58%、0.69、47.37%。混在時の配置による時間差の大半が mixed_full にある。短尺通常の full は current→head で L2 が 90.13→58.01%、DRAM 読出し 33.75→141.82 MB。短尺では走査する K tile が 6 個で、全尺 242 個ほど大きな時間差は出なかった。

### 資源と命令

[資源検査](evidence/phase-4d.1/environment.json) で全 8 エントリに HMMA.884.F32.F32 がある。1 CTA は 128 thread。下表は原版と変換版で共通。動的 shared は Normal の実測と同じ Storage のサイズ、静的 shared はコンパイラの値。静的 HMMA は SASS 中の命令数。

| kernel | registers/thread | shared 動的 + 静的 B | 静的 HMMA | local / spill |
|---|---:|---:|---:|---:|
| full / mixed_full | 255 | 34,304 + 0 | 512 | 0 / 0 |
| semantic 診断なし | 247 | 26,112 + 0 | 384 | 0 / 0 |
| semantic 診断あり | 250 | 26,112 + 256 | 384 | 0 / 0 |

full の静的 IMAD は 335→351、CTAID 読取りは 4→9。コンパイラがインデックスを再取得するため、ソース上で座標を一度算出しても SASS の読取りは 1 回に限られない。全尺通常の動的 HMMA は全配置で 53,732,704,256。プロファイル全 126 件の local 命令は 0。`check_spills.py --strict-hot --all` は SM70 全 28 エントリで spill 0。full は 65,536 registers と 96 KiB shared の双方から 2 CTA/SM、8/64 warp が上限で、実効 occupancy はほぼその上限にある。

## 同値性と既存の数値課題

[照合コード](../../../scripts/volta/cta/l0.cpp) では同一の入力に既存の plan と attend を用い、現行と各候補で別の出力・scratch を確保した。出力と LSE は異なる初期バイトで埋めてから実行する。FP32 の公開値、自然対数 LSE、admission・warnings、scale trace、比較対象の作業領域で **735 比較すべて不一致 0 語**。NaN や −∞ のビット列も対象。拒否された処理の未定義の内部出力は比較から除き、公開結果は比較した。各ケースは Strict / Diagnostic / Normal × 7 候補。

| 群 | 比較数 | 主な確認 |
|---|---:|---|
| [境界と異常入力](evidence/phase-4d.1/edges.csv) | 399 | 0/1/63/64/65/127/128/129 行、B=2 の混在、Q 再利用、GQA 6:2、端数と 2 segment、prefix 5 行と空、長さ、causal、重み、全 mask、負の重み、NaN、Inf、微小値、変換損失 |
| [短尺・全尺](evidence/phase-4d.1/shapes.csv) | 84 | 全尺 1 件につき出力 221,849,600 語、LSE 1,733,200 語。通常は全 policy 成功。混在は Strict admission=64、Diagnostic warnings=64、Normal は双方 0 |
| [実モデル保存値](evidence/phase-4d.1/real.csv) | 252 | [4C.2B 保存処理](evidence/phase-4c.2b/observe.cpp) の step 2・7 × block 0/24/40/45/48/49 × head 0/27/55。各 step/block の 3 head をまとめた計 12 ケース。全 30,950 行、保存済み Q/K/V の指数とも一致。56 head の実データ一括再生は未実施 |

実モデルの 12 ケースは現行から Strict admission=80、Diagnostic warnings=80（conversion_loss 16 と precision_loss 64）、Normal は双方 0。これは新しい配置による退行 0 件と区別する。既知の Refiner Strict、block 49 の raw / row / LSE 等の未達は残る。今回の同値性から最終生成物や独立の精度基準の合格は推定しない。

[既存の FP64 参照と Graph](evidence/phase-4d.1/oracle.csv) は全 8 配置で合格し、テスト出力も同一。prepared / raw、D=64/72/128、変換、出力型、空 key、極端値、再計画、policy 切替を既存テストの範囲で検査した。これは独立した Attention component の確認で、Ref2VA の Graph 対応を追加しない。[CPU 13/13、集中試験の memcheck・initcheck・racecheck・synccheck](evidence/phase-4d.1/checks.log) も合格。Sanitizer は 65 行の通常・混在で現行と共通変換コードの g4 を対象とし、全尺には適用していない。

## 生成時間への換算

1 block は 27.46498048 TFLOP。[4A](phase-4a-report.md) の 47.29 TFLOP/s を起点に、Dense 本体が一様に P TFLOP/s になると仮定した短縮は 27.46498048 × Dense 回数 × (1/47.29 − 1/P) 秒。全尺の Dense 単独は 400 回、Spark 併用は先頭 2 step の 100 回のみ。後半 300 回と Refiner、変換や他工程は固定する。55 / 65 は 4D 全体の感度分析で、4D.1 の必須条件ではない。

| 起点 | 55 TFLOP/s で短縮 | 65 TFLOP/s で短縮 |
|---|---:|---:|
| 4A 速度で Dense 400 回 | 32.57 秒 | 63.30 秒 |
| 同速度で Spark 併用 100 回 | 8.14 秒 | 15.82 秒 |

さらに [4C.4 の観測版 block 個票](evidence/phase-4c.4/blocks.csv) から full + mixed_full + semantic の実測秒数を取り、[通常版 wall](phase-4c.4-report.md) からその秒数だけを置換すると次の通り。観測と通常の差、クロック、他工程の相互作用は補正していない。

| 方式 | 通常 wall / Dense 本体 秒 | 55 で短縮 → wall 秒 | 65 で短縮 → wall 秒 |
|---|---:|---:|---:|
| Dense | 452.705 / 230.916 | 31.17 → 421.53 | 61.90 → 390.80 |
| Spark 全再計算 | 353.300 / 57.798 | 7.86 → 345.44 | 15.54 → 337.76 |
| Spark Cache 有効 | 347.863 / 57.727 | 7.79 → 340.07 | 15.47 → 332.39 |

4A は実入力の混在 block も含む。今回の通常 head の 50.88 TFLOP/s は合成 L0 の現行値であり、4A からの高速化実績には数えない。新規のモデル実行や全尺生成は行っていない。

## 4D.2 への提案と停止点

1. 現行 grid と原版の直接座標参照を固定し、まず通常 head の K128 を基準に比較する。タイル内部の変更、register の生存区間、shared の共用を一つずつ分ける。K64 は softmax の更新境界が変わるため、演算順の契約と評価方法の事前審査を要する。
2. 3 CTA/SM の必要条件は 128 thread/CTA でレジスタ割付丸め前でも 170 registers/thread 以下、静的と動的を合計して 32 KiB/CTA 以下。実際の割付粒度も確認する。K128 の 255 と 34,304 B からは双方の削減が必要。spill を許す上限制限は避け、2 CTA のままでも scoreboard、eligible、Tensor と通常 Event が改善する候補を比較する。
3. 補正側は現行 semantic を対照に分離する。15 head 混在の遅さを全 400 回に外挿しない。実入力で混在が出る 45/48/49 の頻度と head 数を使って採用効果を見積もる。物理 K/V と pack は 4D.3、製品統合と全尺評価は 4D.4 の候補とし、実測に応じて見直す。V 変換と Spark は今回の変更対象外。

**4D.2 は未着手。ChatGPT の技術レビューと依頼者の承認を待つ。**
