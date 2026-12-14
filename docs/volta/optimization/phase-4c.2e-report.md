# Phase 4C.2E　SM70 GPU Reblock と Cache の独立検証

2026年12月15日 JST　[再開条件（df85e39）](phase-4c.2e-restart.md) ・ [手順と証拠](evidence/phase-4c.2e/reblock/README.md) ・ [監査](evidence/phase-4c.2e/reblock/audit.log) ・ [集計](evidence/phase-4c.2e/reblock/summary.json) ・ [計画](implementation-plan.md)

**4C.2E-1～8 を独立経路で実施した。** 固定 k=15 の局所条件を満たし、実モデル 36 組では CPU との置換差が 0 だった。FP64 再計算と先読み hit を半数ずつ含む実測平均は **23.653 ms/block** で、暫定目安 12 ms を超えた。広域 123 件の未達と strict の問題は残る。製品採用と 4C.2F 以降は未承認。旧 4C.2E-0 の中間報告はこの報告の末尾に全文を保存した。

## 実装と数値品質

[本家の関数別分類](evidence/phase-4c.2e/reblock/reuse.md) ・ [GPU 射影](evidence/phase-4c.2e/reblock/project.cuh) ・ [階層分割](evidence/phase-4c.2e/reblock/partition.cuh) ・ [接続](evidence/phase-4c.2e/reblock/runner.cuh)

開始点 7cf08c6 の fork から Hilbert 関数と plan::ReblockCache を再利用した。通常の planner の sparse 順、(1,1,S) の中点標本、head 別の 64 行 leaf、32 landmark、最遠対から重み付き 2 回更新、左優先の leaf 容量、最大 4 二分ごとの再標本化を維持する。本家 2ec10aa の中心化を 4C.1 と同じく積の前に行う。BF16 固有処理を使わず、既に RMS / RoPE 処理済みの FP32 Q/K をそのまま使う。GPU の通常経路に CPU sort や動的な分割結果の読戻しはない。CPU は静的な表、node 容量、所有者を用意する。

- 472 個の sampled Q を中心化し、FP64 で G=XᵀX/N、λ=max(10⁻⁶, 10⁻³ trace(G)/128)、G+λI=LLᵀ とする。1 head の FP64 行列が 128 KiB になるため、因子は大域メモリ上の下三角更新で求める。sample、Gram 対称性、ridge、正の全対角、有限性、相対 Frobenius 残差を検査した。実モデルの Gram 相対差は最大 9.78×10⁻¹⁶、対称差 0、ridge は 0.00048046～0.0255891、最小対角 0.04001、残差最大 1.035×10⁻¹⁵。
- 既存の FP16 operand 変換より前に元の K を head 別に詰め、K L を cuBLAS で計算する。独立検証の標準に **FP64** を選んだ。実モデルの射影 / norm の最大相対 L2 は FP64 が 7.56×10⁻¹⁵ / 4.60×10⁻¹⁶、FP32 が 2.62×10⁻⁷ / 2.19×10⁻⁷。FP32 は速く中間領域も半分だが、合成の同点対照で FP64 Oracle と 68 位置、8 行の tile 所属が変わった。実モデルの置換差は両方式とも 0。Scaled FP16 射影は比較していない。
- 大きい norm から余り 32 行を確保し、残る 472 leaf を 9 回の二分で割り当てる。符号付き FP64 score を 8 bit ずつ選択し、同点なら小さい sparse ID を採用する。子内の入力順を保つため次の中点標本が score 順に変わらない。同一 score の CPU 再分割は全件一致。本家の大 node 量子化を含む bit 一致は評価対象外。
- [合成 12 heads × 2 方式](evidence/phase-4c.2e/reblock/compare-structure.csv) は全零・定数・低 rank・値域・端数・同点・単一 leaf を含む。悪い Q の NaN と K の Inf を拒否した。非正または非有限 pivot は無効化する実装で、有限な入力からの pivot 失敗は観測していない。[全尺合成 56 heads](evidence/phase-4c.2e/reblock/full.csv) でも同一 score 検査、独立 FP64 所属、逆写像を全行照合した。残差最大 4.13×10⁻¹⁶、FP64 参照との位置差 0。
- sparse ID → logical → engine に sink を加え、FP32 Q/K/V を一度 gather する。元の head に対応する Q/K 行指数、V head 指数と half を独立に算出し、出力と自然対数 LSE は inverse で戻す。行重複、欠落、範囲外、sink 欠落、head 混同、逆写像、指数対応の不一致はいずれも 0。単純移動はビット比較。GPU 置換を固定した再実行でも FP64 版の engine 出力・LSE、half、指数が一致した。

## 実モデルと回帰

[実モデルの構造](evidence/phase-4c.2e/reblock/real-structure.csv) ・ [層別数値](evidence/phase-4c.2e/reblock/real-groups.csv) ・ [独立比較器](evidence/phase-4c.2e/reblock/compare_rb.py)

Eros-Max v1.0 orthfix INT8、赤いマグカップ Ref2VA、640×1152、141 frames、24 fps、LCM 8 steps、CFG1、Shift 12/3。保存済み step 2・7 × block 0・24・40・45・48・49 × head 0・27・55 を各 1 head で使った。engine 順の元配列から復元した旧結果が保存済み Spark 順とビット一致することを先に確認した。2 と 7 の間で Cache を使っていない。

旧置換上の 24 行を論理行で固定した。映像 9 行をさらに純 Sparse 7 行、混合 sink 2 行に分けた。CPU と GPU の選択 mask が一致し、標本の有効 key 集合、Exact 質量、純 / 混合の移動は差 0。下表は 36 組ごとの対 Dense 相対 L2 と質量の中央値。丸め前は元の FP32 入力と GPU 代表・bias を FP64 で計算した近似、残りの 2 列は実際の k15 出力である。

| query | 丸め前の近似 | CPU 固定置換 k15 | GPU 置換 k15 | Exact 質量 |
|---|---:|---:|---:|---:|
| 純 Sparse 映像 | 0.019385 | 0.019394 | 0.019394 | 90.46% |
| 混合 sink 映像 | <10⁻¹³ | 0.000300 | 0.000300 | 100% |
| 映像全体 | 0.017169 | 0.017120 | 0.017120 | 92.58% |
| Text | <10⁻¹³ | 0.000369 | 0.000369 | 100% |
| Sheet | <10⁻¹³ | 0.000340 | 0.000340 | 100% |
| Audio | <10⁻¹³ | 0.000328 | 0.000328 | 100% |

近似と局所誤差を分離した。実際の operand・mask・代表を独立 Oracle に渡した 20% の比較は両射影とも 216/216 合格。最大相対 L2 0.000818596、最小 cosine 0.999999892、最大 LSE 差 0.00162978、各群の最大絶対差も契約内。全行の構造とビット比較に対し、独立 Attention 数値比較は計 864 query。未検査のモデルや連続 step の画質に一般化しない。

[0B バイナリの固定回帰](evidence/phase-4c.2e/reblock/corpus.csv) は合成 1,628/1,628、20% と全選択で各 216/216、[保存済み Dense 再評価](evidence/phase-4c.2e/reblock/dense.csv) は 216/216。[当初の対照](evidence/phase-4c.2e/reblock/attention.csv) は k15 が 12/12、Dense の旧消失は 4/6 未達のまま。tiny / unit は 6/6。正常入力の非有限出力は 0。diagnostic は実モデル警告 80 で normal と一致、strict は受理 0/36、拒否出力を NaN と確認した。変換損失、未使用 Summary、確率丸めと相殺、検出漏れは未解決。

[広域](evidence/phase-4c.2e/reblock/wide.csv) は 0B 入力・operand・mask・LSE・出力を照合し、[0C Decimal と固定 logit の参照](evidence/phase-4c.2e-0c/oracle.csv) で再判定。k15 の既知未達は同じ 123/334、新規 0、GPU logit 固定では 124/334。sweep_218 の固定 logit の FP32 限界と [追加 14 件](evidence/phase-4c.2e/reblock/extra.csv) の floor（最小相対 L2 が 1/3）を区別した。追加 k15 は 14 件とも引き続き未達。0C の選択 FP64 の 5 件未達とは別集計。k0・全面 FP32 PV・Neumaier 補償と高精度参照は保持し、新しい補正や admission を導入していない。

## Cache と実測時間

[Cache 所有者](evidence/phase-4c.2e/reblock/owner.h) ・ [転送 50 block](evidence/phase-4c.2e/reblock/cache.csv) ・ [連続入力](evidence/phase-4c.2e/reblock/pair.csv) ・ [接続全標本](evidence/phase-4c.2e/reblock/timing.csv)

同一 device と単一 compute stream に固定し、request、model、weight 世代、attempt、layout、engine 表、方式、head・sparse・block 数を分離した。再利用可否は block 別の保存 step が直前かで決める。step 0、1 は Dense でキャッシュ操作を省略し、2、4、6 は保存、3、5、7 は読出しのみ。50 block の合成置換試験で直接転送と先読み各 150 store / 150 hit、全要素一致。これは cache 単体の転送試験で、300 回の Attention を走らせた時間ではない。強制再計算なら 300 miss となる。

11 種の所有条件変更、cancel / retry / replan、pin 予算 1 MiB での無効化、stage の cudaMalloc に限った OOM 注入時の直接転送を検証した。破棄は compute と copy の双方を完了してから行う。実際の別 GPU にまたがる試験はなく、device ID 変更を模擬した。別の 2 block 試験では次の step の合成 Q/K/V を変更し、両方の hit で保存済み置換を与えた対照と 18 項目がビット一致した。新入力から再計算した出力とは異なった。実モデルでの再利用品質は未測定。

30,950 rows、30,240 sparse、56 heads、d=128、Top-K 20%（94 枚と sink）、normal、全 head 高速経路。CUDA Event で確保、入力 H2D、検証用読戻しを除外した。4 回 warm-up 後に単独方式は 11 回、Cache は 2 block × 2 step の反復で miss と hit を各 22 回測定。表は各区間の中央値、単位 ms。Reblock 列は miss で保存発行まで、hit で取得まで。map は逆写像生成を含む。接続全体には Routing、代表、変換、k15、復元、検査、scatter を含む。

| 経路 | Reblock / load | map | gather | scatter | 接続全体 |
|---|---:|---:|---:|---:|---:|
| CPU 固定置換 | 0.004 | 0.092 | 7.323 | 2.960 | 316.645 |
| 再計算 FP64 | 47.260 | 0.093 | 7.322 | 2.958 | 363.961 |
| 再計算 FP32 | 31.728 | 0.093 | 7.326 | 2.961 | 348.315 |
| 直接転送 miss | 47.253 | 0.095 | 7.332 | 2.959 | 364.018 |
| 直接転送 hit | 0.527 | 0.103 | 7.325 | 2.961 | 317.322 |
| 先読み miss | 47.260 | 0.096 | 7.337 | 2.962 | 364.117 |
| 先読み hit | 0.027 | 0.097 | 7.335 | 2.960 | 316.790 |

Cache なし FP64 で sample gather 0.063、中心化と Gram 0.299、Cholesky 0.520、K pack 3.661、射影 8.832、norm 2.201、余り選択 0.630。FP32 で K pack 2.721、射影 4.452、norm 1.145。下の分割は FP64。行の scatter で元順を保ち、最終段が置換を直接書く。独立した追加の置換生成費はない。

| 二分の深さ | landmark と方向 | score | 境界選択と置換 |
|---|---:|---:|---:|
| 0（root） | 0.056 | 2.159 | 0.460 |
| 1 | 0.045 | 2.273 | 0.290 |
| 2 | 0.061 | 2.347 | 0.204 |
| 3 | 0.081 | 2.360 | 0.158 |
| 4 | 0.352 | 2.371 | 0.149 |
| 5 | 0.409 | 2.404 | 0.196 |
| 6 | 0.608 | 2.410 | 0.311 |
| 7 | 1.039 | 2.429 | 0.539 |
| 8 | 4.210 | 2.260 | 0.862 |

[再計算 FP64](evidence/phase-4c.2e/reblock/off64.csv) の Routing 5.948、Summary 3.450、本体 262.734、既存前後処理込み 306.316。旧 k15 の 263.569 / 307.203 ms と測定回を分けた。旧費用へ今回の全体時間を加算しない。50 block 単体試験の最初の一巡を除いた 100 回ずつの store / load 中央値は直接 0.526 / 0.526、先読み 0.528 / 0.515 ms。連続して要求すると先読みを隠しにくい。接続時は転送と先行 block の計算を重ね、hit の待ちを短縮できた。

実測 44 回の算術平均で直接は Reblock 23.890 / 全体 340.591、先読みは 23.653 / 340.585 ms。前者には追加 VRAM が不要で、全体差は約 0.006 ms に留まる。既定候補は直接転送とし、先読みはオプションとして残す。平均 12 ms の目安に対する超過は先読みでも 11.653 ms。先読みの平均を単純に 300 sparse block へ外挿すると約 102.18 秒、従来の 307.203 ms を置換した差は約 +10.01 秒。Dense warmup、他 layer、製品スケジューラを含まない見積りである。

## メモリと生存区間

[実バイト](evidence/phase-4c.2e/reblock/allocation.json) ・ [プロセス監視](evidence/phase-4c.2e/reblock/memory.json)。単位 MiB。表の生存区間は値が必要な期間で、独立 runner は反復前に確保し終了時に解放する。

| 用途 | 容量 | 期間と共用 |
|---|---:|---|
| centered sampled Q | 25.813 | sample から Gram |
| Gram / L / ridge | 7 / 7 / 448 B | Gram から分解、L は射影まで |
| K pack | 1,653.750 / 826.875 | FP64 / FP32。gather 前の 3 面 FP32 バッファを借用、追加確保 0 |
| Projected K | 1,653.750 / 826.875 | 射影から最終分割。今回の計測では専用確保 |
| norm / 方向 | 12.920 / 25.813 | norm から分割終了 |
| landmark ID / 重み | 各 3.227 | node 更新ごとに再利用。center 等の shared は 36,848 B/CTA |
| score / radix | 12.920 / 1,120 B shared/CTA | 計測版は全階層で 1 面を共用。検証版は段ごとに別保存 |
| 中間 ID / 最終置換 | 各 6.460 | 分割中の交互書込み、最終置換は map と非同期 store まで |
| engine map / inverse | 各 6.612 | gather まで / scatter まで |
| Pinned / staging | 323.000 / 6.460 | 50 block 単体、2 block 接続では pin 12.922。直接転送の stage は 0 |
| Routing / Summary | 104.794 / 68.236 | gather 後から merge。下の Attention scratch に含む |
| 既存 Attention scratch | 2,303.755 | 変換、分割処理、検査まで。既存要求総量 5,696.234 の内数 |
| 追加 engine 入出力 | 3,391.768 | 比較のため元の Q/K/V と逆写像後の O、LSE を保持 |

FP64 Reblock 作業領域は 1,758.156 MiB、FP32 は 934.781 MiB、表と置換等は 19.803 MiB。FP64 直接転送のバッファ要求総量 10,865.961 MiB、空き容量差 10,908 MiB。独立プロセス監視は Cache なし 11,216、先読み 11,224 MiB がピーク。各 2 回、swap、孤児、終了後の VRAM リークは 0。Projected K と分割 scratch は map 生成前に不要となり、容量上は後続の Attention scratch に収まる。後段と一つの arena に重ねる実装や削減量の実測は未実施。W4A16、Qwen Layer streaming、他アプリとの実負荷共存は未検証。

## SM70 実機検査と次の判断

sweet の Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14.3、ccache。既存の固定 1Cat と CUTLASS は clean。[ビルド](evidence/phase-4c.2e/reblock/build.log) は独立バイナリのみを SM70 で作成。CUDA 12.9 から旧アーキテクチャに対する廃止予定警告が出た。既存の tests70 を使った [CPU CTest 13、4C.1 Oracle 8、Summary 4、境界 45](evidence/phase-4c.2e/reblock/cpu.log) と [volta_component](evidence/phase-4c.2e/reblock/checks.log) は合格。ローカルの perf_lint と style_scan は strict 終了 0。後者は clean file を省略し、独立証拠全体のスタイル保証には使わない。

[ptxas](evidence/phase-4c.2e/reblock/rb.ptxas.log)・[SASS](evidence/phase-4c.2e/reblock/rb.sass.log)・[strict-hot](evidence/phase-4c.2e/reblock/rb.spills.json) で接続版 47 と [cache_test](evidence/phase-4c.2e/reblock/cache_test.spills.json) の 3 entry に hot / cold spill、LDL / STL なし。動的リンクした cuBLAS 内部の全 kernel はこの静的検査の対象外。[Compute Sanitizer](evidence/phase-4c.2e/reblock/sanitizer.log) は memcheck、initcheck、racecheck、synccheck を各 3 回。FP64 全零、FP32 端数 17 leaf、Cache 小形を対象にエラー・競合 0。全尺全実行への Sanitizer 適用はしていない。

[Nsight Compute 2025.2.1](evidence/phase-4c.2e/reblock/counters.csv) の 12 launch、各 10 カウンタ。FP64、全尺合成、単位は十進 MB、stall は long scoreboard。route の最初は norm 余り選択、次が root 二分。全計測で local 命令は 0。

| kernel | DRAM 読 / 書 MB | L2 hit % | occupancy % | stall % |
|---|---:|---:|---:|---:|
| Cholesky | 5.1 / 77.5 | 97.73 | 25.00 | 14.91 |
| pack K | 873.8 / 1,732.6 | 67.09 | 92.47 | 92.50 |
| norm | 1,734.1 / 22.9 | 5.95 | 94.62 | 88.20 |
| landmark 最終段 | 415.1 / 18.1 | 5.51 | 24.90 | 13.12 |
| row_scores root | 1,752.7 / 15.1 | 4.20 | 94.14 | 84.75 |
| route root | 128.6 / 7.0 | 7.22 | 12.50 | 59.16 |
| gather | 2,669.1 / 2,660.7 | 50.31 | 95.65 | 96.19 |
| scatter | 902.8 / 894.3 | 53.55 | 79.49 | 90.50 |
| fast | 86,611.9 / 897.5 | 37.68 | 12.48 | 44.60 |
| merge_scaled | 1,430.5 / 871.6 | 94.24 | 12.45 | 42.07 |

HMMA の実行は fast 12,808,355,840、merge_scaled 839,057,408。row_scores は高 occupancy でも root で 1.75 GB を読み、各深さの合計は約 21 ms。最終 landmark では 14,336 CTA が起動し約 4.21 ms。後者には分割を終えた leaf の早期 return も含まれる。個別の計測値を全段へ一律に掛けて帯域を推定しない。

[共通 lock のログ](evidence/phase-4c.2e/reblock/gpu.log) では通常試験前後の device 使用量は 782 MiB。検証済み profiler 前後は 782 → 758 MiB（−24 MiB）。前回の +114 MiB との因果関係は未確定で、相殺や原因解明とは扱わない。既存 2 context を維持し実験 process の残留なし。初回の異常入力試験で固定置換モードが残った問題を修正し、試験間の GPU busy では開始を見送った。初回の実モデル集計後に実行中の shell ファイル更新で終了処理が失敗したため、最終版で全 36 組を再実行して正常終了を確認した。静的監査では dump 用の未使用 score の初期化も追加した。

### レビュー依頼

1. **数値**　FP64 射影を独立基準として維持し、FP32 は同点で所属が変わる比較候補とする。固定 k15 の既知未達、strict、FP32 の表現限界は継続管理する。
2. **性能**　4C.2F が承認された場合、同一 node の方向に対する score の反復読出し削減、後段 landmark の再利用、gather / scatter と既存変換の共用を優先候補にする。測定した時間とメモリの両方を比較し、Dense 置換やモデル全体の利益は別途検証する。
3. **Cache**　直接転送を第一候補にする。実モデルで連続 step の近似差を確認する場合は、同一 fixture の step 2→3 などに限定した観測の事前承認を求める。今回は追加 capture を行っていない。

製品コード、既存 Dense、共有 DiT、モデル loader、数値 policy を変更していない。動画生成、Graph、W4A16、Qwen3-VL Layer streaming、4C.2F の実装は実施していない。ChatGPT 技術レビューと依頼者の承認を待つ。

---

# Phase 4C.2E 中間報告　数値ゲートでの停止

2026年12月15日 JST ・ [4C.2D 追補](phase-4c.2d-acceptance-addendum.md) ・ [検証証拠と手順](evidence/phase-4c.2e/acceptance/README.md) ・ [検証の独立 commit](https://github.com/maestro-mu/tela-volta/commit/9bea91e3cac1040b7274bcde4c7ad63ea823bc7a) ・ [開発計画](implementation-plan.md)

**4C.2E-0 は数値未達。4C.2E-1 以降は未着手。** 4C.2D の旧未達は承認済み契約で解消した。一方、実際の V100 Attention が FP32 で表現できる出力を失う条件を確認した。依頼書 §4.4 に従い、判定を維持して ChatGPT の技術レビューと依頼者の判断を待つ。

## 実施結果

| 項目 | 判定 | 根拠 |
|---|---|---|
| 合成主表の再評価 | 1,628 / 1,628 合格 | [旧結果との照合](evidence/phase-4c.2e/acceptance/reassessment.csv)。edge の 1 群だけが C。旧結果は 1,627 / 1,628 のまま保全 |
| 実モデルの保存結果 | 20%、全選択、既存 Dense で各 216 / 216 合格 | step 2、7 × block 0、24、40、45、48、49 × head 0、27、55。各組で映像全体・純 Sparse 映像・混合 sink 映像・Text・Sheet・Audio を区別した。4C.2D 固定置換の局所誤差のみ |
| tiny と unit | 6 / 6 合格 | [別表](evidence/phase-4c.2e/acceptance/limits.csv)。tiny の 3 条件を C に分類 |
| 判定器と丸め | 45 / 45 期待どおり | [境界](evidence/phase-4c.2e/acceptance/boundaries.json)。表現可能な出力の意図的な消失 6 件を全て検出 |
| 新規 Attention | **4 / 12 合格、8 / 12 未達** | [各条件の数値](evidence/phase-4c.2e/acceptance/attention.csv)。実際の出力消失は全て D。各条件の 129 query 全てで再現 |
| policy | 72 実行を照合 | [実行記録](evidence/phase-4c.2e/acceptance/policy.csv)。check と dump、3 policy、6 入力、2 選択条件を分離。strict は通常の check で未達 8 条件のうち 6 条件を受理 |
| 再現性 | 旧 13 表と新 6 表が各々一致 | [旧比較器の再実行](evidence/phase-4c.2e/acceptance/replay.log) と [新規試験の反復](evidence/phase-4c.2e/acceptance/repeat.log)。独立した 2 回の試験で 72 実行分の O と LSE、計 144 ファイルがビット一致 |
| CPU と証拠 | 既存 Oracle 8、Summary 4、CPU CTest 13 合格 | [CPU](evidence/phase-4c.2e/acceptance/cpu.log) ・ [オフライン監査](evidence/phase-4c.2e/acceptance/audit.log)。証拠の整合と数値合格は別に判定 |

通常経路と Q の指数補正経路で同じ logit 差を作った。非ゼロ V が選択行にだけある場合と、疎 query に対して未選択の tile にだけある場合の両方で消失した。FP32 へ丸めた参照ピークは 1.48949 × 10⁻¹⁰ と 9.53274 × 10⁻⁹。FP32 の表現限界からは十分に離れている。Q/K/V と使用代表を照合した上で、FP16 確率丸めの寄与を除いた相対残差は最大 2.43 × 10⁻¹⁵ だった。logit 差を小さくした 4 条件は最大相対 L2 0.000222 未満で合格した。製品の strict 受理率や性能予算を停止理由には使っていない。

## 実行範囲と未測定項目

開始時のローカルと GitHub の feature/volta-optimization は [6238b31](https://github.com/maestro-mu/tela-volta/tree/6238b3132e5cb44091868a64cd0390b8b4a6806a) で一致。本家参照点は `2ec10aadba0d95899f587c38952504ca92bfe151`。sweet の固定依存 1Cat-vLLM `d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2` は clean。専用 worktree と非公開の実験領域を使用した。

[実機ログ](evidence/phase-4c.2e/acceptance/gpu.log) の GPU は Tesla V100 PCIe 32 GiB、driver 580.196.07。CUDA 12.9.86、GCC 14.3 の [4C.2D SM70 専用 build](evidence/phase-4c.2d/build.log) と実行スクリプトの SHA-256 を照合した。共通 lock 取得後に GPU 使用率と既存 context の活動を確認した。2 回の実行区間の各前後で GPU 全体の使用量は 704 MiB、試験プロセス残留は 0。これはデバイスの前後比較で、Reblock のピーク使用量は未測定。sudo は使っていない。新しい実モデル観測、動画生成、共有 DiT・Dense・モデル loader・数値 policy の変更はない。

| 保留した作業 | 今回の扱い |
|---|---|
| 4C.2E-1～4 | 本家関数の Reuse / Adapt / Replace 分類、Gram、ridge、Cholesky、K projection の方式選定、GPU partition と精度・残差は未評価 |
| 4C.2E-5～7 | 新 permutation、逆写像、指数追随、Reblock Cache、GPU Spark 接続は未実装。新経路の構造不一致 0 件とは判定できない |
| 4C.2E-8 と実モデル比較 | CPU/GPU Reblock の比較、tile membership・選択・mass の変化、対 Dense 相対 L2 中央値 0.019385 との新規比較は未実施。step 2 と 7 は非連続であり Cache hit には使えない |
| 計測・品質 | 再計算と hit の回数・時間、転送重複、接続全体、Scratch、ピーク VRAM、新しい Nsight Compute・ptxas・SASS・spill・Sanitizer は未測定。旧測定値を今回の新規測定には流用しない |

## レビューで決める事項

1. **先に PV の消失を解消する独立対照を審査する。** FP32 の重みと FP32 積和を使う PV を Exact と Summary で個別に比較し、分母、自然対数 LSE、mask、V の復元回数を固定する。小さい重みが消える区間だけを補正する案は、全行対照の結果と費用を見て判断する。検出だけで出力の未達を解消した扱いにはしない。
2. **再開の基準は今回の契約を維持する。** 追加 12 条件、境界・負例、旧全群と strict 等の回帰を再確認する。GPU 実装が変わる場合は SM70 の資源、hot spill、Sanitizer と実測時間を取り直す。4C.2E-1 への移行は未達解消とレビュー後とする。
3. **再開後も計測に基づいて Cache を選ぶ。** 強制再計算を対照に、直前 step だけの再利用、hit で保存 step を進めない規則、layout・世代・request の分離を検証する。Pinned host 直接転送と先読みは比較候補で、採用方式は未決定。実モデルの連続 step 評価が必要なら、既存の固定 fixture で step 2→3 の同一 block・head だけを対象とする観測計画を別途審査する。
4. **4C.2F の最適化は保留する。** 局所性、Q/K 指数補正の範囲縮小、Exact と Summary の融合は、表現可能な重みの扱いを確定した後で比較する。既存の W4A16、Qwen Layer streaming、GPU 共存性の優先順位を維持する。
