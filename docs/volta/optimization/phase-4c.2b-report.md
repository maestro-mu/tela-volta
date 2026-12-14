# Phase 4C.2B　SM70 Sparse Attention の Summary 統合と実モデルの局所誤差

2026年12月14日 JST、sweet、Tesla V100 PCIe 32 GiB、Driver 580.196.07、CUDA 12.9.86、GCC 14.3。開始時の専用 worktree と GitHub の feature/volta-optimization は [c6d3fb2](https://github.com/maestro-mu/tela-volta/tree/c6d3fb2a35d11fb8b3357c25ed7ce32faeabdf2f) で一致。[再現手順](evidence/phase-4c.2b/README.md) ・ [独立監査](evidence/phase-4c.2b/audit.log) ・ [開発計画](implementation-plan.md)

**全尺相当の合成入力で Top-K 20%＋sink の本体は 255.580 ms。** 今回の Mask-only より35.639 ms 長く、Dense の2.25倍の速度。全56 head の層化抽出を含む局所数値条件を満たした。赤いマグカップの実モデルでは映像 query の対 Dense 相対 L2 中央値が 0.04427 から 0.01717 に下がった。個別には悪化もある。実モデル側の比較は未量子化 Q/K/V を使った CPU 計算であり、動画全体の品質や生成時間は評価していない。製品コードと固定依存の変更はない。

## 1　何を一度ずつ加えるか

[4C.1 の独立参照](evidence/phase-4c.1/oracle.py) の元座標と自然対数を維持する。d=128、幅64のタイル t で padding を除く各行 i に対し次を計算する。

```text
uᵢ = a · kᵢ / √d                  Lₜ = logsumexpᵢ uᵢ
pᵢ = exp(uᵢ − Lₜ)                K̄ₜ = Σ pᵢ kᵢ         V̄ₜ = Σ pᵢ vᵢ
bₜ = Lₜ − a · K̄ₜ / √d             zₜ(q) = q · K̄ₜ / √d + bₜ
```

q=a なら zₜ=Lₜ、質量 exp(Lₜ) と分子 exp(Lₜ)V̄ₜ が元タイルに一致する。一般の q でこの等式は保証されない。a は Q のタイル平均を sparse 行数で重み付けした head 全体の平均。映像32行と文章32行の混合タイルは全64行の centroid に重み32を適用する。全尺では完全な映像472タイルから94個を選び、混合を含む末尾12タイルを常に選ぶ。sink query は全484タイルを参照する。末尾は有効38、padding 26行。

[本家の調査基準](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark) との違いは [4B 設計](spark-design.md) のとおり。本家の K 中心化は行ごとの共通シフトで、LSE を元座標へ戻すには底2の値を ln 2 倍して q·mean(K)/√d を加える。今回は中心化、INT8 の整数近似、底2の PV 省略判定（−11）を使用しない。CPU は FP32 原入力から FP64 の代表と bias を求め、K̄/V̄ を FP16 RN、**丸め前の K̄ で得た b を FP32** に一度だけ変換する。丸めた K̄ での bias の再推定は行わない。

### 2本のカーネルで同じ分母を使う

1. [4C.2A の mask_float<true>](evidence/phase-4c.2a/mask.cuh) を直接使用。選択 ID を昇順で走査し、FP16 Q/K/V、FP32 QK・online softmax・PV で正規化済みの Oₑ と自然対数 Lₑ を FP32 出力する。1Cat の底2の最大値はこの境界で自然対数へ変換済み。
2. [add_summary](evidence/phase-4c.2b/summary.cuh) は16 query を4 warp で担当。SM70 WMMA で QK を FP32 累積し、1/√d を掛けてから自然対数の bias を加える。補集合 bit が0の列と範囲外の列は −∞ にする。m=max(Lₑ, max zₜ)、w=exp(Lₑ−m)、pₜ=exp(zₜ−m)、D=w+Σpₜ として、O=(wOₑ+ΣpₜV̄ₜ)/D、LSE=m+ln D を同じ出力領域へ書く。これは部分 LSE の logaddexp に等しい。分母は FP32、両経路とも PV に渡す直前にだけ未正規化の重みを FP16 に丸め、PV を FP32 累積する。
3. [起動側](evidence/phase-4c.2b/l0.cu) は全選択なら1本目だけを実行し、個別の全選択行も2本目の書込み前に return する。空の補集合は Lₛ=−∞ と同じ。通常の Spark は sink を持つため exact が空の行を L0 入力で拒否する。空側の重み0、両側空なら O=0、LSE=−∞ の規約は [CPU 単体試験](evidence/phase-4c.2b/test_summary.py) で別に確認した。無効 query の出力は事前値を保つ。

1Cat の内部ループ変更を避け、既存の選択計算と追加時間を分離できる方法を採用した。出力の再読出し・再書込みが生じる。単一カーネルとの実測比較は行っていない。行写像は [CPU 側](evidence/phase-4c.1/fixtures.py) で適用し、Q/K/V と出力を packed 順に統一した。GPU へ再配置表の複製を転送する必要はない。

## 2　局所数値条件

[11形状](evidence/phase-4c.2b/fixtures.json) は seed 703033。手計算3行、63/64/65、127/128/129、全零65、734、強制1,140、30,950行。NumPy 2.3.5 と前回の 2.5.5 で3形状の Cholesky 残差の記録に差があるが、QKV、行写像、全 mask のハッシュは一致した。[追加対照](evidence/phase-4c.2b/pack.py) は4,097行、q=a、タイル内定数 K/V、先頭と他の logit 差 256/√128。先頭のみ・末尾のみ・奇数列・末尾以外・全選択を使い、両側の最大、非連続な補集合、1個だけの未選択、16/32/64境界と端を検査した。対角 single と追加対照は sink 強制を外した制御条件。通常の routing では全 sink を検査した。

- [質量と量子化](evidence/phase-4c.2b/packed.json) は元行から独立に logaddexp で再構成。全タイルの FP64 最大相対質量差 3.55×10⁻¹⁵、加重平均 V 最大絶対差 1.55×10⁻¹⁵、分子差を元質量で割った最大値 1.33×10⁻¹⁵。転送形式では順に 4.44×10⁻⁵、9.70×10⁻⁴、1.10×10⁻³。全尺の質量差は最大 1.54×10⁻⁶。全形状の K̄、V̄、bias の丸めによる最大絶対差は 9.14×10⁻⁴、9.70×10⁻⁴、2.38×10⁻⁷。
- 全尺は [既存の層化抽出](evidence/phase-4c.1/compare.py) で各 head 24行、計1,344行。それ以外は全行。独立 FP64 参照は同じ mask と実際の operand から1回の softmax を計算し、PV 重みを丸めない。判定単位は形状・head・modality・条件。相対 L2 ≤0.002、cosine ≥0.99999、最大絶対差 ≤0.01×max(1,参照ピーク)、自然対数 LSE 最大差 ≤0.01 を固定した。

| [GPU 比較](evidence/phase-4c.2b/numeric.csv) | 群数 | 最大相対 L2 | 最小 cosine | 最大絶対差 | 最大 LSE 差 |
|---|---:|---:|---:|---:|---:|
| Summary 付き 対 Operand Oracle | 1,552 | 0.000266458 | 0.9999999646 | 0.000159517 | 0.0000020493 |
| Mask-only 対 同一 operand の masked Dense | 1,552 | 0.000231381 | 0.9999999732 | 0.000237560 | 0.0000020493 |
| Dense K128 対 同一 operand の Dense | 267 | 0.000232153 | 0.9999999731 | 0.000153378 | 0.0000018314 |
| 全選択 K64 対 Dense K128 | 267 | 0.000126963 | 0.9999999919 | 0.000132248 | 0.0000019074 |

[集計](evidence/phase-4c.2b/numeric.json) は通常3,632件、全零6件が合格、失敗0。全経路の有効出力 2,901,980,288 要素と LSE 22,671,721 行で非有限値0。全選択の行と sink を含む1,917,461行で M/S の出力と LSE の bit 差0。入力の padding に19、代表の padding bias に100を入れ、出力の無効23,703行は全バイト 0xff の保持を検査した。ID、count、補集合の重複・欠落、sink、padding の不整合0。[負例](evidence/phase-4c.2b/smoke.log) は空 mask、重複、欠落、余分な bit、NaN、±Inf、33、非有限 bias を拒否。

### 近似と実装差の分解

[数値比較コード](evidence/phase-4c.2b/numeric.py) は元の FP32 を FP64 に拡張した A=Dense、B=Masked Dense、C=Spark を分離する。全尺20%の映像9行を連結した head ごとの相対 L2 中央値を示す。演算差のノルムは単純加算できない。

| 変更した要因 | 比較 | 中央値 |
|---|---|---:|
| 選択だけの近似 | B 対 A | 1.658184 |
| 未選択を要約する近似 | C 対 A | 0.629356 |
| Q/K/V を FP16 化 | FP64 代表を固定した中間参照 対 C | 0.000325795 |
| 代表と bias を転送精度へ変換 | Operand Oracle 対 中間参照 | 0.000103672 |
| GPU 実装 | S 対 Operand Oracle | 0.000200772 |

[PV 丸め単独の対照](evidence/phase-4c.2b/rounding.py) では全尺20%の全抽出行を連結し、FP64 の最大値更新と分母を保った。exact の各タイル更新時だけ P を丸めた相対差は 0.00019436、Summary 側だけは 0.00005584、両方で 0.00020210。GPU 全体は 0.00020220、丸めあり参照と GPU の残差は元と同じ分母で 0.00002861。[二乗和](evidence/phase-4c.2b/rounding.csv)。FP32 の演算順や指数関数まで再現した対照ではない。

## 3　実モデルの近似品質

[観測用 main](evidence/phase-4c.2b/observe.cpp) は [既存回帰試験](../../../native/tests/volta/ref2va_request.cpp) と同じ Request 読込みと dense::denoise を使う。Eros-Max v1.0 orthfix INT8、Qwen3-VL INT8、赤いマグカップ、参照320×192、640×1152、141 frames/24 fps、LCM 8 steps、CFG1、Shift 12/3、seed 703033、Dense、LoRA・Graph・再利用 off。[4A の入力](evidence/phase-4a/full.log) と同じ Native Request（SHA-256 `86b9acf5cb46cdf23284e652b594d8850d9575cd397197ebb30d571bdedad7d3`）を再利用し、今回 Qwen とデコーダーは再実行していない。[入力台帳](../ref2va/evidence/phase-3b.3-7/inputs.log) と [観測バイナリ](evidence/phase-4c.2b/relink.log) を照合した。

[GNU ld による診断リンク](evidence/phase-4c.2b/relink.py) で dispatch だけをラップした。on_block / on_block_done で0始まり step 2/7、block 0/24/40/45/48/49 のみを選び、Refiner は除外した。[prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) は RMS・RoPE 適用後の FP32 Q/K、FP32 V を保持したまま別領域へ half を書く。指数確定後、[dispatch](../../../native/src/kernels/attn/compat/leaf.cu) が Q を出力へ再利用する前に同一 stream で head 0/27/55 の列をコピーし、同期完了後に保存した。行 stride は staged の 56×128、コピー幅128。取得対象は half に丸める前の値である。1組 [3,30950,128] で47,539,200 B、計1,711,411,200 B。開始時ディスク空き342 GiB。生データ、行別指数、個別写像は sweet 専用領域だけに保存した。

[取得結果](evidence/phase-4c.2b/capture.json) で36組の重複・欠落0、admission と warnings は全件0。全8 step と Refiner の status、最終 video と raw audio の latent SHA-256 は [4A の記録](evidence/phase-4a/full-stats.json) と一致した。これは Dense 観測版の同一性確認である。

[CPU 解析](evidence/phase-4c.2b/quality.py) で論理順 text 180、sheet 60、audio 470、video 30,240 を engine 順 text、audio、video、sheet に対応付けた。4C.1 の reblock と routing により各 head の映像を先頭に置き、逆写像と各指数を再計算して一致を検査した。抽出した Spark 行番号、modality、route 分布、指数分布は [head 別集計](evidence/phase-4c.2b/quality.json) と [432個票](evidence/phase-4c.2b/quality.csv) を参照。各組で24 query×全有効 key を基準に比較し、下表は映像9行（混合タイルの sink 2行を含む）の36組の中央値。改善率は各組の 1−相対 L2(C)/相対 L2(B) を求めてから中央値を取った。

| Top-K | B 相対 L2 | C 相対 L2 | B → C cosine | B → C 最大 LSE 差 | 選択 / 未選択質量 | 改善率 | C の誤差が小さい組 |
|---|---:|---:|---|---|---|---:|---:|
| 10% | 0.07448 | 0.04346 | 0.997415 → 0.999075 | 0.4973 → 0.1229 | 85.90 / 14.10% | 41.30% | 34/36 |
| **20%** | **0.04427** | **0.01717** | 0.999097 → 0.999870 | 0.2210 → 0.0701 | 92.58 / 7.42% | 40.77% | 33/36 |
| 50% | 0.00943 | 0.00244 | 0.999960 → 0.999997 | 0.0373 → 0.0100 | 98.42 / 1.58% | 40.73% | 34/36 |

20% の最大絶対差の中央値は 2.430 → 1.071、RMS 比は 1.00137 → 0.99999。選択質量は Dense 上の exp(L_B−L_A) で、未選択質量はその補数。query と anchor の L2 距離の行平均の中央値は15.02。text、sheet、audio は sink のため全条件で C の相対 L2 は 1.36×10⁻¹⁴ 以下だった。

| Block（各6組、20%） | B 相対 L2 中央値 | C 相対 L2 中央値 | 選択質量中央値 | 非ゼロ指数 |
|---|---:|---:|---:|---|
| 0 | 0.03549 | 0.00756 | 85.07% | なし |
| 24 | 0.06991 | 0.04602 | 90.18% | V 6組 |
| 40 | 0.03318 | 0.01931 | 95.14% | V 6組 |
| 45 | 0.00337 | 0.00326 | 99.65% | V 6組、両 step の head 27 で Q/K、step 2 head 0 で K |
| 48 | 0.02246 | 0.01374 | 98.35% | V 6組、step 7 head 55 で指数5 |
| 49 | 0.08889 | 0.01242 | 87.99% | V 6組、両 step の head 55 で K |

- 20% の C の95パーセンタイルは0.09937、最大は step 2 / block 40 / head 0 の **0.22710**（B は0.36474）。step 2 / block 0 / head 0 は 0.04768 → 0.04995、step 7 / block 0 / head 55 は 0.00285 → 0.00311 と悪化した。残る非改善は step 2 / block 45 / head 27 の約 2.53×10⁻¹⁵ 同士。両 step のこの head は選択質量がほぼ1で、微小な分母から計算した改善率の解釈には注意が要る。
- 合成の 1.658 → 0.629 より実モデルの相対差は小さい。実モデルでは選択した行に大半の質量が集中している。両者は入力分布と対象 head が異なる。実モデルは1 fixture の選択36組に限られ、最終映像・音声に対する合否や新たな許容閾値は設定しない。非ゼロ指数30組を含む実モデルの全比較は CPU 上で実施した。

## 4　通常計測と容量

[Event 個票](evidence/phase-4c.2b/events.csv) ・ [全86条件](evidence/phase-4c.2b/performance.csv) ・ [集計式](evidence/phase-4c.2b/performance.py)。合成 B=1、R=30,950、H=56、d=128。2回 warm-up 後に順番を回転して11回ずつ測定。転送・初期化・保存・CPU の処理を時間外とした。各列の中央値は個別に計算した。

| 経路 | 起動数 | 中央値 ms | 最小–最大 ms | うち exact / 追加 ms | 有効 / padding 込み TFLOP/s |
|---|---:|---:|---|---|---|
| Dense K128 | 1 | 574.667 | 562.136–587.772 | 574.667 / — | 47.79 / 47.87 |
| Mask-only K64 20% | 1 | 219.941 | 219.110–221.327 | 219.941 / — | 29.61 / 29.82 |
| Summary 付き 10% | 2 | 162.690 | 161.481–164.022 | 126.465 / 36.316 | 26.27 / 26.94 |
| **Summary 付き 20%** | 2 | **255.580** | 254.852–256.032 | 219.561 / 36.014 | 26.76 / 27.34 |
| Summary 付き 50% | 2 | 516.046 | 514.523–517.482 | 479.903 / 36.011 | 28.27 / 28.79 |

20% の追加カーネルは 35.649–36.025 ms。経路全体では同一 run の M 比＋16.20%、[4C.2A](phase-4c.2a-report.md) の219.434 ms 比＋36.146 ms。exact は3,127,040タイル対、12,718,191,584有効行対。未選択は非 sink ごとに378個、639,442,944有効行対。2本目は108,360 CTA 中105,728 CTA が演算し、選択済み列も含めて496列を一括処理する。16×16 のタイル対は3,277,568個。選択済みの PV 重みは0である。この固定幅が10–50%で追加時間がほぼ同じになる理由の一つ。QK と PV の行対あたり4×128 FLOP、padding 込みで6.558＋0.430＝6.987 TFLOP。softmax の演算は含めない。

[容量記録](evidence/phase-4c.2b/memory.log) のバイト数は次のとおり。

| 同時確保 | bytes | 補足 |
|---|---:|---|
| Q/K/V | 1,332,215,808 | 各1本、末尾26行を含む |
| FP32 出力 / LSE | 888,143,872 / 6,932,800 | M と S で共用。LSE は [H,R] |
| ID / count / 有効長 | 52,473,344 / 108,416 / 1,936 | 既存 scratch 合計52,583,696 |
| FP16 K̄/V̄ / FP32 bias | 14,221,312 / 111,104 | 代表を16列境界にそろえ、合計346,752 B の端数を含む |
| 補集合 | 1,734,656 | 16語/行、無効758,912 bit を含む |
| 追加合計 | 16,067,072 | 15.32 MiB。中間出力の global buffer は0 B |

各配列は個別の cudaMalloc。要求量2,295,943,248 B（2,189.58 MiB）に対して cudaMemGetInfo の差は2,196 MiB。差分には確保単位などが含まれ得る。H2D は全尺 S で QKV＋既存 scratch＋追加合計の1,400,866,576 B を転送する。実験では QKV、長さ、K̄/V̄、bias は形状ごとに1回保持し、ID と count、必要な場合だけ bitmap を計時外で更新した。

[CPU の再計測](evidence/phase-4c.2b/cpu_time.csv) は routing 済み、BLAS 1 thread、1回 warm-up 後11回、代表生成と変換が中央値3,340.847 ms（3,321.186–3,347.473）。各回の転送データを照合した。[独立反復](evidence/phase-4c.2b/repeat.log) で初回を除く11回の H2D は QKV 106.658 ms、K̄/V̄＋bias 1.237 ms。通常 S 20% は ID＋count 4.228 ms、bitmap 0.210 ms。長さは単回0.031 ms。これらの Event 時間にはホスト配列の読込みを含めない。CPU 参照の所要時間は将来の GPU での付帯時間の見積りに使えない。

## 5　V100 の資源と律速

[SM70 ビルドと ptxas](evidence/phase-4c.2b/build.log)、[SASS 抜粋](evidence/phase-4c.2b/sass.log)、[strict-hot](evidence/phase-4c.2b/spills.json) で3 entry の HMMA.884.F32.F32 を確認。全て128 threads/CTA、常駐2 CTA/SM、理論 occupancy 12.5%。Dense は255 registers/thread、動的共有34,304 B。M は216、動的共有26,112 B。追加は224、静的共有47,744 B（スコアと PV の共用領域、確率、行別係数）。stack、spill、LDL/STL は0。CUDA 12.9 の旧 arch 廃止予告あり。

[実体と配布元](evidence/phase-4c.2b/provenance.log)、実行ファイルと依存関係、合成入力のハッシュを確認。共有 GPU lock と専用 TMPDIR を使用し、sudo -n は Nsight Compute 2025.2.1.0 による検証済み l0 の起動に限定した。forced の54 CTA で確認後、clock-control none、cache-control all、kernel replay で3群測定した。[起動記録](evidence/phase-4c.2b/counters.log) ・ [全72指標](evidence/phase-4c.2b/counters.csv)。右列は S の2本目のみ。S の1本目と同じ処理を M で計測した。replay 時間は通常計時から除外した。

| 全尺20% | M（exact） | add_summary |
|---|---:|---:|
| 起動 CTA | 27,104 | 108,360 |
| Tensor pipe active / SM throughput（%） | 26.23 / 32.89 | 10.61 / 17.03 |
| HMMA 命令 | 12,808,355,840 | 839,057,408 |
| 実 occupancy（%） | 12.48 | 12.44 |
| active / eligible warps（SMSP あたり） | 2.00 / 0.39 | 1.99 / 0.20 |
| long scoreboard / LG throttle（active warp 比、%） | 44.59 / 0.01 | 43.26 / 19.88 |
| DRAM read / write（十進 GB） | 85.598 / 0.897 | 1.322 / 0.872 |
| DRAM throughput / L2 hit（%） | 43.67 / 38.45 | 6.84 / 94.82 |
| shared LSU wavefront throughput（%） | 34.43 | 10.18 |
| 動的 local memory 命令 | 0 | 0 |

M は前回と同じく、参照先の分散とメモリ依存待ちが主要な制約。追加カーネルは代表を再利用でき L2 hit が高い一方、long scoreboard とロード・ストア命令の発行待ち（LG throttle）が大きい。16 query ごとに代表を読み、出力も再読出しする。共有メモリとレジスタの両方が常駐数を制約し、eligible は0.20。DRAM 帯域の飽和は観測していない。個々のロードの寄与や改善余地を stall 比率から時間に換算することはできない。HMMA 数×512 が両経路の padding 込み FLOP に一致した。

### 解放と回帰

| 時点 | 使用 / 空き MiB | 常駐クライアント（MiB） |
|---|---|---|
| [実モデル前後](evidence/phase-4c.2b/capture.log)、[通常ベンチ前後](evidence/phase-4c.2b/bench.log) | 使用760、ベンチ前後の空き31,735 | llama-server 346、python 308 |
| [Sanitizer 後](evidence/phase-4c.2b/sanitize.log) | 760 / 31,735 | 同じ |
| [Profiler 後](evidence/phase-4c.2b/counters.log) | 748 / 31,747 | 同じ |
| [全尺12プロセスの各終了時](evidence/phase-4c.2b/repeat.log)、[全終了後と短時間後](evidence/phase-4c.2b/final.log) | 748 / 31,747 | 同じ |

実験プロセス残存0。4C.2A の終了値31,735 MiB から始まり、今回は profiler 後に12 MiB 増えた。反復ごとの追加常駐は観測されず、前回の −102 MiB は再現しなかった。以前の差の帰属は未確定。既存ジョブの停止、設定変更は行っていない。[通常200 ms 間隔](evidence/phase-4c.2b/telemetry.csv) の最小空きは29,229 MiB、SM 1,230–1,380 MHz、最高75°C。[反復100 ms 間隔](evidence/phase-4c.2b/peak.csv) の観測ピークは常駐込み3,254 MiB。独立 L0 の値であり、製品や瞬間最大の保証には使えない。

[既存 Oracle 8件](evidence/phase-4c.2b/cpu.log)、[追加4件](evidence/phase-4c.2b/summary-tests.log)、[CPU 13件](evidence/phase-4c.2b/cpu-tests.log)、[GPU volta_component](evidence/phase-4c.2b/focused.log) は合格。129全選択、1,140の20%、65対角の3条件で memcheck、initcheck、racecheck、synccheck のエラー・hazard・警告0。全尺 Sanitizer は未実施。[perf_lint](evidence/phase-4c.2b/perf.log) は違反0。[style_scan](evidence/phase-4c.2b/style.log) は終了0だが、既存ファイルの検査省略と類似箇所の表示があり、全面合格とは扱わない。いずれも sweet の実行結果である。

## 6　残る課題と次の判断

1. 4C.2C では Q/K の行指数を内積の scale に反映し、V の head 指数と代表を同一の値域で合成して最終出力を復元する。bias の座標と LSE の単位を固定し、指数0経路との bit 比較、混在時の dispatch、非有限・復元 overflow・変換損失と strict / diagnostic / normal を検証する。特に block 45 head 27 の広い Q/K 分布、block 49 head 55 の少数行、block 48 head 55 の V 指数5を分ける。block 24/40 でも V 補正が必要だった。
2. GPU routing、代表生成、reblock、cache、Graph、共有 DiT 接続は未実装。指数0限定の合成 L0 の結果から実モデルの速度を推定しない。局所性は [開発計画](implementation-plan.md) に候補を記載し、4C.2F 以降で mask を保った配置と準備費を比較する。
3. 最終 latent と生成品質の基準は後続実装の前に決める。4C.2B は技術レビューと依頼者の承認待ち。4C.2C 以降には着手していない。
