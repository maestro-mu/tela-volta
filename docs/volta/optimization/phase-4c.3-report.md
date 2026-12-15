# Phase 4C.3　SM70 Spark Attention の共有 DiT 統合

2026年12月15日 JST　[再現手順・証拠](evidence/phase-4c.3/README.md) ・ [実装計画](implementation-plan.md) ・ [設計](spark-design.md) ・ [4C.2F](phase-4c.2f-report.md) ・ [CLI](../../SM70.md#experimental-spark-attention)

## 結果と適用範囲

**既定は Dense。`--spark on --cuda-graph off --reuse off` で共有 DiT の自己 Attention を切り替える。** 短尺 Ref2VA で全 400 block 呼出しのうち Dense 100、Spark 再計算 150、Spark 再利用 150 を確認した。通常の短尺 Dense は T2VA・Ref2VA とも 8D の MP4 にバイト一致した。局所数値の新規未達は 0 件。既知の数値未達は残る。

対象は `maestro-mu/tela-volta` の `feature/volta-optimization`、基準 `7cb9b427b131b441c7f838a098fffbf085b7d837`。sweet の Tesla V100 PCIe 32 GB、SM70 単独、CUDA 12.9、GCC 14、Release で実施した。4C.2F の独立版は QKV の保存形式とメモリの所有者が製品と異なり、そのままでは製品の常駐予算や非同期転送の安全性を保証できなかった。今回は入力、配置、状態の寿命、実行条件を既存の共有経路に合わせた。

全尺相当の合成入力で RMS・RoPE と Cache を含む **300.931 ms/block** を測定した。4C.2F の独立版より 7.375 ms、2.51% 増えた。全尺の生成時間と品質は未評価。ChatGPT の技術レビューと依頼者の承認を待つ。

## 選択規則

| 条件 | 動作 |
|---|---|
| 既定、`--spark off` | 既存 Dense。SM70 の自動 preset 終了時にも Dense に戻す。明示したオプションは既存の順序で適用 |
| `--spark on` | eager 限定。既定は warmup 0.2、min_rows 12,288、topk 0.2、tau 1、Reblock 再利用 on |
| `step < ceil(steps × warmup)`、packed 行数が閾値未満、または sparse 行数が 1,088 未満 | 計画上の Dense。全 step が Dense なら Spark の状態と Cache は作らない。ログで warmup、min_rows、sparse_rows を区別 |
| Spark を使う形状で 31,744 行を超える | 事前拒否。CTA の配列は 512 要素、Summary は 16 列単位に丸めて最大 496 列。小さい方の 496 × 64 行を上限とする |
| graph auto/on、trajectory trace、tau ≠ 1、正の QKV chunk、block reuse、step/ref cache | 対応しない組合せとして拒否。Dense の既存 Graph 機能は変更しない |
| causal、prefix、長さ指定、重み付き mask、部分区間、非対応の stride・型・次元 | Spark の binding 検査で拒否。完全な非因果 FP32 自己 Attention、batch 1、同数の Q/KV head、次元 128 が対象 |
| `--spark-reblock-reuse off` | Spark の各 block で置換を再計算。ほかの Cache の設定を変更しない |
| VRAM・pin 予算不足、stale layout、置換破損、非有限入力や演算異常 | 事前の例外または既存の数値 status で停止。異常な Attention の O と LSE は無効化する |

8 step では 0、1 が Dense。block ごとに 2、4、6 で新しい置換を作り、3、5、7 は直前の保存内容だけを読む。hit で保存 step は更新しない。`can_reuse` の `step > 0` は warmup 0 で未登録の −1 と step − 1 が一致する誤りを防ぐ。refiner は常に Dense。

## 関数単位の変更

| 分類 | 対象 | 役割 |
|---|---|---|
| 再利用 | `detail::evaluate`、`run_dit_blocks_eager`、既存 sampler と `plan::Position` | 同じ step・block・layout を常駐側と転送側の `Block::run` に渡す。上位 Engine と反復処理は共通 |
| 再利用・移動 | `plan::warmup_steps`、`is_dense_step`、`spark::sparse_rows`、`spark::order`、`attn::hilbert_samples` | `plan/make.cpp` と `plan/spark.cpp` から `plan/selection.cpp`、`reblock_project.cu` から `spark/ordering.cpp` に共通実装を分離。通常の全行に対する Hilbert 標本を共有 |
| 適応 | `plan::set`、`model::parse`、`gpu::pick_block`、`pipeline/volta.cpp` の `check_options` と `run_dit` | 既存 CLI と C ABI v5 の設定、進捗、実際の行数と理由、hit/miss と常駐量の記録。`dit_windowed.cpp` の再利用割当も専用設定に従う |
| 適応 | `dense::forward`、`Block::run`、`denoise`、`prepare_dit_plan` | 既存 `Component` の検査と `Workspace` を共用。選択時に `dense::Spark::attend` を呼ぶ。世代検査、異常の累積、step 終了時の検査を保持 |
| 適応 | `transform_rows`、`quantize_rows`、`narrow`、`softmax` | RMS・RoPE と指数変換を共通化。Dense の softmax は指数 0、Spark は固定 15。既存の型別 Dense と診断経路を保持 |
| 再利用・適応 | `ReblockCache::prepare`、`store_async`、`load_async`、`wait_d2h`、`spark::reuse_permutation` | 既存の pin・Event・所有規則を使う。SM70 は device stage を省く直接転送。専用オフ時は領域を確保しない |
| SM70 で置換 | 本家の `fit_factor`・射影・分割と Spark 実行部 | `compat/sparse.cu` と `compat/sparse/*.cuh` に 4C.2F の FP64 Gram、ridge、Cholesky、K 射影、容量制約付き分割、隣接 2 段の score 再利用、Routing・Summary・Exact を移植。Modern 用 CUDA 実装は維持 |
| SM70 で置換 | 独立版の所有バッファ、連続 3 面 gather、個別の復元・scatter | `carve`、`Sparse::bind`、`mapping`、`quantize_interleaved`、`restore_scatter` に変更。独立版の入出力配列や CPU Oracle は製品に含めない |

`native/cmake/VoltaSpark.cmake` は既存の固定 1Cat と CUTLASS の検査後、build ディレクトリ内に別名テンプレートを生成する。CTA 座標、ID 共有、k15 の差分に必要な文字列を configure 時に検査する。Dense のテンプレートと依存元は変更しない。固定リビジョンを更新する際は変換内容の再点検が必要。

## 行配置と数値契約

製品の Q、K、V の先頭は `qkv + {0, width, 2×width}`、行 stride は `3×width`。head ごとに 128 要素を読み、CTA の同期後に Q/K を同じ場所に書き戻す。V は読み取り専用。通常の Block は Workspace と重みの重なりを検査する。追加の低レベル試験では、K の RMS 重みに QKV 内のアドレスを指定すると修正前に受理された。`Sparse::attend` でも RMS・RoPE の領域との重なりを実行前に拒否し、再発試験を追加した。

`layout::regroup` の区間と `plan::Layout` を照合し、論理行を sparse 優先に並べる。生成映像と複数時刻の ref_img が sparse、Text、静止画 Sheet、Audio などは非 sparse。製品で利用できる参照は引き続き静止画 1 枚。各行を `engine_row` に通した表と head 別の映像置換を合成し、逆表の重複・範囲も検査する。完全な映像 tile のみを top-k の候補にする。映像の端数を含む混合 tile と後続の sink は全 query から参照し、sink 自身は全 key を参照する。最後の tile は実長を使う。

Q/K は行・head 別、V は head 別の指数を保持する。Exact と補集合の Summary に FP16 Tensor Core と FP32 累積を使い、half 化前の確率を 2¹⁵ 倍、PV 分子を逆スケールする。分母は FP32、LSE は自然対数。逆写像と同時に V 指数を 1 回だけ復元する。normal の対象 head は融合実行し、指数補正対象と診断は分ける。診断では警告を記録し、strict の不合格は status と NaN によって伝える。自動の精度切替は行わない。

## Workspace と Cache の寿命

`Bump::fork/take_max` で FP64 の K pack と射影後の分割を時間分割し、その後の Attention とも同一 stream で共用する。`Workspace` は Dense と Spark を含む最大要求量。置換と表、cuBLAS の 4 MiB は `Slots` の setup から head まで保持する。`plan_dit_residency` は常駐重み、ring、arena、Workspace を合算し、デバイスの空き、外部使用量を引いた上限と余裕を反映してから重みを配置する。

| 観測範囲 | バイト数と測定条件 |
|---|---|
| 30,950 行、映像 30,240 行、56 heads の合成 | Spark scratch 3,509,911,808。Block の Workspace は Dense と Spark 設定とも 7,564,058,112。Spark の永続領域は別に 11,125,504 |
| 同形状で 50 block の置換を保存する場合 | pinned host は計算上 338,688,000。`50 × round_up(30,240 × 56 × 4, 256)`。ベンチの Cache は 2 block |
| 短尺 Ref2VA の製品 DiT、1,546 行 | 常駐重み 20,208,156,672、arena 44,863,756、Workspace 691,382,016、ring 0。計画上の合計 20,944,402,444 |

ここでの合計は DiT の生存領域。CUDA context、外部割当、他 stage を含むプロセスピークは別の測定になる。4C.2F の 6,594 MiB は独立プロセスだけの値。今回の全尺製品ピークは未測定。

`dense::Spark` は 1 回の denoise 内で作成し、参照する layout を不変とする。request・model・weight 世代や attempt をまたいで保持しない。`Block::run` は source、version、generation を照合し、Sparse は device・stream・形状を照合する。copy stream は保存元の完了 Event を待ち、compute stream は次の置換使用前に D2H を待つ。cancel、例外、正常終了とも compute と copy を完了してから arena を解放する。pin 不足は再利用を明示的に切って再試行できる。

## 数値と回帰

[4C.2E の再開条件](phase-4c.2e-restart.md) を維持した。通常域の相対 L2 ≤ 0.002、cosine ≥ 0.99999、最大絶対差 ≤ 0.01 × max(1, max|reference|)、LSE 最大差 ≤ 0.01 と既存の RN32 ゼロ丸め例外を適用した。

| 比較 | 結果 |
|---|---|
| FP64 Oracle、固定置換 | 合成 1,628/1,628、保存済み実モデルの 20% と全選択が各 216/216 |
| GPU FP64 置換を再計算 | 実モデル 216/216。全尺相当の合成は置換・写像が一致し、O と LSE が独立版とビット一致 |
| 製品 Dense の再実行 | 実モデル 216/216。保存済みの O と LSE にビット一致 |
| 当初の対照・tiny / unit | k15 は 12/12。Dense の既知未達は 4/6。tiny / unit は製品 4/4、人工 mask を含む独立版 6/6 |
| 広域・追加 | 334 件で同一 operand 基準 123 件、GPU logit 固定基準 124 件が未達。追加 14/14 未達。製品が直接扱う追加 8 件は出力一致。人工 mask 専用 6 件は独立版で再確認。既知 ID の変化・新規未達 0 |
| policy | 固定置換 176 判定が一致。再射影の実モデル 36 件は diagnostic の警告 80、normal とビット一致。strict 受理 0/36 を保持 |

実モデルの素材は以前保存した Eros-Max v1.0 orthfix INT8 の step 2・7、block 0・24・40・45・48・49、head 0・27・55 の 36 組。1 組 6 群で、群の一部は重なる。実モデルの連続 step は新規取得していない。隣接 step の再利用で生じる近似誤差や最終生成品質は未評価。

- `volta_spark` で 8 × 50 の選択と実際の Cache 操作、異なる 2 block の内容を逆順で読戻す検査、再計画、無効化、転送中の破棄と再試行、warmup 0、専用オフ、予算、境界、特殊 mask、NaN、RMS・行列 RoPE・V のビット一致を確認した。合成試験の Dense 100 回は選択数であり、全 block の実行は短尺の製品経路で確認した。
- CPU CTest 13/13、GPU の Spark・Component・Ref2VA・Trajectory・Integration 5/5。`test_volta_pipeline` の request-only と `test_volta_ref2va_api` の short が合格。Graph auto/on と tau 2 の拒否も確認した。
- 320×192、22 frame、LCM 8 の CLI T2VA と Ref2VA は Spark off で [8D](../ref2va/evidence/phase-3b.3-8d/README.md) とバイト一致。Ref2VA は C API と `--spark on` の 734 行、閾値未満でも同一。512×352、22 frame の Ref2VA は `--spark-min-rows 1088` を明示し 1,546 行で Spark を実行。短尺 2 回の MP4 は同一。これらは入力重複検査の追加前に実施した。正常入力の演算コードにその後の変更はない。
- SM70 264 entry で hot spill 0、許容済み cold spill 2。Spark 単体 36 entry は stack、local、STL、LDL が 0。動的 cuBLAS 内部は静的検査外。Compute Sanitizer の memcheck、initcheck、synccheck、racecheck は各 1 回、小形の `--quick` でエラー・競合 0。`profile_mem.py` の小形試験 2 回は各 342 MiB、swap・書込み・OOM・孤児 0。style_scan と perf_lint は strict 終了 0。既存の重複候補や走査省略は残る。Modern の共通境界 5 ファイルは GCC の構文検査のみ。Modern GPU と Windows 実行は未検証。
- 開発中に数値試験の起動スクリプトを更新したため終了処理が失敗し、次の idle 検査も停止した。再実行で両方の正常終了を確認した。独立対照の出力先と既存ファイルの名前衝突も別ディレクトリで解消した。集計には成功した実行のみを使った。

## 性能差の内訳

[標本](evidence/phase-4c.3/samples.csv) は全尺相当の合成 QKV から製品の `dense::Spark::attend` を直接実行した値。2 block、4 回の予熱後、再計算と hit を各 22 回。単位は ms/block、算術平均。QKV 射影の Linear、他の DiT 層、入力の読込み、出力ファイルへの書込みを含めない。

| 区間 | 4C.2F 独立 | 3×width、RMS・RoPE なし | 3×width、RMS・RoPE あり |
|---|---:|---:|---:|
| Attention 本体 | 244.735 | 245.965 | 245.735 |
| P（TFLOP/s） | 28.55 | 28.41 | 28.43 |
| FP64 Reblock、miss 時 | 37.854 | 37.661 | 37.696 |
| 直接 H2D、hit 時 | 0.526 | 0.528 | 0.538 |
| D2H 完了待ち込み、保存時 | 個別値なし | 0.528 | 0.529 |
| 入力変換・入力検査 | 初期処理 4.282 | 6.305 | 10.644 |
| Cache 込み全体 | 293.556 | 296.675 | 300.931 |

独立版の初期処理と製品の入力変換は範囲が異なる。独立版は変換済みの 3 面入力。製品では RMS・RoPE を外しても Q/K の読み書きと有限値検査を行う。製品の同一形式で BF16 重みと 48 組の行列 RoPE を有効にすると変換区間が 4.340 ms 増え、全体は 4.256 ms 増えた。変換なしと独立版との差 3.119 ms には入力処理の差、本体の約 1.23 ms 差、検査・転送範囲の違いが含まれる。本体差の原因を単独の命令やキャッシュ挙動には帰属していない。P は 4C.2F と同じ padded 6,987,475,582,976 FLOP を本体平均時間で割った値。

RMS・RoPE ありでは map・代表生成・変換と選択に 20.719 ms、結果検査・復元に 4.446 ms。miss 全体 319.737 ms、hit 全体 282.126 ms。計測時は D2H の終了を当該 block に含め、末尾 Event を同期した。ホスト側の平均 300.937 ms、別途 status 回収 0.022 ms。製品では転送を次の置換使用前まで重ね、status は既存の step 境界で回収する。Workspace の構築は各設定 2 回で Dense 0.632～0.650 ms、Spark 0.593～0.603 ms。初期化全体の費用や block ごとの費用へ外挿しない。

## 残る判断

広域の未達、実モデル strict の拒否、Reblock の暫定目安 12 ms/block 超過は継続管理する。全尺 Ref2VA、実モデルの連続 step capture、Spark の CUDA Graph、W4A16、Qwen Layer streaming、main への merge と release は実施していない。4C.4 の開始と新規観測は別途承認の対象とする。
