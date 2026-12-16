# Phase 4E　Dense Attention の V 変換を並列化

2026年12月16日 JST　[実装計画](implementation-plan.md) ・ [個票と再現手順](evidence/phase-4e/README.md) ・ [前回の測定](phase-4d.4-report.md)

## 判断

**総 key 数 256 行以上で 128 行単位の並列変換を採用候補とする。** 4D.4 と同じ Demand-K で、同一バイナリの V 切戻しと比べて全尺の平均生成時間が Dense で **7.460 秒**、Spark＋Cache で **2.649 秒**短くなった。通常生成 25 本は設定ごとに 4D.4 とビット一致。追加 workspace は 0 B。既存の厳格な数値判定と Spark の精度未達は維持した。

| 全尺の生成方式 | 4D.4 基準 | 4E 旧 V | 4E 自動 V | 切戻し比の短縮 | 4D.4 比の短縮 |
|---|---:|---:|---:|---:|---:|
| Dense | 444.414 秒 | 443.208 秒 | **435.748 秒** | 7.460 秒（1.68%） | 8.666 秒 |
| Spark＋Cache | 346.845 秒 | 346.062 秒 | **343.413 秒** | 2.649 秒（0.77%） | 3.432 秒 |

4D.4 の計測も同日だが、4E で旧 V に戻した時点で Dense は 1.206 秒、Spark＋Cache は 0.783 秒短い。V だけを切り替えた同一バイナリの交互比較を主判定に用いた。事前見込みの約 7.5 / 1.9 秒に対応する DiT 内の Dense V 処理だけを見ると、観測版で 7.456 / 1.869 秒短縮した。映像復号にも共通 Component が使われており、生成全体にはこの変化も含まれる。

## 基点と条件

Phase 4D.4 の技術レビュー、[CI の再実行成功（2 回目）](https://github.com/maestro-mu/tela-volta/actions/runs/49697290587)、依頼者承認を受けて Phase 4D を完了とした。`maestro-mu/tela-volta` の `feature/volta-optimization`、`d46925d71b0a2808ec1f7097602846dd65edfbb7` が基点。製品変更は `b21a1ae`、試験を含む照合元は `1f7cba9`。[実行ファイルと入力の識別子](evidence/phase-4e/identity.json) を記録した。

sweet の Tesla V100 PCIe 32 GiB、CUDA 12.9.86、GCC 14.3、Release、SM70 のみ。既存 GPU lock と前後の idle 確認を使用し、clock と power は変更していない。モデルは Eros-Max v1.0 orthfix INT8、Qwen3-VL INT8、Video VAE FP16、Audio VAE FP32。4D.4 と同じ [赤いマグの prompt](../ref2va/evidence/phase-3b.3-3/prompt.txt)、320×192 の参照画像、seed 703033、640×1152、141 frame、24 fps、LCM 8 step、CFG 1、shift 12/3、[固定の 9 knots](evidence/phase-4a/identity.json) を使用した。室内の環境音と雨音、音楽なし。映像 30,240、参照 60、文章 180、音声 470 行。通常測定の Graph、LoRA、encode cache、他の reuse は off。Spark は warmup 0.2、topk 0.2、min rows 12,288、tau 1。

## 何を変えたか

4D.4 では Dense の各 KV head を 1 CTA が担当し、30,950 行を最大値の計算と FP16 変換で 2 回走査していた。Demand-K の観測ではこの処理だけで 21.945 ms/block、400 block で 8.778 秒だった。今回は [設計案](v-quantization-design.md) に沿って [prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) に同じ stream 上の 3 段階を実装した。

1. `value_peaks` は batch・KV head・128 行ごとに 128 thread で絶対値の最大を計算する。元の stage を通すため、prefix は末尾に連結され、非表示の行と未使用の channel は 0、非有限値の検出も従来どおり。
2. `value_scale` は batch・KV head ごとに全 tile を読み、既存の `exponent` を 1 度適用する。128 個を超える partial は各 thread が stride 128 で回収する。指数、診断時の v_peak、scale_summary の V フラグの書込みを [Spark](../../../native/src/kernels/attn/compat/sparse/values.cuh) と共有した。
3. `pack_v` は各 tile を同じ head 指数で変換する。旧経路と同じ [narrow](../../../native/src/kernels/attn/compat/numeric.cuh) の ldexpf、half 最近接偶数丸め、復元後の有限判定と相対誤差判定を使う。絶対誤差の double 最大が 0.001 を超えた tile で precision_loss を OR する。全体の最大が超える条件と等価で、Strict は admission、Diagnostic は warnings に反映する。Attention 本体、出力の指数補正、LSE の処理には変更がない。

Dense は [batch, key, kv_head, 128] の staging を読む。Spark は従来の interleaved V と置換表、head ごとに 128 個の partial と独立した pack を使う。Reblock Cache のキーや転送には手を加えていない。vector 化は行っていない。

### Workspace と切戻し

[carve_buffers](../../../native/src/kernels/attn/compat/component.h) で FP16 V の割当て直前に Bump を分岐し、両者の大きい方まで進める。最大値の退避に必要なのは B × Hkv × ceil(total_keys / 128) 個の float だけで、1 行以上なら必ず FP16 V に収まる。全尺の 242 × 56 × 4 = **54,208 B** は FP16 V の先頭と同じ 256 B 境界にある。value_scale が全ての partial を読み終えてから pack_v が上書きする。この順序は Graph 再生時も必要。measure と実行で同じ割当てを使う。追加確保も同期も発生しない。

[plan](../../../native/src/kernels/attn/compat/component.cpp) は prefix を含む総 key 数で V の方式を決める。内部の Request で旧版と並列版を個別に指定できる。空の場合は強制指定でも旧版で指数と診断値を 0 にする。製品ではプロセス開始時に `TELA_VOLTA_V_QUANTIZATION=serial` を指定すれば共通 Component の旧経路へ戻せる。未指定または `auto` で自動選択し、未知値は拒否する。設定は自動選択の初回に読み、計画済みの実行中は参照しない。4D の `TELA_VOLTA_DENSE_KERNEL=legacy|demand|demand-k` とは独立。Dense と Spark の製品既定、C API、CLI の引数は変えていない。

### 短尺の適用条件

[CUDA Event 個票](evidence/phase-4e/values.csv) の中央値、単位 ms。B=1、D=Dv=128、Normal、query は 1 行。Q/K 変換終了から V 変換終了までを計測した。各欄は 1 CTA/head → tile。2 周の warm-up 後に 12 組、先行する方式を交互に変えた。

| key 行数 | 1 head | 8 head | 56 head |
|---:|---:|---:|---:|
| 128 | 0.035 → 0.050 | 0.040 → 0.044 | 0.041 → 0.053 |
| 129 | 0.036 → 0.049 | 0.040 → 0.044 | 0.042 → 0.054 |
| 192 | 0.063 → 0.050 | 0.053 → 0.045 | 0.070 → 0.080 |
| 256 | 0.102 → 0.050 | 0.089 → 0.045 | 0.140 → 0.091 |
| 257 | 0.103 → 0.049 | 0.090 → 0.044 | 0.141 → 0.091 |
| 734 | 0.289 → 0.050 | 0.270 → 0.051 | 0.437 → 0.131 |
| 4,096 | 1.583 → 0.053 | 2.197 → 0.120 | 2.412 → 0.439 |
| 30,950 | 16.356 → 0.117 | 16.636 → 0.485 | 18.291 → 3.179 |

129 行までは全 head 数で旧版が優位。192 行では 56 head だけ旧版が速い。256 行以上で測った 6 形状では全 head 数、全 12 組で並列版が速かった。そこで **256 行以上**を共通の切替条件にした。全形状の最適点や別 GPU での速度は未確認。合成試験と実生成では先行処理や動作クロックが異なるため、生成時間の差は全尺の実測から求めた。

## 全尺の通常生成

[25 本の個票](evidence/phase-4e/normal.json)。各回を独立した CLI プロセスで実行した。単位は秒。wall は起動、モデル読込み、DiT、映像・音声復号、FFmpeg と終了を含む親プロセスの単調時計。SD は標本標準偏差。DiT は製品ログの denoise、復号は video_decode。旧 V の 2 行は切戻し用の対照。

| 方式 | Dense 指定 | wall 個票 | 平均 | SD | DiT 平均 | 映像復号平均 |
|---|---|---|---:|---:|---:|---:|
| Dense | Legacy | 445.511 / 445.190 / 444.776 | 445.159 | 0.369 | 406.060 | 30.503 |
| Dense | Demand | 437.907 / 437.286 / 437.060 | 437.418 | 0.439 | 398.486 | 30.534 |
| Dense | Demand-K | 435.764 / 435.933 / 435.548 | 435.748 | 0.193 | 396.663 | 30.521 |
| Dense | Demand-K、旧 V | 443.028 / 443.511 / 443.085 | 443.208 | 0.264 | 403.227 | 31.604 |
| Spark＋Cache | Legacy | 346.755 / 345.839 / 345.464 | 346.019 | 0.664 | 306.901 | 30.503 |
| Spark＋Cache | Demand | 344.198 / 343.940 / 343.811 | 343.983 | 0.197 | 304.900 | 30.511 |
| Spark＋Cache | Demand-K | 343.562 / 343.500 / 343.176 | 343.413 | 0.208 | 304.301 | 30.475 |
| Spark＋Cache | Demand-K、旧 V | 346.265 / 346.332 / 345.589 | 346.062 | 0.411 | 305.938 | 31.549 |
| Spark 再計算 | Demand-K | 349.619 | 349.619 | — | 310.411 | 30.536 |

Demand-K の旧 V と自動 V の差は、Dense で 7.264 / 7.578 / 7.536 秒、Spark＋Cache で 2.702 / 2.831 / 2.414 秒。DiT の平均短縮は 6.564 / 1.637 秒、映像復号は 1.083 / 1.073 秒。Cache 無効は 4D.4 の 352.439 秒に対して 349.619 秒で、全尺 1 回の回帰確認に限る。単一 GPU、単一入力、各 3 回の観測であり、数秒の差から別の条件での優劣を推定しない。

## 実生成での V と Attention

[観測版](evidence/phase-4e/details.json) は通常版と別に Demand-K で 3 本実行した。[step](evidence/phase-4e/steps.csv) と [block](evidence/phase-4e/blocks.csv) の区間を CUDA Event で定め、nvprof の GPU kernel 実行時間を合計した。Attention は可視性、変換、量子化、計算、復元と検査を含む。Sparse 区間では分割・経路選択なども含む。待機・重複転送・観測処理を除いた区間和なので、通常版の wall や denoise と直接加算できない。

| 構成と区間 | block | V ms/block 4D.4 → 4E | V 計 秒 4D.4 → 4E | Attention 計 秒 4D.4 → 4E |
|---|---:|---:|---:|---:|
| Dense | 400 | 21.945 → 3.304 | 8.778 → 1.322 | 245.729 → 238.005 |
| Spark 再計算の Dense | 100 | 21.958 → 3.303 | 2.196 → 0.330 | 61.322 → 59.470 |
| Spark 再計算の miss | 300 | 4.407 → 4.408 | 1.322 → 1.322 | 92.542 → 92.235 |
| Spark＋Cache の Dense | 100 | 21.995 → 3.302 | 2.200 → 0.330 | 61.411 → 59.430 |
| Spark＋Cache の miss | 150 | 4.412 → 4.398 | 0.662 → 0.660 | 46.242 → 46.056 |
| Spark＋Cache の hit | 150 | 4.472 → 4.453 | 0.671 → 0.668 | 40.616 → 40.507 |

- [3 段階の個票](evidence/phase-4e/launches.csv) では Dense 400 block の平均が partial 1.1543 ms、指数集約 0.0038 ms、変換 2.1460 ms。各 launch の grid と stream 上の順序を区間内で確認した。Dense 本体の計算時間は 222.617 → 222.365 秒で、主要な短縮は V の準備にある。
- Spark 再計算の Attention 全体は 153.864 → 151.705 秒、Spark＋Cache は 148.268 → 145.993 秒。[経路](evidence/phase-4e/routes.csv) は全 1,200 block で 4D.4 と一致した。先頭 2 step が Dense、Cache 有効では step 2・4・6 が保存、3・5・7 が hit。後半の mapped V は約 4.4 ms/block のままで、既存の高速経路に退行は観測されなかった。
- [映像復号の内訳](evidence/phase-4e/decoder.csv) では各観測版で 1,440 回の V 変換が並列版に切り替わった。Dense の映像復号中の V 合計は 1.935 → 0.587 秒、Attention 合計は 12.896 → 11.598 秒。DiT の 400 block の集計には含めていない。

## 出力とメモリ

[通常版 25 本](evidence/phase-4e/media.json) は、各設定内で 4D.4 の MP4 原本と直接比較した。全 141 枚の RGB24（311,869,440 B）と 32 kHz stereo PCM float32（1,507,328 B）もそれぞれ同じ基準ハッシュで、差分は 0 B。観測版は通常版の MP4 と一致し、[各 step の映像と音声 latent](evidence/phase-4e/latents.csv) も 4D.4 原本と 3 本 × 8 step、各 11,672,320 B で差分なし。入力、ノイズ、sigmas と最終音声の倍率補正後も一致した。SHA-256 の先頭 12 桁を示す。

| 設定 | 通常 / 観測 | 映像 latent | 音声 latent 補正後 | MP4 |
|---|---:|---|---|---|
| Dense | 12 / 1 | 89c9d83bf4a3 | f75424f9c664 | bc26ec757260 |
| Spark 再計算 | 1 / 1 | 7b4cd882d15d | 56b5529f4b55 | f240343b4977 |
| Spark＋Cache | 12 / 1 | ff48af1fa6ff | 3949bc8fb26e | b44d8834ee3b |

通常プロセスの VRAM ピークは全試行で 4D.4 と同じ。Dense 27,494 MiB、Spark は Cache 有無とも 27,514 MiB。DiT scratch は 7,564,058,112 B、arena は Dense 728,952,588 B、Spark 740,078,092 B。Cache の pin は 338,690,048 B で、終了時の登録残りはない。全試行の swap、VRAM 残留、孤児プロセスは 0。[工程別の観測値](evidence/phase-4e/vram.csv) は観測版の約 20 ms 間隔の標本で、通常プロセスとは分けた。

## 数値互換性

[製品試験ドライバ](../../../scripts/volta/dense/product/benchmark.cpp) では 59 入力 × 3 policy × 3 Dense 指定で、旧 V と並列 V の eager 同士、Graph 同士、さらに各経路の eager と Graph 再生を比較した。**2,124 対で全差分列が 0**。4D.4 と共通するケースは status、補正 head 数、配置と scratch も前回の個票と照合した。

| 個票 | 比較対 | 確認した内容 |
|---|---:|---|
| [基本](evidence/phase-4e/focus.csv) | 108 | Q 再利用、補正の有無、2 batch、257 行の複数 tile |
| [端と異常入力](evidence/phase-4e/edges.csv) | 1,440 | 0 行、prefix のみ、GQA、causal、長さ、mask、重み、127～129、255～257、16,385 行、NaN と ±Inf、符号付きゼロ、最小 subnormal、半精度の中点と両隣、head 別の 32 と 2⁻¹⁰ 前後 |
| [実モデルの保存入力](evidence/phase-4e/real.csv) | 432 | 4C.2B の step 2/7、block 0/24/40/45/48/49、head 0/27/55、30,950 行。保存済み指数も照合 |
| [合成形状](evidence/phase-4e/shapes.csv) | 144 | 734 / 30,950 行、56 head、通常 / Q/K 補正 15 head 混在 |

FP16 V と Q/K、各指数、診断時の v_peak と Q/K 誤差情報、scale_summary の 2 語を含む全フラグ、admission と warnings、出力、自然対数 LSE をビット比較した。Graph の attended イベント直後に試験側でコピーを挿入し、受理された非空 399 対で FP32 出力 4,307,042,688 語と LSE 33,648,771 語を照合した。ここで fast head は V 復元前、semantic は既に内部で復元済み。復元後は受理例で内部出力を比較した。拒否例でも公開出力・LSE の NaN と status を比較し、未定義の中間値は評価しない。

保存入力では Strict の admission 80 と Diagnostic の warnings 80、混在合成ではそれぞれ 64 が残る。V に NaN・±Inf を入れた例は Normal で 44、Strict で 108、Diagnostic で 44 と警告 64。同じ値を mask した場合は全て 0。旧版との同値性を示す結果で、既知の精度未達を解消したものではない。

## 回帰と限界

- [短尺](evidence/phase-4e/short.json) は 320×192、22 frame。T2VA、Ref2VA、Spark の min_rows による短尺 Dense 選択、Ref2VA C API の各 MP4 が 4D.4 と一致した。Pipeline の request 試験も成功した。
- 同じ C API エンジンで 734 → 30,950 → 734 行を生成し、各 400 block・8 preview、エンコード前の RGB、PCM、映像 latent を 4D.4 と照合した。全尺 MP4 も一致。別の lifecycle 試験では非対応設定の拒否、キャンセル後の再試行、入力の変更、再設定失敗時のキャッシュ維持を確認した。Graph の capture / replay は Component と trajectory の対応済み経路で検査した。全尺 Ref2VA と Spark は eager で実行した。
- [回帰記録](evidence/phase-4e/tests.json) の SM70 構成で登録された CTest は CPU 13/13、GPU 12/12。skip なし。独立した FP64 参照、D/Dv 64・72・128、Graph の入力切替と失敗後の再生を含む。trajectory API で resident、streaming、Graph、cancel、replan、retry を確認し、空き VRAM は前後 32,923,451,392 B、残存 pin は 0 B。Spark は Dense から同じ領域で miss→hit、無効化、再計画、pin 不足を検査した。
- Compute Sanitizer は複数 tile を含む基本試験で memcheck・initcheck・synccheck が各 0 error、racecheck は 0 hazard・0 error・0 warning。Spark の quick も memcheck 0 error。全尺生成は Sanitizer の対象外。profile_mem の Spark 2 回で GPU 344 MiB、RSS 392.48 / 392.93 MiB、swap、VRAM 残留、warm write、孤児プロセスは 0。
- [SM70 spill](evidence/phase-4e/spills.json) は 277 entry、hot 0。新しい peak は 32、scale は通常 12 / 診断 14、pack は通常 38 / 診断 53 レジスタ。列挙した Dense の stack、local、STL、LDL は 0。既存の cold 許可 2 件は Vision と Video VAE。style_scan の tests 込み strict と perf_lint の strict は規則違反 0。
- 初回に基点のビルド途中で変更を展開し、異なるヘッダのオブジェクトが混在した。volta_text は invalid value kernel、volta_integration は異常終了。確定したソースで空の build からやり直し、両方の呼び出し元のオブジェクトが更新されたことと全件合格を確認した。生成にはクリーンビルド版を使用した。
- 境界試験の初回は旧 V 同士でも差が出た。試験の既定 stream で V を再転送する間に別の nonblocking stream で上書き前の値を読んだことを staging で確認した。ドライバの入力準備完了を待ち、指数の期待値も検査して全グループを再実行した。製品に同期を追加していない。

### 継続する未達と対象範囲

[4C.4](phase-4c.4-report.md) の Dense に対する最終 video / audio の相対 L2 は Spark 再計算 0.13974 / 0.08375、Cache 有効 0.21644 / 0.10887。今回も各設定の出力が同じなのでこの差は残る。相対 L2 ≤ 0.05、cos ≥ 0.998 の暫定目標は未達。[4C.3 の Spark 広域試験](phase-4c.3-report.md)、[8D の Refiner Strict、block 49、Video VAE Encoder](../ref2va/phase-3b.3-8d-report.md) の既知の未達も維持する。全ての外部参照や広域 Oracle を再測定したわけではない。4D の TFLOP/s 目標は今回の判定に使っていない。

4D.4 の照合済み 3 設定の 5 フレームと中央等倍切出しを再確認した。赤いマグの縁・取っ手、窓枠と卓上の位置は保たれ、湯気の形が変化する。今回の確認は静止画、全フレームと音声の復号データ、latent の一致まで。独立した実時間の視聴・聴感評価、別モデル・別 GPU 世代・別 seed の検証は行っていない。媒体と保存テンソルは公開しない。

Phase 4E はレビュー待ち。4F には着手せず、main の変更、tag 作成、release は行わない。
