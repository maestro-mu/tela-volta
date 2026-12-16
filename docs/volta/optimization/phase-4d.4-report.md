# Phase 4D.4　SM70 Dense Attention の製品統合と全尺評価

2026年12月16日 JST　[実装計画](implementation-plan.md) ・ [個票と検算](evidence/phase-4d.4/README.md) ・ [回帰試験](../../../scripts/volta/dense/product/) ・ [4C.4 の同条件比較](phase-4c.4-report.md)

## 判断

**H3 DiT の 30,950 行に限り Demand-K を採用候補とする。** 通常生成の Dense は今回の Legacy 平均 453.891 秒から 444.414 秒へ **9.477 秒短縮（2.09%）**。Spark と Reblock Cache を有効にした場合は 349.171 秒から 346.845 秒へ **2.326 秒短縮（0.67%）**。プロセスピークと scratch は増えなかった。短尺と他の形状は Legacy のまま。Dense が製品の既定であり、Spark の選択と再利用設定は変更していない。

V の先読みを外すだけの Demand でも Dense は 7.543 秒短くなる。K 直接格納の上積みは 1.934 秒（Demand 比 0.43%）。測定順を変えた 3 組で 1.635～2.178 秒、全尺の単体計測でも通常・補正混在とも 12 組全てで Demand より速い。追加の責務は変換先、QK の iterator、補正・診断用の読出しで K の添字を合わせること。バッファやモデルの寿命管理を増やさず、配置の選択を 1 か所に固定できたため、この形状では小さい追加利得を取る。Spark で K 単独の上積みは分離していない。

## 条件と実装

基点は `maestro-mu/tela-volta` の `feature/volta-optimization`、`c11ffa0a55dcba49200f0517746bb6de8bb0a0b3`。製品コードは `b516704`、native 回帰試験を含む照合元は `cdc1190`。[識別子](evidence/phase-4d.4/identity.json) に実行ファイル、入力、依存のハッシュを記録した。sweet の Tesla V100 PCIe 32 GiB、CUDA 12.9.86、GCC 14.3、SM70 のみ、Release。専用 worktree、ディスク上の非公開作業領域、ccache、最大 4 並列を使用した。GPU 処理と終了後検査は既存の lock 下で行った。sudo は使用していない。

[4C.4](phase-4c.4-report.md) と同じ Eros-Max v1.0 orthfix INT8、Qwen3-VL INT8、Video VAE FP16、Audio VAE FP32、[赤いマグの prompt](../ref2va/evidence/phase-3b.3-3/prompt.txt) と 320×192 の参照画像、640×1152、141 frame、24 fps、seed 703033、LCM 8 step、CFG 1、shift 12/3、[明示 9 knots](evidence/phase-4a/identity.json)、音声生成あり。CUDA Graph、LoRA、encode cache、他の reuse は off。映像 30,240、参照 60、文章 180、音声 470 行。Spark は warmup 0.2、topk 0.2、min rows 12,288、tau 1。

| 方式 | V を読む時点 | FP16 K | FP16 Q と V |
|---|---|---|---|
| Legacy | 従来の先読み | 行優先 | 行優先 |
| Demand | PV 時に既存 iterator で読む | 行優先 | 行優先 |
| Demand-K | Demand と同じ | head 優先に直接格納 | 行優先 |

- [VoltaDense.cmake](../../../native/cmake/VoltaDense.cmake) は固定 1Cat の clean-tree、revision、fmha.h の LF 正規化 SHA-256 を照合する。元ヘッダと通知を残し、ビルド先にだけ Demand 用の型を作る。K128、query 優先 CTA、共有メモリの設計は維持。CUTLASS、1Cat、ライセンス、install に変更なし。
- [H3 Block](../../../native/src/models/h3/dense.cpp) は RoPE あり、モデル標準 56 head、30,950 行で計画時に方式を選択する。内部切戻しはプロセス起動時に `TELA_VOLTA_DENSE_KERNEL=legacy`、`demand` または `demand-k` を指定する。未指定は対象形状だけ Demand-K。対象形状で未知値を渡すと拒否する。既存の Component の途中で変更しない。C ABI と CLI 引数は維持した。
- [plan](../../../native/src/kernels/attn/compat/component.cpp) は従来の fast 条件を確定し、対象外は Legacy に固定する。型付きの指定は不変の Binding 内の Request から Execution に渡る。入力変換前に決まり、Graph はこの Component と同じ Block が所有する。再生時は環境変数や直前の workspace 内容を参照しない。
- [prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) は K の FP16 書込みのみを `[batch,head,key,128]` に変える。元の行順の FP16 K は別に残さない。指数、誤差、active、補正フラグは論理順を保つ。[leaf.cu](../../../native/src/kernels/attn/compat/leaf.cu) の full と mixed_full は同じ選択で動く。semantic は補正 head と診断時の通常 head の両方について、K の先頭と stride だけを変え、V は行優先で読む。
- Spark は既存の独立した Execution を使い、mapped 変換は従来の行優先。共有領域には毎回その呼出し用の operand を書く。Cache が持つのは置換であり Dense の K は含まない。[spark.cpp](../../../native/tests/volta/spark.cpp) で実際に Demand-K の warm-up を同じ scratch で実行してから miss、hit を確認した。直前 step、block、次元、再計画、無効化、転送中の破棄・retry、pin 不足を検査。31,744 行までの計画と上限超過拒否、eager 制約を維持した。上限での動画生成は行っていない。

## 切替条件の測定

[製品 Component の CUDA Event 個票](evidence/phase-4d.4/timing.csv)。56 head、1 batch、Normal、非 causal。通常と Q/K 補正 15 head 混在を対にし、表は前後処理込みの中央値、単位 ms。734～24,576 行は 6 周、30,950 行は 12 周。内部の試験用 Request で比較した。CLI に短尺強制の設定は設けていない。

| 行数 | 通常 Legacy | Demand | Demand-K | 混在 Legacy | Demand | Demand-K |
|---:|---:|---:|---:|---:|---:|---:|
| 734 | 1.478 | 1.488 | 1.493 | 2.122 | 2.137 | 2.130 |
| 4,096 | 14.567 | 14.744 | 14.676 | 22.349 | 22.541 | 22.222 |
| 12,288 | 98.471 | 100.636 | 98.909 | 165.383 | 164.780 | 162.266 |
| 24,576 | 370.693 | 366.240 | 362.573 | 627.335 | 623.116 | 610.572 |
| 30,950 | 580.923 | 571.876 | 566.456 | 980.299 | 970.187 | 956.304 |

通常 head で 12,288 行までは Legacy が優位。24,576 行では両候補が速いが、逆転点と他の機能併用での再現は未確定。既定の適用を全尺生成まで検証した 30,950 行に絞った。30,950 行の本体中央値は通常 537.670 / 528.334 / 522.782 ms、混在 935.484 / 925.526 / 911.082 ms。4D.3 の独立値は通常 540.193 / 526.431 / 521.161 ms、前後込み 583.614 / 569.780 / 565.005 ms だった。以下の生成結果は今回の CLI で別途実測した。

## 通常の全尺生成

[全 17 本の個票](evidence/phase-4d.4/normal.json)。毎回新規の通常プロセス。親プロセスの単調時計は初期化、復号、FFmpeg、終了を含む。秒単位で、Δ は同じ Spark 設定の 4C.4 平均からの変化（丸め前の個票で計算）。4C.4 の Dense は 452.705、再計算 353.300、Cache 有効 347.863 秒。SD は標本標準偏差。

| 生成方式 | Kernel | wall 個票 | 平均 | 中央値 | SD | denoise 平均 | Δ 対 4C.4 |
|---|---|---|---:|---:|---:|---:|---:|
| Dense | Legacy | 453.295 / 454.141 / 454.236 | 453.891 | 454.141 | 0.518 | 413.702 | +1.186 |
| Dense | Demand | 446.117 / 446.604 / 446.323 | 446.348 | 446.323 | 0.244 | 406.145 | −6.357 |
| Dense | Demand-K | 444.128 / 444.426 / 444.688 | 444.414 | 444.426 | 0.280 | 404.263 | −8.291 |
| Spark 再計算 | Legacy | 354.943 | 354.943 | 354.943 | — | 314.506 | +1.643 |
| Spark 再計算 | Demand-K | 352.439 | 352.439 | 352.439 | — | 312.061 | −0.861 |
| Spark＋Cache | Legacy | 348.804 / 349.422 / 349.286 | 349.171 | 349.286 | 0.325 | 309.064 | +1.308 |
| Spark＋Cache | Demand-K | 346.981 / 346.787 / 346.768 | 346.845 | 346.787 | 0.118 | 306.659 | −1.017 |

Legacy 自体が前日より約 1.2～1.6 秒長い。日をまたぐ数秒の差だけを退行と判定せず、同日・同設定の反復を優先した。Dense の denoise 差は 9.439 秒。Cache 有効では 2.405 秒で、Dense が担当するのは先頭 2 step の 100 block に限られる。Cache 無効は同日の差が 2.504 秒で、各 1 回の回帰確認に限る。各 3 回も単一マシン、単一入力、同日の観測であり、統計的有意性や別入力での改善幅は主張しない。

## 実生成の内訳

[観測版 7 本](evidence/phase-4d.4/details.json) には 4C.4 の観測器と nvprof を使用した。[2,800 block の個票](evidence/phase-4d.4/blocks.csv) は CUDA Event で区間を定め、各 kernel の実行時間を合算した。表の準備は可視性、RMS・RoPE を含む変換、Q/K と V の量子化。後処理は検査と復元。Dense 本体は full、mixed_full、semantic の合計。Spark は分割、mapping、routing、summary、選択計算と適用の合計。転送の重なりがあるため、各列は同期や待機を含むプロセス時間とは別に扱う。

| 構成 | 区間 | block 数 | 準備 ms | 本体 ms | 後処理 ms | 合計 ms/block | 区間計 秒 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense Legacy | Dense | 400 | 46.672 | 580.297 | 10.915 | 637.883 | 255.153 |
| Dense Demand | Dense | 400 | 46.660 | 561.921 | 10.341 | 618.921 | 247.568 |
| Dense Demand-K | Dense | 400 | 47.454 | 556.542 | 10.327 | 614.322 | 245.729 |
| Spark Legacy | Dense | 100 | 46.692 | 577.765 | 10.909 | 635.366 | 63.537 |
| Spark Demand-K | Dense | 100 | 47.448 | 555.412 | 10.362 | 613.222 | 61.322 |
| Spark Legacy | 再計算 | 300 | 24.529 | 279.217 | 4.566 | 308.311 | 92.493 |
| Spark Demand-K | 再計算 | 300 | 24.533 | 279.373 | 4.566 | 308.472 | 92.542 |
| Cache Legacy | Dense | 100 | 46.688 | 577.463 | 10.934 | 635.085 | 63.508 |
| Cache Demand-K | Dense | 100 | 47.543 | 556.184 | 10.382 | 614.109 | 61.411 |
| Cache Legacy | 再計算 | 150 | 24.550 | 279.376 | 4.569 | 308.495 | 46.274 |
| Cache Demand-K | 再計算 | 150 | 24.533 | 279.177 | 4.567 | 308.277 | 46.242 |
| Cache Legacy | 再利用 | 150 | 24.754 | 241.629 | 4.572 | 270.955 | 40.643 |
| Cache Demand-K | 再利用 | 150 | 24.764 | 241.437 | 4.571 | 270.772 | 40.616 |

Dense 400 block で Legacy から Demand-K にすると合計 **9.424 秒短縮**。Demand からの上積みは 1.839 秒。Q/K 量子化は平均 6.434 → 7.305 ms と増えるが、本体の 5.379 ms 短縮が上回る。Cache 有効では Dense 部分が 2.098 秒短縮し、後半の Spark 部分は 86.917 → 86.857 秒。Cache 無効時の後半は約 0.048 秒増加した。Spark 側の速度変化を採用理由に含めていない。

[step ごとの時間](evidence/phase-4d.4/steps.csv) は下表のとおり。単位は秒。観測版は step 更新、検査、追加読出しを含み、通常の平均には含めない。

| 構成 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Legacy | 51.700 | 51.898 | 51.934 | 51.804 | 51.836 | 51.796 | 51.754 | 51.817 |
| Dense Demand | 50.723 | 50.844 | 50.909 | 50.859 | 50.865 | 50.868 | 50.826 | 50.856 |
| Dense Demand-K | 50.516 | 50.660 | 50.656 | 50.631 | 50.676 | 50.616 | 50.598 | 50.610 |
| Spark Legacy | 51.552 | 51.792 | 35.271 | 35.257 | 35.275 | 35.276 | 35.285 | 35.314 |
| Spark Demand-K | 50.489 | 50.598 | 35.266 | 35.272 | 35.280 | 35.296 | 35.304 | 35.331 |
| Cache Legacy | 51.597 | 51.738 | 35.300 | 33.419 | 35.295 | 33.445 | 35.316 | 33.467 |
| Cache Demand-K | 50.501 | 50.657 | 35.267 | 33.386 | 35.286 | 33.423 | 35.301 | 33.473 |

[経路・補正の記録](evidence/phase-4d.4/routes.csv) は同じ Spark 設定の 4C.4 と全行で一致した。各 400 block のうち Q/K 指数補正ありは 24、V 補正ありは 393。step 0、1 の Dense から step 2 で Spark に切り替わる。Cache 有効時の保存は 2、4、6、再利用は 3、5、7。Demand-K の観測では置換 1 件 6,773,760 B の D2H が平均 0.707 ms、H2D が 0.520 ms。選択 ID は安定ソートの参照と一致した。各 trace で先頭 100 または全 400 block の full の型引数を照合し、意図した K 配置の特殊化が呼ばれたことも確認した。

## VRAM とホストメモリ

通常生成の全 17 本で、プロセスのピークは同じ設定の 4C.4 と一致した。GPU 全体は 4C.4 より 24 MiB 大きい。起動前の常駐分が 1,013.8 → 1,037.8 MiB と同じだけ増えており、起動時との差は変わらない。全試行で swap、VRAM 残留、孤児プロセスは 0。

| 構成 | 通常プロセス MiB | GPU 全体 MiB | DiT arena B | DiT scratch B | DiT 中の製品 pin B |
|---|---:|---:|---:|---:|---:|
| Dense | 27,494 | 28,531.8 | 728,952,588 | 7,564,058,112 | 0 |
| Spark 再計算 | 27,514 | 28,551.8 | 740,078,092 | 7,564,058,112 | 0 |
| Spark＋Cache | 27,514 | 28,551.8 | 740,078,092 | 7,564,058,112 | 338,690,048 |

全尺の単体試験での Component の要求は Normal、Q 再利用ありで各 4,007,531,264 B。製品の DiT 全体の要求との差は他の共有作業領域を含むため。追加 scratch は両方で 0 B。製品の cudaHostRegister の最大は全設定で DiT より前の 427,843,584 B、終了時 0 B。Cache の要求 338,688,000 B はページ単位に丸められる。観測器の別枠の cudaMallocHost は Dense 93,560,960 B、Spark 544,472,960 B。OS と CUDA 内部を含む総 pin は未測定。

[工程別 NVML](evidence/phase-4d.4/vram.csv) は約 20 ms 間隔の観測版。各欄はプロセス / GPU 全体の最大 MiB。3 方式の Dense、2 方式ずつの Spark で、各構成内のピークは同じ。切替時の解放・ロードは CSV の別区間に残した。短い区間のピークを取り逃す可能性がある。観測時のプロセス最大は通常生成より Dense で 24 MiB、Spark で 26 MiB 高い。

| 工程 | Dense | Spark 再計算 | Spark＋Cache |
|---|---:|---:|---:|
| 文章・画像 | 24,208 / 25,245.75 | 24,208 / 25,245.75 | 24,208 / 25,245.75 |
| 参照 VAE | 538 / 1,575.75 | 538 / 1,575.75 | 538 / 1,575.75 |
| pack・load・Refiner | 27,518 / 28,555.75 | 27,538 / 28,577.75 | 27,538 / 28,577.75 |
| denoise | 27,518 / 28,555.75 | 27,540 / 28,579.75 | 27,540 / 28,579.75 |
| 映像復号 | 6,124 / 7,161.75 | 6,126 / 7,163.75 | 6,126 / 7,165.75 |
| 音声復号 | 704 / 1,741.75 | 706 / 1,743.75 | 706 / 1,745.75 |

## 数値と回帰

[製品試験ドライバ](../../../scripts/volta/dense/product/benchmark.cpp) は通常の静的ライブラリを使う。4D.3 の 48 入力 × 3 policy に対し、Legacy と各候補を eager 同士・Graph 同士で比較した 4 対、各方式の eager と同じ Graph の 2 回目を比較した 3 対を集計した。**1,008 対で全ての差分列が 0**。件数は 4D.3 と同じだが、今回は配置案 7 種の比較から、製品の 3 方式と実行形態の比較に変えた。

| 試験 | 比較数 | 確認範囲 |
|---|---:|---|
| [通常・補正](evidence/phase-4d.4/focus.csv) | 42 | 65 行、fast と scaled、Q staging の再利用 |
| [境界](evidence/phase-4d.4/edges.csv) | 630 | 0/1、63～65、127～129、複数 batch、GQA、prefix、causal、重み、全 mask、不正重み、NaN/Inf、相殺、丸め、微小値 |
| [合成形状](evidence/phase-4d.4/shapes.csv) | 84 | 734 / 30,950 行 × 通常 / 補正混在、56 head |
| [実モデル保存入力](evidence/phase-4d.4/real.csv) | 252 | 4C.2B の step 2/7 × block 0/24/40/45/48/49、各 head 0/27/55 を一組にした 30,950 行、保存指数を照合 |

FP16 Q/K/V の論理値、Q/K/V 指数・補正フラグ、診断用の誤差情報、FP32 出力、自然対数 LSE、admission と warnings をビット比較した。V の倍率復元直前の値は試験側だけで Graph の既存イベントにコピーを接続し、受理された非空の 220 対、2,863,943,936 個の FP32 語を比較した。復元後は全受理例で比較した。拒否例は未定義の作業領域を判定から外し、公開値と status を検査した。fast 条件外の試験は既存経路への切戻しを含む。

保存入力の Strict は admission 80、Diagnostic は warnings 80、Normal は両方 0 のまま。混在合成では同様に 64、64、0。拒否・警告は既知の動作で、精度合格に読み替えない。全尺の通常生成は Normal。厳格な判定を無効にする変更はない。

### 回帰と計測の範囲

- [テスト記録](evidence/phase-4d.4/tests.json) の CPU CTest は 13/13。初回の volta_vision_tokens は Windows で展開した fixture の改行差で不一致。専用作業領域のマグ prompt と tokenizer を固定済み LF ハッシュに戻して再実行した。全尺生成は当初から保存済みの 4A 資産と同一の入力を使用した。
- V100 で volta_component、volta_spark、volta_trajectory、volta_integration、volta_ref2va の 5/5 が成功。3 方式で各 8 回の補正 head 切替、出力・LSE と独立した参照計算を照合した。C++ の trajectory API では 50 block × 2 step で resident、streaming、Graph、cancel、replan、retry を検査した。空き VRAM は前後とも 32,923,451,392 B、残存 pin は 0 B。
- [短尺の照合](evidence/phase-4d.4/short.json) は 320×192、22 frame。T2VA、Ref2VA、Spark 有効時の短尺 Dense、Ref2VA C API をそれぞれ既存の 8D と MP4 で照合した。Pipeline の request 試験も成功。Graph の検証は対応済みの Component と trajectory。全尺 Ref2VA と Spark は eager のみ。
- 既定設定の Ref2VA C API では、同じ engine で 734 → 30,950 → 734 行を生成した。各 400 block、8 preview。エンコード前の RGB24、PCM、映像 latent の SHA-256 は [3B.3-7](../ref2va/evidence/phase-3b.3-7/switch.log) の対応する各出力と一致した。全尺 MP4 も 4C.4 の Dense と一致した。この試験では encode cache を有効にし、通常生成の集計から除いた。別の lifecycle 試験では Spark と Graph の非対応設定の拒否、キャンセル後の再試行、入力変更、再設定失敗後のキャッシュ維持も確認した。
- Compute Sanitizer は focus の memcheck・initcheck・synccheck で各 0 error、racecheck は hazard・error・warning とも 0。Spark の quick は memcheck 0 error。全尺生成は Sanitizer の対象外。Spark 試験で profile_mem を 2 回実行し、GPU は各 344 MiB、RSS は 392.77 / 392.26 MiB。swap、warm write、VRAM 残留、孤児プロセスは 0。
- style_scan の tests 込み strict と perf_lint の strict はいずれも規則違反 0。style の重複候補は既存の構造重複 2 組を含む。
- [SM70 spill](evidence/phase-4d.4/spills.json) は 17 オブジェクト、272 entry、hot 0。full は 3 方式とも 255 レジスタ、mixed_full は Legacy / Demand / Demand-K の順に 255 / 255 / 254。Attention の列挙対象は stack、local、STL、LDL が全て 0。cold の既存許可 2 件は Vision と Video VAE の build_rope。

### 全尺の出力照合

[通常版の MP4・RGB24・PCM](evidence/phase-4d.4/media.json) と [観測版の最終 latent](evidence/phase-4d.4/details.json) の比較先は、各方式の 4C.4、seed 703033 の保存物。下表は識別用の SHA-256 先頭 12 桁。観測版では初期ノイズ、各 step のノイズ、条件入力、sigmas が同じことを確認し、最終 video と audio の補正前および 4 で割った後を FP32 のバイト列で照合した。

| 設定 | 通常 / 観測 本数 | video latent | audio latent 補正後 | MP4 | 各比較の差分バイト |
|---|---:|---|---|---|---:|
| Dense | 9 / 3 | 89c9d83bf4a3 | f75424f9c664 | bc26ec757260 | 0 |
| Spark 再計算 | 2 / 2 | 7b4cd882d15d | 56b5529f4b55 | f240343b4977 | 0 |
| Spark＋Cache | 6 / 2 | ff48af1fa6ff | 3949bc8fb26e | b44d8834ee3b | 0 |

全 17 本で MP4 と、各 141 枚の RGB24 311,869,440 B、32 kHz stereo の PCM float32 1,507,328 B が一致した。AAC の末尾 416 sample/channel を含めて比較した。観測版 7 本もそれぞれ通常版と MP4 が一致した。通常プロセス内でテンソルの書出しは行っていない。FFmpeg と GPU を固定した試験であり、他の環境でコンテナのバイト一致は保証しない。

今回と同一の 4C.4 の 3 本について、0/35/70/105/140 frame と中央等倍の切出しを再確認した。赤いマグの縁と取っ手、窓枠と卓上の位置が保たれ、湯気の形が変化する。4C.4 での依頼者の視聴承認はこの入力に対するもの。今回の映像・音声の確認は静止画と復号データの照合までで、独立した実時間の視聴・聴感評価はしていない。媒体・raw tensor は非公開とした。

### 継続する未達

- [4C.4](phase-4c.4-report.md) の Dense に対する最終 video / audio 相対 L2 は Spark 再計算 0.13974 / 0.08375、Cache 有効 0.21644 / 0.10887。各設定の出力を維持したため、この差も残る。暫定の相対 L2 ≤ 0.05 と cos ≥ 0.998 に届かない。今回は同じ設定内での同値性を判定した。
- [4C.3](phase-4c.3-report.md) の Spark 広域試験の未達、[8D](../ref2va/phase-3b.3-8d-report.md) の Refiner Strict、block 49 の raw / row / LSE、Video VAE Encoder の外部参照との差は維持管理する。全ての広域 Oracle や外部参照を再実行したものではない。精度契約と閾値は変更していない。
- 主 seed 1 件の固定場面で、別の動画内容、長さ、同じ行数を作る別の組合せの生成性能は未確認。複数 GPU 世代、Windows の GPU 実行、別モデルでの結果は含まない。

## Phase 4D の総括と申し送り

1. [4D.1](phase-4d.1-report.md) の 8 通りの比較では query 優先の CTA 配置を維持した。
2. [4D.2](phase-4d.2-report.md) で V 先読みのレジスタ生存を短くする K128 demand を選んだ。K64 は速度と相殺の未達で棄却。共有メモリ領域の共用も採用していない。
3. [4D.3](phase-4d.3-report.md) では変換時に K だけを head 優先に書く方法を選んだ。V も変更する方法には一貫した追加利得がなく、独立コピーは時間と容量を要した。
4. 4D.4 で 3 方式を製品の既存計画に統合し、全尺の同値性と速度、追加 VRAM 0 を確認した。30,950 行で Demand-K を既定候補とし、保守上の懸念があれば Demand、全切戻しは Legacy を選べる。固定ヘッダに対するビルド時の特殊化は、依存更新時に元の実装とハッシュの再確認を要する。

4D の参考目標 55 / 65 TFLOP/s は未達。1 block あたり 27.46498048 TFLOP の計算で、Demand-K の通常 head の合成試験は 52.54 TFLOP/s、混在を含む実生成の Dense 本体平均は 49.35 TFLOP/s。補正 head、変換時間、GPU の動作条件を含むため、独立試験だけから生成全体の短縮を推定しない。

[4E の既存案](v-quantization-design.md) には、Demand-K の Dense で V の量子化が平均 21.945 ms/block、400 回計 8.778 秒を占めることを引き継ぐ。この時間は削減保証値ではない。Spark の mapped 経路では同じ分類が約 4.4 ms/block で、別に評価する必要がある。将来の比較では今回の 3 選択、補正前後の出力と指数、非有限・端・複数 batch、Graph、pin、scratch、同設定の全尺出力を保存基準にする。

Phase 4D の作業はここで止める。4E 以降の開発、main への merge、tag 変更、release は実施せず、ChatGPT による技術レビューと依頼者の承認を待つ。
