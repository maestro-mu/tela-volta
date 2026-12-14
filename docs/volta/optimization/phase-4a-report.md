# Tela Volta v0.1.0 の Ref2VA 性能分析

2026年12月14日 • Phase 4A • [再現手順と証拠](evidence/phase-4a/README.md)

**最初に調べる価値が高いのは Dense Attention 本体と V の変換である。** 通常 CLI の平均453.338秒のうち denoising が413.579秒（91.23%）を占める。別途取得した全尺トレースでは、Attention 本体が denoising の56.08%、GEMM 本体が28.15%だった。V の FP16 変換だけで8.800秒かかる。GPU の活動が見えない時間をすべて集めても loop 内では0.155秒だった。

したがって、通常出力を維持する候補では演算量とデータ移動の大きい箇所を優先したい。近似を許容する場合は Spark-H3 の評価対象が大きい。W4A16 は容量削減と速度改善を分けて評価する必要がある。今回の成果物は観測用コードと測定・分析資料に限定した。高速化や精度方針の変更は行っていない。

## 測定条件と比較対象

GitHub の `maestro-mu/tela-volta` にある `v0.1.0` のコミット `3a664079bd522853fb722d61335f62cb15504358` を使った。作業ホストの同名ローカルタグは `c1554b0` を指すため、GitHub の annotated tag を解決して指定 SHA と照合した。タグ、main、製品のソースとビルド定義には変更を加えていない。

| 項目 | 条件 |
|---|---|
| 実機 | sweet、Tesla V100 PCIe 32 GiB、SM70 のみ、driver 580.196.07、CUDA 12.9.86、GCC 14.3、Release |
| 生成 | Native Ref2VA、640×1152、141フレーム、24 fps、音声生成、seed 703033、[固定 prompt](../ref2va/evidence/phase-3b.3-3/prompt.txt)、赤いマグの静止画1枚を320×192で参照 |
| 計算 | LCM 8 step、CFG 1、shift 12/3、[明示 knots](../ref2va/evidence/phase-3b.3-7/env.sh)、Dense、Graph / Spark / reuse / encode cache はすべて OFF、LoRA なし |
| モデル | Eros-Max v1.0 orthfix INT8、Qwen3-VL INT8、Video VAE FP16、Audio VAE FP32。モデル、参照、prompt、tokenizer、実行ファイルと依存 revision は [識別情報](evidence/phase-4a/identity.json) に記載 |
| 比較 | [8D の通常 CLI](../ref2va/phase-3b.3-8d-report.md) の2回、452.369 / 453.647秒、平均453.008秒。旧記録を今回の反復に含めない |

通常版では毎回新規プロセスで同じ `tela render --ref` を実行した。全モデルのハッシュ確認、短尺通常版1回と短尺 nvprof 1回の後に全尺を連続3回測った。OS ページキャッシュは破棄していない。各回とも prompt、sheet、guide、sound のキャッシュは miss。既存の lock を保持し、起動前と解放前にアイドルを確認した。常駐中の2クライアントを維持し、電力上限250 W、クロック、ドライバ、システム設定を変更していない。

## 計測手段と過去の記録

- [Phase 3B.3-3](../ref2va/evidence/phase-3b.3-3/README.md) は保存 Request での DiT と復号を別プロセスで測った。[旧集計](../ref2va/evidence/phase-3b.3-3/performance.py) の attention には status、出力射影には gate、MLP には norm、変換、残差も含む。今回の個別 kernel 時間と区別した。
- [8C 後半](../ref2va/evidence/phase-3b.3-8c-back/observe.py) と [8D](../ref2va/evidence/phase-3b.3-8d/README.md) は通常版に `profile_mem.py`、観測用には GNU ld の再リンクを使った。今回も同じ境界を使い、通常時はプロセス外から NVML を読み、観測時だけ [3関数を記録](evidence/phase-4a/observe.cpp) した。CUDA 呼出しや同期は追加していない。
- [Pipeline](../../../native/src/models/h3/pipeline.cpp) は通常版でも stage 時間を出す。[Volta の DiT](../../../native/src/models/h3/dit_render_fp32.cpp) は host の単調時計と CUDA Event を併用する。C ABI の `tela_outputs.step_ms` を通常 CLI は出力しない。通常3回の step 個別値は欠測。以下の step と block は全尺トレース1回の同時記録で、通常版 denoise の8等分は用いない。
- [CMake](../../../native/CMakeLists.txt) では `tela-bench` と `test_kernels_roofline` は SM70 の対象外。[profile_nsys.sh](../../../scripts/profile_nsys.sh) は nsys が必要。NVTX3 は存在するが、短尺の marker は encode の開始・終了のみで、DiT の block 分類には足りない。sweet の PATH、`/usr`、`/opt` で nsys / ncu を確認できず、両ツールは未実施。代わりに既設 nvprof 12.9.79 の同時実行トレースと CUPTI 記録を使った。

## 通常 CLI の全尺3回

単位は秒。表の「うち」は直上の処理に含まれる。DiT upload は load の内数。その他は wall から encode、pack、sample、decode を差し引いた値で、CLI の起動、媒体出力、終了処理、親のポーリングなどを含む。音声欄は製品ログどおり decode から Video を引いた残りである。

| 項目 | 1 | 2 | 3 | 平均 | 中央値 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Process wall | 452.724 | 453.504 | 453.785 | **453.338** | 453.504 | 452.724 | 453.785 |
| Encode | 2.874 | 2.849 | 2.851 | 2.858 | 2.851 | 2.849 | 2.874 |
| Pack | 0.334 | 0.330 | 0.331 | 0.332 | 0.331 | 0.330 | 0.334 |
| Sample | 415.468 | 416.148 | 416.504 | 416.040 | 416.148 | 415.468 | 416.504 |
| うち DiT load | 2.335 | 2.355 | 2.476 | 2.388 | 2.355 | 2.335 | 2.476 |
| うち denoise | 413.061 | 413.721 | 413.956 | **413.579** | 413.721 | 413.061 | 413.956 |
| Decode | 32.409 | 32.372 | 32.424 | 32.402 | 32.409 | 32.372 | 32.424 |
| うち Video | 31.621 | 31.640 | 31.637 | 31.632 | 31.637 | 31.621 | 31.640 |
| うち Audio 等 | 0.788 | 0.733 | 0.788 | 0.770 | 0.788 | 0.733 | 0.788 |
| その他 | 1.640 | 1.804 | 1.675 | 1.706 | 1.675 | 1.640 | 1.804 |

通常版の NFE は LCM の各区間1回で各8。観測版で `TrajectoryStats.forwards` も照合した。前回平均比 **+0.3296秒（+0.073%）** は3回の幅1.0606秒より小さい。約2秒という依頼上の目安にも収まった。3回から長期のばらつきや性能向上を結論付けていない。

| 資源 | 1 | 2 | 3 | 平均 |
|---|---:|---:|---:|---:|
| プロセス最大 VRAM（MiB） | 27,494 | 27,494 | 27,494 | 27,494 |
| GPU 全体最大（MiB） | 28,425.8 | 28,425.8 | 28,425.8 | 28,425.8 |
| ホスト最大 RSS（MiB） | 19,921.16 | 19,922.37 | 19,921.93 | 19,921.82 |
| 平均温度（°C） | 74.86 | 76.07 | 76.23 | 75.72 |
| 平均 SM クロック（MHz） | 1,241.21 | 1,241.43 | 1,237.83 | 1,240.16 |
| メモリクロック（MHz） | 877 | 877 | 877 | 877 |
| 平均電力（W） | 230.41 | 232.37 | 235.19 | 232.66 |
| 平均 GPU 利用率（%） | 99.27 | 99.23 | 99.21 | 99.24 |

[通常実行の個票](evidence/phase-4a/baseline.json)・[NVML 2,656点](evidence/phase-4a/telemetry.csv)・[個別／横断統計](evidence/phase-4a/analysis.json)に中央値と極値、prompt、sheet、upload、I/O を記録した。各 run の平均に等しい重みを付けた。最高78°C、SM は1,140〜1,380 MHz。電力サンプル最大305.441 W は設定上限250 W と別の瞬時読取りで、持続値や throttling の判定には用いない。GPU 利用率は活動時間の指標で、SM の稼働率や Tensor Core の達成率を表さない。全回で swap、major fault、終了後の VRAM 増分、孤児プロセスは0。

計測中に sweet の実行用シェルに後続コマンドを追加したため、3回の CLI 終了、全 MP4 の比較、親プロセスの [exit 0 と lock 解放前の確認](evidence/phase-4a/baseline.log) の後に外側の Bash が旧読込位置から末尾を再解釈し、引用符の EOF エラーを出した。後続の自動開始は中止された。各回の終了コード、個票、ファイルを再点検し、最終版を `bash -n` で検査して後続処理を別に実行した。計測中の CLI と Python の内容に変更はない。

## 行構成と実装

全尺の1回のモデル評価では、文章180、参照画像60、生成音声470、生成映像30,240の計 **30,950行** を同じ Dense Attention に通す。[Native Request の segments](../ref2va/evidence/phase-3b.3-7/request.json) では参照は論理行 [180, 240)。[regroup](../../../native/src/models/h3/layout.cpp) 後のメモリ順は文章、音声、映像、参照で、参照は [30,890, 30,950)。生成映像は 42 × 36 × 20 行。生成フレーム数141をそのまま系列長に掛けていない。

- [Block](../../../native/src/models/h3/dense.cpp) の隠れ状態は FP32 [30,950, 5,376]。QKV 射影は [30,950, 21,504]。Q、K、V は各 [1, 30,950, 56, 128]、要素単位の行 stride は21,504、head stride は128、先頭 offset は0、7,168、14,336。Q、K に RMS と RoPE を適用後、[operand 変換](../../../native/src/kernels/attn/compat/prepare.cu)で Q/K は行・head ごと、V は head ごとに範囲を調べる。Refiner は文章180行だけで2 block。
- [Attention 本体](../../../native/src/kernels/attn/compat/kernel.cuh) は固定 1Cat H3FMHA と CUTLASS、SM70、Q タイル64、K タイル128、FP16 入力、FP32 累積・出力。[dispatch](../../../native/src/kernels/attn/compat/leaf.cu) は `full`、`mixed_full`、`semantic<false>` を順に起動する。Q/K のスケール補正が必要な場合、通常の full は早期 return し、残り2本が head を分担する。計3本で QKᵀ と PV は1組。以下ではその3本の経過時間を合計し、演算数は1回だけ数えた。
- [Linear](../../../native/src/nn/f32/linear.cpp) の W8A16 は格納時の INT8 コードを [decode](../../../native/src/kernels/linear/compat/a16.cu) で FP16 に展開する。行変換 `pack` は peak、指数、回転、有限検査を含む。[cuBLASLt](../../../native/src/kernels/linear/blas.cpp) が FP16 同士を掛けて FP32 へ累積し、別の `finish` が FP32 積を読み戻して指数と重みスケール、bias、非有限検査を適用する。重み展開と GEMM は融合されていない。範囲補正は複数 kernel に含まれ、単独時間は切り出せない。
- [MLP](../../../native/src/nn/f32/mlp.cpp) は4,096行ごとに FC1、SwiGLU、FC2 を呼ぶ。全尺は4,096行×7と末尾2,278行。QKV と出力射影の重み展開は各 block 1回ずつ、FC1 と FC2 は各8回ずつ、合計18回。全尺の400 block で7,200回展開し、12,800回 GEMM を起動する。全50 block の重みは常駐し、各展開に PCIe 転送は伴わない。
- Refiner 入口の condition は BF16 格納から W16A16 へ変換する。Refiner 内部の2 block は W8A16。[入出力投影](../../../native/src/models/h3/kernels/dit_embed.cu) の BF16 重みを展開して行う float 演算や [AdaLN 投影](../../../native/src/kernels/norm/norm.cu) の8項の double FMA は、W16A16 の cuBLASLt GEMM には含めない。

## 全尺の時間内訳

[全尺プロファイル](evidence/phase-4a/full.log) は観測版と nvprof を併用した1回。プロファイラを含む wall は455.00秒、CLI の clip 区間453.260秒、sample 416.605秒、denoise 414.265秒だった。通常版と計測版では起動範囲や診断出力も異なる。今回、観測版単独、Nsight Systems、Nsight Compute の wall は取得していない。通常3回への混入、過去の計測版との差引き、速度退行の認定は行わない。

### どの処理に時間を使ったか

[GPU 記録](evidence/phase-4a/full-trace.json)から denoise だけを切り出した。以下の各行は排他的。各射影には重み準備、入力 pack、GEMM、積の補正が含まれる。status 合算は別行。端数は表示時に丸めた。

| 区分 | GPU 秒 | 内訳 |
|---|---:|---|
| Dense Attention | 255.276 | 本体232.311、Q/K/V の変換と正規化・RoPE 7.260、範囲確認と FP16 化11.369、出力検査・復元4.313、可視範囲設定0.023 |
| QKV 射影 | 41.861 | うち GEMM 34.848 |
| Attention 出力射影 | 16.048 | うち GEMM 11.619 |
| MLP | 93.820 | FC1 56.263、SwiGLU 3.307、FC2 34.250 |
| Norm、Modulation | 4.494 | RMS 2.676、modulate 1.814、AdaLN 投影0.00368 |
| Gate・残差加算 | 2.437 | Attention と MLP の後処理 |
| 埋込、head、sampler | 0.105 | 0.0330、0.0716、0.00036。step noise の転送は下記 |
| status 合算と finite | 0.033 | 個別演算に組み込まれた検査時間は各演算に残る |
| **kernel 合計** | **414.073** | 87,711起動 |
| memcpy と memset | 0.037 | 活動の和集合で既計上の重複なし |
| GPU の活動を記録していない区間 | 0.155 | イベント処理、発行間隔、CPU 処理や観測による空白を含み得る |
| **loop 合計** | **414.265** | host の denoise 記録との差は0.001 ms 未満 |

[既存タイマー](evidence/phase-4a/full-stats.json)で load 2.045秒、うち weight upload 1.692秒、Refiner 13.457 ms（CUDA Event 13.415 ms）、plan 15.552 ms。いずれも loop の外。sample と loop の差2.340秒の残り約0.266秒には入出力、解放と観測用の保存・ハッシュ等が含まれる。通常版の sample と denoise の差は平均2.461秒。

### step と block

各列は秒。wall は host の1 step、blocks は50 block を囲む CUDA Event。最後の2列は個別 kernel の合計で、blocks の内数。細目は [全 step](evidence/phase-4a/full-steps.csv)、[全 block](evidence/phase-4a/full-blocks.csv)、[起動構成と分布](evidence/phase-4a/full-kernels.csv)に記録した。

| step | wall | blocks | Attention 本体 | GEMM 本体 |
|---:|---:|---:|---:|---:|
| 1 | 51.439 | 51.425 | 28.833 | 14.475 |
| 2 | 51.785 | 51.770 | 29.055 | 14.569 |
| 3 | 51.815 | 51.801 | 29.055 | 14.590 |
| 4 | 51.794 | 51.780 | 29.040 | 14.587 |
| 5 | 51.911 | 51.897 | 29.138 | 14.601 |
| 6 | 51.796 | 51.782 | 29.037 | 14.589 |
| 7 | 51.853 | 51.839 | 29.080 | 14.596 |
| 8 | 51.853 | 51.840 | 29.072 | 14.601 |

step の平均51.781秒、中央値51.805秒。最初が最短で、後半に一貫した悪化はない。8 step 合計以外に loop 内で約20.08 ms を使った。block の中央値は1,024.44 ms、範囲1,001.86〜1,438.31 ms。製品の CUDA Event と nvprof の block 区間の差は最大0.0117 ms。

**遅い位置は8回とも同じだった。** 0始まりの block 45、48、49 では `full` が平均約0.07 ms で戻り、`mixed_full` と `semantic` が主に実行された。該当24回の Attention 本体は平均761.39 ms、残り376回は569.25 ms。block 全体の平均は45が1,129 ms、48が1,089 ms、49が1,424 ms。49では mixed 約409 ms、semantic 約564 ms が順にかかる。実装とこの時間差は head 別の補正経路と整合する。該当 head 数や warp stall 原因までは計時から特定できない。24回を残りと同じ平均まで短縮できたと仮定しても差は約4.61秒。全 block の共通部分も調べる価値が高い。

[短尺の全400 block](evidence/phase-4a/probe-blocks.csv)でも同じ3位置だった。734行から30,950行に増えると、系列長は42.17倍、QKᵀ と PV の論理演算は1,778倍、本体合計は0.195秒から232.311秒へ約1,192倍になる。[短尺](evidence/phase-4a/probe-trace.json)は GEMM 2.791秒、Attention 全体0.694秒で、全尺とは順位が逆になる。2点は画像サイズ、フレーム数、音声長も異なる。独立な系列長 sweep ではない。

## GPU の制約と Roofline

### 何を実測できたか

[nvprof の一覧](evidence/phase-4a/identity.json)では SM70 に対して158項目が列挙された。例えば `tensor_precision_fu_utilization`、`sm_efficiency`、`dram_read_throughput`、`l2_read_throughput`、`achieved_occupancy`、`stall_memory_dependency` がある。[単一 QKV の試行](evidence/phase-4a/counters.log) は legacy nvprof の内部エラー4212:27で終了12。さらに [CUPTI Range Profiler](evidence/phase-4a/range.log) で CUDA コンテキストを明示したところ、初期化、必要サイズの照会、Enable は成功したが、カウンタ情報の実読出しが **error 35、CUPTI_ERROR_INSUFFICIENT_PRIVILEGES** で拒否された。driver の `RmProfilingAdminOnly=1` と整合する。[NVIDIA の権限説明](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)を参照。権限やシステム設定は変更していない。

従って Tensor Core 稼働率、SM 利用率、実 DRAM 帯域、L2 hit 率、shared memory の競合、実達成 occupancy、warp stall 内訳は未測定。利用可能だったのは GPU の kernel、copy とイベントの時刻、起動構成、CPU の API、NVML、静的命令と資源量である。どの値も不明なカウンタをゼロで置き換えていない。

[NVIDIA の V100 仕様](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet.pdf)の PCIe 版は Tensor 112 TFLOP/s、FP32 14 TFLOP/s、HBM2 900 GB/s。112 / 0.9 ≈ **124 FLOP/B** を公称値での境界とする。[Volta の演算構成](https://docs.nvidia.com/cuda/volta-tuning-guide/)と [実機情報](evidence/phase-4a/full-trace.json)では80 SM、6 MiB L2。80 SM × 8 Tensor Core × 128 FLOP/clock を使うと、通常実行の平均 SM クロック1,240 MHz では約101.6 TFLOP/s、最大1,380 MHz では113.0 TFLOP/s 相当。これはクロック換算の参考値で、特定 kernel の実行中の peak は未測定である。表の達成率には公称112を使う。

[別プロセスでの校正9回](evidence/phase-4a/rates.log)の中央値は D2D 256 MiB の read + write が812.85 GB/s、同じ `dense_gemm` で全尺に現れる8形状が70.96〜82.84 TFLOP/s。実データ時とはクロック、重みとキャッシュ状態が異なる。これらを達成限界には使わない。

### Attention

- [命令検査](evidence/phase-4a/sass.json)で `full` に `HMMA.884.F32.F32` があり、FP16 Tensor Core と FP32 累積の実装を確認した。全尺は grid (484,56,1)、128 thread、255 register/thread、動的 shared 34,304 B。`mixed_full` も同構成。`semantic<false>` は247 register、静的0 B と動的26,112 B。SM 当たり65,536 register、96 KiB shared、64 warp に対し、full は register と shared の両方から最大2 CTA、8 warp、**理論 occupancy 上限12.5%**。静的な制約であり、stall の特定には warp のカウンタが要る。
- QKᵀ と PV を FMA あたり2 FLOP として `4 × 30,950² × 56 × 128 × 400`。softmax、マスク、端の無効 lane は演算数に含めない。実効 **47.29 TFLOP/s（42.22%）**。短尺では31.71 TFLOP/s。最大の時間を使うが、達成率だけでは演算器が限界とは言えない。
- Q/K/V を1回だけ読み FP32 出力と LSE を書く仮定では890.17 GB、12,341 FLOP/B。一方、各64行の Q タイルが K/V を毎回読むモデルでは172.34 TB、63.75 FLOP/B、741.83 GB/s 相当。両モデルは公称境界をまたぐ。K/V のタイル間再利用、L2、softmax 処理、同時に滞在できる warp 数が不確定なので compute-bound / memory-bound の断定は保留する。
- Q/K の FP16 化は2.568秒、V は8.800秒。`quantize_values` は56 CTA、各128 thread で、80 SM に対し同時に最大56 SM しか使えない。さらに各 CTA は30,950行を peak 探索と変換で2回走査する。FP32 を2回読み FP16 を書くと論理100.84 GB/s。Q/K は各1,733,200 CTA、FP32 の読取り1回と FP16 の書込みで414.63 GB/s 相当。V には並列度とレイテンシを調べる具体的な理由がある。指数、有限検査と出力を維持できるかは未検証。

### GEMM とその前後

[実測 M/N/K](evidence/phase-4a/full-gemm.csv) の順は `X[M,K] × W[N,K]ᵀ → Y[M,N]`。下表の速度は前後処理を除く本体のみ。各射影について M=4,096 が2,800回、M=2,278 が400回である。

| W8A16 | N | K | 4,096行 TFLOP/s | 2,278行 TFLOP/s | GPU 合計秒 |
|---|---:|---:|---:|---:|---:|
| QKV | 21,504 | 5,376 | 82.32 | 79.94 | 34.848 |
| 出力 | 5,376 | 7,168 | 82.42 | 78.54 | 11.619 |
| FC1 | 28,672 | 5,376 | 84.43 | 81.22 | 45.335 |
| FC2 | 5,376 | 14,336 | 76.74 | 79.28 | 24.807 |

1. 主力は cuBLASLt の `cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8`。例として FC1 は grid (256,28,1)、128 thread、236 register/thread、動的 shared 32 KiB。FC2 の4,096行では `volta_s884gemm_fp16_256x128_ldg8_tn`、grid (21,32,3)、256 thread、250 register/thread、shared 計64 KiB。いずれも register 上は最大8 warp/SM。実行関数名に対応する校正用モジュールの SASS に HMMA があり、STL/LDL は0。Tela 側も SM70 strict-hot は223件中 hot spill 0、既知の cold 2件。
2. 論理 FLOP を `2MNK`、1起動の最小入出力を `2MK + 2NK + 4MN` B とすると、合算で **81.82 TFLOP/s（73.06%）**、1,519 FLOP/B、53.87 GB/s 相当。単純 Roofline では演算側の制約が有力で、実機校正に近い。実際の再読込み・キャッシュミス量は不明。Refiner は M=180、condition だけが W16A16（N=5,376、K=5,120、`volta_s884gemm_fp16_128x64_ldg8_tn`、0.299 ms）。残り8 GEMM は W8A16。全尺 W16 モデルの性能には外挿しない。
3. 4射影計148.421秒のうち、本体116.609秒、入力の回転・スケール・FP16 化16.044秒、出力の再スケール・bias・検査11.111秒、重み展開4.636秒、metadata 0.021秒。INT8 コード読取り801.53 GB と FP16 一時領域書込み1,603.06 GB で論理518.62 GB/s。入力 pack は FP32 2読と FP16 1書で248.89 GB/s。積の補正は FP32 1読1書で543.11 GB/s。各々 scale や status 等の小配列を除く。中間領域の読み書き削減は有望だが、レジスタ増加や scale の扱いを含めた評価が必要である。

## CPU の待ち時間と GPU の空白

[CUDA API と転送の集計](evidence/phase-4a/full-trace.json)では、loop 中の全 kernel が stream 13 にある。launch API と GPU 実行は correlation ID で照合した。

| 観測範囲 | 回数 | 合計 | 解釈 |
|---|---:|---:|---|
| `cuLaunchKernel` / `cudaLaunchKernel` | 10,000 / 77,711 | host 221.302 / 127.282秒 | 発行側が待たされた時間を含む |
| `cudaMemcpyAsync` | 71 | host 30.372秒 | 先行処理と重複 |
| `cudaStreamSynchronize` / `cudaEventSynchronize` | 32 / 8 | host 0.111 / 0.954 ms | 明示呼出しの中だけ |
| `cudaEventRecord` / `cudaEventElapsedTime` | 472 / 448 | host 268.053 / 1.131 ms | CUDA Event 発行・読取り |
| `cudaMemGetInfo` | 8 | host 18.841 ms | 各 step の後 |
| H2D | 30 | GPU 6.602 ms | 82,696,732 B |
| D2D | 9 | GPU 0.122 ms | 42,638,080 B |
| D2H | 32 | GPU 0.059 ms | status 計512 B |
| memset | 22,400 | GPU 30.237 ms | 74,761,600 B |

- launch 開始間隔は中央値311 µs、GPU kernel 開始間隔は462 µs。後者には前の kernel の実行時間が含まれる。launch 開始から当該 kernel の GPU 開始までは中央値3.957秒。別の処理が数秒先までキューに入った状態と整合する。launch API 合計348.584秒を削減可能時間と解釈すると、実行中の GPU 時間を二重に数える。
- [Workspace::finish](../../../native/src/models/h3/dense.cpp) は16 B の D2H と stream 同期を行う。Refiner 後1回が10.78 ms、loop 内は各 step で block 群後、head 後、scheduler 後、統計格納時の4回。合計は順に30.293秒、71.73 ms、0.153 ms、0.118 ms。**約30秒の host 待ちの大半は GPU の実行と重なる**。同期、memcpy、MemGetInfo の API 区間のうち GPU 活動と重ならない部分は合計30.11 ms。数値検査を削る根拠は得られていない。
- loop 内の全 GPU 空白は154.80 ms（0.037%）、中央値1.024 µs、最大5.670 ms。100 µs 超のものの合計は20.25 ms。loop 内で CUDA の確保・解放 API は0。プロセス全体では `cudaMalloc` と `cudaFree` 各10回、仮想メモリの確保・解放もある。CPU ヒープ全体の監査はしていない。
- 最初から最後の CUDA API まで453.578秒、記録した GPU 活動の和集合449.447秒、空白4.131秒。H2D は51.373 GB、4.359秒、D2H は328.78 MB、30.96 ms。DiT の重み20.207 GB を含むロードは前段に集中する。ここでの空白には stage 間、CPU 側の出力処理や観測も含む。FFmpeg 子プロセスは nvprof の対象外。

## 高速化候補の比較

[上限の再計算](evidence/phase-4a/analysis.json)では、通常平均 T=453.3376秒を使う。loop 内の対象時間は観測秒に通常と観測の denoise 比0.998344を掛けて換算した。ほかの時間を固定し、対象 X 秒が L 秒まで減る場合の倍率を T / (T − X + L) とした。Dense と GEMM の L は論理演算数を公称112 TFLOP/sで割った理想時間。他の L は0で、その箇所を完全に消せたという感度分析である。対象は重なるため倍率を合算しない。代替実装の計測がなく、期待倍率は未確定である。

| 候補 | 対象の現状（通常換算秒） | この範囲の理想上限 | 仕組み、実現条件と次に必要な確認 |
|---|---:|---:|---|
| Spark-H3 / Sparse Attention | 本体231.93 | 2.0475倍 | QKᵀ と PV の組を減らす。選別コスト、実効疎率、参照・文章・音声の可視性、拡大縮小と品質を検証する。現行 SM70 Ref2VA は非対応 |
| W4A16 | 重み展開4.63 | 1.0103倍 | コードの格納量が半分になっても FP16 展開先は残る。現構造での単純な入出力量は3から2.5 B/重み。unpack、量子化誤差、回転と scale の互換性、再量子化後の品質が不明。ロードや常駐容量は別評価 |
| Dense Attention | 本体231.93 | 1.4189倍 | 同じ演算数での下限98.09秒。通常 head の K/V 再利用と、補正 head の分担を調べる。別枠で V 変換8.80秒の並列度を検証。register、shared、L2、stall の観測が必要 |
| W8A16 GEMM | 積116.42 | 1.0740倍 | 下限85.19秒。FC1 の総量と FC2 の形状別差を優先し、タイル選択、末尾、精度・再現性を検査。展開と epilogue は別枠 |
| 同期・転送 | loop 空白と全 copy 0.161 | 1.00036倍 | status の重複読取りや ID・noise 転送を調査する場合の広めの上限。非有限値と cancel の検出時点を守る。stage 間の重み転送は含めない |
| CUDA Graph | loop 空白0.155 | 1.00034倍 | 発行間隔だけに効く場合。CPU 負荷に別の利点があり得る。現行 Ref2VA は明示拒否。[条件検査](../../../native/src/models/h3/dit_render_fp32.cpp)、再計画と eager 同一性が前提 |
| Kernel fusion | 積補正・gate・SwiGLU 16.83 | 1.03855倍 | 中間 FP32 往復を減らす。対象3処理だけを数えた。指数補正順序・非有限検査、register 増加と spill、実帯域の再検査が必要 |
| Video VAE | decode 31.63 | 1.0750倍 | 最初の tile 展開から最後のフレーム確定まで30.47秒。最大の GEMM 系14.62秒、full attention 6.29秒。tile 境界の画質、FP16 状態、ピーク VRAM を維持できるか調べる |

同品質を優先する次の判断では、まず Dense の代表形状を通常経路と補正経路に分け、V 変換の並列度とともに検査したい。続いて GEMM 前後の中間領域と Video VAE を比較する。W4 は全50 block が常駐するこの条件では容量の利益がそのまま速度に結び付かない。Spark は近似による品質変化の許容範囲を先に決める必要がある。

## 数値回帰と保管

[回帰結果](evidence/phase-4a/regression.json)では通常全尺3本と観測全尺1本の MP4 がすべて8Dの `bc26ec757260…` とバイト一致した。全141枚の RGB24 と全376,832個の復号 PCM float が一致し、音声は有限。第1回の5枚 strip と中央320×320の等倍 crop も8Dと同一。短尺は通常、通常＋nvprof、[観測＋nvprof](evidence/phase-4a/probe.log) の3本が `e60092db71d5…` と一致した。新たな本人視聴・承認や独立した聴感検査は行っていない。

[短尺](evidence/phase-4a/probe-stats.json)・[全尺](evidence/phase-4a/full-stats.json)とも観測版で Native Request、最終 video、補正前と補正後の audio latent を照合した。全尺の Native Request は `86b9acf5cb46…`。旧保存版 `28700f816a10…` との [既知の2項目の差](../ref2va/evidence/phase-3b.3-7/request.json) は text と cond_video で、通常の Native 入力を維持した。Audio は scale 4 の補正を1回行う契約どおり。FP32 TextStates と DiT 状態、参照、動的範囲補正、非有限値検査を保持した。Refiner と全8 step の status は linear / attention / epilogue / warnings の順にすべて0。通常 policy の結果であり、[既存の未達事項](../ref2va/phase-3b.3-8d-report.md)である Refiner strict、block 49 の raw / row / LSE、外部 Video Encoder 比較、Qwen の外部互換基準と公式 golden の保留は継続する。

[トレース識別情報](evidence/phase-4a/captures.json)と [実行スクリプト](evidence/phase-4a/run.sh)を保存した。raw は sweet の `/home/mune/tela-phase4a/` に限定。通常短尺 `short.nvvp` 12,251,136 B、観測短尺 `probe.nvvp` 12,247,040 B、観測全尺 `full.nvvp` 56,168,448 B。すべて API trace all、concurrent kernels on、unified memory profiling off。モデル、生成媒体、Request 実体、raw trace は Git に含めない。高速化実装はレビューと承認を待つ。
