# Phase 4C.1　Spark-H3 の独立参照と SM70 Mask-only Attention

2026年12月14日 JST　[再現手順・証拠](evidence/phase-4c.1/README.md) ・ [実装計画](implementation-plan.md) ・ [Phase 4B](phase-4b-report.md)

**全尺相当の合成入力で、Top-K 20% の Mask-only 本体は 215.851 ms、既存 Dense 本体は 565.747 ms。比は 2.62 倍。** 同じマスクと同じ FP16 operand を使った独立 FP64 参照に対して、測定した出力は局所条件を満たした。固定 1Cat の sparse LSE は取得不能で判定保留。未選択タイルの寄与を含む Spark の GPU 実装、生成品質、生成全体の短縮は未検証である。

作業は [4B 完了点](https://github.com/maestro-mu/tela-volta/commit/2b734b5e8b518a1eb011dbefc74727939133acc2) から feature/volta-optimization の専用 worktree で開始した。製品の Dense、planner、実行ループ、loader、ビルド定義に変更はない。4F は計画の更新にとどめた。4C.2 は未着手。

## 1　参照する行と演算

[固定した本家の plan](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/plan) と [Spark 実装](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark) の非 chunk・全 query の経路を対象とした。[4B の対照](evidence/phase-4b/source-blobs.csv) のうち、特に以下を再確認した。

| 実装 | 検証した契約と差 |
|---|---|
| models/h3/layout.cpp、plan/spark.cpp、plan/make.cpp | 論理行を modality ごとに engine 行に振り直す。Spark 順では video と複数時刻の guide が先頭。通常の warmup、min_rows、17×64 sparse 行の制限は L0 でバイパス。参照キャッシュで Q だけを圧縮する条件は対象外 |
| reblock_project.cu、reblock.cu | Hilbert 中点標本、中心化 Gram、ridge、Cholesky 下三角因子、K 射影、norm、方向別 score と定員制分割を [CPU で再構成](evidence/phase-4c.1/oracle.py)。FP64 で Cholesky を解き、丸め前の score を比較する |
| spark.cu、layout.cuh、quantize.cu、route.cu | 置換後の Q centroid、pooled K、anchor、Top-K、同点の小 ID 優先、sink、未選択 bitmap。CPU は元座標の内積。比較対象は同一の mask で、本家の INT8 centroid と half score による順位の一致は未評価 |
| summarize.cu、layout.cuh、exact.cu | tile 内の重み付き K/V と mass 補正。選択行と未選択の代表を同一分母に入れる。本家の base 2、中心化・量子化、PV 省略判定は再現しない。CPU の LSE は元座標の自然対数 |

### 独立した A・B・C

入力は RoPE などの前処理後を想定した1 head の Q/K/V。d=128。CPU は FP32 原入力を FP64 に拡張し、製品カーネルの呼び出しや warp ごとの近似を含めずに直接正規化する。行 q に対する logit を zᵢ=q·kᵢ/√d とする。いずれも m=max zᵢ、D=Σ exp(zᵢ−m)、O=Σ exp(zᵢ−m)vᵢ/D、LSE=m+ln D の4出力を返す。D は最大値を引いた後の分母。空集合の規約は O=0、D=0、m=LSE=−∞。

- **A、Dense** は engine 順の可視な元行を全て含む。手計算 fixture では Q=K=0、V の先頭成分が 1, 2, 6 のとき O₀=3、m=0、D=3、LSE=ln 3。中央行を隠すと O₀=3.5。
- **B、Masked Dense** は選択タイル内の有効行を列挙する。Spark 型のマスクでは必須 sink も含む。Mask-only GPU の比較先はこの B。全選択では A と同じになる。
- **C、Spark** は B の各行に、未選択タイルごとに1個の代表を加える。稼働中の最大値を更新する online softmax と数学的に等価な一括計算。小数の丸めを除けば、部分分母と分子を共通の m まで rescale して加える操作に等しい。

head の anchor a は sparse 部分にかかる各 Q centroid を、そのタイルの sparse 行数で重み付けした平均。混合タイルの centroid 自体には同居する sink も入る。タイル t で uᵢ=a·kᵢ/√d、Lₜ=logsumexp(u)、pᵢ=exp(uᵢ−Lₜ) と置く。代表は K̄ₜ=Σpᵢkᵢ、V̄ₜ=Σpᵢvᵢ。補正 bₜ=Lₜ−a·K̄ₜ/√d を加え、任意の q で代表の logit を q·K̄ₜ/√d+bₜ とする。q=a では代表の質量は exp(Lₜ)、分子も元の加重和に一致する。別の q ではこの保証がない。本家のように K の共通平均 μ を引くなら、LSE を元単位に戻す際に log₂ 値を ln 2 倍し q·μ/√d を足す。

### 行・選択・要約の検証

全尺の論理順は text 180、sheet 60、audio 470、video 30,240。engine 順では sheet が [30,890, 30,950) に移る。Spark 順では映像の完全タイル472個の後、映像32行と文章32行の混合タイルから末尾までの12個が sink。最後は有効38、padding 26。sink query は全 key を選び、その他の query も全 sink を選ぶ。総タイル数484、Top-K は nearbyint(0.2f×472)=94。全56 heads の選択数は 56×(472×106+12×484)=3,127,040。

1. [合成入力](evidence/phase-4c.1/fixtures.py) は通常 (1,1,S) の Hilbert 順を等分し、⌊S/64⌋ 個の中点を取る。中心化標本 X の Gram は XᵀX/標本数。対角に max(10⁻³×trace/d,10⁻⁶) を加え LLᵀ に分解。KL の norm 上位の余り行を末尾に残す。同点は小さい元 ID を先に取る。
2. 32個の等間隔 landmark の最遠対から始め、定員を満たす重みに2回更新する。正規化した右中心と左中心の差方向に単位射影 K を採点し、score 昇順、同点は元 ID 昇順で左から ⌈葉数/2⌉×64 行を収容する。最大16分岐ごとに landmark を再構成。元順を保って子へ送り、64行の葉まで繰り返す。本家の BF16 因子・射影、FP16 方向積、近似 radix key の bit 一致は主張しない。
3. ルーターは Q と K の有効行平均の内積を √d で割る。安定ソートと独立の閾値＋同点順位を照合。補集合は 32 bit 語の下位 bit から積み、末尾の余分な bit を検査する。native は各 mask 行の ID を再走査して範囲、重複と選択数を検査。置換逆写像、sink 欠落、選択と要約の重複・欠落も含め、実行した構造検査の不一致は **0件**。これは CPU 参照と転送する mask の検査であり、本家 GPU router との比較は含まない。
4. [8件の CPU 試験](evidence/phase-4c.1/cpu.log) と [全形状の集計](evidence/phase-4c.1/numeric.json) で、Gram 再構成の最大絶対差は 2.67×10⁻¹⁵ 以下。独立に logaddexp した全タイル質量との最大相対差は 3.56×10⁻¹⁵ 以下。20% の先頭 query タイルの mask で q=a を代入した全 head の出力最大差は 1.20×10⁻¹⁶、LSE は 1.78×10⁻¹⁵ 以下。padding を含めず、定数タイルは anchor 外でも一致した。

## 2　Volta の数値契約と GPU 比較

[compat の変換](../../../native/src/kernels/attn/compat/prepare.cu) は FP32 状態を保ち、Q/K は行ごと、V は head ごとに peak を求める。peak>32 または 0<peak<2⁻¹⁰ のとき e=frexp(peak) の指数−5、その他は0。x×2⁻ᵉ を FP16 最近接偶数へ丸める。補正が必要なら QK に 2^(eQ+eK)、PV に 2^eV を復元する。[CPU 境界試験](evidence/phase-4c.1/test_oracle.py) は丸めの中点、高低混在、near-zero、全零、非有限、復元 overflow と指数付き FP32 積を検証。GPU L0 は補正できない head を入力生成時に拒否し、全 operand の指数が0と確認できたものだけを使った。

[固定 1Cat の wrapper](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/forward_sparse.cu) の契約は、同一 GPU、contiguous FP16 [B,64N,H,128] の Q/K/V、bool [B,H,N,N]、int32 [N] の有効長 1～64、正の有限 scale、B×H≤65,535、行数・B×H×N は int32 内。推論用で、各 query タイルに最低1個の key が必要。空 mask は [native で起動前拒否](evidence/phase-4c.1/smoke.log)。CPU の空集合と区別した。

[独立 CUDA/C++](evidence/phase-4c.1/l0.cu) では PyTorch の検査・pack に代えて host で bool 相当の配列から昇順 ID、count、block_sizes を用意する。cudaMalloc の整列済み領域から固定 H3FMHA の DirectParams を渡し、128 threads で sparse operator を起動。FP16 QK/PV、FP32 累積、FP16 出力。padding 入力を非零にして、有効行の出力と無効出力の事前ゼロ保持を検査した。対照は [既存 compat::full_attention](../../../native/src/kernels/attn/compat/kernel.cuh) を同じ並びの先頭 R 行へ直接適用し、FP32 出力と自然対数 LSE を得る。どちらも前処理、policy 集計、scatter、上位 dispatcher を含まない。

### 判定と誤差の分離

3、63、64、65、127、128、129行、全零65行、短尺734行×4 heads、強制1,140行×3 heads は全行。全尺は全56 heads に対し各24行、計1,344行を照合した。各 modality の両端と固定乱数3行、タイル境界と混合部を抽出し、該当する全 key を走査した。全出力の finite と padding は抽出せずに確認。全尺は各 head の全行に対する数値保証ではない。[個票](evidence/phase-4c.1/numeric.csv) ・ [比較コード](evidence/phase-4c.1/compare.py)

| 同一入力・同一 mask の比較 | 最大相対 L2 | 最小 cosine | 最大絶対差 | 最大 LSE 差 |
|---|---:|---:|---:|---:|
| Mask-only GPU 対 B（同一 operand、丸め前） | 0.00032654 | 0.999999947 | 0.00051495 | 欠測 |
| 同 GPU 対 B の出力を FP16 RN | 0.00036544 | 0.999999934 | 0.00097657 | 欠測 |
| 全選択 GPU 対 Dense GPU | 0.00024123 | 0.999999971 | 0.00041378 | 欠測 |
| Dense GPU 対 A（同一 operand） | 0.00023216 | 0.999999973 | 0.00015338 | 1.84×10⁻⁶ |
| CPU FP32 対 FP64 の B（20%） | 0.00000116 | >0.999999999 | 0.00000066 | 8.17×10⁻⁷ |

各 head・modality ごとに相対 L2≤0.002、cosine≥0.99999、最大差≤0.01×max(1,参照の最大絶対値)、取得可能な LSE 差≤0.01 を適用。有限通常域の出力比較 **3,872件合格、失敗0**。別枠の全零6件は絶対差0、cosine と相対 L2 は未定義。未取得の sparse LSE を合格数に含めない。2,569件は観測のみ。FP32 対照は加算順や softmax 確率の中間丸めを GPU と一致させるものではない。

FP32 原入力と FP16 operand の参照同士の最大相対 L2 は 0.000420 以下、B の出力丸め単独では 0.000234 以下。一方、全尺 20% の video 抽出行で原入力の A と比較した head 別相対 L2 の中央値は **B が 1.658、C が 0.629**。C でも 0.583～0.699 の差が残る。標準正規乱数の合成例では anchor における質量一致だけで他の query の誤差を抑えられない。この値から生成映像・音声や最終 latent の品質基準は決めない。

既存の [component](../../../native/src/kernels/attn/compat/component.cpp) と [numeric.cuh](../../../native/src/kernels/attn/compat/numeric.cuh) は厳格な精度違反を strict で admission、diagnostic で warnings に記録し、normal はその品質警告を省く。非有限入力などの致命的異常は別扱い。基準 commit の [CPU CTest 13件](evidence/phase-4c.1/cpu-tests.log) と V100 の [volta_component](evidence/phase-4c.1/focused.log) を再実行し、全件通過。既存経路の3 policy、異常値、graph replay を含む。独立 Mask-only 自体には製品 policy や graph 実装を付けていない。

## 3　性能と資源

sweet、V100 PCIe 32 GiB、driver 580.196.07、nvcc 12.9.86、GCC 14.3.0、SM70 のみ。マスクごとに2回 warm-up 後、順番を毎回回転して11回測定した。CUDA Event の区間は同一 stream の1 kernel の直前から直後。初期化、H2D、CPU での mask 作成・圧縮、D2H、検査は含まない。200 ms ごとの [GPU 観測164点](evidence/phase-4c.1/telemetry.csv) は準備・転送も含み、49～70 ℃、SM 1,230～1,380 MHz、メモリ 877 MHz。クロックは固定していない。[全43条件の中央値と範囲](evidence/phase-4c.1/performance.csv) ・ [全473回](evidence/phase-4c.1/events.csv)

### 全尺相当　B=1、R=30,950、H=56、d=128

| 実行条件 | タイル選択率 | 処理 tile 数 | 中央値 ms | 最小～最大 ms | 有効 / padded TFLOP/s |
|---|---:|---:|---:|---:|---:|
| Dense K128 | 100% | 6,559,168 | 565.747 | 557.463～569.563 | 48.55 / 48.63 |
| Mask-only K64 全選択 | 100% | 13,118,336 | 647.722 | 642.248～652.458 | 42.40 / 42.47 |
| 対角1個のみ、sink 無効 | 0.21% | 27,104 | 4.634 | 4.622～4.644 | 12.25 / 12.27 |
| 1個＋sink | 5.10% | 668,864 | 36.496 | 36.121～38.848 | 37.17 / 38.43 |
| 10%＋sink | 14.37% | 1,884,736 | 123.521 | 122.756～125.795 | 31.63 / 32.00 |
| 20%＋sink | 23.84% | 3,127,040 | 215.851 | 215.177～216.460 | 30.17 / 30.38 |
| 50%＋sink | 52.45% | 6,880,384 | 474.641 | 472.540～477.684 | 30.30 / 30.40 |

タイル数は各 CTA がループで訪れる Q/K タイル対の合計で、ハードウェアカウンター値ではない。分母は各実装の全タイル数。1行対は QK と PV で 4d FLOP。20% は有効 12,718,191,584 行対、6.512 TFLOP、padding 込み 6.558 TFLOP。全ての K64 タイルを分母にした選択率は 23.837%、有効行対同士の比は23.709%、[4B の計算](spark-design.md) と同じ「padded 処理量÷Dense の有効量」では 23.88%。[集計](evidence/phase-4c.1/performance.py) は短い末尾についても MM0 はタイル全幅、MM1 は有効 key を32単位に切り上げた演算量を別列にした。softmax や転送は FLOP に含まない。

全選択の K64 は K128 より約14.5% 遅い。タイル数と softmax 更新回数が増え、出力型・LSE の差もあるため、速度差の全てをマスクの間接参照には帰せない。10～50% では padded 換算で約30～32 TFLOP/s。対角1個だけでは約12 TFLOP/s に落ち、選択率に比例した速度向上は得られない。734行は video 420行、最低1,088行未満。1,140行は guide 65＋video 1,056 で最低行数を満たすが既定 min_rows=12,288 未満。いずれも強制 L0 で、20% は小さい grid のため Dense より遅かった。既存 SM70 製品の Spark 能力判定は変えていない。

### Scratch と VRAM

- 全尺では padded FP16 の Q/K/V/O が各423.5 MiB。ID 配列52,473,344 B、count 108,416 B、有効長1,936 B で GPU 上の追加 scratch は **52,583,696 B（50.15 MiB）**。Mask-only の必要バッファ合計は 1,744.15 MiB。全マスクを CPU で保持し GPU の scratch は再利用する。bool mask の GPU 配列や R×R の確率行列は確保しない。
- 実験は Dense 出力846.29 MiB と LSE 6.61 MiB も同時に持つ。[要求合計](evidence/phase-4c.1/memory.log) 2,597.05 MiB に対し cudaMemGetInfo の確保前後差は 2,606 MiB。GPU 全体の最小空きは28,921 MiB、[前後](evidence/phase-4c.1/bench.log) はともに31,837 MiB。context や他プロセスを含む空きの差と要求量は別の値。完全な Spark、モデル常駐時のピークは未測定。

### 命令、検査、計測環境

[ptxas](evidence/phase-4c.1/build.log) と [SASS](evidence/phase-4c.1/sass.log) で sparse は216 registers/thread、動的 shared 26,112 B/CTA、Dense は255、34,304 B。静的 shared は両方0。128 threads/CTA、65,536 registers/SM の上限からどちらも最大2 CTA、8 warps/SM。実達 occupancy は未測定。HMMA.884.F32.F32 の静的出現はそれぞれ384、512。Volta の FP16 Tensor Core を使用し、INT8/INT4 Tensor Core は仮定しない。両方で ptxas spill load/store、LDL/STL、[strict-hot](evidence/phase-4c.1/spills.json) は0。[Compute Sanitizer](evidence/phase-4c.1/sanitizer.log) は 129行全選択、強制20%、65行 Dense の各々で memcheck、initcheck、racecheck、synccheck を実行し、エラー・hazard 0。全尺 sanitizer は未実施。

追加依頼で [CUDA 12.9 Update 1 の版](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html) に合わせ、sweet の既存 keyring で NVIDIA ubuntu2404/x86_64 の InRelease、Packages.gz と両 deb の SHA-256 を照合した。sudo で追加したのは [Nsight Systems 2025.1.3.140 と Compute パッケージ 2025.2.1.3](evidence/phase-4c.1/nsight.log) のみ。Compute の CLI 表示は 2025.2.1.0 build 35987062。nsys は alternatives、ncu は /usr/local/bin から版指定の実体にリンク。既存 toolkit・driver・サービス、カーネル設定に変更なし。

[Systems の短い記録](evidence/phase-4c.1/trace.log) は CUDA kernel 1件を検出。[Compute](evidence/phase-4c.1/access.log) は管理者で GV100 の指標一覧を照会できたが、通常ユーザーと一時 CAP_PERFMON で ERR_NVGPUCTRPERM。より広い CAP_SYS_ADMIN の付与は自動承認審査で却下された。RmProfilingAdminOnly=1、kernel.perf_event_paranoid=4 を維持。Tensor pipe 利用率、warp stall、DRAM 実バイト、L2 hit は欠測。既存ジョブの強制停止やモジュールの再読込は実施していない。

## 4　完全な Spark への試算と推奨

[4A](phase-4a-report.md) の通常 wall 453.338秒を基準に、[4B モデル](spark-design.md) の時間を使う。2/8 step は Dense、残りは最大8組の summary 適用を加えた処理量比 ρ=0.25492 と置く。推定秒数は 221.412＋231.926×(0.25＋0.75×ρ×47.29/P)＋H。P は summary 適用込みの padded TFLOP/s、H は Reblock・再利用、Routing、Summary 生成、pack、同期、転送などの旧処理との差分秒。[再計算](evidence/phase-4c.1/performance.json) は以下の仮定を比較する。

| 仮定 P | H=10秒 | H=25秒 |
|---|---:|---:|
| 30 | 359.3秒 | 374.3秒 |
| 30.38（Mask-only と同じと仮定） | 358.4秒 | 373.4秒 |
| 47.29 | 333.7秒 | 348.7秒 |
| 65 | 321.7秒 | 336.7秒 |

P、H とも完全な Spark の実測はない。Summary の追加、FP32 出力と LSE、指数復元が register 圧力や速度を変える。4C.1 の実測は 30 TFLOP/s 仮定で次の単体検証を計画する根拠になる。300秒の達成には他の処理の改善も必要になる。

**4C.2 に進む場合** は、同じ選択 ID で FP32 出力と自然対数 LSE を先に検証し、未選択 bitmap の summary を同じ online softmax に一度だけ統合する。段階ごとに B と C を切り替え、指数補正、partial/mixed head、近似のない sink、padding、precision status、hot spill を確認する。CPU/GPU router の同一符号での ID 照合と丸め変更による順位差を分け、Q だけの参照再利用、weighted・partial・causal 可視性は適用範囲を明示してから扱う。Reblock、Routing、Summary 生成、適用と追加メモリを独立計測し、既存の共有 planner と backend 境界を保つ。

Refiner strict、Block49 raw / row / LSE、外部 Video Encoder と Qwen の互換性、Official golden は継続課題。最終 latent の正式閾値は未決定。全尺生成・品質評価は実施していない。**本報告と証拠を技術レビューに付し、依頼者の承認を待つ。**
