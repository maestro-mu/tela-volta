# Phase 4C.2D　SM70 での GPU Routing と Summary 生成

2026年12月15日 JST。sweet の Tesla V100 PCIe 32 GiB、CUDA 12.9.86、driver 580.196.07、GCC 14.3、SM70 専用。開始時の feature/volta-optimization と GitHub は [4C.2C 完了点 ffe1c98](https://github.com/maestro-mu/tela-volta/tree/ffe1c9800d4b71cfd8f8ffbfe4d4753c2337c48f) で一致した。[再現手順](evidence/phase-4c.2d/README.md) ・ [集計](evidence/phase-4c.2d/results.json) ・ [監査記録](evidence/phase-4c.2d/audit.log) ・ [開発計画](implementation-plan.md)

**固定した並びの FP32 Q/K/V から、選択・代表生成・Attention までを GPU 上で接続した。** 同一 score の選択は 323,906 行すべて一致した。実モデル36組の同一 operand 比較は全216群が合格。全尺相当の Routing と代表生成は計 9.419 ms、代表変換を含めると 9.529 ms。製品コードは変更していない。

**局所数値条件は合成1群で未達。** FP64 参照の非ゼロ出力が FP32 で表せず、相対 L2 が 1 となった。既存の strict でも検出しない。実モデルの strict 受理は既存 Dense を含め4条件とも 0/36。しきい値と policy は維持した。製品適用と次段階は保留する。

## 1　再利用の範囲

本家の [2ec10aa](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark) と [fork の Spark](../../../native/src/kernels/attn/spark/)、[planner](../../../native/src/plan/spark.cpp)、[compat](../../../native/src/kernels/attn/compat/)、[reduce.cuh](../../../native/src/kernels/common/reduce.cuh) を参照した。表の Reuse には選択規則の維持と既存関数の直接呼出しを区別して記した。

| 元の単位 | 判断 | 今回の扱い |
|---|---|---|
| plan の sparse_rows、order、begin | Reuse / Adapt | sparse-first の行契約を維持。begin の並べ替え結果に相当する既存の FP32 と固定写像を使う。再計算なし |
| spark.cu の count_topk | Reuse | float 率を double へ拡張し、完全映像 tile 数 F を掛け、nearbyint 後に区間 [1,F−1] へ制限する規則。F<2 は通常の選択不可 |
| dims_of、make_dims、validate、carve、run_spark_ordered | Adapt | Batch 1、1～56 heads、1～30,950 rows、d=128 に限定。割当と固定長タイルの順序を独立ベンチで管理 |
| quantize.cu の reduce_kv、quantize_q、reduce_pool_and_anchor、layout.cuh の store_tile_centroid、reduce_warp8_to_pool、reduce_anchor | Adapt | 元の有効 FP32 行から centroid と pool、疎行数を重みにした anchor を生成。centered INT8 中間表現を除く |
| route.cu の ordered、select_keys、route | Adapt | 32 bit の順序キー、4段 histogram、小 ID 優先、sink 全保持、昇順 int32、別 kernel で補集合と検査 |
| score_keys、layout.cuh の tile_qk、permute_dim、swizzle_k | Replace | 元座標での積和。INT8 MMA、ldmatrix、後発 SM の lane 配置を使わない |
| copy_async16_cached、commit_copies、wait_copies | Replace | 協調ロードと CTA 同期。本家の旧 SM 用コピー分岐も含め、転送実装を直接移植しない |
| summarize.cu の quantize_summarize_kv_kernel、layout.cuh の summarize_tile_keys | Adapt | 最大値を引いた Softmax と加重和を維持。bias は丸め前の分布で安定化 |
| quantize_pool、quantize_q_vpeak_samplek_kernel、reduce_anchor_kmean_vscale、quantize_row_s8_128 | Replace | INT8・FP8 用の scale、pack を外し、4C.2C の FP16 変換と独立指数を使用 |
| warp_reduce_sum、block_reduce_max/sum、compat の scaled、quality、quantize_rows/values、error_budget、finish | Reuse | 共有の還元、指数生成、診断、失敗時の全出力無効化を直接使用 |
| [mask.cuh](evidence/phase-4c.2a/mask.cuh)、[summary.cuh](evidence/phase-4c.2b/summary.cuh)、[scaled.cuh](evidence/phase-4c.2c/scaled.cuh)、[merge.cuh](evidence/phase-4c.2c/merge.cuh) | Reuse | fast、selected、convert、summary_budget、merge_scaled、restore_values、check_result を呼び、mask・代表の入力元を切り替える |

固定依存は 1Cat-vLLM d02a050666497ba88c9c048f656f46ae544fc170 と CUTLASS da5e086dab31d63815acafdac9a9c5893b1c69e2。[ビルド記録](evidence/phase-4c.2d/build.log) の clean 照合を維持。4C.2C の [share.py](evidence/phase-4c.2c/share.py) が固定 Git blob から既存の変換・Softmax・ベンチ用の型を抽出する。

## 2　GPU 内の処理と依存関係

[generate.cuh](evidence/phase-4c.2d/generate.cuh) と [l0.cu](evidence/phase-4c.2d/l0.cu) は同一 stream の順序を利用する。shape・疎行数・率と固定順の Q/K/V が D の入力。CPU の mask、指数表、代表は D の起動条件に使わない。

1. validate が非有限入力に bit 4 を立てて該当要素を中立化する。means は tile と head ごとに128 thread で有効行のみを FP64 加算し、有効長で割る。Q と K で別起動。FP32 最大値でも64行の和と128項の内積に余裕がある。2¹²⁴ の Q と 2⁻¹²⁴ の K で平均の途中の FP32 overflow を回避した。
2. anchor は各 centroid に clip(sparse−64t,0,64) を掛けて合計し、総疎行数で割る。全尺の映像30,240行は完全472 tile と32行。混合 tile は全64行で centroid を計算し重みを32とする。pool は K の算術平均であり、後段の代表とは別。
3. scores は FP64 の 16×16 部分行列を共有メモリに読み、128項を積和して √128 で割り、FP32 に丸める。端はゼロで埋め有効セルだけ書く。行幅484のまま、共有配列の幅は17。全 score を FP16 に狭めず、実際の FP32 ビット列を選択の入力とする。
4. select_keys は query tile 当たり512 thread。有限性を全 lane で確認し、±0 を同一視して符号付き float を順序キーに変換する。上位から8 bit ずつ histogram で境界を探す。同点は ballot と popc で小さい ID に割り当て、再度 prefix を数えて昇順に詰める。全 lane の読取り完了後に同じ行の score 領域へ int32 ID を書く。CTA 間で行を共有しない。非有限 score は順位選択を通さず bit 32 を立て、安全な参照先だけを詰める。
5. complement は count を検査してから ID の範囲、昇順、sink を検査する。異常時は bit 1 を立て、後続の参照だけを安全にするためその行を全選択にする。出力は拒否される。正常時は使用 bit を反転し、末尾の無効 bit を消す。20% では疎 query が 94+12=106、sink query が484を参照し、末尾は38行。製品側の適用条件は変更していない。
6. summarize は anchor と元の K/V を読み、1 warp ずつ有効 key の内積を還元する。最大値を引き FP64 で正規化し、各 channel で代表 K/V を求める。V head 指数の確定後、convert が代表 V に同じ指数、代表 K に独自の指数を使い FP16 化する。W=496、bias は自然対数 FP32。元 K の指数は流用しない。
7. GPU の Q/K フラグで fast と selected の担当を排他にする。補正 head は内積を scale の仮数と指数で復元してから Softmax。diagnostic と strict の shadow は高速 head の出力を書かない。merge_scaled は未選択代表の内積を eQ+eKS で復元し、bias と Exact の自然対数 LSE を同じ座標で統合する。V の復元は最後に一度だけ。担当 CTA 数と有効 O/LSE を検査してから段階ごとの status を OR し、finish が拒否時に両出力を NaN にする。

起動時の割当と入力転送はループ外。計時用の Event 待ちと status 読戻しは全処理の後に限る。CPU が次の kernel を選ぶための同期はない。検査時の score 保存、後続の比較用 FP32 積和とファイル出力は通常の接続計時から除外した。

| 経路 | mask | Summary | 用途 |
|---|---|---|---|
| A | CPU | CPU | 保存済み4C.2C の再現 |
| B | GPU | CPU | 選択差を抽出 |
| C | CPU | GPU | 代表生成差を抽出 |
| D | GPU | GPU | 連続実行と主評価 |

## 3　Routing の順位と選択の検証

[独立比較](evidence/phase-4c.2d/compare_gpu.py) は GPU が実際に渡した score を [4C.1 の select](evidence/phase-4c.1/oracle.py) に与え、stable sort と閾値・同点順位の双方で照合した。合成271,634行と実モデル52,272行、選択 ID 合計51,422,998件。**同一 score 一致率100%**。ID の重複・範囲外・順序不正、count 不一致、sink 欠落、補集合の重複・欠落、padding bit 異常は各0件。[合成](evidence/phase-4c.2d/synth-selection.csv) ・ [実モデル](evidence/phase-4c.2d/real-selection.csv)

FP32 入力の統計を FP64 で求めた後の score 比較。実モデル36組の絶対値の最大は約734.97。FP64 積和後の FP32 score は CPU FP64 を FP32 に丸めた値と全セル一致した。合成では還元順の差による丸め後の最大絶対差 9.31×10⁻¹⁰ があった。

| GPU score の候補 | 実モデル最大相対 L2 | 最大絶対差 | FP64 順位からの交換数 10 / 20 / 50% | 全尺 ms |
|---|---:|---:|---:|---:|
| FP64 積和 → FP32 | 2.73×10⁻⁸ | 3.05×10⁻⁵ | 0 / 1 / 2 | 1.865 |
| 共有メモリで FP32 化、FP32 積和 | 2.50×10⁻⁷ | 5.86×10⁻⁴ | 1 / 4 / 0 | 1.395 |

両者とも Tensor Core 不使用、出力50.04 MiB。共有メモリは順に4,352 / 2,176 B。後者の時間は全処理の直後に別計測した。主条件の20%で境界変化が少なく、元座標の広い範囲に対応できる前者を採用した。FP16 score、cuBLAS、Tensor Core 版 Routing の速度は測っていない。

### 取得済み36組での FP64 順位差

[4C.2B 取得記録](evidence/phase-4c.2b/capture.json) の赤いマグカップ Ref2VA、Eros-Max v1.0 orthfix INT8、640×1152、141 frames、24 fps、LCM 8 steps、CFG 1、Shift 12/3。0始まり step 2/7、block 0/24/40/45/48/49、head 0/27/55。保存された FP32、行写像のハッシュ、元指数列を [fixtures_scaled.real](evidence/phase-4c.2c/fixtures_scaled.py) で検証した。

| 率 | K | 完全一致した疎 query tile | 交換数 | 平均 Jaccard（sink key 込み） | FP64 境界の最小差 |
|---|---:|---:|---:|---:|---:|
| 10% | 47 | 16,992 / 16,992 | 0 | 1 | 2.82×10⁻⁶ |
| 20% | 94 | 16,991 / 16,992 | 1 | 0.999998900 | 1.12×10⁻⁷ |
| 50% | 236 | 16,990 / 16,992 | 2 | 0.999999055 | 3.62×10⁻⁸ |

各組24行の標準抽出には交換箇所がなかった。[追加測定](evidence/phase-4c.2d/changed.csv) は該当する全192行を含む。20% の step 7 / block 45 / head 55 では64行の選択質量平均が 0.570703 → 0.571759、行別絶対変化の最大が 0.009958。選択だけを変えた FP64 Spark の出力差は相対 L2 0.001671、対 Dense は 0.038994 → 0.039031。実測 D 対 A は 0.001673。同一 D operand の Oracle に対しては 0.0000622、LSE 最大差 0.0000289 で合格した。50% の step 2 / block 48 / head 0 と block 49 / head 55 の質量平均変化は +0.0000388 と −0.00000891。10/50% は GPU 選択と FP64 での影響評価まで。

合成では 129 行の K の1要素だけを 1 の次の float にした対照で2行の選択が変わった。FP64 境界差は 1.65×10⁻¹⁰、FP32 では同点で小 ID が優先された。全負、全同値、境界同点、全選択、小形状は強制試験。実際の製品の最小行数、warm-up や step 判定を通過したことを意味しない。

## 4　代表の精度と質量

有効行だけで uᵢ=a·kᵢ/√128、m=max u、D=Σexp(uᵢ−m)、pᵢ=exp(uᵢ−m)/D とする。K̄=Σpᵢkᵢ、V̄=Σpᵢvᵢ、bias=log D+Σpᵢ(m−uᵢ)。これは丸め前の K̄ での logsumexp(u)−a·K̄/√128 と等価なエントロピーである。範囲の clamp はしていない。

| 統計 | 実モデル最大相対 L2 | 実モデル最大絶対差 | 合成最大絶対差 |
|---|---:|---:|---:|
| centroid / pool / anchor 各々 | 0 | 0 | 1.78×10⁻¹⁵ |
| K̄ | 1.11×10⁻¹⁵ | 1.14×10⁻¹³ | 7.11×10⁻¹⁵ |
| V̄ | 2.50×10⁻¹⁵ | 7.35×10⁻¹³ | 1.42×10⁻¹⁴ |
| bias 対 FP64 安定式 | 9.45×10⁻¹⁶ | 1.69×10⁻¹⁴ | 1.78×10⁻¹⁵ |
| bias 対 FP64 直接差 | 3.43×10⁻¹⁵ | 5.15×10⁻¹⁴ | 4.158883 |
| K̄ の FP16 変換と復元 | 0.00021104 | 0.06235 | 0.01546 |
| V̄ の FP16 変換と復元 | 0.00020931 | 0.12185 | 0.03078 |
| bias の FP32 変換 | 3.47×10⁻⁸ | 2.38×10⁻⁷ | 2.38×10⁻⁷ |

[合成統計](evidence/phase-4c.2d/synth-stats.csv) ・ [実モデル統計](evidence/phase-4c.2d/real-stats.csv)。最後の3行は GPU の丸め前値を分母とした。eKS の CPU 参照との差は0件。実モデルでは変換後の代表 K/V も CPU 生成と一致した。K が相殺する ks_only は Q/K/V の指数が0で、代表2個だけ eKS≠0。境界試験では正負の行指数、subnormal、32 と 2⁻¹⁰ の両隣を含めた。

- [cancellation](evidence/phase-4c.2d/synth-anchor.csv) は Q/K の全成分が 2³² の統計単体試験。等しい大きな logit では直接差が log 64 を失う。GPU と安定式は log 64 = 4.158883 を維持した。1行なら0、1行支配では0に近づく。観測した範囲違反は0件。実モデルでの2つの CPU 式の最大差は 5.06×10⁻¹⁴。
- [q=a の検査](evidence/phase-4c.2d/real-anchor.csv) は最大行の K を引いてから log 質量差 δ を求め、|expm1(δ)| と |exp(δ) V̄−V̄参照| の最大を比較した。後者は元タイルの質量で割った加重 Value の差。実モデルで生成直後は 4.09×10⁻¹⁴ と 4.60×10⁻¹²、operand 変換後は 0.007884 と 1.6344。合成では順に 1.50×10⁻¹⁴ と 2.49×10⁻¹⁴、0.02138 と 0.03079。代表の生成誤差よりも operand 変換の影響が大きい。
- 追加の合否しきい値は設けていない。今後の統計比較では相殺で相対誤差が発散するのを避けるため、加算項の絶対値和に FP64 の γₙ = nu/(1−nu)、u=2⁻⁵³ を掛けた前進誤差上限を候補にする。内積・exp・log の誤差伝播と FP32 化の丸めを別に検証してから採否を決める。

## 5　Attention の局所条件と近似差

[4C.1 Oracle](evidence/phase-4c.1/oracle.py) に GPU の実際の mask、代表、bias、指数と half を渡し、元座標へ戻して選択行と未選択代表を一括 Softmax した。相対 L2 ≤ 0.002、cosine ≥ 0.99999、最大絶対差 ≤ 0.01 × max(1,参照ピーク)、自然対数 LSE 最大差 ≤ 0.01 を各群に適用した。参照が全零なら従来通り完全なゼロ出力と LSE を判定する。

| 同一 operand | 合格 / 全群 | 最大相対 L2 | 最小の定義済み cosine | 最大絶対差 | 最大 LSE 差 |
|---|---:|---:|---:|---:|---:|
| [合成 D](evidence/phase-4c.2d/synth-attention.csv) | 1,627 / 1,628 | 1 | 0.999999966 | 0.004691 | 0.002350 |
| [実モデル D](evidence/phase-4c.2d/real-attention.csv) | 216 / 216 | 0.00081860 | 0.999999892 | 0.093249 | 0.001630 |
| 実モデル全選択 | 216 / 216 | 0.00081860 | 0.999999892 | 0.093249 | 0.001630 |
| 既存 Dense | 216 / 216 | 0.00081905 | 0.999999892 | 0.093249 | 0.001630 |

[合成の全行検査](evidence/phase-4c.2d/synth-coverage.csv) は手計算、63/64/65、127/128/129、734、1,140、4,097、30,950 行、ほか指数・選択対照。全尺は全56 heads から各24行を層化抽出、他は全行を数値比較した。D の全出力・LSE は合成12,149,146行、[実モデル](evidence/phase-4c.2d/real-coverage.csv) 1,114,200行が有限、padding 計12,814行の上書きなし。合成の合格群に限る最大相対 L2 は 0.00059206。

### 未達の再現と限界

[edge の head 2](evidence/phase-4c.2d/synth-attention.csv) は129行。Q=32、K は先頭が32、残りは−32で有効成分は1つ。先頭の V がゼロで、非ゼロ V の logit は最大より約181低い。FP64 出力ピークは 1.598988×10⁻⁷⁷。FP32 の最小正 subnormal 2⁻¹⁴⁹ より小さく、最終出力を正しく FP32 に丸めてもゼロとなる。実際には確率の half 化でも消える。相対 L2=1、cosine 未定義、LSE 差 1.55×10⁻⁶。絶対値の条件を満たしてもこの群は不合格である。

[追加対照](evidence/phase-4c.2d/limits.py) で同じ head を単独にした tiny は A、D、全選択でも同じ未達。先頭 V だけを1に変えた unit は3条件とも相対 L2=0。[比較値](evidence/phase-4c.2d/limits-check.csv) ・ [policy](evidence/phase-4c.2d/limits.csv)。tiny も全 policy が受理した。既存の確率診断は V peak 換算の絶対誤差を評価し、この相対精度の喪失を検出しない。補足3失敗は同じ原因の再現として主表から分離した。現在の FP32 出力でこの参照に対する相対 L2 条件を達成できない。非ゼロ分子の消失検出、診断専用の高精度参照、必要なら出力表現の変更を別途レビューする。判定からの除外や閾値変更は行わなかった。

### 対 Dense の実モデル近似差

[実モデル個票](evidence/phase-4c.2d/real-quality.csv)。元 FP32 を使った FP64 Dense に対する組別相対 L2 の中央値。中央2列は元の Q/K/V で選択と代表の生成元だけを変え、実測 D は量子化と Attention の計算差も含む。映像の全体と内訳は重複する。

| 対象 | 抽出行 / 組 | CPU 生成 | GPU 生成、丸め前 | 実測 D | 選択質量中央値 |
|---|---:|---:|---:|---:|---:|
| 全映像 | 9 | 0.017169 | 0.017169 | 0.017120 | 92.58% |
| 純 Sparse 映像 | 7 | 0.019385 | 0.019385 | 0.019394 | 90.46% |
| 混合 sink の映像 | 2 | 5.83×10⁻¹⁵ | 5.83×10⁻¹⁵ | 0.000300 | 100% |
| Text | 5 | 6.84×10⁻¹⁵ | 6.84×10⁻¹⁵ | 0.000369 | 100% |
| Sheet | 5 | 4.78×10⁻¹⁵ | 4.78×10⁻¹⁵ | 0.000340 | 100% |
| Audio | 5 | 8.19×10⁻¹⁵ | 8.19×10⁻¹⁵ | 0.000328 | 100% |

標準抽出では A と B/C/D の出力・LSE 差は0。FP64 内で選択を固定した代表生成だけの出力差は最大相対 L2 1.22×10⁻¹⁵、Q/K/V を変換済みに固定した代表 operand 化の追加差は 0.000132、LSE 差 0.000834。境界交換の影響は第3節の全該当行で評価した。全尺動画の生成品質は判定していない。

## 6　Dense と strict の直接比較

[dense.cu](evidence/phase-4c.2d/dense.cu) は [既設ライブラリ](evidence/phase-4c.2d/dense-build.log) の compat::plan と attend を呼ぶ。全条件で同じ固定順の変換済み FP32、scale=1/√128 の float、同じ可視範囲、非 causal。Raw の norm と RoPE は空。Dense と全選択では全 key が可視。20% では同じ全域を選択行と補集合に分けた。

| [Dense](evidence/phase-4c.2d/dense.csv) / [Spark](evidence/phase-4c.2d/real.csv) | normal 受理 | diagnostic 受理 | strict 受理 | 新規 strict 拒否 |
|---|---:|---:|---:|---:|
| 既存 Dense | 36 | 36 | 0 | 比較元 |
| 全選択、代表なし | 36 | 36 | 0 | 0 |
| A 20% | 36 | 36 | 0 | 0 |
| D 20% | 36 | 36 | 0 | 0 |

各条件36組。admission / warnings は全組で normal 0 / 0、diagnostic 0 / 80、strict 80 / 0。80 は conversion_loss 16 と precision_loss 64 の OR。全選択・A・D の診断は段階ごとに別の device status に書いてから合成した。D は fast 31、semantic 5、Dense fallback 0。Dense は既存実装の最終 status を直接記録し、個別原因は共通の変換 kernel の再実行から特定した。

- [変換診断](evidence/phase-4c.2d/real-loss.csv) では元 V の相対差 > 2⁻¹⁰ が全36組、計681要素。絶対差 > 0.001 も全組。Q/K の変換最大絶対差は 0.02954 / 0.0625、誤差上限による bit 64 は全組。計算中の score 復元 overflow、生成統計の異常 bit は実モデルで0件。
- A と D の代表 V は14組計18要素で相対差を超え、全36組で絶対差が超過した。代表の誤差上限も36組で bit 64。Exact の確率診断は全選択・A・D の30組、統合時の合算診断も A・D の30組で bit 64。これらは同じ組に重なる。合算診断の発火だけで代表確率単独の超過とは判断できない。
- [P16 の独立対照](evidence/phase-4c.2d/probability.csv) は FP64 の running max と分母を固定し、確率丸めの寄与だけを再構成した。Dense は高速 K128、補正 K64。全選択は K64。組別相対 L2 最大は両者とも 5.79×10⁻⁵。A と D は Exact 5.79×10⁻⁵、代表 1.10×10⁻⁵、合計 5.79×10⁻⁵。既存 Dense では準備で strict 拒否すると後段を省き、診断でも全指数0の高速 head は再計算しない。未実行段階に実測 bit 0 を割り当てていない。

[数値 policy 回帰](evidence/phase-4c.2d/policy.csv) 75件と [統合異常](evidence/phase-4c.2d/faults.csv) 9件は4C.2Cと同一。新規 [27件](evidence/phase-4c.2d/invalid.csv) は Q/K/V 非有限、score NaN/Inf、範囲 overflow、負 ID、count 破損、重複を各 policy で拒否した。演算異常の途中で他の診断が立つ場合がある。異常注入専用の不正な1タイル起動は [host で拒否](evidence/phase-4c.2d/guard.log)。初回の再試行で異常注入と正常例が出力名を共有したため専用ディレクトリに分けた。[再実行](evidence/phase-4c.2d/repeat-check.log) は全尺を含む7条件で各18ファイルが一致した。

## 7　全尺相当の時間とメモリ

Batch 1、30,950×56×128、20%＋sink。合成入力で2回 warm-up 後11回の CUDA Event 中央値、単位 ms。[反復記録](evidence/phase-4c.2d/bench.csv) ・ [全段階集計](evidence/phase-4c.2d/performance.json)。Routing は centroid から補集合まで、生成は同じ開始点から代表の FP64 加重和と bias まで。本体は Exact と代表の統合。付帯は各反復の合計から本体を引いた値の中央値。合計は validate 前の初期化から finish までの一続きの Event 実測である。

| 条件 | Routing | 代表生成 | 代表変換 | QKV 変換等 | Exact | 統合 | V 復元 | 本体 | 付帯 | 合計 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 指数0 | 5.937 | 3.481 | 0.111 | 24.625 | 219.955 | 42.653 | 0.094 | 262.654 | 43.653 | 306.326 |
| V のみ | 5.939 | 3.479 | 0.112 | 25.655 | 220.060 | 42.650 | 2.406 | 262.711 | 47.001 | 309.766 |
| 全 head Q 補正 | 5.940 | 3.479 | 0.112 | 24.906 | 515.417 | 48.028 | 0.094 | 563.466 | 43.893 | 607.318 |
| 全 Q/K と代表 K 補正 | 5.938 | 3.480 | 0.114 | 25.241 | 514.704 | 48.099 | 0.094 | 562.825 | 44.356 | 607.341 |
| 混在 28 / 28 | 5.941 | 3.481 | 0.112 | 25.527 | 368.287 | 45.380 | 1.223 | 413.700 | 45.726 | 459.477 |
| 同じ混在、diagnostic | 5.939 | 3.480 | 0.427 | 35.604 | 633.140 | 46.938 | 1.223 | 680.080 | 56.068 | 736.154 |

指数0で centroid 1.250、pool 1.270、anchor 0.063、score 1.865、Top-K 1.375、補集合・検査 0.116。連続した生成区間は 9.419、反復ごとに別区間の代表変換を加えた中央値は 9.529。ほかに初期化・入力検査 4.239、出力・担当検査 1.458、finish 3.705。V 復元はゼロ指数時も空起動する。診断時は変換列に各誤差上限の計算を含む。

CPU 読込み 2,068、割当 98.38、H2D 等 235.11 は最初の full ジョブの一度限りの wall。後続ジョブの割当は約5 ms。入力は既に固定順で CPU Reblock 時間を含まない。終端 Event の host 待ちは 308.26 ms で GPU 処理や計時前の番兵設定と重なる。status と担当の D2H は 0.025 ms。いずれも GPU 合計には加算しない。検査用 O や中間値の保存は別実行。

4C.2C の指数0本体 255.883 ms に対して +6.771 ms。前回の add_summary 35.669 ms に対し、今回は GPU 指数に対応する共通の merge_scaled で 42.653 ms。全体では 290.096 → 306.326 ms。V のみでは 293.797 → 309.766、全 head Q 補正では 599.202 → 607.318、混在では 450.204 → 459.477 ms。指数0での統合の負担を残している。

[4B の付帯費用モデル](spark-design.md) の約13 ms は目安。今回の9.529 ms を300 block に掛けると約2.86秒になる。単純な動画の短縮量にはならない。[4A](phase-4a-report.md) への反映では疎区間の本体を置き換え、H には生成・再配置・Reblock・変換・同期等の差分から旧前処理費を引いて入れる。統合は本体に一度だけ含める。実製品での全尺 wall は未測定。

### Scratch と VRAM

[内訳](evidence/phase-4c.2d/memory.json) ・ [cudaMemGetInfo](evidence/phase-4c.2d/bench.memory)。単位 MiB。反復用の独立検証版で、未使用時の最小プレースホルダを含む。

| 領域 | 容量 | 寿命 |
|---|---:|---|
| centroid / pool / anchor | 26.469 / 26.469 / 0.055 | 最初の2つは score 後、anchor は代表生成後まで |
| FP32 score または int32 ID | 50.042 | 同じ領域を選択中に上書き。Exact まで ID を保持 |
| count / 有効長 / 補集合 | 0.103 / 0.002 / 1.654 | count と補集合は統合まで |
| FP64 代表 K/V、bias | 54.250 / 0.212 | 生成検査と変換まで |
| FP16 代表 K/V、FP32 bias、eKS | 13.563 / 0.106 / 0.106 | 統合まで |
| FP16 Q/K/V、指数 | 1,270.500 / 13.223 | 最終使用と復元まで |
| 独立出力 stage | 847.000 | 計測用 FP32 入力を保存し finish まで保持 |
| 診断専用 | 60.353 | 診断実行のみ。変換誤差・確率誤差など |

還元の追加 global scratch は0。共有メモリは CTA 当たり代表生成1,056 B、選択1,104 B、補集合64 B。選択 ID を uint16 にすると25.021 MiB だが現行の Attention には int32 が必要。[全幅の展開対照](evidence/phase-4c.2d/ids.csv) は 0.111 ms、出力を別確保すれば展開時に計75.064 MiB となる。今回は直接 int32 へ書いた。選択検証時のみ別に score を保存する。

normal / diagnostic の scratch は 2,303.755 / 2,364.107 MiB。入力、独立出力、LSE 等を含む割当は 5,696.234 / 5,756.586 MiB、空き容量差は 5,712 / 5,774 MiB。前回 normal の scratch から +約107.45 MiB で、主因は FP64 中間値。将来は score 完了後に centroid と pool の領域を代表の一部に再利用できる。製品の staged Q 共用、W4A16、他アプリと共存できるピークは未検証。

## 8　GPU カウンタと回帰

[検証済み実行ファイル](evidence/phase-4c.2d/provenance.log) の合成入力だけを、限定 sudo・共通 lock・専用 TMPDIR で Nsight Compute 2025.2.1 に渡した。clock-control none、cache-control all、kernel replay。全尺各1起動、means の2回目を pool とした。[120 指標](evidence/phase-4c.2d/counters.csv)。表の DRAM は十進 MB、eligible は scheduler あたりの warp 数 / cycle。

| 対象 | occupancy % | eligible | long scoreboard % | DRAM 読 / 書 | L2 hit % | shared % |
|---|---:|---:|---:|---:|---:|---:|
| centroid | 94.78 | 0.22 | 53.15 | 887.4 / 28.6 | 3.04 | 0.16 |
| pool | 94.80 | 0.22 | 53.20 | 887.4 / 28.6 | 3.04 | 0.16 |
| anchor | 6.23 | 0.05 | 83.63 | 27.1 / 1.45 | 0.29 | 0.01 |
| score | 98.78 | 2.17 | 10.22 | 55.5 / 59.9 | 96.92 | 88.29 |
| Top-K | 98.59 | 0.56 | 2.18 | 52.5 / 13.2 | 41.12 | 17.19 |
| 補集合 | 83.96 | 1.36 | 25.02 | 14.1 / 2.58 | 25.42 | 24.00 |
| 代表生成 | 73.88 | 0.28 | 86.17 | 2,662.5 / 56.6 | 2.24 | 10.53 |
| 代表変換 | 94.01 | 2.37 | 52.68 | 55.7 / 14.2 | 23.23 | 20.11 |

代表生成は内積と加重和で K を2回、V を1回読む。long scoreboard が高く、再読込みと待ち時間が改善候補。score は shared の使用率が高い。Top-K と補集合の shared atomic wavefront は各5,291,121 / 1,521,217。global atomic と reduction の要求は対象起動で0。発行数だけで histogram 競合の寄与は決められない。全体では Exact と統合の時間が大きく、補正付き Exact と診断の再計算が重い。

- 生成側の計測対象8起動の Tensor pipe、HMMA、local 命令は0。[SASS](evidence/phase-4c.2d/sass.log) では既存 Attention の6実体に HMMA.884.F32 があり、未起動の add_summary も含む。SM70 の [28実体](evidence/phase-4c.2d/spills.json) と [展開対照](evidence/phase-4c.2d/id-spills.json) の hot/cold spill は0。nvcc は古い arch の将来廃止を警告した。
- [Sanitizer](evidence/phase-4c.2d/sanitize.log) は部分タイル・指数境界・負の同点・異常 ID・非有限・overflow で memcheck、initcheck、synccheck 各0 errors、racecheck 0 hazards。固定 mask を使う A は [47条件](evidence/phase-4c.2d/regression.csv) で延べ17,398,804行の O/LSE が4C.2Cとビット一致。うち従来の指数0は10,463,424行。D の反復と混在 head の担当も照合した。
- [Oracle 8件](evidence/phase-4c.2d/oracle.log)、[Summary 4件](evidence/phase-4c.2d/summary.log)、既設 Release の [CPU 13件](evidence/phase-4c.2d/cpu.log)、[volta_component](evidence/phase-4c.2d/focused.log) は合格。製品は再ビルドしていない。[perf_lint](evidence/phase-4c.2d/lint.log) は違反0。style_scan は増分対象0で、新規独立コードの全面検査には数えない。GPU 使用量は開始736 MiB、[終了704 MiB](evidence/phase-4c.2d/final.log)、実験プロセス残留なし。常駐ジョブは停止していない。

## 9　レビュー事項

1. 既存 FP32 出力と極小の非ゼロ参照に対する相対誤差契約の両立は未解決。strict の受理と局所条件の合否は別々に監査する。実モデルの厳格な受理率と Q/K/V 変換損失も継続課題。
2. 承認後の 4C.2E は固定入力 D を対照に、Reblock の置換・逆写像、行指数の追随、cache の再利用条件と破棄、再計算を強制できる試験を推奨する。丸め境界で変化した全行と混合 sink の別集計を維持する。
3. 4C.2F 以降で補正の粒度、指数の先読み・共有、Exact と代表適用の融合、診断再計算、局所性と中間領域の寿命を比較する。共有 DiT、GPU Reblock、CUDA Graph、全尺生成には進んでいない。ChatGPT による技術レビューと依頼者の承認を待つ。
