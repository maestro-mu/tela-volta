# Phase 4C 以降の開発・受入計画

基準は v0.1.0 `3a664079bd522853fb722d61335f62cb15504358`。[Phase 4A](phase-4a-report.md) の通常 CLI 3回、メディアと latent の hash、[既存数値未達](../ref2va/phase-3b.3-8d-report.md) を固定する。以下は1名の CUDA/C++ 開発者の実作業人日で、レビュー待ち・追加 model 取得・未承認の環境整備を含まない。[4C.1](phase-4c.1-report.md)、[4C.2A の独立試験](phase-4c.2a-report.md) に続き、[4C.2B の Summary 統合と実モデル調査](phase-4c.2b-report.md)、[4C.2C の指数補正と数値 policy](phase-4c.2c-report.md)、[4C.2D の GPU Routing と Summary 生成](phase-4c.2d-report.md) を独立経路で実施。4C.2 は下記の6段階に分ける。分割前の合計見積りは6–10日で、段階ごとの再見積りは未実施。[4C.2E-0](phase-4c.2e-report.md) の追加対照に続き、[4C.2E-0B](phase-4c.2e-0b-report.md) で PV を独立検証した。[4C.2E-0C](phase-4c.2e-0c-report.md) の選択的 FP64 補償加算は広域 334 条件を同一 operand 参照で満たした。[再開承認](phase-4c.2e-restart.md) を受け、[4C.2E-1～8 の独立実装と検証](phase-4c.2e-report.md) を実施した。依頼者の 4C.2E 承認を受け、[4C.2F](phase-4c.2f-report.md) で独立経路を最適化した。4C.2F 承認後、[4C.3](phase-4c.3-report.md) で共有 DiT に統合した。依頼者の 4C.3 承認後、[4C.4](phase-4c.4-report.md) で全尺 Ref2VA を評価した。2026年12月15日、依頼者が生成動画を視聴し、今回の入力での実用性を承認した。Phase 4C は完了。[4D.1](phase-4d.1-report.md) では独立ベンチマークで CTA 配置を評価し、現行の query 優先配置を維持する。4D.1 の承認後、[4D.2](phase-4d.2-report.md) で K128 の内部最適化と K64 fast を独立評価した。依頼者の 4D.2 承認後、[4D.3](phase-4d.3-report.md) で K/V 配置を独立比較した。依頼者の 4D.3 承認後、[4D.4](phase-4d.4-report.md) で 3 方式を統合して全尺を再測定した。Phase 4D は技術レビューと [CI 再実行](https://github.com/maestro-mu/tela-volta/actions/runs/49697290587) を終え、依頼者が承認した。承認済みの `d46925d71b0a2808ec1f7097602846dd65edfbb7` を基点に [4E](phase-4e-report.md) で V 変換を並列化した。4E は技術レビュー、CI、依頼者承認を完了した。

`fc27a8bf1c3ce30438bc68283c04e31ccad1c685` を基点に [4F.1A](phase-4f.1a-report.md) で SM70 の W4A16 方式Aを独立検証した。4F.1A の技術レビューと依頼者承認を完了した。`a6666401da57799fdaba54009a2f1dbb50149219` から [4F.1B](phase-4f.1b-report.md) で H3 の製品経路に統合し、依頼者承認を得た。`f39b485e21f3b87d5bd78c9c5598e6245e9b3e30` から [4F.1C](phase-4f.1c-report.md) で全層を変換して計測した。技術レビューと依頼者の視聴判定待ち。

| 段階 | 目的・主な変更箇所（native/src 以下） | 実装・成果物と review gate | 人日・予想効果／切戻し |
|---|---|---|---|
| 4C.1 | [Spark](spark-design.md) の CPU reference と mask-only L0。既存 plan/layout、tests/l0 相当の独立 harness | FP64 Gram/Cholesky、置換・tie、sink と端、summary mass を決定論的に出力。固定1Cat H3 sparse＋CUTLASSで選択 tile のみの対照。mask、ID、補集合、行写像と自然対数 LSE を照合 | 3–5日。モデル性能は未定。独立 executable を除外できる |
| 4C.2A | Mask-only Attention の FP32 出力と自然対数 LSE。独立 SM70 L0 | 同一選択 ID で固定 1Cat K64 の FP32 accumulator を直接出力。指数0の同一 operand で FP64 Oracle、全選択 Dense、従来 FP16 と照合。Event、資源、Sanitizer、可能な範囲で counter を記録 | [測定結果](phase-4c.2a-report.md)。製品は既存 Dense を維持 |
| 4C.2B | Summary 付き Sparse Attention | 固定 mask と CPU 生成の代表 K/V・質量補正で、未選択 tile を一度だけ同じ online softmax に統合。sink、端、補集合、FP64 Spark の出力と LSE を確認 | [独立試験](phase-4c.2b-report.md)。Mask-only 対照を保持。共有 DiT は Dense のまま |
| 4C.2C | Dynamic-range scaling と数値 policy。compat の変換・診断境界 | Q/K 行指数、V head 指数、mixed head、非有限・精度損失を strict / diagnostic / normal ごとに照合 | [独立試験](phase-4c.2c-report.md)。実モデル normal 36/36、strict 受理 0/36。製品は Dense を維持 |
| 4C.2D | GPU Routing と Summary 生成。固定 permutation の独立 SM70 経路 | CPU/GPU 生成の4経路、同一 score 選択、代表、指数、既存 Dense との policy 比較 | [実測](phase-4c.2d-report.md)。指数0で Routing 5.937 ms、代表生成 3.481 ms。実モデルでは Dense と Spark 3条件とも strict 0/36。製品は Dense を維持 |
| 4C.2E | [SM70 Reblock・Cache・固定 k15 の接続](phase-4c.2e-report.md) | [再開条件](phase-4c.2e-restart.md) により独立試験を再開。通常合成 1,628、固定実モデル各 216、当初 12、GPU 置換各 216 群合格。広域 k15 未達 123/334、追加 14/14 未達、実モデル strict 受理 0/36 を保持 | FP64 再計算 47.260 ms、先読み込み平均 23.653 ms/block は目安 12 ms 超。4C.2F の独立検証へ継続 |
| 4C.2F | [統合カーネルの性能・数値検証](phase-4c.2f-report.md) | 固定 k15・FP64・直接転送の全尺相当平均 293.556 ms/block、P 28.55 TFLOP/s、推定差分 H 2.879 秒、プロセスピーク 6,594 MiB。既知未達維持、hot spill 0、Sanitizer 16 件合格 | Reblock 平均 19.191 ms。依頼者承認済み。4C.3 の独立比較基準 |
| 4C.3 | [共有 DiT への SM70 Spark 統合](phase-4c.3-report.md)・[検証記録](evidence/phase-4c.3/README.md) | Dense 既定。`--spark on` で eager を選択。行 stride 3×width、FP64 射影、固定 k15、直接転送と作業領域共用。合成と短尺で Dense 100、miss 150、hit 150 を確認。CLI/API の短尺 Dense は基準とバイト一致 | 局所数値の新規未達 0。広域の既知未達を保持。31,744 行上限。依頼者承認済み |
| 4C.4 | [実 Ref2VA 全尺の評価](phase-4c.4-report.md)・[計測個票](evidence/phase-4c.4/README.md) | 640×1152、141 frame、LCM 8。通常 CLI は Dense 452.705 秒（3 回平均）、Spark 全再計算 353.300 秒（1 回）、Cache 有効 347.863 秒（3 回平均）。追加 seed で Dense と Cache を比較 | 主 seed の Dense 比で Cache の最終相対 L2 は video 0.2164、audio 0.1089。再計算のみでも暫定目安を超過。依頼者の視聴に基づき 4C 承認。Dense 既定を維持 |
| 4D.1 | [Dense の CTA 配置と L2 局所性](phase-4d.1-report.md)・[実測値](evidence/phase-4d.1/README.md) | K128 のまま現行を含む 8 配置を比較。全尺中央値は現行が最短で、通常 539.75 ms、補正 15 head 混在 935.49 ms。出力・LSE・指数・policy は現行と一致 | 独立試験のみ。製品変更と採用による短縮は 0。4D 全体の参考目標は 55 / 65 TFLOP/s |
| 4D.2 | [Dense のレジスタ生存と共有メモリ](phase-4d.2-report.md)・[個票](evidence/phase-4d.2/README.md) | 全尺通常 K128 は現行 539.94 → demand 529.72 ms。追加試験の direct は 527.73 ms、52.04 TFLOP/s。K64 fast は 633.07 ms で相殺の新規未達あり | 依頼者承認済み。query 優先 K128 demand が第一候補、direct が第二候補。K64 棄却。既定変更なし |
| 4D.3 | [K/V 配置と変換費用](phase-4d.3-report.md)・[個票](evidence/phase-4d.3/README.md) | FP16 変換で K だけ Head-major に直接格納。全尺の前後込みは demand 569.78 → 565.01 ms、15 head 混在 971.17 → 958.18 ms。追加 scratch 0 B。短尺に一貫した利点なし | 依頼者承認済み。全尺 B を統合候補とし、別バッファ複製、V のみ、K/V 両方は見送り。独立比較のみ |
| 4D.4 | [製品統合と全尺評価](phase-4d.4-report.md)・[個票と再現](evidence/phase-4d.4/README.md) | H3 DiT の検証済み 30,950 行で Demand-K を選択。通常生成平均は Dense 453.891 → 444.414 秒、Spark＋Cache 349.171 → 346.845 秒。方式内で 4C.4 の出力と一致、追加 scratch 0 B | 4D 完了、依頼者承認済み。短尺は Legacy、Spark の既定と数値未達は維持 |
| 4E | [V 変換の製品統合と全尺評価](phase-4e-report.md)・[個票と検算](evidence/phase-4e/README.md)・[設計](v-quantization-design.md) | 256 行以上を 128 行単位で並列化。旧 V 切戻しとの同日比較で Dense 443.208 → 435.748 秒、Spark＋Cache 346.062 → 343.413 秒。数値 2,124 対、通常生成 25 本が各基準と一致 | FP16 V の領域を再利用し追加 scratch 0 B。既知の数値未達を維持。4E 完了、依頼者承認済み |
| 4F.1A | [W4A16 方式Aの独立検証](phase-4f.1a-report.md)・[コードと再現](evidence/phase-4f.1a/README.md)・[測定表](evidence/phase-4f.1a/summary.csv) | V100 の4射影、M=4096/2278。合成 W4 の全 388,355,072 要素で FP64 に対する形状別相対 L2 は最大 0.00027411。低rank の途中 underflow を指数補正で修正 | 承認済み。格納差 −8.563 GiB、全体ピーク −3.820 GiB、Dense 時間 +2.59%（再外挿 +2.26%）は試算 |
| 4F.1B | [W4A16 の製品統合](phase-4f.1b-report.md)・[再現手順](evidence/phase-4f.1b/README.md)・[測定表](evidence/phase-4f.1b/summary.csv) | main 50 block の格納と実行、Refiner W8、Condition W16。Eros は block 0 のみ試作し、実装の相対 L2 は最大 0.00009915、再量子化差は最大 0.02975。W8 への切戻しと同一 binding の再試行を検証 | 全常駐で −8.5625 GiB、主積 77.71～82.91 TFLOP/s、射影の全尺外挿 +10.12 秒。依頼者承認済み |
| 4F.1C | [Eros-Max 全層 W4](phase-4f.1c-report.md)・[再現手順](evidence/phase-4f.1c/README.md)・[試験動画一覧](evidence/phase-4f.1c/movies.csv) | 全200射影を変換。低 rank の積の下限に対して指数を補正。全尺3入力×2方式で最終 latent の暫定基準は未達。W8 を維持 | 常駐 −8.5625 GiB。Dense の全工程ピーク −3.232 GiB、時間 +2.58%。Spark＋Cache では −3.252 GiB、+3.09%。技術レビュー・視聴判定待ち |
| 4F.2 | Qwen3-VL 32B INT8 LM の部分常駐・Layer streaming。models/qwen3vl/f32.cpp、qwen3vl.cpp | Vision と LM の既存 Ring を活用。全層常駐と FP32 TextStates、品質、ピーク、処理時間を比較 | 設計時に見積もる。全層常駐に戻す |
| 4F.3 | DiT W4A16 と LM streaming を併用した他 GPU アプリとの共存評価 | 追加 4 / 6 / 8 / 12 GiB で確保余裕・断片化・同時演算の競合と生成品質を比較 | 設計時に見積もる。各機能を個別に戻して切り分ける |
| 4F.4 | W4A16 Dequantization fusion | 方式A の実測を基に要否を判断。group 別 oracle で方式Bの M=4096/2278、必要なら C の固定 CUTLASS iterator の layout/ライセンスを確認 | B追加8–15日、C調査2–4日。FP16 展開領域最大294 MiB。方式Aを保持 |
| 4G | GEMM 入出力 pack/finish。nn/f32/linear.cpp、nn/f32/mlp.cpp、kernels/linear/compat/a16.cu | 合成 FC1/FC2→実4形状。共有する FP32 入力を再利用できる寿命だけで pack を共有、次に finish/bias/gate の中間の往復を減らす。指数・丸め・status の時点、失敗後再試行を照合 | 4–8日。16.044＋11.111秒が当該範囲の理想上限。改善率は未測定。既存 epilogue に切戻し |
| 4H | Video VAE。models/h3/video_vae_fp16.cpp、video_vae_plan.h、kernels/video_vae_attn.cu | decoder の tile と attention/GEMM 別計時。重複 tile の寿命短縮・layout 変更を個別に検査。境界 frame と overlap blend、FP16 state、RGB/PCM、peak を比較 | 4–8日。31.632秒全消去が上限、decode を1.5倍なら10.54秒短縮。旧 decode plan に戻す |

上から承認済み順位どおりに審査する。4E の小規模さだけを理由に優先順位は変更しない。CUDA Graph は4Aで loop 空白0.155秒、copy/memset 0.037秒。status のタイミングを変える作業をこの計画のクリティカルパスに置く根拠はない。

## 4C.2D 追補から 4C.2E 再開までの判断履歴

実モデル同一 operand は全216群が合格。旧合成の未達 1 群と別表 tiny の 3 条件は、[承認済みの独立 Oracle 判定](phase-4c.2d-acceptance-addendum.md)で FP32 表現限界に分類。非ゼロの FP64 参照を最近接・偶数丸めで FP32 へ変換して全成分がゼロとなる場合に限り、出力全零、有限性、構造、最大絶対誤差と LSE を要求し、相対 L2 と cosine は観測値とする。数学的全零は別分類。通常域は元の FP64 参照と従来の全条件を維持する。

[境界試験](evidence/phase-4c.2e/acceptance/boundaries.json) は 45 件すべて期待どおり。[実機対照](evidence/phase-4c.2e/acceptance/attention.csv) は 12 条件中 8 条件で FP32 に残る非ゼロ出力を消失した。FP16 確率丸めの影響を Exact と Summary の両方で測定した。この記録と判定器を保全した。

[4C.2E-0B](phase-4c.2e-0b-report.md) では Dense でも同じ消失を再現した。Spark の固定 2¹⁵ 倍は 12/12、合成 1,628/1,628、実モデル 36 組の 20% と全選択で各 216/216。指数0の本体は従来 262.752 ms、固定 263.454 ms、FP32 PV 874.821 ms。広域 334 条件では FP64 の相殺も別途検算すると k=15 が 123 件、FP32 が 14 件未達。strict の受理と数値合格は個別に扱う。[先行研究](pv-precision-research.md) と [独立対照](evidence/phase-4c.2e-0b/README.md) をもとに、k=15 を基準に補正範囲、相殺、FP32 の指数限界をレビューする。製品 Dense、policy、閾値、走査順は変更しない。方式決定と GPU Reblock 再開には ChatGPT の技術レビューと依頼者の承認が必要。

[4C.2E-0C](phase-4c.2e-0c-report.md) では QK も再計算する行単位の FP64 補償加算で旧 12 件と広域 334 件を同一 operand 参照で満たした。GPU logit 固定では表現限界の 1 件が未達。追加 14 件では相殺の見逃し 4 件と非全零 subnormal の限界 1 件が未達。実モデルは各モード 1,114,200 行中 1,000 行が発動し、比較 1,851 行で補正前の未達は 0。全尺の合成例では全行を選ぶ場合もある。固定 k=15 は独立試験の高速基準、FP64 は対照として保持する。[保証範囲案](pv-numerical-contract.md) の審査では固定 logit と同一 operand の区別、見逃し、発動上限と費用、strict の継続課題を扱う。製品採用と Reblock の実装は未承認。

実モデル36組の normal と diagnostic は既存 Dense、全選択、CPU と GPU が各々生成した20%の全条件で受理。strict は各36組を拒否した。V の変換に加え Q/K の誤差上限、代表変換と確率丸めの診断を個別に扱う。しきい値を維持し、strict の改善を別途審査する。

[4C.2E-R0](phase-4c.2e-restart.md) で依頼者が独立実装の再開を承認した。上記 0B・0C の停止判断は当時の記録として残す。[検証証拠](evidence/phase-4c.2e/reblock/README.md) では 36 組の同一論理 query、同じ score に対する分割、FP64 参照との差、直前 step のみ再利用する 50 block の機能試験と接続時間を分離した。保存済み step 2 と 7 では連続 step の品質を評価できない。次のレビューでは score の反復読出し、FP32 射影の同点差、作業領域共用、直接転送と先読みの選択を扱う。製品の Dense と共有 DiT は維持する。

[4C.2F の独立検証](evidence/phase-4c.2f/README.md) で tile 単位の Q/K 指数補正、Exact と Summary 適用の融合、診断の非担当 PV 省略を比較した。Reblock での K 再読込みを減らし、作業領域と後段の配置変換を共用した。4C.2F では実モデルの連続 step は未観測。[4C.3](phase-4c.3-report.md) で製品の行 stride、同期、常駐量を含むメモリ予算、off 時の短尺回帰を検査した。[4C.4](phase-4c.4-report.md) では Spark のプロセス最大 27,514 MiB、GPU 全体 28,527.8 MiB を測定した。再利用で DiT 中の製品 pin が 323 MiB 増えた。

4C.4 は固定マグ 1 入力・2 seed の範囲。主 seed の全再計算と Cache は step 2 まで latent が一致した。最初の hit から差が生じ、最終相対 L2 は両者間で video 0.1906、audio 0.0833。局所数値の契約と下記の暫定案は維持する。新しい連続 step の Q/K/V は取得していない。必要時は同一入力での影響を分ける限定観測案を別途審査する。4C.4 報告時点の保留は、依頼者による完成動画の視聴で解消した。Spark の最終 latent の相対 L2 と cos は暫定基準を満たしていない。視聴による実用性の承認後も局所演算の数値契約を維持する。他の入力・モデル・動きの大きい場面への一般化は未検証。Dense、Spark、Reblock Cache の既定値を変更しない。

## 4C.2F 以降で比較するメモリアクセス局所性

[4C.2A の追加対照](phase-4c.2a-report.md) では全非 sink query の選択 ID を共通にすると、同じ HMMA 数で 219.598 → 158.710 ms、DRAM 読出し 85.520 → 5.683 GB、L2 hit 38.63 → 98.10%、long scoreboard 44.08 → 12.04% になった。参照する key が変わるので、この対照を製品に採用せず、27.73% を短縮見込みにも含めない。

4C.2F または後続の Attention 最適化で、各 query の選択集合、ID の走査順、各 K tile 内の演算順、sink と補集合を固定したまま次を比較する。4C.2C の selected でも DRAM 読出し増加と L2 hit 低下を観測した。4C.2F では下記のうち選択の共通性による CTA 配置、head 順、sink 集約、ID 共有と Summary の再利用を比較した。K/V の物理転置は未測定。

1. head 内で選択 ID の重なりが大きい query tile を近くに配置する。CTA の論理番号から元 query への写像だけを変更する案と、head を走査する順序の変更を分ける。
2. 選択 ID 列の格納順、head 別 K/V 配置、共通の sink key、Summary K/V と bias の再利用を個別に試す。ID と物理アドレスを対応付け、元の出力行に戻す。
3. CUDA は CTA 実行順を保証しない。同一入力で出力と LSE の bit 一致を先に確認し、通常 Event と counter replay を分離する。並べ替え、グループ作成、追加 buffer、転送・逆写像込みの時間とピークを、L2 hit、DRAM bytes、stall、HMMA と併記して採否を決める。

## 4F の共存目標と判定順

4F.1C の全層実測で [性能・VRAM の暫定3目標](evidence/phase-4f.1c/performance.json) を満たした。W4 では全体のピークが Qwen の 24,184 MiB に移った。保存 Request だけのピークは 11,328 MiB であり、全工程の共存余裕はこれより小さい。最終品質の判断は保留し、W4 は明示指定のままとする。

別プロセスで実際に書き込んだ領域を保持し、主条件 Dense W4 は [4 GiB](evidence/phase-4f.1c/reserve4.json) と [6 GiB](evidence/phase-4f.1c/reserve6.json) で全工程を完了した。[8 GiB](evidence/phase-4f.1c/reserve8.json) の保持後は見込み余裕が −953.75 MiB のため CLI 起動前に停止した。8 GiB での生成と実アプリとの同時演算は未試験。

1. **4F.1** の受入案は DiT 常駐重みを 8 GiB 以上、プロセス全体のピークを 3 GiB 以上削減し、全体生成時間の増加を 10% 以内に抑えること。追加常駐 4 GiB を最低試験、6 GiB を実用目標、8 GiB を挑戦目標とする。同一 Eros の再量子化誤差、最終品質、実配置と全尺の実測を揃えて判定する。公開 Ref2VA の INT4 は形式の参照に限る。
2. **4F.2** は [Volta の f32.cpp](../../../native/src/models/qwen3vl/f32.cpp) で Vision に使用する Ring と、[qwen3vl.cpp](../../../native/src/models/qwen3vl/qwen3vl.cpp) の LM 用 Ring を参照する。現在の全層常駐から一部を転送に切り替え、既存 uploader、先読み、解放時の drain を共有する。同じ 32B INT8 重み、FP32 TextStates、既存生成品質を維持し、原則 bit-exact。Text Encoder の合計時間が約10秒まで延びることは許容候補。正式な速度と VRAM 目標は設計時に決める。
3. **4F.3** は他アプリに約 12 GiB を残せるかを調べる。予約なし、4 / 6 / 8 / 12 GiB の予約、許可された同時実行を区別し、各 stage の live allocation、Scratch、最大確保可能量、断片化、再試行時の戻り、双方の処理時間を記録する。各単独構成と併用を同一条件で比べる。
4. **4F.4** は方式A の展開時間とピーク寄与が融合の費用に見合う場合に検討する。Qwen3-VL 32B 自体の W4A16 化と Plato Keys による小型 Text Encoder 対応は将来研究に残す。

## 精度の受入案

**全段階共通**。FP32 TextStates と DiT 状態、FP16 TC operands、FP32 accumulation、dynamic-range scaling、finite、policy 別 status、最終 audio latent の scale 4 を一度適用する契約を固定。eager が基準。Graph は既に対応する組合せのみ検証。既存 Refiner strict、block 49 raw/row/LSE、外部 Video Encoder、Qwen 外部比較と公式 golden は継続課題。既知未達を変化と混同しないよう失敗の項目別 baseline を保存する。

1. **同値変更**。layout/V のみなら transformed Q/K/V、half bits、指数、diagnostics、全 head の out/LSE、各 step X0/prediction、最終 latent、RGB24・PCM・固定環境の出力 hash の差0。strict/diagnostic の admission と警告も同じ。入力形状は R=0 が API で有効な境界のみ、1/63/64/65/127/128/129/734/30,950、head mapping、空 prefix、全 mask、非有限。K tile の変更など演算順を変える候補で bit 差が出れば別試験として事前審査。
2. **独立参照の分解**。CPU float64（大行列は query 行を層化抽出して全 key を走査）で元 FP32 入力の Dense、選択行だけの masked Dense、同じ mask＋未選択 summary の Spark を別々に計算。最後に量子化・指数・half RN と FP32 加算を明示した operand oracle を用意する。mask-only kernel は mask-only oracle、Spark kernel は同じ置換・同じ summary・同じ mask の oracle と比較する。Dense と Spark oracle の差が近似、oracle と kernel の差が実装。近似差を kernel 誤差の許容に加算しない。W4 も同じ packed bytes の scalar unpack、group scale、smooth、Hadamard、rank を含む FP64 matmul と、再量子化前の同一 Eros W8 を対にする。
3. **数値の仮 gate（実装前に承認）**。有限な通常域の L0 で固定 mask・同じ operands の attention 出力と W4 射影は相対 L2 ≤0.002、cos ≥0.99999、最大絶対誤差 ≤0.01×max(1,‖reference‖∞)、LSE 最大絶対誤差 ≤0.01 natural-log units を提案。全零は max abs で判定、cos 未定義を除外件数として記録、全 mask の −∞ 等は sentinel 完全一致。これは製品の既存閾値に追加する候補であり置換しない。wide-range/病的条件は別群で policy と既存 oracle の overflow/precision 判定を保持する。全項目を head・modality・代表層別に報告し、大 tensor の平均で局所失敗を隠さない。
4. **近似の受入案**。FP64 小 fixture は全行・大 fixture は text/ref/audio/video 別に端＋固定 seed で抽出。ID の重複・範囲外・sink 欠落・tie 順序差0。CPU/GPU 同じ score 符号化で mask 一致。丸めの異なる router は Jaccard、top-k 境界の score 差、出力差を別報告。各 step で video/audio を分けて相対 L2、絶対最大値、cos、RMS 比、補正前後を追う。初期 quality gate 案は最終 latent の各 modality 相対 L2 ≤0.05、cos ≥0.998、RMS 比 0.98–1.02、全 step 有限、通常 admission/warnings は基準より悪化0。各 step の同指標と新規発散を個別レビューする。知覚差の許容をこの仮値だけで認定しない。
5. **制御変数と視聴**。4A の赤いマグ、固定の T2VA、異なる動き・参照・音を含む許可済み fixture の3入力以上、各3 seed（例 703033/703034/703035）。固定解像度・frame・24 fps・knots・LCM8/CFG1/shift12/3・cache条件、画質比較時は同 seed、同モデル。Dense、Spark単独、W4単独、併用を対で比較。別 checkpoint の出力は別系列。5-frame strip と等倍 crop、全尺再生で参照維持・ちらつき・動き、PCM の長さ/finite/RMS/クリップ率と音切れ・同期をブラインド評価。重度の破綻0、映像・音声ごとに依頼者が採否を決定。設計段階で threshold/例外を固定し、holdout の結果による事後緩和は行わない。

## ベンチ・レビュー・昇格

4C.1 は手作りの全選択/同点/1 tile と reference 区間、4C.2 は短尺が実際には Dense へ落ちることに注意し、経路強制の L0 には sparse 映像 ≥1,088 を使う。GPU 単体は warmup、交互実行、最低11反復、中央値・範囲、GPU/driver/clock、shape、status と peak を残す。各候補で 4A の通常 CLI 全尺を再実行する必要はなく、L0 合格後、統合候補だけを同条件で独立3 run、平均・中央値・全個票と親 wall で評価する。NVML の process と total に加え stage 別 allocation high-water を記録。4A の1.061秒幅と同程度の差では再現性を追加確認する。

SM70-only、CUDA12.9/GCC14、build≤4、GPU lock は開始から cleanup まで保持。対象 L0 の memcheck/initcheck/racecheck/synccheck、hot spill 0、CPU tests、policy・中断／解放／再試行。数値処理、入力形式、配置、各機能 toggle を別 commit にし、失敗した段階で有効化を戻す。強制 push や本家全体 merge は不要。review packet は commit、binary/入力識別子、結果 JSON/CSV、固定 Oracle 閾値、A/B 差分表、未達と次段判断で構成する。

4C.1 と 4C.2A の局所数値条件は事前承認どおりに適用した。300/225秒、全尺最終 latent の近似品質基準、4F の数値目標と対象モデルは暫定であり、各段階の着手前に依頼者が決定する。追加の環境変更、モデル実体の取得、実アプリとの同時実行は必要になった段階で個別承認を得る。
