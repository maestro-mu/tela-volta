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
