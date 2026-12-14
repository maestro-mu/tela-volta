# Phase 4C.2E 再開条件（4C.2E-R0）

2026年12月15日 JST。依頼者は [0C 技術レビュー](phase-4c.2e-0c-report.md) 後、PV の追加研究を一区切りとし、独立 GPU Reblock、Cache、Spark との接続と検証（4C.2E-1～8）を承認した。[中間報告](phase-4c.2e-report.md)・[0B](phase-4c.2e-0b-report.md)・0C の停止判断について再開条件のみ更新する。過去の失敗、数値判定、証拠は維持する。

## 検証経路

- 標準は独立実装の固定 k=15。FP16 Tensor Core QK/PV と FP32 累積、P の half 変換前の 2¹⁵ 倍と PV 分子の逆スケール、FP32 分母、自然対数 LSE、Exact と Summary の統合、V 指数の一度だけの復元、Mixed head dispatch を維持する。k=0 と全面 FP32 PV を比較用に残す。
- 0C の FP64 QK/PV 再計算、両分割をまたぐ Neumaier 補償、FP64 座標の V 復元、Decimal Oracle と GPU logit 固定参照は検証・原因調査用に保存する。通常経路で高精度補正を自動発動しない。
- [4C.2D 追補](phase-4c.2d-acceptance-addendum.md) と [数値契約](pv-numerical-contract.md) に従い、通常域の相対 L2 ≤ 0.002、cosine ≥ 0.99999、最大絶対差 ≤ 0.01 × max(1, max|reference|)、自然対数 LSE 最大差 ≤ 0.01、構造不一致と正常入力での非有限出力は各 0 件。承認済みの全成分 RN32 ゼロ丸め例外を維持する。保証は検証した入力、operand、実装、条件の範囲に限る。
- 同じ入力・operand・mask・permutation で合成 1,628 群、実モデル各 216 群、当初 12 条件を回帰する。広域 334 条件中の同一 operand 基準 k15 未達 **123 件** と追加 14 条件の結果を維持し、既知・新規・FP32 表現限界を分離する。高精度 Oracle を切り分けに使う。広域全件合格を再開の必須条件から外す。通常域の新規未達、構造不整合、非有限出力、説明できない退行は技術レビュー対象とする。
- strict / diagnostic / normal、admission bit、閾値を変更しない。実モデル strict 受理 0/36、FP16 operand の損失、確率丸め・相殺の診断能力、未使用 Summary の診断、補正対象の検出漏れは未解決。

## 作業範囲

開始点は feature/volta-optimization の `7cf08c62bae812806539298ac3fdd12cbc86ad63`。安定版 v0.1.0 は `3a664079bd522853fb722d61335f62cb15504358`、本家調査点は `2ec10aadba0d95899f587c38952504ca92bfe151`。1Cat-vLLM `d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2` を固定する。

本家関数の分類、中心化 Gram・ridge・Cholesky、元の FP32 K の射影、容量制約付き GPU 分割、置換と逆写像、直前 step の Cache、既存 Routing・Summary・k15 接続、実モデル 36 組の同一論理行比較を行う。step 2 と 7 は非連続のため hit 検証には合成系列を使う。全尺相当で再計算と hit を含む平均 12 ms/block を暫定設計目安とする。前後処理の重複加算を避け、性能・メモリ・実機検査・未達を記録する。

sweet の専用領域、共通 GPU lock、SM70 単独、最大 4 並列を守る。保存済み実モデルデータ、指数、置換、生の出力や媒体は非公開。連続 step の実モデル観測は別途承認が必要。製品 Spark 統合、既存 Dense や共有 DiT の変更、新規 Pipeline・Loader、CUDA Graph、全尺生成、W4A16、Qwen3-VL Layer streaming は対象外。ChatGPT 技術レビューと依頼者の次の承認まで 4C.2F 以降へ進まない。
