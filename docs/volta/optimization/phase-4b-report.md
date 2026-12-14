# Tela Volta Phase 4B　高速化と VRAM 削減の設計

2026年12月14日。**全尺300秒に向けた第一候補は、共有 planner に SM70 用の Spark attention を接続し、Dense warmup と V 変換も改善すること。** 本家既定に近い条件で、Sparse 本体が現 Dense と同じ実効速度を出し、追加処理が全体10秒なら **333.7秒**。225秒は、Attention 以外の短縮も含む別の開発目標になる。**共存性には、W4A16 による DiT 常駐量と Qwen 実行時のピークを別々に測る必要がある。**

基準は Tesla V100 PCIe 32 GiB、CUDA 12.9.86 SM70-only、Native Ref2VA、Eros-Max orthfix INT8、Qwen3-VL INT8、Video VAE FP16、Audio VAE FP32。640×1152、141 frames/24 fps、LCM 8 steps/CFG1/shift12/3、Dense、Graph off、LoRAなし。通常3回の平均 wall 453.338秒、denoise 413.579秒、Video decode 31.632秒、process 27,494 MiB、device 28,425.8 MiB。稼働99.24%、平均SM 1,240 MHz。別の全尺 trace 1回の Attention 本体232.311秒・前後22.965秒、GEMM 本体116.609秒・入力16.044秒・出力11.111秒・重み展開4.636秒。今回新たに取得した GPU データは V の独立ベンチ。生成全体の高速化・画質・共存性は未測定。[4A 報告書](phase-4a-report.md)・[4B 証拠と再現](evidence/phase-4b/README.md)

## 開発候補の比較

工数は開発者1名の人日。効果は同一の全尺入力に対する単独効果を基本とし、同じ処理の短縮は重ねて足さない。

| 推奨順位・候補 | 時間の評価 | VRAM・共存性 | 工数 | 数値品質・実装リスク | 本家・既存コードの再利用と保守 |
|---|---|---|---:|---|---|
| 1　[Spark-H3](spark-design.md) | 既定2 Dense＋6 sparse、条件例311.7–374.3秒。疎率・効率・追加秒数の感度であり予報値ではない | 追加 scratch。FP16 QKV を丸ごと二重化すると約1.24 GiB。共存には不利になり得る | 18–31 | 近似。Ref2VA sink、summary mass と row scale の誤りが大きく響く。高 | plan/order/selection は共有、SM70 exact は新 leaf。1Cat を固定して保守 |
| 2　[Dense](dense-attention-design.md) | 全体本体47.29→55/65 TFLOP/sなら32.5/63.2秒短縮。特殊3 block のみの改善は約4.6秒 | grid 順変更はほぼ中立、別配置 buffer は増加 | 5–9 | 同一演算順を先行。tile 変更は再検証。中～高 | 固定 CUTLASS、既存 H3FMHA と compat dispatch を活用 |
| 3　[V 並列化](v-quantization-design.md) | V100 単体6.75倍、全体換算約7.5秒短縮 | 約53 KiB/B=1、ピークへの影響小 | 2–4 | 合成6条件で同値。製品 gate は bit-exact。低 | exponent、narrow、policy は既存関数。3 kernel で局所化 |
| 4　[W4A16](w4a16-design.md) | 速度は未確定。GEMM は引き続き FP16。速度低下の許容は要承認 | payload −8.56 GiB、全体推定 −3.82 GiB、空き約8.06 GiB。共存への寄与が最大 | A 8–13、B追加8–15、C調査2–4 | 近似。Eros 同一性、残差、Hadamard、group scale が要点。高 | loader/WeightStorage/ProjectionFormats と cuBLASLt を共有、Aを基準器として保守 |
| 5　GEMM 前後処理 | 入出力だけで27.155秒。実効帯域・融合後の register 未測定、短縮量不明 | 一時積の往復・局所 buffer の削減余地、peak 寄与不明 | 4–8 | 補正順・status、MLP chunk 末尾。中 | f32 Linear の pack/finish を局所変更 |
| 6　Video VAE | 31.632秒中、1.5倍なら10.54秒短縮。達成率は未測定 | 現状 decode 時 device 約6.86 GiB、全体 peak 寄与は小 | 4–8 | frame 境界、blend、色、FP16。中 | 既存 FP16 decoder と tile plan を使用 |

Spark の非選択 tile は代表 K/V と log-mass を介して寄与する。T4 の実機では Ref2VA の DiT が340.5→280.8秒になったが、SM75 の INT8 Tensor Core は V100 で使えない。固定 1Cat の sparse kernel を mask-only 対照にして、summary と FP32 out/LSE を加えた SM70 経路を検証する。推奨順位は承認済みの順を維持する。[T4 実機報告](https://github.com/sfumato-ai/tela/issues/365)・[本家 Spark の固定ソース](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark)

重みは Eros の740件の台帳と公開 Ref2VA の1,332 tensor のヘッダーに基づく。50 block 200射影の group256/rank32 化を仮定し、他の format と Qwen を固定した。予約8 GiBでは prompt 時の残りが約62 MiBしかなく、12 GiBには別の encoder 対策が必要。初版は展開＋cuBLASLt を選び、速度・stage別 peak を得てから融合への投資を判断する。[W4 の実測メタデータと内訳](w4a16-design.md)

## レビューで決めること

- Spark の近似品質、300秒を満たすための複数施策、225秒を残す条件。300/225秒は暫定。数値同値な V・配置変更には bit-exact、近似には独立 oracle と映像・音声別判断を設定する。
- W4 の品質・速度低下許容、予約4/8/12 GiB のどれを正式 gate にするか。同一 Eros の再量子化と別モデルの配布 checkpoint を分けて評価する。
- カウンタが必要なら Nsight Compute 2025.2 系か既設 CUPTI の限定計測。管理者使用・導入・driver設定変更、モデル実体取得、他アプリ試験は各々別承認。V100 の stall 原因・W4 の速度・実動画の near/dense 差は未確定。[profiler 環境](profiler-environment.md)
- [段階別のファイル、工数、受入、切戻し](implementation-plan.md) を技術レビューし、依頼者承認後に 4C へ進む。既存 Refiner strict、Block49 raw/row/LSE 等の未達は継続する。
