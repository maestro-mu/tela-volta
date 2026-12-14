# Phase 4C 以降の開発・受入計画案

基準は v0.1.0 `3a664079bd522853fb722d61335f62cb15504358`。[Phase 4A](phase-4a-report.md) の通常 CLI 3回、メディアと latent の hash、[既存数値未達](../ref2va/phase-3b.3-8d-report.md) を固定する。以下は1名の CUDA/C++ 開発者の実作業人日で、レビュー待ち・追加 model 取得・未承認の環境整備を含まない。依頼者の Phase 4B 承認が次段階の開始条件。

| 段階 | 目的・主な変更箇所（native/src 以下） | 実装・成果物と review gate | 人日・予想効果／切戻し |
|---|---|---|---|
| 4C.1 | [Spark](spark-design.md) の CPU reference と mask-only L0。既存 plan/layout、tests/l0 相当の独立 harness | FP64 Gram/Cholesky、置換・tie、sink と端、summary mass を決定論的に出力。固定1Cat H3 sparse＋CUTLASSで選択 tile のみの対照。mask、ID、補集合、行写像と自然対数 LSE を照合 | 3–5日。モデル性能は未定。独立 executable を除外できる |
| 4C.2 | SM70 leaf。kernels/attn/compat と kernels/attn/spark の境界、plan/spark.cpp | 同一 mask の FP16 TC QK/PV＋summary、scale、FP32 出力。SM70 用 score/project、partial reduction。個別 CUDA Event と allocations、full と mixed head の結果。SM70 hot spill 0、L0 sanitizer | 6–10日。全尺形状の P/H を測る。Dense dispatcher を選択して戻す |
| 4C.3 | 既存 models/h3/dense.cpp の Block、pipeline/volta.cpp の check_options、plan/make.cpp、dit_fp32.cpp の scratch/residency | 同じ sampler/loop に step・block・layout を渡し、明示指定時のみ Sparse に dispatch。fork は既に plan と Spark ファイルを持ち、旧版では reblock reuse を flag で切れない。必要な upstream 差分のみ移す。cancel/retry、旧入力、予算、再計画の検査 | 4–7日。新規上位 Engine なし。Spark off で同じ出力へ |
| 4C.4 | DiT trajectory と実 Ref2VA 全尺の品質・速度評価、docs と evidence | 8 step、全50 block の route/count と score 分布、video/audio latent の error、局所入力・複数 seed、画像／音のレビュー。通常版 wall と sparse breakdown、VRAM の収支を公開 | 5–9日。単独の達成値は未確定。品質・時間が不合格なら opt-in を保留し Dense を既定 |
| 4D | [Dense](dense-attention-design.md) のタイル再利用・配置。compat/kernel.cuh、leaf.cu | 同じ K 順序で grid 順だけを先に A/B。次に K64/K128 と register の寿命を独立変更。SMEM、spill、全尺 kernel 時間と pack 込み wall、数値 gate | 5–9日。55/65 TFLOP/s の条件なら単独約32.5/63.2秒短縮。元タイルを選んで戻す |
| 4E | [V 変換](v-quantization-design.md) の製品化。compat/prepare.cu、component.h、workspace の計画 | partial、head reduction、並列 narrow。既存 helper と status を共有し旧出力と bit 比較、全 mode・異常入力・B>1 と端を追加。通常 CLI を比較 | 2–4日。約7.5秒見込み、追加 scratch 約53 KiB/B=1。旧1-CTAに戻す |
| 4F.1 | [W4A16](w4a16-design.md) の schema/復元、方式A。models/h3/checkpoint.cpp、dit_store.cpp/dit_fp32.cpp、nn/f32/linear.cpp、kernels/linear/compat/a16.cu | header検証→1射影→4 shape→1 block→同一モデル全尺の順。INT4 validation と rank の寿命を共有化。Eros 側の同一重み評価と 4/8/12 GiB の予約試験。追加 checkpoint は必要時に承認 | 8–13日。payload −8.56 GiB、全体 −3.82 GiBの条件付き試算。W8A16＋既存 checkpoint に戻す |
| 4F.2 | 方式Bの融合または C の固定 CUTLASS iterator | 方式A の group ごとの oracle を使い、方式Bの M=4096/2278、C の layout/ライセンス適合を確認。採用は peak/速度/品質の比較後 | B追加8–15日、C調査2–4日。FP16 展開領域最大294 MiBの区間。方式Aを保持 |
| 4G | GEMM 入出力 pack/finish。nn/f32/linear.cpp、nn/f32/mlp.cpp、kernels/linear/compat/a16.cu | 合成 FC1/FC2→実4形状。共有する FP32 入力を再利用できる寿命だけで pack を共有、次に finish/bias/gate の中間の往復を減らす。指数・丸め・status の時点、失敗後再試行を照合 | 4–8日。16.044＋11.111秒が当該範囲の理想上限。改善率は未測定。既存 epilogue に切戻し |
| 4H | Video VAE。models/h3/video_vae_fp16.cpp、video_vae_plan.h、kernels/video_vae_attn.cu | decoder の tile と attention/GEMM 別計時。重複 tile の寿命短縮・layout 変更を個別に検査。境界 frame と overlap blend、FP16 state、RGB/PCM、peak を比較 | 4–8日。31.632秒全消去が上限、decode を1.5倍なら10.54秒短縮。旧 decode plan に戻す |

上から承認済み順位どおりに審査する。4E の小規模さだけを理由に優先順位は変更しない。CUDA Graph は4Aで loop 空白0.155秒、copy/memset 0.037秒。status のタイミングを変える作業をこの計画のクリティカルパスに置く根拠はない。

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

300/225秒、W4 の許容速度低下、4/8/12 GiB 常駐、近似品質基準と対象モデルは依頼者が実装前に決定する。候補の例として、W4 は単独 wall +10%以内（≤498.7秒）、同一 Eros の品質 gate、4 GiB 予約で3回完走・解放後再試行を一次目標にし、8 GiB は探索条件とする。これらは正式 gate ではない。環境導入と権限、モデル実体の取得、実アプリとの同時実行はそれぞれ必要になった段階で個別承認。製品コード着手は 4B review 後とする。
