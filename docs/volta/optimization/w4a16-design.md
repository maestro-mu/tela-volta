# W4A16 の適用範囲と VRAM の見積もり

**Eros-Max の50 block の主要4射影を、公開 Ref2VA と同じ group/rank 構成で再量子化できれば、常駐 payload の差は8.56 GiB。** 他の生存領域を4Aと同じにすると、先に実行する Qwen3-VL がプロセス全体のピークを決め、全体の改善は約3.82 GiBにとどまる。この二つの値を別々に受入判定する。[Eros の実 tensor 台帳](../ref2va/evidence/phase-3b.3-8c-front/views.tsv)・[公開 INT4 ヘッダー集計](evidence/phase-4b/int4-header.json)・[再計算](evidence/phase-4b/model.json)

## どの重みを読むか

対象の公開モデルは sfumato-ai/MiniMax-H3-INT4 の `dit/minimax-h3-ref2va-int4.safetensors`、revision `7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b`、11,773,628,456 B（10.96 GiB）。配布 API の LFS SHA-256 は `158ea7d687b3d91a71a99eb6ebbac342b11a651d8c34481331be88ecac69d7ea`。調査では長さ欄8 B と JSON ヘッダー146,368 B を Range で読んだ。Ref2VA 用の H3 基盤モデルで、Eros-Max v1.0 orthfix の fine-tune、8-step の軌道と品質を復元するものではない。新規 checkpoint を使う実機試験には個別承認が必要。モデルの利用・再配布には MiniMax H3 Community License と配布元の条件が適用される。Tela の BUSL-1.1 とは別に扱う。[固定モデルカード・ライセンス](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/tree/7b3aca37f1a8447cf60e64108a0e6ae12a5cec2b)・[ヘッダー再取得コード](evidence/phase-4b/int4_header.py)

実ヘッダーは `tela_w4a4_v1`、self_contained、Walsh、group_size=256、rank=32、symmetric_7=False。W4A8 は実行時の activation 型。ファイルは200射影すべてで q_weight U8 [N,K/2]、w_scale F16 [N,K/256]、smooth_scale BF16 [K]、lora_down BF16 [32,K]、lora_up BF16 [N,32]。後二つは量子化残差の一部で、利用者指定 LoRA=なしでも必須。本家の `inspect_w4a4_layer` は group 64/128/256・rank 8..64（8の倍数）と全 shape を検証し、`upload_layer` は `place_weight/prepare_weight` で実行形式にする。公開ヘッダーだけでは nibble の実値や品質は確認できない。[本家 loader](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/models/h3/dit_quantize.cpp)・[INT4 変換](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_quant.cu)

**同じ重み形式から W4A16 を設計できる。** 入力 x を FP32 で smooth の逆数と正規化 Walsh に通した座標で、signed 4-bit の2値/byteを解釈して group scale を適用した W と掛ける。低 rank 枝は元 loader の `fold_smooth_lora_down` と元の activation 座標を一致させて下射影・上射影を加える。折込みを二度適用しない。既存 Eros の convrot 座標との二重回転も拒否する。group ごとに異なる scale は全 K の積の後に一つの row scale として掛けられない。重み側で先に反映するか、group 別 FP32 部分和に反映する。A8 の行量子化、整数 accumulate、×16 nibble 展開に付随する係数は A16 経路には持ち込まない。scale と Hadamard による FP16 overflow/underflow は既存の指数補正・finite status の対象。FP16 operands/FP32 accum と FP32 残差・bias を仕様化する。

fork の `checkpoint::stored_formats` は現在 root と lora_ 名を検査し、ブロック一式の uniform format を確認する。単に拒否を外すと個人 LoRA や部分的な metadata を誤受理する。schema/version を先に判定し、量子化残差の完全な組だけを allowlist 化する。共有 `ProjectionFormats` で main/refiner/condition を別指定し、`WeightStorage`、配置 plan、`linear::Format::int4` と capability の `Path` に A16 選択を足す。入力検査完了後に確保し、cache key に format/group/rank/transform/operand policy を入れる。新しい loader、engine は要らない。[fork checkpoint.cpp](../../../native/src/models/h3/checkpoint.cpp)・[配置型](../../../native/src/models/h3/dit.h)・[既存 f32 Linear](../../../native/src/nn/f32/linear.cpp)

独立 oracle は disk の列 k 偶数で low nibble、奇数で high nibble を読み、u≥8 は u−16 として scale[n, floor(k/G)] を掛ける。prepare_weight は disk の [N,G数] scale を device の [G数,N] へ転置する。主枝は Walsh(x/smooth) と dequant した行列の積、低rank 枝は (x/smooth)·down_rawᵀ·upᵀ。device に down_raw/smooth を用意した場合は後者の入力に元 x を使う。低rank 枝には Walsh を掛けない。bias を最後に一度だけ加え、0x80/0x7f/0xf1、group と chunk の境界を golden に含める。受け側は Format の int4 を再利用し、現行 Path の base/w4a8 に対して A16 の明示 dispatch を設計する。[本家 scalar 復元と prepare_weight](https://github.com/sfumato-ai/tela/blob/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/linear/int4_quant.cu)

実装時は models/common/checkpoint.cpp の linear_format が従来の .weight を必須とする手前で、.q_weight と schema を識別する。検証済みの rows/cols/group/rank を1個の descriptor に保持し、dit_fp32.cpp の plan_blocks の stored_bytes と実配置で同じ measure/place 計算を使う。nn/f32/linear.cpp の現行 W4 metadata 拒否は、認定済みの W4A16 dispatch のみに入口を作り、W8/W16 の不正 metadata 検査を維持する。

## 方式と工数

| 方式 | 実装・ベンチ対象 | 主な得失・採否 |
|---|---|---|
| A。unpack/dequant → cuBLASLt | 1射影単位で [N,K] FP16、一時 x は既存4096行、FP32 product に低rank補正。8–13人日（schema/Oracle を含む） | **最初に選ぶ**。既存 W8A16 の実測70–84 TFLOP/s級の matmul を利用可能。全重みの FP16 常駐は不要。unpack と transform、残差の費用で速度低下もあり得る |
| B。tile dequant＋GEMM 融合 | packed 重みと group scale を tile ごとにレジスタ/shared に展開し SM70 HMMA。出力 FP32、残差はまず別 GEMM。追加8–15人日 | FP16 重みの global 書戻しと再読込を回避。最大 FC1 の展開294 MiBを節約できる区間があるが、全体 high-water が下がるかは scratch の max 次第。register、tail、group 境界、spill がリスク |
| C。既存実装利用 | 固定 CUTLASS Sm70 iterator に dequant load を Adapt。ggml.org の Q4_0/K-quant の convert/mmq と V100 派生版を比較。適合調査2–4人日、採用なら B と重複 | GGUF の量子化単位、scale/min、並び、activation 量子化、LLM の skinny GEMV/expert と H3 の M=4096/2278 は別。GEMM/control の計測を先に行い、他製品の tok/s を換算しない |

MIT の [llama.cpp CUDA](https://github.com/ggml-org/llama.cpp/tree/221f47fe6e5871505825470cbd5ed77cf2100f75/ggml/src/ggml-cuda) は `dequantize.cuh/convert.cu/mmq.cu` に量子化展開・dispatch がある。全経路が FP16 Tensor Core を使うわけではない。[V100 派生版](https://github.com/1115714829/llama.cpp-v100/tree/09cb5316baf21ca7f0e1bf6a27ff6aa8274ffb19/ggml/src/ggml-cuda) は SM70 guard/専用経路、V100 実機報告あり。repository 表示 GPL-3.0、派生物の具体的なライセンス適合精査が必要なため直接取り込みは計画外。両者とも本調査時に H3 group256/r32・CUDA 12.9.86 の同一 shape での実測なし。既存 BSD-3-Clause の [CUTLASS 固定版](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/arch) の SM70 FP16 atom を優先する。

## 容量の積算と生存期間

以下は byte 単位。Eros の実ファイルは948 tensor。ヘッダーで main の200件と Refiner の8件の I8 weight、F32 row scale、および対応する208件の comfy_quant を確認した。実行時の台帳は740 view、合計20,206,999,648 B。格納時の一部 BF16 bias/table は実行時 F32 になるため、ファイル長の差ではなく view の byte 数を基準にする。code と既存 scale は対で置換する。[Eros ヘッダーの集計](evidence/phase-4b/eros-header.json)

| Eros 内訳 | tensor 数 | 現行 bytes | 計画 |
|---|---:|---:|---|
| main の QKV/out/FC1/FC2 INT8 | 200 | 19,267,584,000 | 50×各4射影を W4 化 |
| 同じ射影の row scale FP32 | 200 | 12,185,600 | group scale に置換 |
| main の他（norm、AdaLN 等） | 300 | 97,868,800 | 維持 |
| Refiner 2 block | 25 | 771,245,568 | 8 INT8 重み、8 scale、他9。初期案では W8A16 のまま |
| condition projection | 2 | 55,060,992 | BF16 格納の W16A16 と bias |
| その他 | 13 | 3,054,688 | 入出力投影、table 等 |

同形状の公開200射影は codes 9,633,792,000、group scales 150,528,000、smooth 3,225,600、down 103,219,200、up 194,969,600。5項合計10,085,734,400。置換前19,279,769,600との差9,194,035,200 B=8.563 GiB。Eros にこの**構造**を採用した場合の payload は10.257 GiB。公開モデル自体の refiner は BF16 17件・1,541,461,504 B であり、その checkpoint を丸ごとロードした場合は同じ構成にならない。ファイルの差分には format とモデル内容の差の両方が含まれる。

既存形状の staging は最大 FC1 の28,672×5,376×2=308,281,344 B（294 MiB）。方式Aは W8A16の展開先を同じ寿命で再利用する。rank32 下射影一時 [4096,32] FP32 は0.5 MiB、追加の full FP32 output を作らず既存 product に合算する。古い同形状の保存 request 記録に scratch 7,564,058,112 B、arena 746,567,692 B がある。4Aの通常プロセスの計測項目と分けて扱う。実装時は `prepare_dit_plan`、`plan_dit_residency` で alignment、全常駐・ring、refiner、ライフタイム別 max、load 時の二重保持、ライブラリ workspace を再測定する。[保存済み shape 内訳](../ref2va/evidence/phase-3b.3-7/fixed.log)・[現在の計画コード](../../../native/src/models/h3/dit_fp32.cpp)

| Stage | Phase 4A の観測 | W4A16 にした場合 |
|---|---|---|
| Qwen prompt | 3本とも開始1.2–2.5秒の内部窓で GPU 全体24,513.75 MiB | Qwen INT8 を維持する場合の下限。常駐背景931.75 MiBを引いた proxy は23,582 MiB=23.03 GiB |
| sheet/pack/load | 短時間で境界を跨ぐ。run 1 で3.155秒に1,241.75、4.229秒に21,209.75 MiB | load/upload の重複で増える可能性。GPU allocation high-water と stage marker を併記 |
| DiT loop | 全体28,425.75、process 27,494 MiB | 他領域一定の単純モデルは process 18.29 GiB、全体19.20 GiB＋追加 scratch |
| Video VAE | 各 run の425–445秒に全体7,027.75 MiB | 同じ FP16 decode。DiT 解放済みを lifecycle で再確認 |
| Audio VAE と終了 | 約0.77秒。run 1 の451.43秒に1,605.75 MiB。単独 peak は0.5秒 sampling で同定不能 | FP32 のまま。実装後 stage マーカー・allocator high-water で短い peak を検査 |

従って、新プロセス全体の単純モデルは max(23.03,18.29＋追加,他 stage) GiB。現状26.85 GiBから**約3.82 GiB減**、背景を含む GPU 空きは **約8.06 GiB**。離散サンプルのため瞬間ピークと割付の成功は保証されない。12 GiB 共存には prompt 側で少なくとも約3.94 GiB＋実行余裕の追加削減が必要。W4 DiT のみを採用した場合の上限が見える。[4A NVML 全点](evidence/phase-4a/telemetry.csv)

## 共存を試験する条件案

予約なし、別プロセスが4/8/12 GiBを確保・全ページを touch して待機、の4条件を paired test。8 GiB では推定空きが約62 MiBにすぎず、既存の余裕設定を満たさない可能性が高い。reservations は生成前から終了まで保持、起動順を逆にした試行と小口 allocate/free の反復で断片化を試す。各 stage の free/total、他プロセスの実割付、最大単一 allocation の成否、OOM の位置、エラー後の解放、同一入力再試行、メディアと status を記録する。予算による明示拒否は OOM と分ける。他アプリ本体を使う試験は個別に承認された公開 fixture で、待機状態と演算状態を分けて双方の wall/応答性・peak を比較する。既存アプリの停止や解放操作は前提にしない。

Eros INT8 の scale/convrot の逆写像が確定すれば CPU 上で代表層を復元し、同じ Eros 行列を近似する再量子化は可能。ただし失われた BF16 原精度は戻らず、公開 Ref2VA の codes を転用するのとは異なる。最初は合成 packed tensor と既存 W8 を基準にする。Eros の高精度原重みや公開 INT4 の取得は、実モデル互換試験が必要になった時点で容量・目的を添えて承認を求める。速度低下許容、予約容量、視聴品質の閾値は [実装前の承認事項](implementation-plan.md)。
