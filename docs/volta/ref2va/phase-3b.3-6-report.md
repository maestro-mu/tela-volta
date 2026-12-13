# Phase 3B.3-6　Native Qwen Vision / LM の V100 検証

2026-12-13 JST。sweet の Tesla V100 PCIe 32 GiB で、赤いマグの参照画像と文章から FP32 の文章状態 180 行を生成した。Native Video VAE Encoder が出力した参照 latent と合わせて共有 Request を組み立て、320×192、22 フレームの映像とステレオ音声まで復号した。通常 CLI / C API からの画像入力は -7 の作業として残る。

## 基準と調査範囲

- 開始は `6134f85141b385f44c21e86322289e0dea432c84`、Video VAE Encoder は `7a03534794d676cfcbc51132689d3392dba4df78` の演算のまま。-5、-5.1 は精度未達を残して依頼者承認済み。[実行手順と証拠](evidence/phase-3b.3-6/README.md)。
- 本家 API 調査基準は `86971e180abe7de497b12c3e2086f2e1e2c603c0`。#299 の `4397cdcca082a9f71c5d93a719d6865c8fdb30eb` と親との差分を調べた。INT8 embedding の ConvRot 復号、指定層の BF16 tap と最終 Norm、層数制限付き streaming が増える。今回の embedding は BF16、50 層全てを使い、最終 Norm はない。この変更への依存はなく、取り込み、rebase と新規モデル取得は行っていない。
- [固定値](evidence/phase-3b.3-6/limits.json)は候補演算計測前の `257615f` で定義した。[実ファイル照合](evidence/phase-3b.3-6/fixture.json)には全モデル、tokenizer 4 ファイル、画像、prompt、保存状態の SHA256 と、層番号をまとめた全 tensor 名・dtype・shape・件数がある。既存の [mug](evidence/phase-3b.3-3/fixture-manifest.json) と [toy boat](evidence/phase-3b.3-2/fresh-fixture.json) を変更せず使用した。

`qwen3vl_32b_minimax_h3_int8_convrot.safetensors` は 27,141,342,152 bytes。SHA256 は `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923`。1,602 tensor 中 BF16 が 552、I8、F32、U8 が各 350。文章埋め込みは BF16 [151936,5120]、Vision の重み・bias・位置表・Norm も BF16。LM の投影は符号付き INT8、F32 [出力行数,1] の scale と U8 [72] の記述を持つ。全 350 記述が int8_tensorwise、ConvRot 有効、group 256 だった。metadata は 50 層後の未正規化状態を指定する。

## 共有した処理と精度

modern の `run_pass` を直接使うと BF16 prefix KV、saliency、重み転送と readback の所有が結び付く。従来の FP32 LM だけを拡張すると画像の処理順が二重になる。そこで本家の順序を以下の単位で両 caller から使い、型が変わる演算と寿命だけを分けた。

| 所有箇所 | 今回の接続 |
| --- | --- |
| [prompt_format](../../../native/src/models/h3/prompt_format.cpp)、[Tokens](../../../native/src/models/qwen3vl/qwen3vl_tokens.cpp) | 既存の `format_sheets`、`format_clip`、`smart_resize`、`append_vision`、`fill_positions`、`rope` を使用。先頭は動画用の `<Picture 1>: `。後続は head の行数と next を受け取る |
| [sequence.h](../../../native/src/models/qwen3vl/sequence.h) | 共有 Stack、walk_tokens、append_token_rows、append_sheet_rows、embed_rows、run_layer。各部分の 3 軸位置から作った回転表を行順に連結。画像の置換と層通過後の加算を区別 |
| [weight_layout.h](../../../native/src/models/qwen3vl/weight_layout.h)、[vision_weights.cpp](../../../native/src/models/qwen3vl/vision_weights.cpp) | 共通 Placer と walk_vision で形と型を検査し、転送元と vision_at のスロット配置を一致させる。vision_schedule は tap の個数、範囲、昇順を検査 |
| [vision.h](../../../native/src/models/qwen3vl/vision.h) | 本家の分割、scratch の計画と実行、embed_vision_patches、run_vision_block、run_merger、VisionStage の順序を抽出。LayerNorm、残差、block の tanh GELU と merger の erf GELU は既存実装 |
| [vision.cu](../../../native/src/models/qwen3vl/kernels/vision.cu) | patchify、位置補間、RoPE、残差と scatter を modern の量子化 kernel から分離。scatter は BF16 または float を読み、float の行へコピーまたは加算 |
| [vision_f32.cpp](../../../native/src/models/qwen3vl/vision_f32.cpp) | `nn::f32::Linear` の W16A16、bias、動的調整、FP32 集計と数値 status を使用。modern の TF32、BF16 QKV、BF16 Attention 出力と merger の BF16 書き出しを通さない。各残差と特徴は FP32 |
| [f32.cpp](../../../native/src/models/qwen3vl/f32.cpp) | 既存の Q/K RMSNorm、causal GQA 64/8 heads、D128、W8A16/W16A16、SwiGLU、FFN 25600 を維持。1 枚＋1 clip の全行を一つの causal 領域にする。prefix 再利用なし。最終 float を TextStates、text_encoder::Prompt、engine::Prompt、model::Request に渡す |

SM70 は単一の密な Vision segment のみに制限した。全パッチ相互可視、16 heads、D72、36 組の split RoPE。Q/K に LM の RMSNorm はかけない。1 回の Vision 実行内で同じ scratch アドレスを使う 27 層に限って Attention plan を共有し、呼び出しを越えて持たない。Graph capture、疎な vision_keep、不整合な grid、重複行、複数画像・動画を含む clip は受け付けない。通常の cache key、保存 dtype、公開 C ABI は変更していない。

## マグ画像と文章の対応

320×192 RGB をサイズ変更せずに [−1,1] へ正規化し、同じ静止画を時間方向に 2 回使う。16×16、C,T,Y,X の 1,536 要素が 1 パッチ。12×20 の grid を 2×2 ごとに左上、右上、左下、右下の順に並べる。48×48 の位置表を補間し、各行へ足す。DeepStack は block **8、16、24 の実行後**に 4 パッチを連結して幅 4,608 で正規化する。block 26 後の最終 merger は幅 1,152 で正規化してから連結する。各 FC2 出力は [60,5120]。

0 起点でラベルは 0–5、開始 ID 151652 は 6、特徴は 7–66、終了 ID 151653 は 67。タグ 0 の 62 行のうち両端 2 行は token embedding を使う。文章は 68–179 の 112 行。画像内の T,H,W は (7, 7+行, 7+列)、終了位置 17、末尾 129。[CPU 検査](evidence/phase-3b.3-6/rows.log)と専用 [ComfyUI 実行](evidence/phase-3b.3-6/comfy.log)では画像オブジェクトを同数のゼロ ID に展開して照合し、全 ID、位置、タグが一致した。保存文章 payload `d1f96b324d4aecb90daef8244369ca0848174384b17af6a9686c25765e8ceece` の再現も確認した。

## 数値検証

独立計算には二種類ある。[合成データ](evidence/phase-3b.3-6/vision.log)は C++ の double で重みを解釈し、[実モデル](evidence/phase-3b.3-6/oracle.py)は CPU の PyTorch float64 で checkpoint を読み直した。モデルの演算を参照側には呼び出さない。各層へ同一の入力を与えた局所比較と、RGB から FP64 だけで走らせた累積比較を分けた。各値は全要素の差の L2 ノルムを参照のノルムで割ったもの。行ごとの最大、絶対値の最大、cosine、各出力 SHA は [oracle.json](evidence/phase-3b.3-6/oracle.json) に残した。

実行は token 配置と既存の D72、LM の検査から始めた。実画像の観測後に合成の LayerNorm、GELU、Merger と scatter の検査を補い、最終ビルドで再試験した。事前に固定した上限は変更していない。

| 合成検査 | 結果 |
| --- | --- |
| 64×96 の全 RGB、時間方向の複製、RoPE | 最大絶対差 1.34e-7、回転成分 2.97e-8 以内。上限 2e-7、1e-7 |
| LayerNorm、W16A16 と bias、erf / tanh GELU、Merger | Norm の相対 L2 最大 6.48e-8、W16 は 0.000209、GELU は絶対上限 1e-5 以内、Merger は 0.000297 以内。幅 72、288 で strict の fatal は 0、NaN / Inf 入力は検出 |
| scatter と注入 | 非連続の行を逆順に指定し、置換、各層通過前、通過後、非対象行と 4 層目の不変性を全要素で確認 |
| [D72](evidence/phase-3b.3-6/component.log) | 240×240、16 heads、非 causal の QK、softmax、PV、LSE を既存 FP64 基準で比較。変換込み出力の相対 L2 は 0.00114340、最大絶対差 2.718e-5、LSE 1.0702e-5。変換後入力の出力最大絶対差 2.605e-5、LSE 5.698e-7 以内。37 行の複数 segment も検査。両方とも単体 eager と graph の差は 0 |
| [2 層 LM](evidence/phase-3b.3-6/text.log) | T/H/W の異なる位置を含む。W16 は 0.00011551、W8 は 0.00011445、上限 0.003 |

### 実画像の Vision

| 境界 | Native と同一入力 FP64 | Native と累積 FP64 | Native と ComfyUI |
| --- | ---: | ---: | ---: |
| patch | 0.00014804 | — | 0.00014812 |
| 位置加算後 | 3.52e-8 | — | 0.00170891 |
| block 0 | 0.00010396 | 0.00016843 | 0.00134880 |
| block 8 | 0.00016856 | 0.00070979 | 0.00608626 |
| DeepStack 0 | 0.00021495 | 0.00047736 | 0.00311810 |
| block 16 | 0.00007311 | 0.00102478 | 0.01275045 |
| DeepStack 1 | 0.00021962 | 0.00086432 | 0.00948367 |
| block 24 | 0.00015657 | 0.00088962 | 0.01195526 |
| DeepStack 2 | 0.00029707 | 0.00151742 | 0.02219857 |
| block 26 | 0.00011802 | 0.00162553 | 0.04656976 |
| 最終 Merger | 0.00019329 | 0.00311022 | 0.04667286 |

元 PNG の RGB から計算したパッチとの差は全 368,640 要素で最大 1.32e-7。位置加算の最大絶対差は 7.81e-7 以内。最初の QKV 投影の相対 L2 は 0.00009262、実際の QKV から回転を含めた Attention 単体は 0.00018777。patch と QKV の最悪行はそれぞれ 0.00024832、0.00019256 以内。全 27 層の同一入力比較で最大は block 23 の 0.00022208。4 個の Merger とも事前上限 0.004 以内だった。

**外部比較の差の主因**は、この画像では位置補間の丸めだった。専用プロセスの ComfyUI は `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`。実ファイルの hash は [identity.log](evidence/phase-3b.3-6/identity.log) にある。`qwen35.py` の `fast_pos_embed_interpolate` は位置表の型で係数を保持する。ComfyUI の patch 出力に、4 点の積と加算を BF16 で模した位置を足すと 276,480 要素すべてが位置加算後の実測に一致した。FP32 で同様に計算したときの不一致は 270,115 要素だった。

さらに FP64 の patch 投影を保持して、位置項だけを ComfyUI で観測した増分に交換し、FP64 のまま 27 層と Merger を通した。最終 Merger の対 ComfyUI 相対 L2 は 0.0460390 から 0.00001198 になった。ComfyUI の block 24 出力から残り 2 層を再計算すると 9.87e-7、同じ block 26 出力からの Merger 単体は 4.09e-7。Native と ComfyUI で block 26 の最大絶対差は 2304.23、最悪行 114 の相対 L2 は 0.73944 に達する。これらを集計から除外していない。この再計算は原因の診断に限り、製品は本家の FP32 補間を維持した。

### LM と画像の効果

埋め込み表の BF16 を展開し、60 行だけを最終 Merger で置換した初期状態と、LM の 0、1、2 層の直後に対応する特徴を一度ずつ足した結果は、各 921,600 要素が FP32 のバイト単位で一致した。実モデルの各 LM 層に同じ入力を与え、256 要素の ConvRot、行別 scale、RMSNorm、3 軸回転、GQA、SwiGLU を FP64 で計算した相対 L2 は順に 0.00004999、0.00004567、0.00003020。実モデルの局所値は診断用で、合成用の閾値は流用していない。

| ComfyUI との比較 | 初期状態 | 層 0 | 層 1 | 層 2 | 層 24 | 層 49 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 入力または層の出力 | 0.046661 | 0.040240 | 0.032228 | 0.026230 | 0.004146 | 0.009929 |
| DeepStack 加算後 | — | 0.033899 | 0.026798 | 0.025857 | — | — |

最終 180×5120 の FP32 payload は `f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c`。層 49 の出力と一致し、921,563 要素は BF16 で正確には表せない。対 ComfyUI の cosine は 0.999951、最大絶対差は 23.56、最悪は行 66 の相対 L2 0.70148。特徴 60 行全体は 0.01257、末尾の文章 112 行は 0.008177。外部互換性の合否基準は未設定であり、**一致・合格の判定はしていない**。

文章を固定して最後の 112 行をマグ入力と比較した。[画像変更試験](evidence/phase-3b.3-6/effects.log)では、手続き生成の格子と勾配が 0.2110、左右反転が 0.03310、初期の画像特徴だけをゼロにすると 0.10953、3 個の DeepStack をゼロにすると 0.05510 だった。画像を省くと 5.60691 だったが、ラベル、位置と文脈長も変わる。画像と各注入経路が出力に作用することを確認した。意味理解の評価には別の場面が必要になる。

## 共有 Request と短尺の映像・音声

[固定 prompt](evidence/phase-3b.3-3/prompt.txt)、seed 703033、320×192、22 フレーム、LCM 8、CFG 1。sigmas は保存 Request から取得。DiT は INT8、LoRA、Graph、キャッシュ再利用は OFF。参照画像は同じで、2 個の Encoder が出力した値の組合せだけを変えた。A と C は [-5 の比較結果](evidence/phase-3b.3-5/request-comparison.json)と実際の保存データを使った。B と D は [probe.cpp](evidence/phase-3b.3-6/probe.cpp) で `engine::pack` と共有 Request の保存・読戻しを行い、[1 / 8-step](evidence/phase-3b.3-6/short.sh) を新たに実行した。D の参照は -5 の実測ファイル `traced/rgb/latent.f32` を使用した。

[全 4 条件の比較](evidence/phase-3b.3-6/short.json)を示す。数値は A を基準とした相対 L2。PSNR は MP4 復号後の RGB24、音声は AAC 復号後の float PCM で評価した。

| 条件 | 文章 / 参照 latent | 1-step 映像 / 音声 | 8-step 映像 / 音声 | PSNR (dB) | PCM |
| --- | --- | ---: | ---: | ---: | ---: |
| A | ComfyUI / ComfyUI | 基準 | 基準 | — | — |
| B | Native / ComfyUI | 0.00019241 / 0.00033050 | 0.01783020 / 0.00900141 | 43.681 | 0.08267 |
| C | ComfyUI / Native | 0.00002810 / 0.00003736 | 0.00220739 / 0.00056441 | 46.047 | 0.05084 |
| D | Native / Native | 0.00018999 / 0.00032339 | 0.01776865 / 0.00871436 | 43.770 | 0.08368 |

- 734 行は文章 180、参照 60、音声 74、映像 420。論理行 180 が実行時の参照区間 [674,734) の先頭へ移る。時間の種類は初回 2、以降 3。A↔B、C↔D は `text` だけ、A↔C、B↔D は `cond_video` だけが変化した。タグ、位置、noise、schedule は同一。
- 4 条件とも 1-step と 8-step の最初の予測と latent はバイト一致し、実行後も参照 buffer は入力と同一。文章を変更したときの Refiner 出力の相対 L2 は 0.08073 で、参照だけなら差は 0。今回の短尺では、映像 latent と音声 latent の差には文章側の寄与が大きい。
- [D の Native 復号](evidence/phase-3b.3-6/D-decode.log)は映像 22 枚と 32 kHz ステレオ 29,600 サンプル。復号した MP4 の 0、5、10、16、21 枚目と 10 枚目の原寸 160×160 を 4 条件で比較した。赤いマグ、右側の取っ手と木のテーブルの配置が保たれている。短い再生範囲では動きは小さく、音は静かな背景音。依頼者本人の視聴・品質承認は未実施。媒体は Git に含めていない。

## 常駐量と処理時間

Vision の BF16 重みを共通 Placer で 3 分割し、2 スロットの Ring へ先読みする。共有する FP32 特徴は 4×60×5120×4 = 4,915,200 bytes。Vision の scratch と重みを解放した後もこの特徴だけは別 Arena に保持する。LM の全層を転送してから計算する。各段階の計画量に特徴を含め、両段階をともに確保する予算を要求しない。ストリームの完了と転送の drain を確認し、検査済みの出力を返す。画像処理では成功、例外ともに退避領域を解放する。文章のみでは成功時の既存の重み再利用を維持した。

[計測用プローブの時間内訳](evidence/phase-3b.3-6/bench.log)は CUDA Event を置いた単独実行。モデルを開く 7.58 ms と tokenizer 構築・整形の 109.55 ms はホスト計時で、後続の encode 2,825.17 ms の外側。ファイルは読み込み済みの状態で、モデルを開く時間には GPU 転送を含めない。

| 区間 | ms | 測定範囲 |
| --- | ---: | --- |
| 画像前処理 | 0.347 | RGB 転送と patchify |
| Vision 重み H2D | 112.742 | 転送 stream での 3 区間合計。計算と重なる |
| 最初の投影までの待ち | 41.753 | 位置回転表、初回の重み待ちを含む |
| patch 投影 / 位置加算 | 45.096 / 0.045 | 初回の演算準備を含む |
| 27 層の合計 | 27.147 | QKV まで 7.648、Attention 7.440、残り 12.059。別途層開始前の待ち合計 34.686 |
| 3 個の DeepStack と最終 Merger | 2.705 | Norm、FC、GELU、出力保存を含む |
| Vision 解放 / LM 準備 | 1.058 / 49.438 | Vision 完了から切替、続いて LM の確保から転送開始まで |
| LM 重み転送 | 2210.15 | 配置、ホストからの読み込みと drain を含む |
| 初期状態 / 50 層 / 3 回の加算 | 0.649 / 387.672 / 0.046 | 文章と画像の配置、層実行、DeepStack 加算 |
| 読み戻し | 0.439 | 最終 FP32 と fatal status |

全体はホスト待ちと解放を含む。各 Event の直接の加算値とは一致しない。主な時間は LM の重み転送にかかる。文章のみの過去の約 2.6–2.7 秒、[今回の toy 単体](evidence/phase-3b.3-6/toy.log) 2.734 秒は 91 行であり、画像付き 180 行とは条件が異なる。

[profile_mem.py の独立 2 回](evidence/phase-3b.3-6/memory.json)で process wall は 3.3690 / 3.4363 秒、encode は 2.8375 / 2.9095 秒、ピーク RSS は 458.54 / 458.71 MiB、ピーク process VRAM はいずれも 24,182 MiB。swap、warm write、major fault、VRAM leak、孤児プロセスは 0。pinned は実行中に 67,125,248 bytes、前後は 0。cudaMemGetInfo によるデバイス全体は開始時 965.875 MiB、Vision 終端 1,979.875 MiB、解放直後 973.875 MiB、LM 初期状態 24,839.875 MiB、終了時 967.875 MiB。初回の 2 MiB 増は以後のキャンセルでも増えず、プロセス終了後は基準に戻った。

別実行の [NVML サンプル](evidence/phase-3b.3-6/stages.json)では、対象 PID の Vision 最大は 1,322 MiB。解放の境界で 316 MiB、切替から LM 重み転送終了までは 316–23,582 MiB、LM 実行の最大は 24,182 MiB。解放の境界は 1 サンプルしかなく、短い区間の瞬間最大は確定できない。LM 重みと Vision の全重みを同時に置く経路はない。

## 既存経路の回帰

- **文章のみ**。toy boat の FP32 [91,5120] は `8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770`。最終実装でも [入力一式と Request](evidence/phase-3b.3-6/toy-request.log) が -2 の保存値とファイル単位で一致した。時刻、noise、配置と modulation を含む。
- **全尺 T2VA**。[通常 CLI](evidence/phase-3b.3-6/t2va.log) で 640×1152、141 枚、seed 702026、LCM8、CFG1、Graph と reuse は OFF。[1 回の実測](evidence/phase-3b.3-6/t2va-memory.json)は 449.4954 秒、27,454 MiB。過去 448.9132 / 449.1740 秒に対し +0.13% / +0.07%、ピークは同じ。1 回から速度の有意差は判断できない。MP4、全 RGB24、復号 PCM は [-3 の記録](evidence/phase-3b.3-3/t2va-media-comparison.json)と SHA256 が一致した。
- **測定時点**。この全尺実測は製品コード `9c12683` の[実行ファイル](evidence/phase-3b.3-6/render-identity.log)で行った。その後に Vision の一時領域再利用、失敗時の解放と capture の拒否順を修正し、最終 CLI の SHA は変わった。成功時の文章出力と Request を最終版でも照合し、DiT、NN、codec、pipeline と Volta 基盤の archive、固定 Request 用実行ファイルが開発起点からバイト一致することを [cmp と hash](evidence/phase-3b.3-6/identity.log) で確認した。最終版で 2 度目の全尺 T2VA は生成していない。最終映像・音声 latent は [-3 の保存値](evidence/phase-3b.3-3/t2va-tensor-comparison.json) の再ハッシュと、入力・下流の同一性による確認。今回の CLI からの新規 latent dump はない。
- **固定 Request の Ref2VA**。保存 full Request と [保存済みの映像・音声 latent](evidence/phase-3b.3-3/full-tensor-comparison.json) の SHA も再確認した。この経路は文章 Encoder を通らず、実行ファイルが同一のため全尺再生成を省略した。[既存の媒体照合](evidence/phase-3b.3-3/ref2va-media-comparison.json)、449.8042 / 449.9380 秒、27,508 MiB は過去の測定である。短尺の B・D は下流の同一バイナリで実行し、最終版で再度作った Request、各中間値と出力の [53 ファイル](evidence/phase-3b.3-6/recheck.log) が修正前と一致した。

## 安全性・ビルド・保守

開発起点からの実装・テスト終端は **`a59b9d9f8a18b0212b0cad870cac88b6fa25d552`**。先行する fixture 固定、共有抽出 `affce5d`、SM70 演算の追加 `fa7a65a`、modern の namespace 修正 `9892cbf`、FP32 接続 `9c12683`、検査補強 `3da98b2`、監査後の修正 `1918dd8`、`70dead6`、`bcfc67e`、説明コメントの除去 `a59b9d9` に分けた。最後にコメントを取り除いた後の [再ビルド照合](evidence/phase-3b.3-6/source.log) で、試験時と比較した実行ファイル・archive と modern の 13 object はバイト一致した。証拠一式の commit は `cd88eac7eee0d3a6b3078a895b959836a1cc6b6c`。

| 項目 | 確認結果 |
| --- | --- |
| sweet の [Release](evidence/phase-3b.3-6/build.log) | Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14.3、SM70 のみ。ccache、最大並列 4。1Cat と CUTLASS は固定 revision と clean を確認。SM70 の warnings-as-errors は OFF |
| CTest と実機 | [CPU 12/12](evidence/phase-3b.3-6/cpu.log)、[L0 10/10](evidence/phase-3b.3-6/l0.log)、[Encoder shapes L1](evidence/phase-3b.3-6/encoder-l1.log)、[Video Encoder lifecycle](evidence/phase-3b.3-6/vae.log)。GPU は各回既存 lock と競合検査を使用 |
| Compute Sanitizer | 新規 Vision L0 の [memcheck](evidence/phase-3b.3-6/memcheck.log)、[initcheck](evidence/phase-3b.3-6/initcheck.log)、[synccheck](evidence/phase-3b.3-6/synccheck.log) は error 0、[racecheck](evidence/phase-3b.3-6/racecheck.log) は hazard 0。実モデルの [memcheck](evidence/phase-3b.3-6/leak.log) は 0 bytes leaked、error 0 |
| ホスト | [ASan と UBSan](evidence/phase-3b.3-6/asan.log) を Qwen の変更対象 C++、設定と token 処理、試験側に適用。依存 archive や CUDA 全体への適用はしていない |
| 静的検査 | [strict-hot](evidence/phase-3b.3-6/spills.log) は SM70 の 223 件で hot 0、許可済みの cold 2 件は Vision と Video VAE の build_rope。[style](evidence/phase-3b.3-6/style.log) は全走査で規則違反 0、型違いの短い起動関数等の重複候補表示あり。[perf lint](evidence/phase-3b.3-6/perf.log) は 0 件。git diff --check を実施 |
| modern | [SM75 / SM86 の 13 object](evidence/phase-3b.3-6/modern.log) を warnings-as-errors ON でコンパイル。対象は Qwen、H3 caller、既存 L0/L1。ptxas は build_rope の 40 bytes の local memory と、既存の幅 5120 の RMSNorm 2 種で .minnctapersm を無視する警告を出した。modern の最終リンク・GPU 実行、Windows 実機は未実施 |

設計時の Simplicity、Maintainability、Extensibility の監査で、[無効 tap を受理する旧動作](evidence/phase-3b.3-6/before.log)、タグと置換行の区別、例外時の所有順を確認した。Unslop 監査で、QKV 投影後の LayerNorm 出力を同一 stream の Attention に再利用し、modern 側の一時容量の増加を解消した。また、[数値異常後の pinned 残留](evidence/phase-3b.3-6/text-before.log)を再現し、文章のみのときも成功時に限って重みを保持するようにした。[CUDA 12.9 の capture 中の失敗](evidence/phase-3b.3-6/capture-before.log)は所有デバイス照会前に capture を検出することで解消した。

[実モデルでの異常系](evidence/phase-3b.3-6/lifecycle.log)では、重複行、疎な指定、1 MiB の予算、Graph capture を拒否し、Vision block、切替、LM 転送開始、LM 層での cancel と同じ Encoder での再試行を確認した。capture は呼出側で正常に閉じられる。実機が 1 枚のため別 GPU の stream を渡す検査と、意図的な実 OOM は実施していない。

## 次の段階

現時点は **Phase 3B.3-6 の完了候補、依頼者レビュー待ち**。-7 は承認後に開始する。通常 CLI / C API、Codecs と共有 Pipeline、画像付き cache identity、全尺での同時生存量と視聴・品質はその段階で扱う。単一画像以外の参照、疎な Vision、prefix KV 再利用、Graph、追加の量子化・LoRA は今回の検証範囲外。

-8 では FP32 LM の `carve_weights` と BF16 行の `MappedEmbeds` を、型と寿命を保ったまま共通 loader と residency に接続する。modern の `run_pass`、`run_lm_layers`、`readback_pass_outputs` に残る prefix・saliency・転送所有と、FP32 側の `Impl::run` の違いを整理し、共有の実行計画から backend を選ぶ。今回の CMake は modern と SM70 の両方に抽出した Vision 配置と CUDA 部分を加え、SM70 にだけ `vision_f32.cpp` を加えた。上流更新時は #299 の embedding と tap、Qwen の配置・層進行、kernel の分割と CMake source list が主な競合候補である。既存の pipeline_dense / registry_dense と Volta の CMake 早期分岐は残っている。

承認済み保留の Refiner strict、Video VAE Encoder の対 ComfyUI 相対 L2 **0.002647150 > 0.002**、Block49 の旧 raw / row / LSE 未達と公式 golden 未取得をそのまま引き継ぐ。今回の短尺成功でこれらの判定は変わらない。
