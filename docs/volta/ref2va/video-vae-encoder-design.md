# Video VAE Encoder の SM70 接続設計

2026-12-13 JST、Phase 3B.3-4。**3B.3-5 の実装は依頼者のレビュー・承認後に開始する。** 今回の実証は共有 Encoder のコンパイル、作業領域を計算する関数と共有前処理の試験まで。以下の畳み込み方式、作業領域の増分、許容誤差と実装順序は次 Phase の設計である。

## 1. 共有する実装と未解決の依存

[共有 Encoder](../../../native/src/models/h3/video_vae_encode.cpp) と [Conv API](../../../native/src/kernels/conv/conv.h) は本家 `86971e1` と同じ。別の Encoder クラスは作らない。

| 境界 | 責務と依存 |
| --- | --- |
| `Encoder::load` とコンストラクタ | Safetensors の shape/dtype を検査。latents_mean/std、25組の gamma/beta、34組の Conv weight/bias を読み込む。各種オフセット、最大生重みサイズ、pinned 領域を計画 |
| `make_encode_plan` / `select_plan` | 個数・16倍数の寸法、`split_tiles`、単一画像と17フレームの chunk、batch 上限。予算に合わせ full、8、4、2、1 枚の候補を試す |
| `measure_plan` / `carve_act` | `nn::Ctx::measure/over` と scope で配置を一致させる。重み常駐中に転送 staging と activation 領域を時間で共有 |
| `prepare_device_weights` | 正規化係数をまとめて転送。各層の生重み・bias を同じ stream で staging し、`weight_at`、`prepare_weight` を使って配置。単一画像でも転送元は全時刻 |
| `encode_impl` | RGB24 または half の model input を upload。座標、`launch_extract_tiles`、batch、D2D、pinned D2H、`sync_download`、CDHW 化、結合、正規化。既存 StreamSyncGuard と uploader の drain を維持 |
| `forward_batch` | conv_in、6段×2残差 block、4 downsample、conv_out、quant_conv。3個の 1×1 shortcut を含む。観測は `EncodeTap` |
| `run_conv` | 必要時に `stats → prepare`、その後 `convolve`。この1か所で実行用 workspace を渡せる |

以下は Phase 4 時点のビルド構成。現在は [8D](phase-3b.3-8d-report.md) の共有 `tela_h3_video_vae` が両方の Encoder を構成する。

[当時の CMake](https://github.com/maestro-mu/tela-volta/blob/cb5415ec6e0c1a85f01128ae2ab96a272dcde162/native/CMakeLists.txt) は SM70-only と CUDA 12.x を検査し [Volta.cmake](https://github.com/maestro-mu/tela-volta/blob/cb5415ec6e0c1a85f01128ae2ab96a272dcde162/native/cmake/Volta.cmake) を読んで return する。modern はその後の `tela_kernels` に `convolve.cu` と `prepare.cu` を含め、`tela_h3_video_vae` で Encoder をビルドする。

SM70 では `tela_core` が RAII、PinnedUploader、Safetensors、`tela_volta` が profile/capability、BLAS、Norm、`tela_volta_nn` が bounds 等を供給する。`tela_volta_codecs` に `models/common/tile.cpp`、`video_vae_patch.cu`、blend、FP16 Decoder、FP32 Audio が既にある。[VoltaDense.cmake](https://github.com/maestro-mu/tela-volta/blob/cb5415ec6e0c1a85f01128ae2ab96a272dcde162/native/cmake/VoltaDense.cmake) は固定 1Cat/CUTLASS と clean tree を確認し Attention を追加する。[VoltaPipeline.cmake](https://github.com/maestro-mu/tela-volta/blob/cb5415ec6e0c1a85f01128ae2ab96a272dcde162/native/cmake/VoltaPipeline.cmake) は現行の pipeline、CLI、C API を構成する。いずれの製品 target にも今回の Encoder は入らない。

`TELA_TESTS` のときだけ `tela_volta_encoder_check` が共有 Encoder と `prepare.cu` を静的アーカイブにする。`test_volta_video_plan` と `test_kernels_conv_prepare` が前処理オブジェクトだけを取り出す。Encoder オブジェクトを強制的に足した[負のリンク試験](evidence/phase-3b.3-4/expected-link-failure.log)で未解決だったのは `weight_bytes`、`weight_at`、`prepare_weight`、`convolve` の4関数。成功を返す代用品、実行時 fallback、未実装機能の capability は追加していない。

## 2. 固定するデータ契約

- `Shape{n,d,h,w,c}` は tile batch、時刻、高さ、幅、channel。`Pad{front,top,bottom,left,right}`。時間前方はゼロ、空間は端を重複させない reflect。Conv 内の追加 padding は0。フレーム最後の不足を `launch_extract_tiles` で末尾複製する処理とは別である。
- `Format::fp16`、`Path::base` のみを最初の SM70 計算対象とする。activation/weight は FP16、積和・bias・residual 加算は FP32、最終ストアは最近接偶数丸めの FP16。正規化済み latent は FP32。`fast` の half accumulation、`int8`、`int8_rot`、未知 enum と参照動画は入口で拒否する。サイズ照会には既存 `carve_act` の `int8_rot` 見積もりがあるため、見積もりと実行の許可を分ける。
- [前処理](../../../native/src/kernels/conv/prepare.cu)の `stats_bytes` は `F=N·D, G=32, V=C/8, L=(256/V)·32, J=ceil(HW/L)` とすると `align256(8FG)+8FJG` bytes。`stats` は各 item・frame・group について元の非 padding 領域を使う。母分散、ε=1e-6。`prepare` は正規化する場合だけ gamma/beta と SiLU を適用。`Input.codes` は連続 NDHWC、`scale=nullptr`、shape は padding 後。`prepared_bytes` は FP16 で `align256(2N(D+front)(H+top+bottom)(W+left+right)Cpad)`。RGB の 3→8 は余りをゼロにする。
- [重み処理](../../../native/src/kernels/conv/convolve.cu)は保存順 K,C,T,R,S から K,T′,R,S,Cpad へ並べ替える。`Cpad=align8(C)`、`T′=T−t_begin`。`Weight.codes` のパディングはゼロ。`weight_bytes` は FP16 で `align16(2KT′RSCpad)+align16(4K)`。`weight_at` が後段を FP32 bias に割り当てる。`scale=nullptr`。bias 省略時は0。重みブロック間は256バイト境界。
- `convolve` は相互相関。filter を反転しない。準備後の各軸について `out=floor((in−kernel)/stride)+1`。出力順は N,Z,P,Q,K。`K%8==0`、入出力の整合、正の stride、16バイト境界、十分な extent と実容量を launch 前に確認する。負数や積の overflow はサイズ計算前に拒否する。
- 通常9 block の conv2 では `residual == y`。各出力位置の旧値を読み終えてから一度だけ書く。両者に非 alias を仮定しない。拡幅3 block は `short_buf` を使う。部分重複や入力・重み・workspace との重複は許可しない。

### 1枚で省ける計算

`count=1` のとき D=1、front=0。T=3 の重みは `t_begin=2` で最後の平面だけを使い、T=1 は先頭のまま。因果的に前の2面はゼロ入力なので、この場合に限り T′=1 の Conv2D と同じ積和になる。down1/2 の `stride_t=2` もそのままで出力の深さは1。shortcut と quant_conv は無正規化・無 padding・同じ入力 channel 配置で `prepare` を通さない。特に48 channel は6ベクトルで256を割り切れず、一律に `prepare` すると拒否される。

参照動画では T=3、front=2、17→17→9→5→5 の時系列と chunk 間の出力規則を維持する必要がある。単一画像の最後の平面を各時刻へ流用できない。今回の合意範囲外とする。

## 3. 必須 shape と赤い mug

[checkpoint header と静的計算](evidence/phase-3b.3-4/shapes.json)には全34層の名前、元の KCTRS、最後の時刻、1 tile の出力行数と内積長を記録した。画像は幅320×高さ192。`split_tiles(320,64,256,16)` の開始 x は0と64、幅256、実際の重なりは192画素。高さは分割しない。通常 B=2、予算制約時は B=1。以下は1 tile、H×W。各段の block 0 は Cin→Cout→Cout、block 1 は Cout→Cout→Cout。両方の3×3は stride 1、same pad。拡幅時だけ block 0 に Cin→Cout の1×1を置く。

| 位置 | H×W | Cin→Cout | 後続 downsample の (時,空間) stride | 次の H×W |
| --- | --- | --- | --- | --- |
| conv_in 3×3 | 192×256 | 3 (pad 8)→128 | なし | 192×256 |
| down0 | 192×256 | 128→128 | (1,2) | 96×128 |
| down1 | 96×128 | 128→256 | (2,2) | 48×64 |
| down2 | 48×64 | 256→256 | (2,2) | 24×32 |
| down3 | 24×32 | 256→512 | (1,2) | 12×16 |
| down4 | 12×16 | 512→512 | なし | 12×16 |
| down5 | 12×16 | 512→1024 | なし | 12×16 |
| norm_out + conv_out 3×3 | 12×16 | 1024→48 | なし | 12×16 |
| quant_conv 1×1 | 12×16 | 48→48 | なし | 12×16 |

downsample は Cout→Cout の3×3、空間 pad は下・右に1だけ。same は上下左右1、1×1は全0。各軸とも256の正方形、最小32、境界を越える長さ272、複数行・列の tile、B=1/2/16 と端数 batch、行数が warp や GEMM 分割単位を割り切らない形状も試験する。16画素の辺は最深段で長さ1になり reflect 1 が成立しない。既存の16倍数検査を補い、呼出し前に拒否する。

[画素の変換](../../../native/src/models/h3/kernels/video_vae_patch.cu)は RGB24 の場合 `half(2·u/255−1)` とし、half model input の場合は C,D,H,W から読む。双方で既存の half 演算による `(x+1)·0.5` と ImageNet の mean/std を使う。生の [0,1] を model input に入れない。

出力は tile ごとに48 channel の NDHWC を CDHW へ変換する。`stitch_chunk` は元の上隣、次に左隣から境界を混合し、重なり幅 e の各位置 i で現 tile の係数は i/e。half への丸め位置を保つ。mug は横12 latent 列が重なり、左4列と右16列で幅20になる。先頭24 channel のみ `(float(v)−mean[c])·(1/std[c])` で出力する。分散側のサンプル抽選はしない。

## 4. SM70 の計算方式

**第一選択は画像1枚に限定した行分割 im2col と既存 `linear::dense_gemm` の組合せ。** T′=1 の性質を使い、GEMM と epilogue を時間軸の有無から分離する。1×1 では直接行列を渡す。直接畳み込みは比較用に限る。

| 候補 | 工数・shape・配置 | 精度と scratch | 性能見通し・拡張と差分 |
| --- | --- | --- | --- |
| CUTLASS Sm70 implicit GEMM | 大。NDHWC/KTRSC、Cpad=8、K=48、stride、tail ごとの iterator・fragment 検証が必要 | FP32 accumulator と専用 epilogue。展開行列は不要 | 転送削減の余地。動画も設計可能。固定版の型実体化とレジスタ圧は未検証。Turing の tile の差替えだけでは成立を保証できない |
| 行分割 GEMM | 中。全34 shape。TRSC 順に入力だけ展開し、重みはそのまま利用 | FP16×FP16→FP32、FP32 の一時出力、上限付き行領域と BLAS workspace | Decoder の BLAS と cache を利用。メモリ往復が増える。将来は gather の時間添字を増やせる |
| 独立した1枚専用 Conv2D | 中〜大。T′=1 と判定済みの全 shape に限定 | FP32 集計が可能。方式により tile のみ、または別 workspace | 時間計算の省略は上記 GEMM でも得られる。専用 executor を増やすと動画で二重保守 |
| 単純な直接 Conv | 小。添字、pad、bias、alias の対照に適する | FP32 逐次 FMA、追加領域は小さい。独立 FP64 基準が別途必要 | 大きい積和で Tensor Core を生かせない。検証用の小 shape まで |

指定2 tile の padded GEMM は積和を2演算と数えて約327 GFLOP。3×3の展開データは累計約1.62 GB、FP32 出力は約0.45 GB（いずれも書込み片道、同時常駐量ではない）。[層別表](evidence/phase-3b.3-4/shapes.json)の `M·inner·K` から算出した。実速度は未測定。初回は層別に展開、GEMM、epilogue と stage 全体を測り、転送が支配的な層だけ implicit 化を検討する。

### 接続方法と所有権

1. `convolve.cu` 内の `weight_bytes/weight_at/prepare_weight` とその kernel を、CUTLASS 計算部に依存しない共通の重み用翻訳単位へ移す。実装を複製しない。modern と SM70 の両方で同じコードを選ぶ。SM70 側の `conv::convolve` だけを専用の計算用ファイルに置き、modern の再帰列挙からは除く。
2. #285 の9引数を保つため、次 Phase では `Input` の末尾に既定で空の型付き非所有 workspace view を設ける案を採る。`carve_act` で計画した領域と数値 status の参照を `run_conv` が直接入力・前処理済み入力の両方に設定する。modern は追加容量0。SM70 では未設定や不足を事前拒否する。内部型の変更時に両側の集成体初期化、全 caller、ABI への非露出を再検査する。stream 別の隠れた scratch、グローバル状態、空バッファでの成功は禁止。
3. `M=ZPQ` を tile 内で固定順に分割、`N=Kout`、`K=T′RSCpad`。重み行列は [N,K]、分割後の行数を r として入力は [r,K]、結果は [r,N]。`trans_w=true, trans_x=false, alpha=1, beta=0`。 [FP16 Decoder](../../../native/src/models/h3/video_vae_fp16.cpp) の最終投影と同じ `CUDA_R_16F / CUDA_R_32F / CUBLAS_COMPUTE_32F`、bias なしの設定を使う。Decoder の中間 `gemm` は出力が half のため転用しない。FP32 で bias、次に旧 residual を加え、half 化は最後の1回にする。非有限、half overflow、変換前後の異常を検出し、同期済みの download 境界で報告する。
4. [BLAS](../../../native/src/kernels/linear/blas.cpp) の `AlgoKey` は device、m/n/k、batch、leading dimension・stride、型、alignment、workspace サイズ、転置、bias、beta 有無を区別する。端数を含む必要な計画を cold path で準備する。未対応 plan は明示エラー。tile 数を変えても1 tile 内の分割を変えない。重み upload 完了前の上書き、切替時の未完了処理、失敗後の半端な plan 公開を防ぐ。
5. 成立後は試験用 archive を外し、同じ共有 source と SM70 leaf を既存 `tela_volta_codecs` に移す。GPU と build、精度、入力を集中判定し、通常 Pipeline の画像入力は Vision と統合するまで拒否を継続する。

### 予算を決める式

現行の device 必要量は `prepared_weights + max(max_raw_conv_bytes, carve_act_peak)`。各 allocation を `Bump` で256バイトに整列する。`carve_act` は A/B、`max(prep_lvl0,align256(prep_hi)+short_bytes)`、stats、tile_in、chunk_in、coords、chunk_out を順に持つ。shortcut は prep と同時に生存する。`select_plan` は最小 batch でも予算超過なら1を返し得るため、最終 `measure_plan` と利用可能上限を比較してから実行する。

初期分割上限は1 tile あたり1024行。各層で `r=min(1024,M)` として `align256(2rK)+align256(4rN)` を計算し、1×1 の第1項を0にする。全層中の最大に既存 BLAS 4 MiB を加え、activation 区間で再利用する。別に status 1語を割り当てるなら丸め込みで256 bytes を加算する。1024行は設計初期値で最適性は未検証。

| 赤い mug の静的見積もり、bytes | B=1 | B=2 |
| --- | ---: | ---: |
| prepared weights（norm 43,520 を含む） | 121,232,896 | 121,232,896 |
| 最大 staging | 56,625,152 | 56,625,152 |
| 現行 activation | 38,705,664 | 77,005,568 |
| 現行 scratch | 177,858,048 | 198,238,464 |
| GEMM 追加領域 | 12,845,056 | 12,845,056 |
| 提案 scratch（status 別） | 177,858,048 | 211,083,520 |

[算出手順](evidence/phase-3b.3-4/shapes.py)は header とコードからの計算。実行時は `nn::Ctx` を唯一の配置元とする。重み用 host pin 360,676,096 bytes、PinnedUploader、pinned 出力、host tile、driver 等は device scratch の外。32 GiB 適合は実測で確認する。

## 5. 実装前に固定する比較基準

[既存 fixture](evidence/phase-3b.3-3/fixture-manifest.json)の `reference.png` (320×192、SHA-256 `fedc5b65b2987e09797a979c5f04020c2bb309cc8a3a96d33583025b16b486fa`) と [Video VAE FP16](baseline-manifest.md) を使う。ComfyUI `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` の [既存取得手順](evidence/phase-3b.3-3/reference-encode.py) は RGB/255、`vae.encode(image).float()`。固定された `conditioning.safetensors` の `reference_latent` は F32 [1,24,1,12,20]、5,760要素、payload SHA-256 `95511bfbee971ace950391a51c192fd9eb70f05842e0210c254e7a4609efbf32`。packed `cond_video` とは並びが異なる。既存の [再照合結果](evidence/phase-3b.3-4/history.json)を基準にする。

1. **最適化前の独立系。** FP64 で生 KCTRS から全時刻・因果ゼロを含む相互相関を直接計算し、別に FP32 FMA と所定の half 丸めを再現する。production の packing、gather、GEMM を Oracle に使わない。単一画像の先頭2面だけを変更しても不変、最終面の変更では出力に差が出ることを確認する。端と中心、stride の偶奇、全出力 channel、別 residual と同位置 residual、広い値域、ほぼゼロ、NaN/Inf、部分 warp を含める。
2. **局所値。** 小 shape は全要素、全34 production shape は [既存 Conv 試験](../../../native/tests/l0/kernels_conv_convolve.cpp)の積和予算3億/ケースを基準に境界・末尾・中央と等間隔の行を事前固定し、全 channel を採る。元入力からの照合と各層に同じ実入力を与えた局所照合を区別する。`||y−ref64||₂ ≤ 1.05·||half_RN(ref64)−ref64||₂`。床0では誤差0。独立 FP32 の丸め誤差も記録し、相殺点は絶対誤差と積の絶対値和を併記する。bias・padding・転置・T の選択とゼロ埋めを個別に検査する。
3. **統計と前処理。** [既存試験](../../../native/tests/l0/kernels_conv_prepare.cpp)の平均誤差（標準偏差単位）・逆標準偏差相対誤差は各1e-5以下。FP16 は規定の丸め床×1.02 と事前固定済み reference がある場合の既存条件。padding は完全一致。内部 NaN/Inf は失敗として位置を記録する。
4. **中間と最終値。** 比較専用に同一の固定画像から ComfyUI の前処理、conv_in、12 block、4 downsample、conv_out、quant_conv、結合直前・直後と正規化後を採取する。既存 `capture_tap` は最初の chunk/batch の先頭 tile 19点に限られる。x=0,64 の両 tile を個別にも照合し、通常 batch の両出力は観測用 build で保存する。前処理や外部実装の分割が違う場合は同一 tile の局所差と全画像の最終差を分ける。過去取得した最終値は差し替えない。
5. **受入値。** [既存 L1](../../../native/tests/l1/vae_encode.cpp)の FP16 sheet 基準から、mug の正規化後も相対 L2 ≤ 0.002 を事前上限とする。RGB24 と half model input の両方で判定する。guide 専用 quant_conv の FP64 基準 5.025e-4 は元の試験に限定する。新しい中間 tap の累積誤差は候補 kernel 実行前に独立 FP32/FP64 逐層結果と固定 ComfyUI との差を記録し、各 tap の上限を両者の対 ComfyUI 誤差の大きい方に固定する。ゼロ分母では絶対 L2 を使用する。相対 L2、最大絶対差、RMS、cosine、非有限数を記録する。reference 不足は未判定。超過時は原因を切り分け、閾値を緩和しない。
6. **決定性と運用。** 全層と最終 latent を同一条件で3回、B=1/2、再 load、短長交互、失敗後 retry で byte 比較する。GEMM の eager/graph と再計画を対応範囲で検査し、未対応 graph は明示拒否。既存の sweet lock 下で focused sanitizer 4種、spill、pin・stream 解放、`profile_mem.py --repeat 2` と T2VA/固定 Request 回帰を行う。

実装順は fixture・独立基準の凍結、重みの共有抽出、workspace と能力検査、1×1 と3×3、全 production shape、両 tile と最終 latent、解放と性能、回帰。主なリスクは FP32 積和順、残差の alias、外部実装の tile 境界、入出力の half 丸め、GEMM の一時転送量である。
