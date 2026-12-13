# Phase 3B.3-5　V100 での共有 Video VAE Encoder

2026-12-13 JST。対象は `maestro-mu/tela-volta`、`feature/volta-ref2va`。

**精度条件未達。今回の成果物は完了候補に含めない。** 赤いマグカップの参照画像を共有 Encoder に渡し、正規化済み FP32 latent を生成できた。両入力で保存済み latent との相対 L2 が **0.00264715** となり、固定上限 **0.002** を約32.4%超えた。全34層を同じ入力で個別に検査すると、合成値・実モデルとも FP64 に対する丸め誤差の条件を満たす。最初の畳み込みから ComfyUI と丸め位置が異なることを確認した。後段で差が拡大する要因ごとの寄与は未確定である。

| 検査 | 結果 |
| --- | --- |
| 共有 Encoder と SM70 Conv | 実モデルの両タイルで動作。重み準備は modern と共通 |
| [同一入力の単体比較](evidence/phase-3b.3-5/verdict.json) | 合成・実画像で各34/34層。2タイルで各604,160出力を独立照合 |
| [RGB24](evidence/phase-3b.3-5/rgb.json) と [FP16 model input](evidence/phase-3b.3-5/model.json) の累積差 | 両入力で前処理は一致。各19点×2タイル、結合直後、最終 latent がそれぞれ事前上限を超過 |
| 再実行と資源解放 | 全層と最終値がバイト一致。キャンセル後・失敗後の再実行と解放を確認 |
| DiT 接続 | 固定文章条件で新旧の参照を使い、1・8 step を実行。8 step から映像と音声を復号 |
| 既存経路 | 主要4バイナリと既存92 object が開始時と一致。短尺の固定 Request と保存済み全尺記録を再照合 |

[証拠一覧と再現方法](evidence/phase-3b.3-5/README.md)にコマンドを記載した。保存値・閾値は変更していない。通常 CLI / C API の画像入力は未解禁。Phase 3B.3-6 は依頼者のレビュー・承認待ちである。

## 1. 変更と所有関係

開始は承認済みの `cb5415ec6e0c1a85f01128ae2ab96a272dcde162`、前回実装終端は `e9ae94e94eb4313dc6b3e5c1a34ab2fa9ac01f50`。Conv API は本家 `86971e180abe7de497b12c3e2086f2e1e2c603c0` に由来する。[本家取り込み台帳](upstream-integration.md)と [事前設計](video-vae-encoder-design.md)を引き継いだ。今回の実装・試験コード終端は `7a03534794d676cfcbc51132689d3392dba4df78`。以後の記録・文書は実装の計測対象外である。

| 境界 | 実装と再利用 |
| --- | --- |
| 重み | `21bd568` で [convolve.cu](../../../native/src/kernels/conv/convolve.cu) から `weight_bytes`、`weight_at`、`prepare_weight` と準備 kernel を純粋抽出。`d2c0320` で翻訳単位を [packing.cu](../../../native/src/kernels/conv/packing.cu) とした。`f42fa4f` で前処理の重複した形式判定を共有化 |
| データと能力検査 | `eb4a69a`。[conv.h](../../../native/src/kernels/conv/conv.h) の `Input` 末尾に既定で空の非所有 `Workspace`。`convolve` の9引数と C ABI は維持。modern の追加 scratch は0 |
| SM70 計算 | `0baf9fa`。[compat/leaf.cu](../../../native/src/kernels/conv/compat/leaf.cu) に行展開、既存 `linear::dense_gemm` 呼び出し、FP32 加算と status を集約 |
| 共有 Encoder | `c47bae1`。[video_vae_encode.cpp](../../../native/src/models/h3/video_vae_encode.cpp) の計画、配置、`run_conv`、診断 tap、異常時の解放を接続。`Encoder::encode` 末尾に既定 null の cancel、`EncodeTap` に tile 番号を追加。内部 C++ 利用側は再コンパイルを要する |
| ビルド | `dc80128`。[Volta.cmake](../../../native/cmake/Volta.cmake) の compile-check 用 archive を廃止し、既存 `tela_volta_codecs` に準備、重み、leaf、共有 Encoder を追加。[modern の列挙](../../../native/CMakeLists.txt)から Conv の compat だけを除外 |
| 試験 | `8ff8f24`、`c14e4f3` で入力・独立比較を先に固定。`dc80128`、`0ae80c0`、`fb07bc6`、`35a593f`、`7a03534` で実機試験、解放、境界を検査・修正 |

`Encoder::load` と生重みの保持、`make_encode_plan`、`select_plan`、`prepare_device_weights`、`forward_batch` の層順、#285 の統計・前処理、タイルの抽出・結合、正規化は既存処理を使う。SM70 は1枚、各辺32以上の16倍数、FP16/base、Graph OFF に限定した。予算の最小候補も実行前に再計測する。動画、INT8/rotated、half 積和の fast path、未定義形式、capture を拒否する。`carve_act` の INT8 を含むサイズ照会は残した。

生重み KCTRS の T=3 では `t_begin=2`。K,T′,R,S,Cpad へ配置し、Cpad は8の倍数とする。RGB の余剰5成分、未指定 bias はゼロ。入力の reflect・因果 padding は既存 `prepare` が担当する。leaf は準備済み NDHWC から1タイル内で最大1,024行ずつ TRSC 順に展開し、1×1・空間 stride 1 なら元の行を直接使う。M はタイル内の出力位置数、N は出力チャンネル、K は T′RSCpad。FP16×FP16 → FP32、`CUBLAS_COMPUTE_32F`、α=1、β=0。FP32 の和に bias、次に residual を足し、最後の1回だけ最近接偶数で FP16 化する。通常9ブロックの `residual == y` では同じ位置の旧値を先に読み、部分重複は禁止する。

`nn::Ctx` の measure と実配置は同じ `activations` を使う。scratch の所有者は呼び出し元。256バイト境界の領域に status、BLAS 4 MiB、必要な列と FP32 一時出力を置き、最大の層に合わせて再利用する。stream、device、申告容量、ポインタ属性、16バイト整列、積の上限と範囲重複を照合する。生ポインタの実割当長は呼び出し元の契約である。各実行で status を初期化し、非有限値を bit 0、half 化による Inf を bit 1 に集約し、既存の download 同期で拒否する。通常経路に層別同期や個別の GPU 確保を追加していない。

BLAS の計画は[既存キャッシュ](../../../native/src/kernels/linear/blas.cpp)が端数を含む shape の初回に作成し、使用可能な algorithm が決まってから登録する。device、形状、各 stride、型、転置、alignment、作業量などがキーに入る。初回や新しい shape の途中に探索費用が生じる。全層の事前一括探索 API は追加していない。未対応時は例外となる。上流更新時は重み関数を両方に戻さず、共通 TU として差分を適用し、`Input` の集成体初期化、tap と cancel、CMake の列挙を両側で再検査する。

## 2. 独立計算と全34層の判定

[固定素材の実照合](evidence/phase-3b.3-5/baseline.json)では画像 `reference.png`（320×192）の SHA256 が `fedc5b65b2987e09797a979c5f04020c2bb309cc8a3a96d33583025b16b486fa`、`minimax_h3_video_vae_fp16.safetensors` が `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522`、既存参照 payload が `95511bfbee971ace950391a51c192fd9eb70f05842e0210c254e7a4609efbf32` と一致した。

[独立 Oracle](../../../native/tests/volta/encoder_conv_oracle.h) は入力座標を鏡映し、生 KCTRS と因果ゼロから順次 FP64 相互相関と FP32 `std::fma` を別々に計算する。製品の packing、im2col、GEMM、epilogue は使わない。[本家 L0](../../../native/tests/l0/kernels_conv_convolve.cpp) の判定は、FP64 解に対する出力の二乗誤差和が、FP64→FP32→FP16 丸めの二乗誤差和の 1.05² 倍以下。保存基準がある場合の追加判定も丸め床×1.05 と保存値の大きい方を上限とする。今回の試験では直接 FP64→FP16 の床も計算し、両方の小さい方を使用した。床が0なら誤差0を要求した。FP32 FMA と丸めた FP32 との差は別に記録した。

[小規模試験](evidence/phase-3b.3-5/conv-small.log)では全出力を比較。先頭2面だけの書換えでは不変、最終面では変化した。時間切出し0/1/2、1×1・3×3、stride 1/2、1,025行、padding、bias の有無、3種類の residual、相殺、最大有限値、最小 subnormal、丸め中点、加算順、出力ガードを検査した。NaN 入力、Inf 重み、NaN bias、−Inf residual は status 1、実 overflow は2、再試行は0だった。

[34層の仕様](evidence/phase-3b.3-4/shapes.json)をそのまま使い、合成入力は seed 703035＋層番号。全出力チャンネルを、四隅、中心、1,023/1,024 行境界と等間隔の位置で両タイルから採取した。1層3億積和・48行を上限に、計1,562行を比較した。重みは全60,566,784要素と FP32 bias 13,920要素を毎層の生値と照合した。

| 測定 | 比較した出力 | 誤差と丸め床の比の最大値 | 最大となった層 | status |
| --- | ---: | ---: | --- | --- |
| [合成・実寸](evidence/phase-3b.3-5/conv-full.log) | 604,160 | 1.00002034 | `encoder.down.0.downsample.conv` | 全層0 |
| [実モデル・同一入力](evidence/phase-3b.3-5/local.log) | 604,160 | 1.00062484 | `encoder.down.0.block.0.conv1` | 全層0 |

合成試験では各回112,693,248要素の全出力を3回バイト比較した。独立数値比較は上記の抽出範囲に限る。実モデルでは[観測用の別ビルド](evidence/phase-3b.3-5/same-input.py)で各層の前処理後の内側だけを入力とし、padding を独立に再構成した。上書き前の residual と元の KCTRS を使い、同じ製品 kernel の結果を比較した。この試験は前段の差を持ち込まない。GroupNorm と activation は既存の [prepare 試験](../../../native/tests/l0/kernels_conv_prepare.cpp)の統計誤差各 1e-5、FP16 丸め床×1.02、固定基準と padding 検査を維持した。

## 3. 実画像で最初に差が出る位置

比較用に ComfyUI `9e7bef5`、PyTorch 2.10.0+cu126、cuDNN 91002 の専用 process を使った。[再取得した最終値](evidence/phase-3b.3-5/reference.log)は以前の payload とバイト一致した。分割は両実装とも高さ192、幅256、x=0 と64。RGB24 と FP16 CHW の前処理後の値は2枚とも ComfyUI と一致した。

[固定基準](evidence/phase-3b.3-5/limits.json)では [既存 CPU 参照](../../../native/tools/capture/vae_references.py) を FP32 と FP64 でそれぞれ入力から連続実行し、各境界の対 ComfyUI 相対 L2 の大きい方を上限にした。ゼロ分母では絶対 L2 を使う。最終値は[本家 L1 の FP16 sheet](../../../native/tests/l1/vae_encode.cpp) に合わせて両入力とも0.002。guide の `quant_conv` 用 5.025e−4 は今回の sheet には適用していない。

代表点を抜粋した。各列は相対 L2、左と右の順に「実測 / 上限」を示す。ブロック途中での再初期化はない。

| 境界 | 左タイル | 右タイル |
| --- | ---: | ---: |
| 正規化済み入力 | 0 / 0 | 0 / 0 |
| conv_in | 0.00033991 / 0.00029169 | 0.00033991 / 0.00029169 |
| down0.block1 | 0.00069441 / 0.00064358 | 0.00069441 / 0.00064358 |
| down1.block1 | 0.00090115 / 0.00083510 | 0.00089998 / 0.00083595 |
| down2.block1 | 0.00097842 / 0.00088209 | 0.00098493 / 0.00089216 |
| down3.block1 | 0.00100297 / 0.00088944 | 0.00100050 / 0.00087602 |
| down4.block1 | 0.00107346 / 0.00096103 | 0.00107302 / 0.00093679 |
| down5.block1 | 0.00080875 / 0.00066330 | 0.00143047 / 0.00099546 |
| conv_out | 0.00060765 / 0.00056647 | 0.00286889 / 0.00155556 |
| quant_conv | 0.00048635 / 0.00041397 | 0.00103384 / 0.00063483 |

結合直後の48チャンネルでは **0.00067611 / 0.00050297**。Native 側は両 `quant_conv` の実測から横12列の重複を FP32 で混合し、half に戻した値を再構成した。先頭24チャンネルを元の係数で正規化すると、実 Encoder の出力と全バイトが一致した。ComfyUI 側は結合直後を直接採取した。

| 正規化済み FP32 [1,24,1,12,20]、5,760要素 | 相対 L2 | 最大絶対誤差 | RMS | cosine | 非有限数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB24 対保存値 | 0.002647150 | 0.13772047 | 0.002827504 | 0.999996498 | 0 |
| FP16 入力対保存値 | 0.002647150 | 0.13772047 | 0.002827504 | 0.999996498 | 0 |

両入力の出力 SHA256 は `035f33611d7c39e6c240ea5f464d5575335212deedf431ca0d41f9e786cf61ea`。Native の対 FP32、対 FP64 相対 L2 は 0.00130580、0.00130549。独立 FP32、FP64 の対保存値は 0.00148181、0.00148208 だった。合否の比較先はあくまで保存値である。

### 丸め位置の調査

1. [最初の層](evidence/phase-3b.3-5/rounding.json)で独立 FP64 解を直接 half にした場合、各タイル6,291,456要素中 Native と違うのは97要素。FP64 に対する丸め床は 0.0002288660683、Native は 0.0002288660687。この最寄りの half を ComfyUI と比較しても相対 L2 は 0.0003399110 で事前上限を超える。
2. [比較専用の追加観測](evidence/phase-3b.3-5/bias.json)で外部実装の42点の hash を再確認した。この環境の `comfy/ops.py` は `NVIDIA_MEMORY_CONV_BUG_WORKAROUND` が有効で、該当する62回では `torch.cudnn_convolution` の FP16 出力に bias を加えている。残る6回も含め、実際の68回の出力と「bias なし FP16 出力に bias を別加算」した対照が全112,693,248要素で一致した。`CausalConv3d` の residual 加算も後段にある。対照値は Encoder に戻していない。
3. [誤差範囲の試算](evidence/phase-3b.3-5/bias-probe.py)では、初層の FP32 誤差が `γ × (Σ|xw| + |bias|)` 以下と仮定した。`u=2⁻²³`、`γ=73u/(1−73u)` とし、ゼロ埋めを含む72項と bias に余裕を持たせた。FP64 解の上下端を half に丸め、各範囲で ComfyUI に最も近い値まで許しても相対 L2 の下限は **0.000316995**。各タイルで Native の範囲外は0、ComfyUI は795,348要素。これは仮定付きの初層の診断であり、Tensor Core 全般や最終 latent の不可能性を証明するものではない。
4. 別の CPU 診断で、畳み込みの和を FP64 で求め、FP32 に変換して bias・residual を加え、各層で half に戻した。正規化・活性化も独立計算して half にした。この連続計算でも保存値との差は 0.00247569、Native との差は 0.00056931。実測の最大差は `[0,14,0,2,10]` で Native 1.18996、保存値 1.32768、連続 FP64 1.25702。二乗誤差の41.19%がこの1点、91.59%が上位10点に集中した。

初層で指定どおりの1回丸めと対外部上限の両立が難しい。右タイル後半の拡大には、統計・活性化、bias、residual と累積した入力差も影響し得る。初層だけで最終差を説明したとは判断していない。bias 前の half 化、既存 Norm の変更、GEMM の実測値による選別、入力・保存値・閾値の差し替えはいずれも行わなかった。

## 4. 決定性・異常系

- [固定画像の観測](evidence/phase-3b.3-5/traced.log)は RGB24 と FP16 のそれぞれで B=2 を3回、B=1 を容量不足の前後で実行した。32×32、256×256 を挟んだ再実行、予算変更と再計画、再ロードでも入力と全34層×両タイル、最終値がバイト一致した。tap 無効時の最終値も一致。再実行と照合したファイルは2入力で計142件。観測は `EncodeTap` を要求した場合だけ行う。
- [追加の境界試験](evidence/phase-3b.3-5/tiles.log)では seed 703035 の合成 RGB24 を使用。高さ×幅 272×192、272×272、656×848、48×80 で通常計画と最小計画の最終値が一致した。656×848 は20タイルで、B=16 の後に4枚が残る。ここでは全層の tap 比較を行っていない。
- [capture 時の不具合](evidence/phase-3b.3-5/capture-before.log)では stream の所有者照会が capture を無効化した。`0ae80c0` で先に capture 状態を検査し、明示拒否後に正常に終了できるようにした。[既定 stream の不具合](evidence/phase-3b.3-5/default-before.log)では null の終了待ちが省略され、キャンセル後に未完了処理が残った。`fb07bc6` と `35a593f` で既定 stream のハンドルを明示した。
- [最終 lifecycle](evidence/phase-3b.3-5/lifecycle.log)で寸法、動画、INT8、capture、予算不足、Inf、実行中の cancel を検査。明示 stream と既定 stream の両方でキャンセル直後の `cudaStreamQuery` と再試行が成功。`PinnedUploader::DrainGuard` と device guard を用い、pinned 出力の拡張は新規確保後に入れ替える。終了時の pinned 使用量は0。

## 5. 共有 Request からの短尺生成

[実行手順](evidence/phase-3b.3-5/request-run.sh)は前回の固定テキスト、Vision タグ、Eros INT8、LoRA なし、seed 703033、320×192、22フレーム、LCM 8、CFG 1 を維持した。1 step は同じ schedule の先頭のみ。Native の実測値を [engine::pack の試験](evidence/phase-3b.3-5/request-pack.cpp)に渡し、参照値の先頭を変更した場合に条件が変わることも確認した。全734行、text 180（Vision タグ62）、映像420、音声74、参照60行 `[674,734)`。異なる時刻数は先頭2、その後3。`cond_video` 以外の保存フィールドはバイト一致し、各 Request と GPU 上の参照も一致した。

| [新旧の差](evidence/phase-3b.3-5/request-comparison.json) | 最終 Video 相対 L2 | 最終 Audio 相対 L2 | 固定 Request の旧記録との一致 |
| --- | ---: | ---: | ---: |
| 1 step | 0.00002810 | 0.00003736 | 11/11ファイル |
| 8 step | 0.00220739 | 0.00056441 | 25/25ファイル |

8 step の結果を [固定](evidence/phase-3b.3-5/request-fixed-decode.log)・[Native](evidence/phase-3b.3-5/request-native-decode.log) とも既存映像・音声 Decoder で復号した。固定側は以前の MP4、全22フレームの RGB24、復号 PCM まで一致。Native 側は固定側と22フレームすべてで画素差があり、8 bit 値で RMS 1.2712、最大22、PSNR 46.05 dB。32 kHz ステレオの MP4 復号後 PCM 59,392個の float 値で RMS 0.00021957、最大 0.00643171。圧縮前出力の hash は各 decode ログに分けた。

フレーム 0・5・10・16・21 の並びとフレーム10の原寸160×160切り出しでは、赤いマグ、取っ手、湯気、机の輪郭が双方で保たれ、明らかな配置崩れは見られなかった。音声の主観品質と本人の再生・視聴承認は未確認。接続の確認範囲は固定文章条件の短尺である。Qwen Vision/LM は未実装で、完全 Native Ref2VA の認定は行っていない。

## 6. 性能とメモリ

sweet の Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14.3、Release、SM70-only。`/tmp/tela-volta-phase2a.lock` の下で競合を確認し、測定とビルドを直列に実行した。比較用 PyTorch の CUDA runtime は12.6。数値検査後に計測し、結果選別のための kernel 変更は行っていない。

[profile_mem.py の2プロセス](evidence/phase-3b.3-5/memory.log)は各々ロード後、固定 RGB 画像を tap なしで11回 encode した。GPU trace 無効時の値で、ロードはモデル読み込み・host pin を含む。cold は各プロセスの初回であり、OS のファイルキャッシュは消去していない。

| 区間・資源 | 1回目 | 2回目 |
| --- | ---: | ---: |
| モデルロード | 95.372 ms | 96.592 ms |
| 初回 encode | 120.378 ms | 123.850 ms |
| プロセスのピーク VRAM | 512 MiB | 512 MiB |
| ピーク RSS（ツール表示） | 975.50 MB | 975.38 MB |
| swap / 終了後の VRAM 増分 / 孤児 | 0 / 0 / 0 | 0 / 0 / 0 |

温間20回の全 encode 時間は中央値 **58.708 ms**。[メモリ検査](evidence/phase-3b.3-5/memory.json)は上限8G、10 ms 間隔、両回とも書き込み0、OOM・VRAM leak 検出なし。ページ整列後の重み pin は 360,677,376 bytes、upload と出力を含む実測合計は 427,843,584 bytes。これは観測したプロセスと反復回数での結果である。

| 処理 | 温間の実測 | 計測方法 |
| --- | ---: | --- |
| 重み・Norm の H→D | 27.695 ms | [nvprof](evidence/phase-3b.3-5/timing.json) の2回目、69転送 |
| 重み準備 | 3.965 ms | 34 kernel。転送開始から準備完了までの経過は32.011 ms |
| 画像・座標の H→D とタイル抽出 | 0.020 / 0.006 ms | 2転送と1 kernel |
| GroupNorm 統計 | 0.766 + 0.130 ms | 部分集計と最終集計が各25回 |
| 活性化・padding | 1.459 ms | write 30回 |
| im2col | 3.379 ms | 660回 |
| GEMM | 17.386 ms | split-K の集約を含む |
| FP32 epilogue | 2.217 ms | 690回 |
| タイル複製・結合など / 正規化 | 78.304 / 11.171 µs | [別の host 計時](evidence/phase-3b.3-5/clock.log)で `stitch_chunk` の温間10回の中央値 |

GPU 各行は同じ trace 内の処理時間の合計。転送開始から最終 download 完了までの経過は59.814 ms。別実行の host 計時と単純合算しない。最大のコストは毎回の重み転送で、im2col が GEMM を上回った層は0。比率が最も高い `encoder.conv_in` でも約73%だった。将来は、Encoder と後段の同時常駐量と解放境界を確認した上で、重み再転送を省ける条件を先に検討できる。Implicit GEMM は未導入。

| 計画済み device 領域、bytes | B=1 | B=2 |
| --- | ---: | ---: |
| 前回の提案値 | 177,858,048 | 211,083,520 |
| 現在の `scratch_bytes` | 177,858,048 | 211,083,776 |
| 差分 | 0 | +256 |

準備済み重み 121,232,896 bytes に、生重み staging と activation 領域の大きい方を足した量。層別 Conv workspace は 4,231,424〜12,845,312 bytes。status 1語の整列で256 bytes 増えた。B=1 は staging が最大なので変化しない。ドライバや CUDA context を含むプロセスのピークとは区別する。

## 7. 安全性・互換性と回帰

[変更対象の SHA256](evidence/phase-3b.3-5/source.sha256)、[バイナリ・依存の同一性](evidence/phase-3b.3-5/identity.json)、[コンパイル条件](evidence/phase-3b.3-5/commands.json)を保存した。1Cat と CUTLASS は固定 revision で clean。SM70 の既存設定は warnings-as-errors OFF、modern は ON。`70ee704` 時点の初回目録は `2d8175f` に残した。共通の終了待ち修正と境界試験追加後、SM70 codec archive の SHA256 は引き続き `ef6a3d104ea54f78a555bfee03eb4e0d546c0aecb81f4581455897ce1f5ffc26`。更新した試験バイナリで入力別の再照合、同一入力プローブ、解放、計時を再実行した。

| 検証 | 結果と範囲 |
| --- | --- |
| [Release](evidence/phase-3b.3-5/final-build.log)・[CPU](evidence/phase-3b.3-5/cpu.log)・[GPU L0](evidence/phase-3b.3-5/l0.log) | CPU 11/11、既存 L0 8件と新規1件の9/9、全層 L1 `volta_encoder_shapes` 1/1。実モデルは外部素材を明示して直接実行 |
| Focused compute-sanitizer | 小規模 Conv の [memcheck](evidence/phase-3b.3-5/memcheck.log)・[initcheck](evidence/phase-3b.3-5/initcheck.log)・[synccheck](evidence/phase-3b.3-5/synccheck.log) でエラー0、[racecheck](evidence/phase-3b.3-5/racecheck.log) hazard 0。[実モデル lifecycle の memcheck](evidence/phase-3b.3-5/leak.log) は0 errors、0 bytes leaked。全 Pipeline の racecheck は未実施 |
| [Host ASan/UBSan](evidence/phase-3b.3-5/asan.log) | 共有 Encoder と試験の C++ 翻訳単位を計装し、lifecycle 合格。初回は CUDA 初期化がメモリ確保エラーで [skip 77](evidence/phase-3b.3-5/asan-skip.log)。プロセス限定で `ASAN_OPTIONS=protect_shadow_gap=0` とし、実デバイスで再実行。shadow gap の保護外と非計装ライブラリは検査範囲外 |
| [SM70 spill](evidence/phase-3b.3-5/spills.json) | 14対象214件で hot 0。既存の cold 許可 `build_rope_kernel` が1件。[resource と SASS のキー](evidence/phase-3b.3-5/coverage.log)を照合し、`l2.cu.o` のみ空の実体を別検査 |
| [modern](evidence/phase-3b.3-5/modern-spills.json) | sm_75・sm_86 の Conv 3 TU、Encoder、Codecs、L0 2件と L1 の計8 object。120件で spill 0。Encoder に SM70 workspace 参照なし。全体リンク、modern・Windows 実機は未実施 |
| 静的検査 | [style](evidence/phase-3b.3-5/style.log) と [perf](evidence/phase-3b.3-5/perf.log) は strict 違反0。既存の類似関数表示は残る。`git diff --check` を実施 |

開始時の同一ディレクトリ・同一構成のビルドを退避して照合した。`tela`、`libtela.so`、`test_volta_ref2va_request`、短尺 `decode` は SHA256 が一致し、新 Encoder と Conv のシンボルはリンクされていない。codec archive に4 object 追加、既存 object は92/92一致。[過去の全尺記録](evidence/phase-3b.3-4/history.json)も保存物から再計算してファイル全体が一致した。これらを根拠に全尺再生成は省略した。

| [Phase 3B.3-3 の保存実測](phase-3b.3-3-report.md) | 全プロセス時間、秒 | ピーク VRAM | 既存の回帰基準 |
| --- | ---: | ---: | --- |
| T2VA | 448.9132 / 449.1740 | 27,454 MiB | 最終 Video・Audio、141フレームの RGB24 と PCM のバイト一致 |
| 固定 Request Ref2VA | 449.8042 / 449.9380 | 27,508 MiB | 参照不変、保存 step・最終値・映像・音声のバイト一致 |

これらの秒数は当時の実測で、今回の Encoder の処理時間は含まない。今回の新規生成は 第5節の短尺のみである。

## 8. 残件と次の承認境界

**今回の新規 FAIL は未承認。** 初層の外部 FP16 加算と指定の FP32 加算の差、右タイル後段での増幅、最終値の誤差集中をレビュー対象とする。今後の調査では、同一の中間入力を両実装へ与え、GroupNorm と活性化、bias、residual の各境界で差を個別に追跡する余地がある。現時点で片方の条件を捨てる変更は行っていない。

[Refiner strict](phase-3b.3-3.1-report.md) は両入力で FAIL のまま承認済み保留。Block49 の独自 raw row/LSE 保留も継続する。A16、Attention、FP32 Norm、strict 判定と既存閾値は変更せず、今回再認定していない。official golden、full-model CFG Graph、本人の視聴承認も未実施。動画入力、INT8 Conv、Audio Encoder、W4A16、Spark-H3、共有 Pipeline 全体の移行は対象外である。

Phase 3B.3-6 の Qwen Vision/LM は未着手。依頼者のレビュー・承認後は、固定文章条件に代わる画像由来の文章状態を、同じ共有 Request の参照行配置・時刻・DiT 入力と突き合わせる。[実装計画](implementation-plan.md)の機能面と構造面の完了条件は維持する。
