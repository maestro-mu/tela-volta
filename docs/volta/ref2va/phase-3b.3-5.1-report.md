# Phase 3B.3-5.1　赤いマグカップの Video VAE Encoder 数値差

2026-12-13 JST　`maestro-mu/tela-volta` · `feature/volta-ref2va` · 依頼者レビュー用

**最終 latent の対 ComfyUI 判定は FAIL のまま。** 5,760要素の相対 L2 は **0.002647150**、事前上限 **0.002** を32.36%上回る。前回の機能実装、共有化、Conv 単体、性能、決定性と既存経路の回帰は承認済み。今回の未達の保留と次 Phase への移行は未承認である。

**現時点では製品修正を推奨しない。** 本家の FP16/base と同じ位置で丸め、畳み込みの積和を独立 FP64 に置き換えても対 ComfyUI は **0.002633007** だった。Native からその独立計算への距離は **0.000528490**。右タイルの最終残差ブロックが、上流から来た小さな差を特定の座標で拡大する。最大差の上位10要素はすべてその座標に集まり、全二乗誤差の91.59%を占める。調べた範囲では SM70 固有の誤演算や本家との丸め契約の不一致を示す証拠はない。

現行演算と外部判定を維持し、独立評価を併記することを勧める。保留の可否は依頼者が判断する。製品ソース、係数、入力、参照値、閾値は変更していない。新しい映像・音声は生成していない。

[再現手順と証拠索引](evidence/phase-3b.3-5.1/README.md) · [元の設計と受入条件](video-vae-encoder-design.md) · [前回報告](phase-3b.3-5-report.md) · [固定判定](evidence/phase-3b.3-5/verdict.json)

## 1. 対象と比較の意味

| 項目 | 固定点 |
| --- | --- |
| 調査開始 | `a0696c15e1d4ece50c74dcbafa13935463dd1d1f` |
| 前回実装終端 | `7a03534794d676cfcbc51132689d3392dba4df78`。開始時と同じ native tree `2c9174ffa2ab55371169a37ab3dbad4ad9056fa7` |
| 本家 Tela | `86971e180abe7de497b12c3e2086f2e1e2c603c0` |
| ComfyUI | `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`。PyTorch 2.10.0+cu126、cuDNN 91002、comfy-kitchen 0.2.42 |
| 実行 | sweet、Tesla V100 PCIe 32 GiB、driver 580.196.07。前回の CUDA 12.9 / GCC 14 SM70-only archive と別プロセスの比較用 PyTorch。GPU は既存 lock 下 |
| 入出力 | RGB24 320×192 と同じ FP16 model input。幅256の2枚、原画像 x=0,64。各出力は48×1×12×16、結合後48×1×12×20、先頭24チャンネルを正規化し FP32 [1,24,1,12,20] |

[再照合した SHA-256](evidence/phase-3b.3-5.1/inputs.json) は画像 `fedc5b65…86fa`、VAE `7c1f1314…e522`、固定 latent payload `95511bfb…bf32`、Native `035f3361…61ea`。係数も checkpoint と全数一致した。前回の RGB24 と model の保存値は各71ファイルの集合 hash まで照合した。今回の連続試験は両者に共通の正規化済み入力から始めた。Native の通常出力・CPU 連続参照・初層全数・34層の単体判定は前回の証拠を使用した。今回の新規観測は演算途中の値と比較用計算である。別の作業ディレクトリから[再実行](evidence/phase-3b.3-5.1/repeat.log)し、数値結果13ファイルがバイト一致した。観測用実行ファイルの hash は異なった。

### 0.002 はどの比較の値か

[本家と同一の L1](../../../native/tests/l1/vae_encode.cpp) の `compare` と FP16 分岐は `r3cap/crush-092mp`（幅864×高さ1088、model_in と RGB24）および `crush-05mp`（640×800、model_in）の **保存済み `sheet.safetensors:Sheet.latent`** を分母・比較先とする。[本家の取得手順](../../../native/tools/capture/vae_references.py) は RTX 4090 の ComfyUI 環境を指定し、再取得した `encode-sheet-*` を既存の R3-CAP と比較する。L1 が読むのは後者。テスト本体は特定の GPU 名を要求しない。元の R3-CAP 生成機の個体、実際の全環境と modern GPU での今回のマグの値は確認できていない。guide の最終値と、guide の `quant_conv` 対 FP64 上限 5.025e−4 は別の検査である。

マグへの 0.002 適用は[Phase 3B.3-4](phase-3b.3-4-report.md)でこの fork が事前に決めた条件である。本家による任意画像・任意 GPU の一律保証は確認できない。中間値は[凍結済みの上限](evidence/phase-3b.3-5/limits.json)を用い、各点で既存の連続 FP32 / FP64 の対 ComfyUI 誤差の大きい方を採る。今回も入力以外の38点、結合直後、最終値の計40点が両入力で未達。相対 L2 は `||候補−比較先||₂ / ||比較先||₂`、分母0なら絶対 L2 とした。

## 2. ソースと実測から確認した演算契約

本家の [convolve.cu](https://github.com/sfumato-ai/tela/blob/86971e180abe7de497b12c3e2086f2e1e2c603c0/native/src/kernels/conv/convolve.cu)、[prepare.cu](https://github.com/sfumato-ai/tela/blob/86971e180abe7de497b12c3e2086f2e1e2c603c0/native/src/kernels/conv/prepare.cu)、[Encoder](https://github.com/sfumato-ai/tela/blob/86971e180abe7de497b12c3e2086f2e1e2c603c0/native/src/models/h3/video_vae_encode.cpp) を git object から比較した。Volta 側は [packing.cu](../../../native/src/kernels/conv/packing.cu)、[compat/leaf.cu](../../../native/src/kernels/conv/compat/leaf.cu)、[prepare.cu](../../../native/src/kernels/conv/prepare.cu)、[video_vae_encode.cpp](../../../native/src/models/h3/video_vae_encode.cpp) が対象。静止画 FP16/base に限る。

| 境界 | 本家 GPU と Volta | 固定 ComfyUI の sweet での経路 |
| --- | --- | --- |
| 画像と重み | half の画素正規化。空間 reflect、因果ゼロ。単一時刻は最終面だけを使う。生 KCTRS から KTRSCpad へ準備し、bias は half から float | `vae.encode`、`_normalize_pixels`、`CausalConv3d`。同じ2タイルと正規化済み half 入力、単一時刻は因果面を切り詰める |
| 積和 | FP16×FP16 → FP32。本家は CUTLASS、SM70 は im2col または直結＋`dense_gemm` の `CUBLAS_COMPUTE_32F`。縮約順は一致を要求できない | half 入力・重み、cuDNN 等の見える出力は half。明示的な kitchen FP16 積和の経路は観測されず、内部の積和順・精度は出力から確定できない |
| bias、residual、状態 | 本家は単位 scale の `fmaf` で bias を加え、float のまま residual を加算。SM70 の `epilogue_kernel` も同順。最後の1回だけ最近接偶数で half に戻す。shortcut 自体も別の Conv 出力 | この環境では bias 前に half 出力、加算後も half。residual はさらに `out += residual` で half。以後の状態も half |
| GroupNorm | 1 frame ごと32群、母分散、ε=1e−6。`partial_kernel` は FP32 の逐次更新と部分併合、`finalize_kernel` は FP64 併合、mean と rstd を FP32 で保存 | 同じ群と ε。実行された `F.group_norm` は half 入力・係数・出力。対応する `native_group_norm` が返す mean/rstd も half。内部の全縮約順は未確定 |
| γ/β と SiLU | FP32 の `scale=rstd*gamma`、`u=fmaf(x-mean,scale,beta)`、`u/(1+expf(-u))`。活性化後に初めて half | affine 後に half を出し、`F.silu` が half を受け half を返す。専用 CUDA backend が無効な環境での観測 |
| 横結合 | `blend_tile_x` は右係数 i/12、左係数 1−i/12。FP32 で積と和を計算し half に1回丸める | `blend` は位置・係数・左右の積・和が half |
| 最終正規化 | `stitch_chunk` は先頭24 ch に FP32 の `(v−mean)*(1/std)` | `moments.float()` 後に同じ係数で FP32 の `(v−mean)/std` |

固定版の [vae.py](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/ldm/minimax/vae.py)、[ops.py](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/ops.py)、[quant_ops.py](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/quant_ops.py) とローカルの eager 実装を確認した。[今回の観測](evidence/phase-3b.3-5.1/dispatch.json)では CUDA 12.6 版 Torch のため kitchen の専用 CUDA backend が無効で、Triton も無効。GPU 上の eager 経路で `F.group_norm` と `F.silu` が各50回、元の42点の hash が一致した。[前回の bias 観測](evidence/phase-3b.3-5/bias.json)では62回が workaround を通り、残る6回も含む68回すべてで独立の half 後加算と一致した。異なる設定への一般化はしない。

### 既存の CPU 参照との違い

- 本家固定点では Conv の試験は `native/tests/l1/kernels_conv_convolve.cpp` にあり、fork の [l0 の同名ファイル](../../../native/tests/l0/kernels_conv_convolve.cpp)と Git blob が同じ（`47c0293`）。`make_oracle` は FP64 の和に bias と residual を **FP64 のまま** 加える。`Error::add` は最後に float → half とした丸め床を作る。単体の許容比 1.05 はこの床との比較である。
- [本家 CPU の Enc64](../../../native/tools/capture/vae_references.py) は `conv_taps` の初期値が bias。`addmm_` の後に残差を足し、`norm_silu` も選択した精度で連続計算する。前回の [compare_reference.py](evidence/phase-3b.3-5/compare_reference.py) がこれをマグ両タイルへ適用し、同精度で結合と正規化を行った。各層の half 化はない。今回の実験 A は積和をゼロから計算し、FP32 への変換、各加算と half 化を本家 GPU 順に入れる。

## 3. 丸め位置を変えた連続試験

[前回の rounding.py](evidence/phase-3b.3-5/rounding.py) の走査と本家の `conv64` を使った[比較専用計算](evidence/phase-3b.3-5.1/experiment.py)。積和は生重みの有効面を CPU FP64 で計算し FP32 に戻した。各試行は途中で実測値を入れ直さず、同じ入力、重み、stride、padding、2タイル、Tela の結合・正規化を使用した。B は bias 前だけに half 化を追加する。残差付き層では bias 後の half 化は C と D 以降に限る。全条件で層出口は half。

| 試行と変更点 | 右 conv_out 対 ComfyUI | 最終対 ComfyUI | 最終対 Native | 旧上限超過点 / 42 |
| --- | ---: | ---: | ---: | ---: |
| [A](evidence/phase-3b.3-5.1/A.json) 本家 GPU の型と丸め順 | 0.00285087 | 0.002633007 | 0.000528495 | 40 |
| [B](evidence/phase-3b.3-5.1/B.json) A ＋ bias 前の half 化 | 0.00068996 | 0.000791622 | 0.002273813 | 21 |
| [C](evidence/phase-3b.3-5.1/C.json) A ＋ residual 前の half 化 | 0.00256092 | 0.002400858 | 0.000642300 | 40 |
| [D](evidence/phase-3b.3-5.1/D.json) A ＋ 上記の両方 | 0.00071484 | 0.000764774 | 0.002282433 | 10 |
| [H](evidence/phase-3b.3-5.1/H.json) D ＋ affine 後の half 化 | 0.00355483 | 0.003279969 | 0.000938018 | 28 |
| [S](evidence/phase-3b.3-5.1/S.json) H の SiLU を GPU `F.silu` へ変更 | 0.00355483 | 0.003279969 | 0.000938018 | 28 |
| [T](evidence/phase-3b.3-5.1/T.json) S ＋ Tela の mean/rstd を half に丸め FP32 へ復元 | 0.00089206 | 0.000931615 | 0.001979647 | 1 |
| [E](evidence/phase-3b.3-5.1/E.json) D ＋ 実測と同じ GPU `F.group_norm`、`F.silu` | 0.00116772 | 0.001160547 | 0.001783736 | 5 |

各リンクに両タイルの正規化済み入力、conv_in、12残差、4 downsample、conv_out、結合前の quant_conv、結合後と最終値を記録した。全点で相対 L2、最大絶対誤差、RMS、cosine、非有限数を両比較先に対して計算。非有限数はすべて0。表の超過数は診断用で、製品の判定対象は現行 Native のままである。

**bias 前の丸めが強く効いた。** A→B の最終対外差の縮小は約0.001841、A→C は約0.000232、B→D は約0.000027。residual の効果は他の丸め位置に依存する。D→H では逆に悪化し、H→S は全42点がバイト一致した。S→T の大幅な変化は統計値の保存精度にも敏感なことを示す。T→E は集計や affine の具体的な演算順も含む。単独の SiLU 関数の選択で説明できる差はこの対照では観測されなかった。これらの距離の差を足して寄与率にはできない。E も cuDNN の積和や ComfyUI の結合を再現する試行ではない。

### 独立計算の確認

[独立の統計計算](evidence/phase-3b.3-5.1/moments.cpp)は固定形状のグループを CPU で処理する。部分統計は32行ずつの FP32 更新、チャネル内と群内の併合、8分割の FP64 最終併合。FP32 affine の後に V100 上で FP32 の指数・加算・除算を行い half にする。製品の packing、GEMM、epilogue、統計 kernel は独立計算には使わない。

[全50回の同一入力照合](evidence/phase-3b.3-5.1/replay.json)で Native の mean/rstd 計3,200値は数値一致し、準備後の内側83,951,616要素も差0。外部実装の実入力を E の正規化に通した場合も全活性化が一致。CPU の `std::exp(float)` を使う予備試行では Native の half 出力が340要素ずれ、A 相当の対外差は0.002139430だった。実測された中間値との一致を根拠に V100 版を主比較とした。[予備結果](evidence/phase-3b.3-5.1/summary.json)も保持した。前回の 0.00247569 は統計・SiLU が FP64 の別試算である。

| [全要素の相対 L2](evidence/phase-3b.3-5.1/summary.json) | 対 A | 対 CPU 連続 FP64 | 対固定 ComfyUI |
| --- | ---: | ---: | ---: |
| Native | 0.000528490 | 0.001305491 | 0.002647150 |
| A | — | 0.001293815 | 0.002633007 |
| 既存 CPU 連続 FP32 | 0.001294158 | 0.000000427 | 0.001481806 |
| 既存 CPU 連続 FP64 | 0.001293869 | — | 0.001482081 |
| ComfyUI | 0.002632836 | 0.001481923 | — |

行が候補、列が分母。Native 対 A は最大絶対差0.00404644、RMS 0.00056453、cosine 0.99999986。独立評価に新しい合格線は設けていない。最終値全体では Native の方が CPU 連続 FP64 に近い一方、個々の値が常に近いとは限らない。

## 4. 同じ中間入力を与えた局所比較

[観測用ホスト翻訳単位](evidence/phase-3b.3-5.1/probe.py)を専用ディレクトリで作り、前回の codec archive をリンクした。右タイルの実入力、前処理後、上書き前の残差、GEMM の残存 FP32 和、half 出力と status を取り出した。[局所比較](evidence/phase-3b.3-5.1/local.json)は同一の実測前処理済み入力に対し、FP64 和、Native、GPU の `torch.cudnn_convolution`＋half 加算を比較した。外部側は前回の bias 観測に合わせた対照で、別入力の ComfyUI 全体出力との比較は次節に分けた。Native の加算途中は採取した和と係数から再構成し、最終 half と保存 tap の一致を確認した。

| 右タイル、同一入力 | Native 和 対 FP64 | Native 出力 対 FP64 | 外部順出力 対 FP64 | 出力同士 | Native / 丸め床 |
| --- | ---: | ---: | ---: | ---: | ---: |
| conv_in 末尾1,024行 | 4.29e−8 | 0.00022061 | 0.00027706 | 0.00024045 | 1.0000000 |
| down5.block0.conv1 | 2.86e−7 | 0.00020798 | 0.00028135 | 0.00031143 | 1.0000007 |
| down5.block0.shortcut | 5.62e−7 | 0.00020675 | 0.00029059 | 0.00035561 | 1.0000046 |
| down5.block0.conv2 | 4.75e−7 | 0.00020744 | 0.00023945 | 0.00023859 | 1.0000003 |
| down5.block1.conv1 | 5.47e−7 | 0.00020914 | 0.00029252 | 0.00034410 | 1.0000037 |
| down5.block1.conv2 | 9.35e−7 | 0.00020890 | 0.00024984 | 0.00026107 | 1.0000017 |
| conv_out | 3.23e−7 | 0.00020655 | 0.00027847 | 0.00033984 | 1.0000003 |
| quant_conv | 9.89e−8 | 0.00021750 | 0.00031826 | 0.00035794 | 1.0000000 |

初層全出力は[前回の両タイル各6,291,456要素](evidence/phase-3b.3-5/rounding.json)を使う。対 FP64 は Native 0.0002288661、ComfyUI 0.0002916936。FP64 解を直接最近接 half に丸めた値と Native の差は各97要素だった。前回の [bias-probe.py](evidence/phase-3b.3-5/bias-probe.py) の FP32 誤差仮定の下では、対 ComfyUI の初層下限0.000316995が上限0.000291690を超える。この仮定付きの下限は最終値には適用できない。今回は上書きされる workspace の最終チャンクだけを追加観測した。後段7層は右タイル192行全チャンネル。各 status は0。床は直接 half と float 経由の小さい方。たとえば down5.block1.conv2 の実装間の相対 L2 は bias 後0.00029705、residual 後0.00024984、両方 half にした後0.00026107。右 conv_out の局所出力同士は0.000340、連続では0.002869。増幅した位置でも Native 単体の FP64 からの乖離は丸め床に近い。

### 統計と活性化

同じ Native 入力で down5 の4か所と norm_out を照合した。右 norm_out の例では、独立 FP64 に対する相対 L2 が次のように変化した。

| 境界 | Tela 順 | PyTorch 対照 |
| --- | ---: | ---: |
| mean | 5.12e−8 | 2.36e−4 |
| rstd | 3.03e−8 | 2.81e−4 |
| 返却 rstd から逆算した分散 | 7.80e−8 | 4.00e−4 |
| γ/β 適用後 | 5.98e−8 | 3.20e−4 |
| SiLU 後の half 出力 | 2.10e−4 | 4.36e−4 |

分散は直接出力されない。両者の `1/rstd²−ε` は保存丸めを含み、内部の分散そのものではない。独立集計で得た丸め前の母分散の対 FP64 は5.67e−8。外部は `F.group_norm` と出力一致を確認した `torch.native_group_norm` の返却値を観測し、FP32 別実行も記録した。

5か所の mean/rstd を Tela 側で half にすると外部返却値と一致した。affine を両方 half に揃えても884,736要素中329,620要素が異なるが、[外部返却統計だけで affine を再計算](evidence/phase-3b.3-5.1/local.py)すると差は66要素まで減った。half の統計値で大部分を説明できる。残りの内部命令順は断定しない。同じ half の affine を SiLU に渡すと出力の相違は0だった。

## 5. 二乗誤差が集中する理由

[全5,760要素からの順位](evidence/phase-3b.3-5.1/points.json)では上位1点41.19%、10点91.59%、100点93.63%。上位10点はすべて **[0, ch, 0, 2, 10]**。同じ空間位置の全24 ch で92.48%となる。左タイルは (y,x)=(2,10)、右は (2,6)。重複幅12列の右係数は6/12、左も0.5。以下は Native − ComfyUI の符号付き差。各行の元の値、係数、丸め前の和、両側の48入力、FP64 投影と局所残差、平均と標準偏差は上記ファイルに収録した。

| ch | 結合前 左 | 結合前 右 | 結合後 half | std | 最終 FP32 差 | 全二乗誤差の割合 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | −0.003906 | −0.193604 | −0.099121 | 0.71973 | −0.137720 | 41.19% |
| 15 | −0.002930 | −0.187500 | −0.094727 | 0.69385 | −0.136524 | 40.48% |
| 19 | +0.002930 | +0.195312 | +0.098633 | 2.10938 | +0.046759 | 4.75% |
| 23 | +0.003906 | +0.140625 | +0.074219 | 2.61328 | +0.028401 | 1.75% |
| 22 | −0.006348 | −0.096191 | −0.051270 | 2.28125 | −0.022474 | 1.10% |
| 7 | +0.004395 | −0.041504 | −0.018555 | 1.05664 | −0.017560 | 0.67% |
| 12 | −0.000488 | −0.024658 | −0.012451 | 0.79980 | −0.015568 | 0.53% |
| 6 | −0.002441 | +0.030273 | +0.014160 | 0.96533 | +0.014669 | 0.47% |
| 16 | −0.006104 | −0.077148 | −0.041504 | 2.96094 | −0.014017 | 0.43% |
| 17 | 0 | −0.060547 | −0.029297 | 2.76953 | −0.010578 | 0.24% |

### 右タイルの (2,6) で何が起きるか

[実測入力の差を各重みに掛けた FP64 分解](evidence/phase-3b.3-5.1/propagation.json)で、3×3 の中央の項から次の経路を確認した。これは同じ位置を通る大きな項を追った結果で、最初の丸め1回だけを起点として確定したものではない。

1. **down5.block0 出力**の当該位置は右タイル内の二乗誤差の6.24%。ch171 の値は2.23047 と1.81641。次の正規化と SiLU 後の差は +0.13965。block1.conv1 の ch607 へ入る中央のこの項は −0.12110 で、出力差は −0.12097。
2. **block1.norm2 の ch607** では入力0.14099 と0.26196、γ=3、rstd は両方約3.072。affine の倍率は約9.22。SiLU 後は0.39746 と1.46680 になる。それぞれの入力から FP64 でやり直しても差は −1.06982（実測 −1.06934）。この段の統計計算の不正確さだけでは説明できない。準備後の二乗誤差の96.65%がこの位置に集まった。
3. **block1.conv2 の ch299** では ch607 中央の項だけで +2.08855、全積和の差 +2.27498、残差入力の差 +0.01172、丸め等の残り +0.00041。実出力は1.19727 と −1.08984。ブロック出力の誤差の65.38%がこの位置にある。
4. **norm_out と conv_out** で ch299 の活性化差 +0.56445 が ch43 の中央の項 −0.26459 になる。全項 −0.31904、実出力差 −0.31836。conv_out の全48 ch の二乗誤差の95.47%がこの位置に集中する。
5. **quant_conv** は同じ位置の48 ch を混合する。右 ch14 の出力差 −0.193604 のうち、実測 conv_out の差に重みを掛けた和は −0.193397（ch30、13、9 など）、残りは −0.000207。ch19 では ch43 の項だけで +0.108814。複数の出力チャンネルへ差が広がる。A でも右 conv_out の同位置に95.14%が集中した。

### 結合と正規化の切り分け

最大差 ch14 は左が0.7651367 / 0.7690430、右が0.4743652 / 0.6679688（Native / ComfyUI）。等分した丸め前の値は0.6197510 / 0.7185059、実際の half は0.6196289 / 0.7187500。mean=−0.2368164、std=0.7197266 で最終値は **1.189959 / 1.327680**。A は1.192673、CPU 連続 FP64 は1.257021。右の差が結合でほぼ半分になり、共通の標準偏差で割ると再び大きくなる。ch14 と15では std が1未満、ch19では2を超える。これが全体の81.66%を上位2点が占める一因である。

[固定した左右の出力を組み替えた全要素比較](evidence/phase-3b.3-5.1/stitch.json)では、両実装の結合直後と最終出力をそれぞれ再構成した。Native の結合直後は前回同様に tap からの再構成で、実機から直接読んだのは最終出力。外部は結合直後も実測した。

| 左右 quant_conv の選択 | 結合と最終正規化 | 対固定 ComfyUI |
| --- | --- | ---: |
| 両方 Native | Tela | 0.002647150 |
| 両方 Native | 結合だけ half 演算 | 0.002642481 |
| 両方 Native | 最後だけ除算 | 0.002647150 |
| 両方 Native | 両方とも外部順 | 0.002642481 |
| 左 Native、右 ComfyUI | 両方とも外部順 | 0.000509468 |
| 左 ComfyUI、右 Native | 両方とも外部順 | 0.002555774 |
| 両方 ComfyUI | Tela | 0.000255779 |
| 両方 ComfyUI | 両方とも外部順 | 0（バイト一致） |

同じ Native タイルで結合だけを変更した出力と元の Native の距離は0.000255967、逆数乗算を除算へ変更した距離は4.46e−8。結合演算の違いは測定できるが、最大の差は結合に入る前から右に存在した。座標、タイル、チャンネルの除外による判定はしていない。

## 6. 原因分類と判断

| 分類 | 今回の証拠と限界 |
| --- | --- |
| A　SM70 実装の不具合 | 調べた範囲で検出せず。[前回の実モデル34層](evidence/phase-3b.3-5/local.log)は抽出604,160出力で丸め床比最大1.00062484。今回の右後段の同一入力でも床に近く、上書き前の残差から出力を再現した |
| B　本家との契約不一致 | 静止画 FP16/base の対象境界で検出せず。GEMM の縮約順、実機間の bit 一致までは要求・確認していない |
| C　本家と ComfyUI の契約差 | 確認。bias、residual、統計値と affine の精度、SiLU の入力型、結合の精度、正規化の演算順が異なる。特に bias 前の丸めと統計の扱いが結果を動かす |
| D　累積と局所感度 | 確認。右 down5 の ch171 → 607 → 299 と最終投影で拡大。両経路の実入力をそれぞれ FP64 に通しても増幅は残る。結合係数と共通 std が最大差の大きさを変える |
| E　証拠不足 | cuDNN 内部の積和、PyTorch 内部の全命令順、初期のどの丸めが右の差を決めたか、modern 本家実機の同一画像、他画像での頻度は未確定 |

| 選択肢 | 判断、利益と制約 |
| --- | --- |
| 現行演算を維持して未達を保留 | **依頼者の承認があれば推奨**。既存の共有経路、局所精度、メモリ計画を保つ。外部 FAIL は台帳に残り、画像一般の品質保証にはならない |
| 本家契約の独立評価を追加 | **併用を推奨**。今回の A と同一入力比較を次回の診断に再利用できる。FP64 と追加観測は検査時に限定し、正式な追加 gate は別途レビューする |
| 任意の ComfyUI 互換モード | 将来の再現性要件がある場合に再検討。複数の丸め・統計境界と backend 依存を管理する負担がある。E でも中間5点が超過し、外部一致は保証されない |
| 局所修正 | 現時点で修正対象の不具合を特定できていない。`epilogue_kernel` の早期 half 化は初層の FP64 誤差を増やし、本家契約から外れる。`blend_tile_x` と正規化だけの変更でも未達が残る |

前回の[固定短尺22フレーム](evidence/phase-3b.3-5/request-comparison.json)は RGB24 PSNR 46.05 dB。これは以前の同条件比較で、今回の再生成値ではない。本人の視聴承認、modern GPU / Windows 実機、他画像・動画での検証は未実施。性能・メモリの再認定も行っていない。今回の調査用 probe の所要時間は製品性能と比較できない。

**レビュー事項**　この外部未達を記録して保留し Phase 3B.3-6 へ進むか、追加の修正検討を先に行うか。今回の成果物は原因調査に限る。Phase 3B.3-6 は未着手である。
