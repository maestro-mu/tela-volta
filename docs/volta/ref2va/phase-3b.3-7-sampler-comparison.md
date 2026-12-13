# Phase 3B.3-7 追加調査　赤いマグのサンプラーと音の違い

> この節以下は 3B.3-7.1 着手前の記録。後日の依頼者の聴感評価では、LCM は人工的、B（C）は自然、D は BGM が混入した。[3B.3-7.1 の報告](phase-3b.3-7.1-report.md)では比較記号を改め、Native の結果とこの試聴を分けて扱う。


2026-12-13 JST。sweet の Tesla V100 PCIe 32 GB で、[Native Ref2VA の既存試験](phase-3b.3-7-report.md)と同じ画像・文章を使用した。依頼者は既存の Native 版と ComfyUI 版を視聴し、特に効果音の質感に違いを感じた。過去に別モデルの Eros-Max v0.5 で経験した金属感の原因が今回も同じかを調べるため、まずサンプラー、次にスケジューラを変えた。

**既存の2本は LCM と sigma 列が同じでも、初期 Noise が違っていた。** ComfyUI で Tela の初期 Noise と7回の途中 Noise を使うと、Native と同じ 2.186 秒付近のピークが現れ、圧縮前 PCM の相関は −0.040 から 0.944 になった。サンプラーやスケジューラの変更にも大きな影響があり、res_multistep で金属感が改善するかは試聴待ちである。

## 試聴の順序とファイル

**D の原音は A より全体 RMS が 24.62 dB 高い。** 小さめの再生音量で始める。sweet の `/home/mune/tela-mug-sampler-20261213/review/listen.html` は単体で開ける。初期設定では圧縮前の音声の全体 RMS をそろえ、選んだ条件だけを再生する。音量補正は再生時のみで、知覚音量が一致する保証はない。動画には元の AAC 音声と音量差が残る。

| ファイル | 経路 | Sampler | Scheduler | 初期 Noise | 途中 Noise |
| --- | --- | --- | --- | --- | --- |
| A.mp4 | ComfyUI、既存 | LCM | Tela と同じ明示列 | ComfyUI | 7回、標準 LCM |
| B.mp4 | ComfyUI | res_multistep | A と同じ明示列 | ComfyUI | なし |
| C.mp4 | ComfyUI、B を再利用 | res_multistep | simple | ComfyUI | なし |
| D.mp4 | ComfyUI | res_multistep | beta | ComfyUI | なし |
| N.mp4 | Native Ref2VA、既存 | LCM | 明示列 | Tela | 7回、Tela |
| H.mp4 | ComfyUI Encoder ＋ Tela DiT / Decoder、既存 | LCM | 明示列 | Tela | 7回、Tela |
| S.mp4 | ComfyUI、Noise 共有試験 | LCM | A と同じ明示列 | Tela | 7回、Tela |

すべて上記の `review/` 内。各記号に `-raw.wav` を付けると AAC 圧縮前のステレオ、`-aac.wav` は動画から復号し表示尺にそろえた音声。いずれも 32 kHz、float32、各チャンネル 188,000 サンプル。WAV 自体の音量は変更していない。

1. **A → B** で LCM と res_multistep を比較する。1.30〜3.10 秒の響きと減衰、3.50 秒以降の雨音の連続性、4.90 秒付近の突発音を確認する。
2. **B（C）→ D** で sigma 列を比較する。0.90 秒以降に音楽のような音程を感じるか、静かな室内と遠い雨という指示を保つかを確認する。
3. **A → S** で生成用 Noise の影響、**S → H** でその Noise を共有した実装間の差、**H → N** で Encoder 経路の差を確認する。N と H は特に 2.18 秒付近を聴く。
4. `AB-raw.png`、`ABD-raw.png`、`ABDSNH-raw.png` が波形とスペクトログラム。原音と同じ図を MP4 復号後でも `-aac.png` に保存した。映像は `all-strip.png` にフレーム 0・35・70・105・140、`all-crop.png` にフレーム 70 の中央 512×512 を等倍で収録した。

## 既存 ComfyUI 版の生成条件

sweet の `/home/mune/tela-mug-comfy-20261213/` にある専用試験の `mug.py`、`logs/{inputs,encode,sample,audio,video}.log`、`run/` の実体を照合した。A は `run/mug-comfyui-703033.mp4`（SHA-256 `b2d3ef0ff997d80ca27a80622601d6d27d9c3e5bbb410cfd5b60e2b3f4b8b70e`）。左右比較動画の既定音声は右の ComfyUI 版であり、分析には単独版を使った。

| 項目 | A と Tela に共通する条件 |
| --- | --- |
| Checkpoint | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` |
| SHA-256 | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| 入力 | 赤いマグの PNG 320×192、英語6節の Prompt 525 bytes、末尾 LF 込み。静かな室内、遠い雨、発話・歌・音楽なし |
| 出力 | 640×1152、141フレーム、24 fps、5.875 秒、H.264、AAC 192 kb/s 指定 |
| 生成 | seed 703033、LCM、8 steps、CFG 1、Video shift 12、Audio shift 3、音声生成、LoRA なし |
| Encoder と VAE | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`、`minimax_h3_video_vae_fp16.safetensors`、`minimax_h3_audio_vae_fp32.safetensors` |
| Audio VAE | 両方とも FP32。SHA-256 `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |

- A は ComfyUI `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`、PyTorch `2.10.0+cu126`。既存環境には `comfy/text_encoders/qwen35.py` のローカル差分がある。再エンコードせず、専用試験の `positive.pt`（文章・タグ・参照 latent）を B、D、S でも共有した。元の Encoder は FP16 指定、文章の出力は FP32。参照サイズは `match`。Negative は `ConditioningZeroOut`。カスタムノード無効、PyTorch Attention、DiT は INT8 混合精度モデル、推論 dtype は FP32。Audio VAE はグローバルの FP16 指定に対して読み込み時に FP32 を明示し、実ログも `MiniMaxH3AudioVAE torch.float32`。
- N は [通常 CLI の1回目](phase-3b.3-7-report.md) `/home/mune/tela-phase3b3-7/run/release.mp4`。文章と DiT 状態は FP32、W8A16 等と FP32 accumulation を使用する。Spark、reuse、CUDA Graph、encode cache は無効。[実引数](evidence/phase-3b.3-7/env.sh)と[入力ハッシュ](evidence/phase-3b.3-7/inputs.log)を参照。
- H は `/home/mune/tela-phase3b3-3/reference-native-1/native.mp4`。ComfyUI 由来の文章・参照条件を保存し、Tela で pack、DiT、復号を行った。N と H の [保存 Request](evidence/phase-3b.3-7/request.json) は `text` と `cond_video` のみ差があり、残り25項目は同じ。既存の映像・音声をそのまま再利用した。

### 実際の sigma 列

A は `sample_custom` に直接 FP32 の列を渡した。Tela も `--knots` 指定。B は同じ列、C と D は `MiniMaxH3SigmaShift` を設定後の `model.get_model_object("model_sampling")` から `comfy.samplers.calculate_sigmas(..., 8)` で求めた。列末の 0 を含めて9点、モデル評価は8回。

| 点 | A・B・C・N・H・S | D |
| ---: | ---: | ---: |
| 0 | 1 | 1 |
| 1 | 0.9882352948188782 | 0.9949881434440613 |
| 2 | 0.9729729890823364 | 0.9825119376182556 |
| 3 | 0.9523809552192688 | 0.9607445001602173 |
| 4 | 0.9230769276618958 | 0.9233605265617371 |
| 5 | 0.8780487775802612 | 0.8552915453910828 |
| 6 | 0.800000011920929 | 0.7207329869270325 |
| 7 | 0.6315789222717285 | 0.4249083995819092 |
| 8 | 0 | 0 |

この条件では `simple` が選ぶ1,000点の表の値が明示列と全36バイト一致し、B のサンプラー入力を C にそのまま使える。C の独立再生成は省略し、反復再現性の試験には数えていない。他の steps や Tela の既定スケジュールには一般化できない。`beta` は ComfyUI 既定の α=β=0.6 を使用した。

サンプラーは映像側の列で映像と音声を一緒に扱う。音声の内部時刻は `time_shift_sigma` で変換する。映像の値を v とすると、基準の時刻は v/(12−11v)、その値を t とすると音声の値は 3t/(1+2t)。終端直前で A〜C は約 0.300、D は約 0.156。[機械可読記録](evidence/phase-3b.3-7-sampler/comparison.json)には実列と、式から別途求めた音声側の値を区別して収録した。

## サンプラーとスケジューラを順に比較

A・B・D では `comfy.sample.prepare_noise` が seed 703033 から作る初期テンソルを確認した。映像は `5bd279a6e8f8cea642e47795efb62918da185b1b4f73bc87f30dae9f62e21344`、音声は `b476a0e1a92ba974fbb8d3213ca013c7dd9780c43e9173e36e032704d14750d2`。B・D は A のログの両 SHA-256 と一致した場合にのみ推論を開始した。B と D は初回予測のハッシュも両系統で一致した。後続試験用に同じ初期テンソルを CPU で再構成して照合し、sweet の `/home/mune/tela-mug-sampler-20261213/` に `comfy-initial.safetensors` として保存した。

ComfyUI の `comfy/k_diffusion/sampling.py` の標準実装を使った。`sample_lcm` は次の sigma が正のときに7回 Noise を加える。`sample_res_multistep` は非 ancestral 版で、η=0、CFG++ 無効。最初と終端は Euler、途中で過去の予測を使い、追加 Noise は入らない。A と B の差にはサンプラー固有の Noise の有無が含まれ、更新式だけの効果を分離していない。

### A → B　サンプラー

- 全体 RMS は **+8.34 dB**、絶対ピークの時刻は 1.966 秒から 4.905 秒へ移った。圧縮前 PCM の相関は 0.0072。音声 latent も変化した。
- 8〜16 kHz の全体に占める割合は 1.043% から 0.373% に下がった。同じ帯域の絶対レベルは −61.67 から −57.80 dBFS に上がった。音量差が大きく、割合だけでは高域が弱くなったと判断できない。
- 3.50 秒以降、同帯域の強い順に上位30窓が占めるエネルギーは A で 17.2%、B で 79.7%。A の高域は比較的均一で、B には短い縦筋が多い。B の 4.06〜4.11 秒付近には約 2.78 kHz の細い線もある。連続した遠い雨に聴こえるか、個別の水滴や電子音に聴こえるかを比較できる。

### B（C）→ D　スケジューラ

- D は B に比べ全体 RMS が **+16.28 dB**。8〜16 kHz の絶対レベルは −58.38 dBFS。全体の約 99.97% が 2 kHz 未満に集まり、8 kHz 以上の割合は 0.0077% に下がった。後半の上位30窓の割合は 68.4%。
- D の 0.90 秒の境界で隣接する 20 ms の RMS が約 25.3 dB 上がった。0.90〜1.30 秒に約 330 / 660 Hz、1.65〜2.05 秒に約 415 / 830 Hz、2.15〜2.55 秒に約 147 / 294 Hz のピークがある。スペクトログラム上でも複数の水平線が持続する。音程を伴う音が意図せず目立つ可能性があり、音楽なしの指定との整合を確認したい。
- D の最後の 15 ms は直前の 15 ms に対し約 33 dB 下がる。冒頭・末尾の変化と途中の欠落を区別する。原音でも生じており、AAC の余りを集計した影響ではない。

## Tela との比較で Noise をそろえた結果

S と N のピーク位置はサンプル単位で一致し、H との差も1サンプルだった。圧縮前 PCM の相関は S と H で 0.978 と最も高い。MP4 の復号後にも同じ傾向が残った。相関の上昇は波形が近づいたことを表す。どちらが自然か、どの成分が金属的に聴こえたかは直接の試聴が必要である。

| 条件 | 全体 RMS（dBFS） | 絶対ピーク | 時刻（秒） | 625〜1,000 Hz の割合 | 8〜16 kHz の割合 | 3.5秒以降の RMS（dBFS） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | −41.87 | 0.1021 | 1.966 | 44.00% | 1.043% | −47.09 |
| B＝C | −33.53 | 0.2731 | 4.905 | 27.00% | 0.373% | −35.59 |
| D | −17.25 | 0.8465 | 1.620 | 4.61% | 0.0077% | −20.93 |
| S | −42.11 | 0.2478 | 2.186 | 71.85% | 0.725% | −49.90 |
| N | −41.66 | 0.2514 | 2.186 | 80.01% | 0.446% | −52.03 |
| H | −41.34 | 0.2977 | 2.186 | 79.51% | 0.486% | −50.30 |

- **短い響き**　N の 2.16、2.18、2.20 秒から始まる各 20 ms の RMS は順に −43.55、−21.22、−44.15 dBFS。S と H でも同じ位置に約 22〜25 dB の急上昇がある。2.14〜2.22 秒のエネルギーの約 97% が3本とも 625〜1,000 Hz に集まる。A では同区間の約 78%。N の 8 kHz 以上の総量が A より多いという仮説は今回の原音からは支持されない。
- **雨音と連続性**　N の後半は A より全体 RMS が約 4.95 dB 低い。S と N はピークの時刻が一致しても、後半の RMS は約 2.13 dB 異なる。3.5 秒以降を反復し、持続音の途切れ方と粒状の音を比較する。Prompt は遠い雨を指定しており、他の水音専用の場面は含まない。
- **異常の確認**　全条件の圧縮前と AAC 復号後の表示尺内で、非有限値、絶対値 1 以上のサンプル、左右同時に完全なゼロとなるサンプルは各0。原音の 20 ms RMS が −80 dBFS 未満となる窓は冒頭 0.14 秒以内に限られた。飽和や長いデジタル無音は見つからなかった。短い雑音、耳に付く歪み、音の不自然さの有無まではこの検査から確定できない。

| 比較（右が相対 L2 の分母） | 圧縮前 PCM 相関 | AAC 復号 PCM 相関 | 音声 latent 相対 L2 | 全映像 RGB PSNR（dB） |
| --- | ---: | ---: | ---: | ---: |
| B / A | 0.0072 | 0.0072 | 1.5666 | 13.61 |
| D / B | 0.1710 | 0.1709 | 0.9588 | 12.94 |
| S / A | −0.0307 | −0.0306 | 0.9824 | 13.32 |
| N / A | −0.0401 | −0.0405 | 0.9825 | 12.89 |
| H / A | −0.0277 | −0.0276 | 0.9917 | 13.34 |
| N / S | 0.9442 | 0.9430 | 0.1350 | 18.80 |
| H / S | 0.9784 | 0.9786 | 0.0806 | 24.40 |
| H / N | 0.9235 | 0.9219 | 0.1348 | 18.81 |

映像も同じ方向に変化した。S と H の差がこの表では最も小さい。各組で背景・構図・動きの違いを含むため、PSNR を画質の順位には使わない。以前の報告の N / H と本表の H / N は相対 L2 の分母が逆である。

### Phase 3A からの再利用範囲

保存コミット `9ea84eefd1097bc7d7d57c9a93a5173884c92950` の `scripts/volta/benchmarks/trajectory/__init__.py` の `lcm` と `assemble.py` を調べた。既存の取得処理は LCM の初期状態と7回の Noise を分離し、映像、音声の順に保存する。当時の toy boat のテンソルは流用していない。

今回の [Tela の pack](../../../native/src/models/h3/pack.cpp) は Philox と Box–Muller により用途別の乱数列を作る。ComfyUI は初期値を CPU の PyTorch で順番に作り、LCM の途中でデバイス上の別の generator を使う。seed だけをそろえた A と N の初期テンソルは両系統で異なる。過去の A の途中 Noise 自体は保存されていない。

S では既存の `full-request.safetensors` の `noise_video`、`noise_audio` と `step_noise_video`、`step_noise_audio` を使用した。初期値を ComfyUI の `NestedTensor` に渡し、標準 `ksampler("lcm")` の `noise_sampler` 引数に保存済みの各組を順次供給した。初回 callback で受けた x と、その後7回 GPU に渡した Noise を再分割し、計16テンソルのバイト列の SHA-256 が N・H とすべて一致した。LCM の更新処理はそのまま。初期と途中のどちらが支配的かは、両方を同時にそろえた今回の試験では分離していない。

共有したのは生成用 Noise である。参照画像に加える微小な Noise は両実装のまま残した。S と H の Encoder 出力は同じでも、拡張後の参照60行の相対 L2 は H を分母に 0.001345。さらに DiT の演算経路も違う。初回の音声予測時点で S と H に相対 L2 0.02548 の差がある。この残差の原因を一つに絞ることはできない。

### 同一 latent での Audio VAE 比較

N と H について、各々の保存済み最終 latent を [既存の復号プログラム](evidence/phase-3b.3-3/decode.cpp) に渡し、FFmpeg に入力する一時 PCM を比較用ディレクトリ内で複製した。再復号した MP4 の SHA-256 は各原本と同一。さらに同じ音声 latent を ComfyUI の `VAEDecodeAudio` で復号した。

| 入力 | ComfyUI 対 Tela の PCM 相対 L2 | 最大絶対差 |
| --- | ---: | ---: |
| N の音声 latent | 4.47 × 10⁻⁶ | 1.29 × 10⁻⁶ |
| H の音声 latent | 2.19 × 10⁻⁶ | 7.03 × 10⁻⁷ |

この2本での FP32 Decoder 間の数値差は、Noise やサンプラーを変えたときより小さい。共通の VAE が音質に与える影響や他の入力での一致は未評価。

## 測定範囲と再確認

- 主表は圧縮前、RMS は左右の全サンプルの二乗平均を 10 log₁₀ で dBFS に換算。ピークは左右の絶対値の最大。Pearson 相関は左右交互の PCM 全体。ずらし・音量正規化は行わなかった。FFmpeg で復号した各チャンネル 188,416 サンプルのうち末尾の余り416サンプルを全条件で除き、188,000 サンプルを比較した。動画は各141枚の RGB24 全画素、ピーク255の PSNR。
- スペクトログラムは周期 Hann 窓を使用し、左右のパワーを平均した。全帯域は 1,024 点、ホップ 256 点、片側スペクトルで DC と Nyquist 以外を2倍。中低域の拡大は 2,048 点、ホップ 128 点。全条件で図の表示範囲を −108〜−45 dBFS/bin に固定した。帯域の割合は全帯域に対する対象帯域のパワー合計。後半は窓中心が 3.5 秒以降の295窓、上位30窓は時間的な集中度を見るための記述値。625〜1,000 Hz と 2.18 秒周辺は既存 A・N・H を観察して選んだ探索的な区間である。
- 音程の確認は 400 ms の Hann 窓、32,000 点にゼロ埋めした FFT の 60 Hz 以上 2 kHz 未満の局所ピークを参照した。これらの値は合否の閾値にしていない。オフライン HTML の初期値は全体 RMS −42.2 dBFS、切替時のみ 12 ms のクロスフェード。図と保存済み WAV は原音。比較用 HTML に埋め込んだ6本の MP4 と6本の PCM は個別ファイルと照合した。操作は別の試験用データを使って Chromium で確認した。実媒体のブラウザ再生は未確認。
- sweet の `/home/mune/tela-mug-sampler-20261213/` に実行用の `compare_mug.py` と `shared_mug.py`、各条件の `spec.json`（B・C・D・S）、`logs/`、分析用の `signals.py`、`charts.py`、`envelope.py`、`tones.py`、`compare_frames.py`、`validate_records.py` を保存した。共通 lock `/tmp/tela-volta-phase2a.lock` と稼働確認の下で GPU を直列使用した。追加の ComfyUI 実行は専用プロセスで、既存サービスへの生成要求や解放要求は行っていない。
- [既存報告](phase-3b.3-7-report.md)の視聴履歴を補足すると、A と N は依頼者が視聴済み。追加条件の人による視聴、金属感・雨音の自然さ・総合品質の判定、Phase 承認は未了。この記録は1場面、1 seed、1 checkpoint の結果であり、Eros-Max v0.5 での経験を検証したものではない。

## Phase 3B.3-7.1 への引き継ぎ

1. まず同じ初期 Noise と sigma 列で res_multistep、Euler、LCM を比較し、LCM は7回の途中 Noise も共有する。今回保存した ComfyUI 初期値を B・D の照合に利用できる。B が金属感を解消したとは未判定であり、既定値の変更は保留する。
2. [共有 sampler の係数](../../../native/src/models/common/sampler.cu)には `res_multistep_coeffs` と Euler があり、[現在の更新処理](../../../native/src/models/h3/dit_step.cpp)も `step_coeffs` を経由する。一方、[Dense の入口](../../../native/src/models/h3/pipeline_dense.cpp) と [trajectory](../../../native/src/models/h3/trajectory.cpp) は LCM と固定 shift を検査し、途中 Noise 数も LCM 前提で、過去の予測には null を渡している。[共有の history_count と noise_count](../../../native/src/models/common/sampler.h) に合わせた状態の扱いを確認する。
3. simple と beta は実際の列を保存し、shift は別の変数として調べる。shift を可変にする際は音声側の時刻、サンプラー内の音声スケール、復号前の逆変換を併せて確認する。Noise・参照の拡張・映像・音声をそろえた試験と、複数 seed での試聴を分ける。

今回は調査と比較生成のみ。Tela Volta の製品コード、モデル、既存の数値閾値、保存済み基準を変更していない。Phase 3B.3-7.1 の実装には着手していない。
