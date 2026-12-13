# Phase 3B.3-7.1　V100 の res_multistep と効果音の比較

2026-12-13 JST。`feature/volta-ref2va` の起点は `876c4d765aa312f8f92e2a68bc13d111fe42ef14`、前回の実装終端は `e46ef089eabffe4f6874bd9093aa6584be7a0825`。今回の製品コードは `177e1428a0a024c8b49a8c7a4d045983be3a8b4c`、実機試験の追加は `e289a7b` まで。[再現手順と検査記録](evidence/phase-3b.3-7.1/README.md)を参照。

**V100 32 GiB の対象範囲で機能試験に合格した。生成品質は依頼者の確認待ち。** 従来の効果音に人工的な響きがあるという指摘を受け、通常の `tela render` と公開 C ABI v5 で、文章のみと静止画1枚の両方に `res_multistep` を指定できるようにした。既定は LCM。3B.3-8 は未着手。

全尺8段で DiT 評価は8回、生成は平均452.438秒。既存 LCM の2場面は映像・音声とも前回にビット一致した。新しい Native 版では中盤の規則的な反復音が弱まったが、水滴と低い響きは残った。ComfyUI と同じ初期 Noise を与えると水音のタイミングが近づいた。まず下記の A と B で変化を確認できる。

## 今回の試聴方法

sweet の `/home/mune/tela-phase3b3-7.1/review/listen.html` を開く。別の端末で聴く場合は、sweet に SSH 接続できる端末で次を実行すると、比較に必要な音声・動画・図を含む単体の HTML を手元に取得できる。

```sh
scp sweet:/home/mune/tela-phase3b3-7.1/review/listen.html .
```

最初に A と B の音声を再生中に切り替える。中盤の響きと減衰、3.50秒以降の遠い雨の連続性、水滴の質感、金属音や意図しない旋律の有無を確認する。映像はマグの形、湯気、固定画角と背景を確認する。条件記号は**今回の依頼書**に合わせた。前回の B と C は今回の C に当たる。

| 今回 | 映像と音声 | 文章・画像の符号化 | DiT・復号 | サンプラー | 初期 Noise |
| --- | --- | --- | --- | --- | --- |
| A | `A.mp4` | Native | Tela | LCM | Tela |
| B | `B.mp4` | Native | Tela | res_multistep | Tela |
| C | `C.mp4` | ComfyUI | ComfyUI | res_multistep | ComfyUI |
| E | `E.mp4` | Native | Tela | res_multistep | ComfyUI |
| F | `F.mp4` | ComfyUI | Tela | res_multistep | ComfyUI |

- **A → B** で Native のサンプラーを比較。A は途中で7組の Noise を使うため、この差には Noise の有無も含まれる。
- **B → E** は映像・音声の初期 Noise だけを変更。**E → F** は保存した ComfyUI 由来の `text` と `cond_video` だけを変更。**F → C** には参照への微小 Noise、DiT の演算、復号など複数の差が残る。B と C の差をサンプラーに帰属させることはできない。
- 上記ディレクトリの `A-raw.wav` 等は AAC 圧縮前、`A-aac.wav` 等は MP4 復号後の表示尺分。HTML では初期設定で圧縮前の全体 RMS をそろえる。知覚音量の一致までは保証しない。動画と WAV は元の音量を保つので、再生時は音量を下げて始める。媒体は sweet の専用領域に保存し、Git には含めていない。

## 直前の ComfyUI 比較と依頼者の聴感

[前回の調査記録](phase-3b.3-7-sampler-comparison.md)と[元データ](evidence/phase-3b.3-7-sampler/comparison.json)を保存した。sweet の `/home/mune/tela-mug-sampler-20261213/review/` に各記号の MP4、圧縮前 WAV、`listen.html` がある。**以下の表だけは前回の記号**を使う。

| 前回 | 経路 | Sampler / Scheduler | 初期 Noise / 途中回数 | 依頼者の評価・用途 |
| --- | --- | --- | --- | --- |
| A | ComfyUI | LCM / 明示列 | ComfyUI / 7 | 複数のスケジュールで LCM に人工的な傾向が残るとの申告 |
| B | ComfyUI | res_multistep / 明示列 | ComfyUI / 0 | 自然な効果音 |
| C | ComfyUI | res_multistep / simple | ComfyUI / 0 | B の媒体を再利用。独立した反復に数えない |
| D | ComfyUI | res_multistep / beta | ComfyUI / 0 | 不要な BGM が混入 |
| N / H / S | Native / ComfyUI Encoder＋Tela / ComfyUI | LCM / 明示列 | Tela / 7 | 既存の Native と Noise 共有比較。N の効果音の人工的・金属的な質感が課題 |

全条件は8 steps、CFG 1、Video / Audio shift 12 / 3、seed 703033、追加 LoRA なし。赤いマグの PNG 320×192 と英語6節の Prompt 525 bytes を使用した。出力は 640×1152、141フレーム、24 fps。静かな室内と遠い雨、発話・歌・音楽なしが指示内容である。今回も同じ入力を固定した。[入力ハッシュ](evidence/phase-3b.3-7/inputs.log)と[今回の照合](evidence/phase-3b.3-7.1/inputs.log)を参照。

| モデル | SHA-256 |
| --- | --- |
| `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| `minimax_h3_audio_vae_fp32.safetensors` | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |

Audio VAE は両系統とも FP32。Video VAE は FP16、文章は `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`。ComfyUI `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`、PyTorch `2.10.0+cu126`、PyTorch Attention、INT8 混合精度 DiT の推論 dtype は FP32。保存条件の Encoder は FP16 指定、文章出力 FP32。既存のローカル差分も含めて[使用ファイルを照合](evidence/phase-3b.3-7.1/provenance.log)した。Native は文章・DiT 状態を FP32 に保ち、W8A16 と FP32 accumulation を使う。

前回の B と C の設定を読み直すと、記号と scheduler 名だけが異なる。設定後の実列は9点、FP32 全36バイトが一致し、SHA-256 は `0065740df9b67deec207c8a160d2c5d8c73d0be9c37fa96993a43e807aaa49f5`。映像・音声の初期 Noise も同一で、MP4 の SHA-256 はともに `a63fec5c8ff5f349c8624f6799d89d02effedb368152e2e2d52028a9c57d7d38`。前回 A/B/D の ComfyUI 初期値は映像 `5bd279a6e8f8cea642e47795efb62918da185b1b4f73bc87f30dae9f62e21344`、音声 `b476a0e1a92ba974fbb8d3213ca013c7dd9780c43e9173e36e032704d14750d2`。Tela と ComfyUI は乱数の作り方が異なり、seed の一致だけでは初期値が一致しない。

| 点 | 明示列・前回 simple・今回全条件 | 前回 beta |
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

実行時は [前回の env.sh](evidence/phase-3b.3-7/env.sh) を読み込んだ。表は確認用。依頼書の説明用の3番目の中間値と末尾の桁が異なる。今回の結果を Eros-Max v0.5、別の画像、seed、step 数に一般化しない。

## 変更した境界

[DensePipeline](../../../native/src/models/h3/pipeline_dense.cpp) は既存の CLI / C API の H3 option 経路を使う。`--sampler res_multistep` は Dense、CFG1、INT8 DiT と文章、指定の shift、生成音声、Graph off、Spark/reuse/LoRA なしで許可する。Graph auto / on と他の sampler は拒否する。直接入力の LCM 参照は従来どおり8段。新しい sampler は1〜1000段で、1から0までの有限・厳密降順の列を使う。上限は配列生成前にも検査する。全サイズで1000段分のメモリが保証されるわけではない。利用方法は [SM70.md](../../SM70.md#samplers) にまとめた。

- [pack](../../../native/src/models/h3/pack.cpp) と [Request](../../../native/src/models/h3/request.cpp) は既に sampler を保存し `noise_count()` を使う。形式は維持し、[trajectory](../../../native/src/models/h3/trajectory.cpp) で初期 Noise と途中 Noise の両系統の形・有限性、途中の個数を検査する。保存済み Request はファイルの sampler と列で実行する。明示した sampler との競合や、実際に読み込んだ sampler では使えない Graph・精度も拒否する。公開の `--request` は video latent 出力。音声 latent は従来どおり診断時のみ検査した。
- `Slots` で初期状態、今回の予測、[detail::StepHistory](../../../native/src/models/h3/dit_sampler_internal.h) の前回の予測の生存期間を重ね、各状態に別々の領域を割り当てる。いずれも生成映像と生成音声の FP32 だけを含み、参照は別領域に置く。初回の `d1(0)` は null。前回分を [step_sampler](../../../native/src/models/h3/dit_step.cpp) に渡し、同じ stream で更新後に `push` する。終端後のコピーは省く。履歴は render ごとに作り、解放前に既存の `StreamSyncGuard` で未完了処理を待つ。通常実行の step ループに新しい同期・確保はない。
- [共有 sampler](../../../native/src/models/common/sampler.cu) の `step_coeffs`、`steps::linear` と既存の FP32 CUDA 実装を使う。`history_count` は LCM が0、res_multistep が1。`needs_step_noise` は後者で false。両者とも `stage_count` は1で、`eval_schedule` と `nfe_count` は各段1回。サブステップや追加 DiT 評価は不要。既存の [sampler_oracle](../../../native/tests/cpu/sampler_oracle.cpp) を SM70 に登録するため、`effective_step_attention` の定義だけを `dit_sampler.cpp` から両 build にある `dit_step.cpp` に移した。処理内容は同じ。DiT、Encoder、Decoder、公開ヘッダー、CUDA kernel は変更していない。

### 音声を同じ sigma で更新する理由

H3 の flow matching では、映像の時刻を `s`、音声の時刻を `a = s / (4 − 3s)` とする。4 は shift の比 12/3。サンプラー内の音声 `x` はモデル側の音声状態の `s/a` 倍。モデルには `y = (a/s)x` を渡し、音声の速度 `v` を `(1−4)y + (1+3a)v` に変換する。これで映像も音声も同じ `s` に関する速度となり、`denoised = x − s × 速度` をそのまま履歴にできる。復号前に音声を4で割る。[入力変換](../../../native/src/models/h3/dit_io.cpp)、[音声出力](../../../native/src/models/h3/kernels/dit_embed.cu)、ComfyUI の `comfy/ldm/minimax/model.py` と `comfy/model_base.py` を照合した。極小時刻の clamp 位置には違いがある。対象の非終端時刻の最小値は約0.632で、0ではモデルを呼ばない。

初回は Euler。途中は `q = s_next / s`、`h = −log(q)`、`g = log(s_prev / s)`、現在と前回の予測を `d`、`p` とすると、更新は `q x + (1−q)d + (h−1+q)(d−p)/g` になる。これは対数時間で一次外挿した予測の指数重み積分。終端では Tela は `d` を直接コピーし、ComfyUI の `sample_res_multistep`（η=0、CFG++ 無効）は Euler で0まで進める。実数では同じで、FP32 の丸め、係数の計算精度や加算順には差がある。今回の比較のために別の音声用更新や終端演算の変更は行っていない。

## 事前基準と短尺の実測

[事前基準](evidence/phase-3b.3-7.1/criteria.md)は `b1a8709` で固定した。[変更前](evidence/phase-3b.3-7.1/before.log)は新しい入力検査テストと CLI の両方で res_multistep を拒否した。

- [V100 の更新テスト](evidence/phase-3b.3-7.1/trajectory.log) は初回、終端、不等間隔、1・2・8段、259要素の端数と全尺の2,918,080要素を照合。入力倍率は 1、10²⁵、10⁻²⁵。独立 FP64 係数の誤差は上限 10⁻⁶ 以内。全尺形状の最大正規化誤差は **1.818×10⁻⁷**、上限 2×10⁻⁶。履歴と終端はビット一致。
- 赤いマグ、320×192、22フレームの [全段記録](evidence/phase-3b.3-7.1/steps.json) では映像40,320要素、音声2,368要素。初回予測は LCM と一致。8回の予測、更新後の全要素、履歴、参照60行を検査し、非有限値なし。終端後には第7回の予測が履歴に残り、第8回の予測が最終状態となる。独立 FP64 に対する最大正規化誤差は映像 **3.70×10⁻⁷**、音声 **2.88×10⁻⁷**。
- [ComfyUI との比較](evidence/phase-3b.3-7.1/compare_steps.py)では初期値と同じ8個の予測を固定し、モデル再評価を外した。全体を2のべき乗の16で割り、PyTorch CPU 上で既存の `sample_res_multistep` に入力。全段・全要素の CUDA 更新との差は両系統とも最大 **5.96×10⁻⁸**、上限 5×10⁻⁶。DiT や VAE の実装間の一致はこの試験から判定しない。
- [反復照合](evidence/phase-3b.3-7.1/short.log)では2回の Request、全段のデータ、映像・音声 latent、復号 RGB・PCM と MP4 が一致。通常 CLI も同じ MP4。LCM は前回の短尺と Request、全診断ファイル、MP4 が一致した。5枚の等倍フレームで赤いマグと湯気を確認。約0.92秒の短尺は音の連続性を判断するには短い。

## 入口、切替、失敗時の動作

| 検査 | 実測 |
| --- | --- |
| 通常 CLI | 静止画1枚は [1段](evidence/phase-3b.3-7.1/steps-1.log)・[2段](evidence/phase-3b.3-7.1/steps-2.log)・[8段](evidence/phase-3b.3-7.1/short-cli.log)を復号。文章のみは [toy boat の8段](evidence/phase-3b.3-7.1/t2va.log)を復号。いずれも短尺 |
| 保存ファイル | [旧 LCM と新 res_multistep](evidence/phase-3b.3-7.1/cli-suite.log) は通常 CLI で読み込み、直接入力で得た各映像 latent と全バイト一致。新しい Request は sampler の指定を省略して再生 |
| [CLI の拒否10件](evidence/phase-3b.3-7.1/reject.log) | sampler の競合を両方向で拒否。Graph on / auto、Euler、res_2s、dpmpp_2m、1001段、終端不正を拒否し出力なし |
| [C ABI](evidence/phase-3b.3-7.1/samplers.log) | 同じエンジンで LCM → res_multistep → LCM。各完走で50ブロック×8段、予測通知8回。最初と最後の LCM の RGB・PCM・映像 latent が一致。新 sampler では通常 CLI と MP4 が一致。文章のみの2回も一致 |
| 途中キャンセル | 第2段の3ブロック目で `tela_cancel`。`tela_free_vram` 後に再試行し、Encoder cache hit、RGB・PCM・映像 latent が初回と一致。無効な `tela_set` 9件の後も有効な設定で完走 |
| [保存 Request の中断・解放](evidence/phase-3b.3-7.1/lifecycle.log) | 8段完走、中断、Graph 拒否、8段再試行。映像・音声 latent が一致し、空き VRAM は前後とも33,057,669,120バイト、追跡対象の pinned memory はともに0 |
| [公開シンボル](evidence/phase-3b.3-7.1/build-final.log) | `native/include` は差分なし。起点と現行の `libtela.so` で外部定義名21件をソートし一致 |

`tela_set` で sampler を変更すると以前の列が解除されるので、同じ呼び出しで `knots=…` も渡した。C のゼロ初期化と保存済み Request の `cfg_scale=0` は従来どおりガイダンスなしを表す。明示指定では CFG 1 を使う。1〜1000段の上限と不正な初期・途中 Noise、NaN/Inf は [CPU の入力検査](../../../native/tests/volta/contract.cpp) で検証した。1000段の実モデル生成は行っていない。

## 全尺の時間とメモリ

[通常 CLI の2回測定](evidence/phase-3b.3-7.1/res-memory.json)は sweet の Tesla V100 PCIe 32 GiB、SM70-only Release、CUDA 12.9 / GCC 14。`build-sm70/tela` の SHA-256 は `151949e632ab920c9d3692515736c9e1c7c6b98795f3a132b70ca3f7b5672e45`。`--encode-cache off` を使い、OS のファイルキャッシュは消去していない。ログの時間には包含関係がある。[内部計測](evidence/phase-3b.3-7.1/res.log)の MP4 は2回とも `3a55915ddf684cb4fa51c72f798f55fc0e7b605700442c4e0f2bc25c07c9f744`。

| 640×1152、141フレーム、8段 | 1回目 | 2回目 |
| --- | ---: | ---: |
| プロセス全体（秒） | 452.2941 | 452.5816 |
| 文章・画像の符号化（秒） | 3.0955 | 3.0855 |
| pack（秒） | 0.0588 | 0.0630 |
| DiT load（秒） | 2.1248 | 2.1289 |
| denoise（秒） | 412.7685 | 413.0598 |
| 映像復号（秒） | 31.4938 | 31.4187 |
| 音声復号（秒） | 0.6884 | 0.6986 |
| プロセス VRAM ピーク（MiB） | 27,496 | 27,496 |
| デバイス全体ピーク（MiB） | 28,427.8 | 28,427.8 |
| ホスト RSS ピーク（MiB） | 19,862.98 | 19,864.07 |
| OS 記録の書き込み（MiB） | 4.09 | 2.88 |
| swap / 残留 VRAM（MiB） | 0 / 0 | 0 / 0 |
| 孤児プロセス数 | 0 | 0 |

平均 **452.438秒**。前回 [LCM の平均452.846秒](phase-3b.3-7-report.md) との差は −0.408秒（−0.09%）。この回数から小さな速度差の有意性は判断できない。32,768 MiB までの観測上の余裕は4,340.2 MiB。RSS の差は約1.1 MiB で、2プロセスの終了時に残留は観測されなかった。長期常駐時の全条件を保証する試験ではない。

| 生成部分のみ、8段 | 履歴 GPU | 途中 Noise GPU | 途中 Noise host |
| --- | ---: | ---: | ---: |
| 短尺 LCM | 0 | 170,752 B | 1,195,264 B |
| 短尺 res_multistep | 170,752 B | 0 | 0 |
| 全尺 LCM | 0 | 11,672,320 B | 81,706,240 B |
| 全尺 res_multistep | 11,672,320 B | 0 | 0 |

全尺の FP32 映像2,903,040要素と音声15,040要素の合計から計算したデータ容量。初期 Noise は両者で必要。参照、アラインメント、コンテナ管理、初期状態などを表には含めない。LCM の7組の途中 Noise を host に置く必要がなくなり、GPU では途中 Noise 1組の代わりに同じ容量の履歴1組を置く。

### 各段の時間

[観測用に再リンクした B](evidence/phase-3b.3-7.1/B.log) でも通常 CLI の2回と MP4 がバイト単位で一致した。参照60行、NFE=8、全段の数値警告0。各段の wall は CPU 側の経過時間、更新区間は CUDA event 間の時間で、予測通知、更新、履歴保存（終端以外）と有限性検査を含む。両列は加算しない。

| 段 | wall（秒） | 更新区間（ミリ秒） |
| ---: | ---: | ---: |
| 1 | 51.346 | 0.197312 |
| 2 | 51.529 | 0.129184 |
| 3 | 51.597 | 0.128640 |
| 4 | 51.728 | 0.127264 |
| 5 | 51.629 | 0.127584 |
| 6 | 51.587 | 0.128704 |
| 7 | 51.640 | 0.127648 |
| 8 | 51.629 | 0.066048 |
| 合計（丸め前から計算） | 412.686 | 1.032384 |

更新区間は平均0.129ミリ秒で、全段の wall 合計の約0.00025%。段数を超える DiT 評価はなく、既存の同期点までの処理時間にも大きな増加は見られなかった。

## 5条件の映像と音声

今回の **B では、A の中盤で目立つ規則的な反復音は弱まった。** 一方、背景には低い響きが続き、近くで水滴が落ちるようにも聞こえる。「静かな室内と遠い雨」をどの程度満たすか、金属感が十分に減ったかは依頼者の評価待ちである。

### 試聴メモ

圧縮前の全5本と A・B・C の MP4 音声を、比較用の 16 kHz モノラルに変換して試聴した。圧縮前は全体の RMS が約 −32 dBFS になるよう各音源のゲインを調整した。帯域と左右の広がりの判断には限界がある。配布用の HTML では元の 32 kHz ステレオを保ち、初期設定は −41.7 dBFS にそろえた。

- **A** は小さい雨のような音の上に、2秒付近で短い音が同じ高さで何度も跳ねる。急に強くなり、電子音のような余韻が伸びる。後半は静かになる。
- **B** は早い時点から水滴や細かいぱちぱちした音が重なる。強い音の位置が散り、A のように中央だけが突出しない。弱い金属的な響きも残って聞こえる。
- **C・E・F** は中央に水が揺れながら泡立つようなまとまりがあり、終盤の約4.9秒にも水滴が聞こえる。三者の発音位置は近い。短い試聴で E と F のどちらがより自然かは決められない。
- 明瞭な発話、歌や BGM の旋律は5条件とも聞き取れなかった。前回の beta の聴感評価とは別に扱う。途中に明瞭な無音の切れ目は感じなかった。

[無補正の圧縮前 PCM の集計](evidence/phase-3b.3-7.1/media.json)と[区間集計](evidence/phase-3b.3-7.1/ABCEF-raw-detail.json)を示す。各音源は左右各188,000サンプル。末尾区間は3.50秒から5.875秒。中央の帯域比は2.14〜2.22秒で 625〜1,000 Hz が全帯域のパワーに占める割合で、窓長32ミリ秒、間隔8ミリ秒。金属感を判定する閾値ではない。

| 条件 | 全体 RMS（dBFS） | 末尾 RMS（dBFS） | 絶対ピーク時刻（秒） | 中央の帯域比 |
| --- | ---: | ---: | ---: | ---: |
| A | −41.66 | −52.03 | 2.186 | 96.97% |
| B | −34.11 | −34.05 | 5.465 | 0.17% |
| C | −33.53 | −35.59 | 4.905 | 45.16% |
| E | −34.00 | −35.49 | 4.905 | 47.57% |
| F | −34.01 | −35.72 | 4.905 | 42.97% |

B は A より全体で **7.55 dB** 大きい。元の音量で比較するとこの差も聴感に影響する。圧縮前と AAC 復号後の全条件で非有限値と絶対値1以上のサンプルはいずれも0。圧縮前の20ミリ秒区間で RMS が −80 dBFS 未満となったのは、開始0.10秒までに始まる区間に限られる。低い残響や雨音の自然さは無音区間の有無だけでは分からない。

### 差を切り分ける

[Request の全テンソルの照合](evidence/phase-3b.3-7.1/controls.json)で、A と B は sampler と2種類の途中 Noise だけ、B と E は映像・音声の初期状態と初期 Noise だけ、E と F は `text` と `cond_video` だけが変化した。追加の [E](evidence/phase-3b.3-7.1/E.log) と [F](evidence/phase-3b.3-7.1/F.log) も NFE=8。これら2条件は比較用バイナリで保存済み入力を渡した。通常 CLI の新機能は sampler 選択である。

相対 L2 は「左と右の差のノルム ÷ 右のノルム」。PCM は補正前の全長で、左右を合わせて時刻の再整列なしで算出。映像 PSNR は MP4 復号後の RGB24 全141フレーム。異なる映像内容の差も含む。

| 左 / 右 | RGB PSNR（dB） | 映像 latent 相対 L2 | 音声 latent 相対 L2 | PCM 相対 L2 | PCM 相関 | AAC 復号 PCM 相対 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B / A | 12.60 | 0.721 | 1.636 | 2.585 | 0.001 | 2.590 |
| B / C | 12.35 | 0.756 | 1.304 | 1.356 | 0.019 | 1.356 |
| E / B | 12.27 | 0.843 | 1.292 | 1.408 | 0.021 | 1.408 |
| E / C | 24.38 | 0.369 | 0.121 | 0.285 | 0.959 | 0.288 |
| F / E | 23.99 | 0.339 | 0.096 | 0.230 | 0.974 | 0.234 |
| F / C | 25.83 | 0.198 | 0.056 | 0.164 | 0.987 | 0.168 |

今回の固定入力では、C に対する圧縮前 PCM の相関は B の **0.019** から、初期 Noise を共有した E で **0.959**、Encoder 出力も共有した F で **0.987** になった。B と C の響きや水滴の出る位置を比較する際は初期 Noise が大きな要因になる。F にも差が残る。非線形の生成過程なので、各要因の寄与をこの数値から足し引きすることはできない。

### 映像の確認と試聴ページ

全5本の映像・音声を最後まで復号し、開始時刻0、表示尺5.875秒、フレーム時刻の誤差1マイクロ秒未満、各141枚の異なる RGB フレームを確認した。`B-strip.png` 等は0、35、70、105、140フレーム目、`B-crop.png` 等は70フレーム目の中央320×320の等倍切り出しである。

参照は平面的な赤いマグの絵。5本とも右向きの丸い取っ手、木のテーブル、湯気、固定した画角を保った。質感は写真風で、背景は指示の深い被写界深度よりぼけている。A は背後に手すり、B は格子窓と針葉樹が見え、B の上部では湯気が丸い半透明の塊に見える箇所がある。C・E・F は窓辺の鉢植えの位置が近く、E はテーブルの木目の向きが C・F と違う。等倍の中央部ではいずれも縁と液面を確認できた。

`review/spectrogram.png` は波形と全帯域・中低域の拡大図。`listen.html` に含めた5本の MP4 とステレオ PCM は元データとバイト単位で照合した。HTML の SHA-256 は `7b5aacd14f5fce12ba5ce824c772bef5be7c795de09658f03f90b93f121ea991`。同じテンプレートと同尺の模擬データを使い、Chromium で5条件の選択・音声再生・音量補正解除・末尾反復・停止と動画の尺を検査した。実データでの依頼者のブラウザー再生とステレオ試聴は未確認。

## LCM の全尺回帰

通常 CLI を2種類の固定入力で各1回実行し、[前回の Ref2VA](evidence/phase-3b.3-7/media.json) と [T2VA](evidence/phase-3b.3-7/toy-media.json) に照合した。いずれも **MP4、全141フレームの個別 RGB24、全体の RGB24 と復号 PCM がビット一致**した。[照合結果とハッシュ](evidence/phase-3b.3-7.1/lcm-compare.json)の PCM は復号時の余りを含む376,832個の float。上の試聴比較では各チャンネルの末尾416サンプルを除き、表示尺を使った。

| 入力（640×1152、8段） | seed | encode cache | wall（秒） | プロセス VRAM / デバイス全体（MiB） | RSS（MiB） |
| --- | ---: | --- | ---: | ---: | ---: |
| [Ref2VA 赤いマグ](evidence/phase-3b.3-7.1/lcm-full-memory.json) | 703033 | off | 452.9341 | 27,496 / 28,427.8 | 19,941.83 |
| [T2VA toy boat](evidence/phase-3b.3-7.1/toy-memory.json) | 702026 | 既定 | 449.9597 | 27,454 / 28,385.8 | 19,917.84 |

両方とも swap、残留 VRAM、孤児プロセスは0。試聴用 A は前回の媒体を再利用し、[今回の通常 CLI](evidence/phase-3b.3-7.1/lcm-full.log) はその再現性を調べた。[toy boat](evidence/phase-3b.3-7.1/toy.log) は5枚のフレーム、等倍切り出しと音声を確認し、白い容器内で青い舟が回る様子と小さい環境音を確認した。

## 検査範囲と残件

sweet の [固定環境](evidence/phase-3b.3-7.1/provenance.log)で 1Cat と CUTLASS の revision と clean tree を照合した。GPU 実行は既存 lock で直列化し、前後で稼働状態を検査した。通常 CLI、追加観測、sanitizer の所要時間は混ぜていない。

| 検査 | 判定と範囲 |
| --- | --- |
| [CPU](evidence/phase-3b.3-7.1/cpu.log) / [V100 L0](evidence/phase-3b.3-7.1/l0.log) | 13/13、10/10 合格。共有 sampler_oracle、pack、保存・読戻し、Volta の入力契約、CUDA 更新を含む |
| 更新テストの Compute Sanitizer | [memcheck](evidence/phase-3b.3-7.1/memcheck.log)、[initcheck](evidence/phase-3b.3-7.1/initcheck.log)、[synccheck](evidence/phase-3b.3-7.1/synccheck.log) は各エラー0、[racecheck](evidence/phase-3b.3-7.1/racecheck.log) は hazard 0 |
| [実モデルの中断・再試行](evidence/phase-3b.3-7.1/leak.log) | 保存済み短尺。memcheck の kernel 検査を `step_linear_kernel` に絞り、`--leak-check full` を使用。エラー0、リーク0バイト。全 Pipeline の全 kernel 検査と racecheck は実施していない |
| [SM70 spill](evidence/phase-3b.3-7.1/spills.log) | 223件を検査し hot 0、既存許可の cold 2件。新規 kernel なし |
| [style_scan](evidence/phase-3b.3-7.1/style.log) / [perf_lint](evidence/phase-3b.3-7.1/perf.log) | テスト込み、差分限定なし。strict の違反0。style の既存の構造重複2群等は情報表示のまま。`git diff --check` も実施 |
| [modern の部分コンパイル](evidence/phase-3b.3-7.1/modern.log) | **一部未達**。SM86 構成、GCC 14.3 で `dit_step.cpp`、`sampler_oracle.cpp`、`engine_request.cpp` は `-O3 -Werror` を通過。`dit_sampler.cpp` は下記の既存エラー |

`build_h3_modes` の `std::vector<H3Mode>::push_back` で GCC が `-Wstringop-overflow` を報告した。[起点の -O3](evidence/phase-3b.3-7.1/modern-base.log) と[変更後の -O3](evidence/phase-3b.3-7.1/modern-O3.log)、[変更後の -O2](evidence/phase-3b.3-7.1/modern-O2.log) で同じエラー。`-O1 -Werror` ではコンパイルできた。製品の警告設定や対象外の制御コードは変更していない。modern 全体のビルド・リンク・実機、Windows は未検証。

測定準備中は SM70 のテスト追加後に CMake の再構成が必要だった。観測用コードの関数名衝突を解消し、直接入力の拒否試験は復号が有効となる MP4 指定に直して再試験した。ComfyUI の CPU 比較では新しい GPU 向けの PyTorch に関する警告が出た。[実行ログ](evidence/phase-3b.3-7.1/steps.log)を残し、既存環境を維持した。

[Refiner strict と Block49 の raw / row / LSE](phase-3b.3-3.1-report.md)、[Video VAE Encoder](phase-3b.3-5.1-report.md) の対 ComfyUI 相対 L2（0.00264715、上限0.002）は引き続き未達。公式 golden 未取得、[Qwen の外部互換性](phase-3b.3-6-report.md) の基準未設定も引き継ぐ。既存の数値閾値に変更はない。

**Phase 3B.3-7.1 の機能判定と、依頼者が音声・映像を承認する判断は別である。** 後者と今回のレビューが済むまで [3B.3-8](implementation-plan.md) は開始しない。
