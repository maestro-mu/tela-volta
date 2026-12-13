# Phase 3B.3-8B　H3Pipeline、Codecs、Registry の共通化

## 到達点

SM70 の通常 CLI と公開 C API が通常入力と保存 Request のどちらでも [H3Pipeline](../../../native/src/models/h3/pipeline.cpp) を使う。以前は SM70 の登録、設定、進捗通知、復号、解放を別々のファイルで保守していた。今回、両ビルドが使う制御を一つにまとめ、精度や GPU 上の寿命が異なる箇所を H3 内で選べるようにした。

V100 の短尺4条件と全尺3条件で固定出力が一致した。全尺 Ref2VA の通常 CLI は LCM 平均451.646秒、res_multistep 平均451.960秒で、両方ともプロセス VRAM 最大27,496 MiB。既存の性能・容量の範囲に収まった。Modern は Debug のリンクまで確認し、Release 全体には開始前からのコンパイルエラーが残る。

- 対象は `maestro-mu/tela-volta` の `feature/volta-ref2va`。起点 [21fb391](https://github.com/maestro-mu/tela-volta/commit/21fb3911294cf699e92474e4b6081590ec9f6165)。実装終端は [fd4922e](https://github.com/maestro-mu/tela-volta/commit/fd4922ed6d7e7f0dcbd0f38db5aed716b782b84d)。検証記録の終端は [0cbb41d](https://github.com/maestro-mu/tela-volta/commit/0cbb41d63449200caab3a3172f164b66749f1613)。8A 実装終端は `6b77acf`、本家の調査基準は `f4f5c68`。
- 8B は依頼者のレビュー対象。7 と 7.1 の機能、8A の調査と設計は承認済み。音声の最終聴感評価は独立して保留。8C は未着手。
- [再現方法](evidence/phase-3b.3-8b/README.md) と [検証記録](evidence/phase-3b.3-8b/) は新しいディレクトリに収めた。比較基準は [8A の固定条件](evidence/phase-3b.3-8a/baseline.json)、[短尺の全ハッシュ](evidence/phase-3b.3-8a/short.json)、[7.1 の全尺](phase-3b.3-7.1-report.md)。媒体は sweet の専用領域内に置いた。

## 変更と受付条件

| 単位 | 変更 | 確認点 |
| --- | --- | --- |
| [B1](https://github.com/maestro-mu/tela-volta/commit/88b0f42) | 入力検査を分離し、SM70 の保存形式で未消費フィールドを拒否 | 変更前は未知の tensor でも sampling に到達した。[変更前の失敗](evidence/phase-3b.3-8b/before.log)と[変更後](evidence/phase-3b.3-8b/b1.log)。任意フィールドの欠落した組も検査 |
| [B2](https://github.com/maestro-mu/tela-volta/commit/53d219e) | [Registry](../../../native/src/engine/registry.cpp) を static と shared で共有 | retention の解析を一本化。SM70 は H3 のみ。Modern は H3、SeedVR2、RelayVSR |
| [B3](https://github.com/maestro-mu/tela-volta/commit/aeca7b9) | `DenseCodecs` を廃止し、型別の `Codecs::Impl` へ移行 | FP32 文章、FP16 Video VAE、FP32 Audio VAE の順次実行 |
| [B4 前半](https://github.com/maestro-mu/tela-volta/commit/a4c550b) | [Modern の設定計画と export](../../../native/src/models/h3/pipeline/modern.cpp) を分離 | Modern の重み更新、先読みと保持を維持 |
| [B4 切替](https://github.com/maestro-mu/tela-volta/commit/7ef629f) | 両経路を H3Pipeline に接続 | 構成ごとに必要な Model だけを持つ。上位の configure、render、結果、通知、解放を共有 |

**Probe**　SM70 は `blocks.0.attn.qkv_proj.weight` と `audio_patch_proj.weight` が揃ったときに `model_spec(video_only)` を返す。Safetensors のキーを調べる段階で CUDA を初期化しない。H3-Image と ControlNet を公開しない。`TELA_H3_ONLY` で SeedVR2 と RelayVSR の登録を外し、Codec gazer は false、RefMod 構築と量子化 export は明示エラー。標準の接頭辞や画像モデルの判定は維持した。

**Configure**　[Volta の受付処理](../../../native/src/models/h3/pipeline/volta.cpp) は既存 parser と schedule 検査を使い、宣言と実際の重み形式、VAE、tokenizer を確認する。LoRA、Spark、CFG2、窓、先頭・末尾フレーム、未対応 sampler などは拒否。res_multistep は INT8 DiT と文章、CFG1、Graph OFF に限定。静止画参照の LCM にはさらに8段が必要。T2VA に一律の画像用制限は加えていない。

**Render**　[共通の検査と conditioning](../../../native/src/models/h3/pipeline/conditioning.cpp) に加え、SM70 は参照1枚まで、RGB24 の寸法・pointer・count・旧入力との一致を検査。参照動画、音声、保存 Request と生の画像の競合は拒否する。保存時は [request::read](../../../native/src/models/h3/request.cpp) の後で指定 sampler との競合を調べ、旧 BF16 の文章だけを FP32 に拡幅する。`dense::check_request` が layout、形状、sigma、noise、値の有限性と未対応機能を確認する。通常入力も pack 後に同じ検査を通す。保存には同じ `request::write` を使い、形式と cache の名前空間は維持した。[拒否試験](evidence/phase-3b.3-8b/reject.log)
| [B5](https://github.com/maestro-mu/tela-volta/commit/fd4922e) | 回帰確認後に未使用の `pipeline_dense.cpp`、`registry_dense.cpp` と `DensePipeline` を削除 | クリーン再リンク、再試験、配布確認 |

[追加テスト](https://github.com/maestro-mu/tela-volta/commit/62acf5f) では通常の PCM 復号後にも音声 latent が非公開であることを確認した。Modern 側でも登録される `volta_contract` では GPU 能力の組合せを両構成で検証し、SM70 の専用実装を必要とする部分はリンクする構成で実行する。

## 資源の所有と進捗

### 設定候補、確定、解放

`ConfigurePlan` と `ConfigureStage` を使って候補を作り、`commit_configure` で確定する。SM70 は設定のたびにパス、Codecs、Cache、GPU 名を準備し、成功時だけ重み世代を進める。DiT の重みを configure から保持しない。Modern は `ConfigureSnapshot` に基づく再利用・再読込の判定を続ける。

同じ device で候補生成や事前検査が失敗した場合、SM70 の直前の設定と cache が残る。Modern で既存の重みを解放した後の失敗は再設定を要する。device 変更時には [Engine](../../../native/src/engine/engine.cpp) が旧 device 上で teardown して stream を再作成する。切替後に configure が失敗すると ready を落とす。複数 GPU 間の移動はソース確認のみ。

`free_vram` は SM70 の GPU 資源を解放してホストの成功済み cache を保持する。`release_vram` は teardown 時に stream を完了し、Codecs と cache を破棄して再設定が必要な状態にする。Modern は model、heap、prefault も管理する。

### 各 stage の寿命

- [Codecs の共通宣言](../../../native/src/models/h3/stages.h) に対して [SM70 の実装](../../../native/src/models/h3/codecs_fp32.cpp) と [Modern の実装](../../../native/src/models/h3/codecs.cpp) をビルド時に選択。`start_prep` と `finish_decode` を使う標準の先読み・保持は Modern 内に限定した。
- 静止画では整形済み RGB を所有する変数が `Picture` の借用期間を覆う。[Fp32Encoder](../../../native/src/models/qwen3vl/f32.cpp) は Vision の作業領域を先に解放し、LM が使う特徴を別の領域に保持する。転送と stream の完了を guard が保護する。文章のみの場合は Vision と映像 Encoder を通らず、LM 終了後に明示的に `release_gpu()` を呼ぶ。
- FP32 TextStates はホスト側で所有する。Encoder callback と `CodecContext` は `Cache::refresh` 中だけ使用する。映像 Encoder と Arena は callback 内で生存し、pack には所有する latent を返す。`dense::denoise(Request)` 終了後に映像、続いて音声を各 decoder と scratch の寿命内で復号する。W8A16 / W16A16、FP32 accumulation、DiT 50 block、Refiner、Attention、sampler 更新には変更を加えていない。実生成の固定重みは INT8。

### キャッシュと中断

[RenderState](../../../native/src/models/h3/pipeline/internal.h) に置いた SM70 の候補 Cache は有効時に一度だけ従来の Cache をコピーする。`Cache::Result::encoded` を借用し、候補の生存中に pack する。出力の組立と最後の中断確認が済んだ時だけ候補を移す。保存入力では候補を作らない。Modern の piece 単位の更新を維持した。checkpoint と tokenizer、backend、精度、世代、prompt、画素、前処理、geometry、参照順の既存キーを引き継いだ。

[公開 API の連続試験](evidence/phase-3b.3-8b/lifecycle.log) では同じバッファの画素を変えて B を作り、DiT の3 block 目で中断した。解放後の A は hit、再試行の B は miss、その成功後の B は hit となった。prompt、参照解像度、同じ重みを指す別 checkpoint パス、同じ辞書を別のパスにコピーした tokenizer でも再計算を確認した。欠落 tokenizer の拒否後は hit。T2VA → Ref2VA → T2VA と不足 VRAM からの復旧も確認した。異なる内容の大型モデルは取得していない。

[Sampler 切替](evidence/phase-3b.3-8b/samplers.log) は LCM → res_multistep → LCM。通常完走では `ProgressRelay` が encode 開始・終了、sample 開始、decode 開始・終了、done の順に6通知し、block 400回、X0 8回。step は0始まり、block は1始まり。形状、常駐50、W8A16、stream を検査した。X0 は従来どおり更新前に callback 内だけで借用する FP32 device pointer。最終 X0 で中断すると decode 開始の通知直後、復号に入る前に停止し、出力と候補は公開しない。保存入力では encode と decode の通知を出さず、動画 latent を返す。[旧 BF16 と FP32 の回帰](evidence/phase-3b.3-8b/pipeline.log)

### 音声

8B の `dense::TrajectoryResult` は既に `Request::audio_scale` の補正を済ませている。SM70 の `Codecs::decode` はこの型を参照で受け、そのまま FP32 で復号し、全サンプルを保持する。12/3 で倍率4となる。新たな固定係数は使わない。Modern の `model::Result` は未補正で、復号前に補正する。SM70 の `tela_get_audio_latent` は空を返す。

## 数値と出力の回帰

sweet の Tesla V100 PCIe 32 GB、CUDA 12.9、GCC 14.3、SM70-only Release を使用した。[13件の入力照合](evidence/phase-3b.3-8b/inputs.log)で Eros-Max v1.0 orthfix INT8、Qwen INT8、VAE と fixture を確認した。共通条件は 24 fps、8段、CFG1、shift 12/3、Dense、Graph OFF、LoRA なし。[固定引数](evidence/phase-3b.3-7/env.sh) の sigma 列と seed 703033（Ref2VA）または 702026（T2VA）を使用した。

### 短尺 320×192、22フレーム

[B1](evidence/phase-3b.3-8b/b1.log)、[B2](evidence/phase-3b.3-8b/b2.log)、[B3](evidence/phase-3b.3-8b/b3.log)、[B4](evidence/phase-3b.3-8b/short-suite.log)、[B5](evidence/phase-3b.3-8b/b5.log) の各切替で4本の MP4 を完全比較した。表はハッシュを省略表示している。

| 入力 | sampler | MP4 SHA-256 先頭 | B4 で一致した診断ファイル |
| --- | --- | --- | ---: |
| Ref2VA | LCM | `e60092db71d5` | 26 |
| Ref2VA | res_multistep | `bd8ef05e1b95` | 42 |
| T2VA | LCM | `f97b7f3ced4a` | 25 |
| T2VA | res_multistep | `f619ee02c570` | 33 |

[126ファイルの照合結果](evidence/phase-3b.3-8b/short.json) は 8A の JSON とバイト一致。FP32 TextStates、tags、参照 latent、layout と noise を含む packed Request、8段の prediction・更新後の映像と音声、最終 latent、RGB24、圧縮前 PCM を照合した。LCM の途中 noise は7組、res_multistep は0組。後者の履歴は各段と最終段での保持を確認した。参照は入力と終了時で不変。res_multistep の参照行は全8段を追加照合した。[公開 C API](evidence/phase-3b.3-8b/short-api.log) も同じ MP4 となった。

[保存 Request](evidence/phase-3b.3-8b/saved-suite.log) は 7.1 の2種類を読み込み、通常入力と動画 latent が bit-exact。res_multistep の中断後の再実行では音声も含めて一致した。短尺 T2VA / LCM の SHA-256 は 8A の short.json にある。baseline.json の短尺一覧にはこの1件がないため、同じ Phase の保存実測と媒体を比較元にした。

### 全尺 640×1152、141フレーム

B4 の製品を使い、削除前に通常 CLI を別プロセスで5回実行した。参照画像の指定は 320×192 のまま。Ref2VA は encode cache OFF、T2VA は既定値。下の各行のリンクに全ハッシュを記録した。

| 条件 | 回数 | MP4 SHA-256 | 7.1 保存媒体との一致 |
| --- | ---: | --- | --- |
| [Ref2VA / LCM](evidence/phase-3b.3-8b/lcm-full-decoded.json) | 2 | `bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af` | 各141枚と PCM、MP4 |
| [Ref2VA / res_multistep](evidence/phase-3b.3-8b/res-decoded.json) | 2 | `3a55915ddf684cb4fa51c72f798f55fc0e7b605700442c4e0f2bc25c07c9f744` | 各141枚と PCM、MP4 |
| [T2VA / LCM](evidence/phase-3b.3-8b/toy-decoded.json) | 1 | `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92` | 141枚と PCM、MP4 |

ffmpeg で全数復号し、RGB24 計705枚、32 kHz stereo の復号 PCM 各376,832 float を比較した。表示尺は5.875秒。AAC 末尾の片側416 sample も比較に含めた。映像・音声の開始時刻は0、最大 PTS 誤差は 1 µs 未満。圧縮前の左右各188,000 sample とは区別する。5枚の strip と等倍 crop を専用領域に生成した。既存媒体と同一で、今回新たな本人視聴・聴感承認はない。全尺 T2VA / res_multistep の新規基準は作っていない。

## 性能とメモリ

### 通常 CLI

[集計](evidence/phase-3b.3-8b/performance.json) の wall は起動と終了を含む `profile_mem.py` の実時間。RAM 上限は50 GiB。各行の2値は1回目、2回目の順。warm は別プロセスによる反復で、同一エンジンの cache hit とは区別する。

| 条件 | wall 秒 | 平均秒 | 既存平均秒 | 差 | プロセス VRAM 最大 MiB | GPU 全体最大 MiB | RSS 最大 MiB | 書込 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Ref2VA LCM](evidence/phase-3b.3-8b/lcm-full-memory.json) | 451.466 / 451.827 | 451.646 | 452.846 | −0.27% | 27,496 | 28,427.8 | 19,942.17 / 19,942.64 | 5.69 / 5.70 |
| [Ref2VA res](evidence/phase-3b.3-8b/res-memory.json) | 451.866 / 452.055 | 451.960 | 452.438 | −0.11% | 27,496 | 28,427.8 | 19,869.03 / 19,864.18 | 2.88 / 4.09 |
| [T2VA LCM](evidence/phase-3b.3-8b/toy-memory.json) | 448.973 | 448.973 | 449.960 | −0.22% | 27,454 | 28,385.8 | 19,913.54 | 4.72 |

[7 の LCM](evidence/phase-3b.3-7/release-memory.json)、[7.1 の res](evidence/phase-3b.3-7.1/res-memory.json)、[7.1 の T2VA](evidence/phase-3b.3-7.1/toy-memory.json) とプロセス VRAM 最大値は同じ。wall の差は小さく、反復が少ないため速度向上を結論づけない。swap、VRAM 残留、OOM、孤児は全回ゼロ。warm 書込は上限10 MiB 以内。LCM の warm 書込は従来の 2.85 MiB から 5.70 MiB になった。[profile_mem.py](../../../scripts/profile_mem.py) はプロセス群の `/proc/io` の累計ピーク、wait のブロック出力、cgroup 計測値の最大を採る。今回は `rchar` が 29,576.49 → 59,152.97 MiB、`wchar` が 301.43 → 602.86 MiB、取消書込も 1.44 → 2.88 MiB と一斉に倍になった。一方、wait 由来の `fs_out_mb` は両回 2.85 MiB のままで MP4 は同一。子の終了時に親へ合算される I/O をサンプリング時に重複集計した可能性がある。個々のシステムコールは追跡していないため、判定には大きい方の実測をそのまま使った。

全子プロセスが終了し、残ったプロセスの RSS はない。OS のページキャッシュを含む RAM 全体の残量をリーク指標にしていない。

### 段階別の時間

単位は秒。CLI の encode、pack、sample、decode と `trajectory.cpp` の内部計時から集計。load は転送を含む準備、upload は CUDA event 区間で load と重なる。denoise は出力時間を除くループ時間。sample とその内訳を足し合わせない。

| 試行 | encode | pack | sample | load | upload | denoise | 映像復号 | 音声復号 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [LCM 1](evidence/phase-3b.3-8b/lcm-full-profile.log) | 3.085 | 0.339 | 414.268 | 2.068 | 1.686 | 411.551 | 31.389 | 0.675 |
| LCM 2 | 3.071 | 0.336 | 414.865 | 2.127 | 1.708 | 412.021 | 31.125 | 0.696 |
| [res 1](evidence/phase-3b.3-8b/res-profile.log) | 3.082 | 0.058 | 415.056 | 2.132 | 1.691 | 412.077 | 31.129 | 0.695 |
| res 2 | 3.066 | 0.059 | 415.073 | 2.173 | 1.724 | 412.304 | 31.401 | 0.682 |
| [T2VA](evidence/phase-3b.3-8b/toy-profile.log) | 2.632 | 0.331 | 412.050 | 2.101 | 1.696 | 409.678 | 31.398 | 0.717 |

### 観測用実行と転送

製品オブジェクトを別途リンクして [LCM](evidence/phase-3b.3-8b/observed-lcm-full.log)、[res](evidence/phase-3b.3-8b/observed-res.log)、[T2VA](evidence/phase-3b.3-8b/observed-toy.log) を各1回実行した。上記の wall 集計と分けた。すべて NFE 8。DiT 重みの計画上の payload は各20,206,999,648 B。参照の2条件で画像・文章・映像 Encoder の大きな領域が DiT 開始時に解放され、復号前に DiT も解放された。

| 全尺条件 | Host → Device（B） | Device → Host（B） | 返却音声、デコーダー入力、生 PCM の照合先 |
| --- | ---: | ---: | --- |
| Ref2VA LCM | 51,372,863,244 | 328,775,484 | [7 の中間値と生出力](evidence/phase-3b.3-7/switch.log) |
| Ref2VA res | 51,291,157,004 | 328,775,484 | [7.1 の B](evidence/phase-3b.3-7.1/B.log) |
| T2VA LCM | 49,819,088,176 | 326,915,892 | [7 の音声 latent](evidence/phase-3b.3-7/toy-observed.log) と同一の保存値を [既存 FP32 単体 decoder で再復号](evidence/phase-3b.3-8b/pcm.log) |

[観測値](evidence/phase-3b.3-8b/boundary.json) は直接呼んだ `cudaMemcpy` と `cudaMemcpyAsync` のうち明示方向の成功した転送を合計した。外部ライブラリ内部の通信は含まない。Ref2VA の差は H2D の 81,706,240 B で、LCM の途中 noise 7組 × 11,672,320 B と一致する。短尺4条件と全尺3条件のいずれも DiT の返却音声から decoder 入力まで SHA-256 が一致し、生 PCM も表の基準と一致した。全尺 T2VA の生 PCM 比較元は今回の単体再復号で、復号後の AAC は保存済み MP4 と直接照合した。

以下は全尺 Ref2VA の2条件に共通する値。VRAM は `cudaMemGetInfo` で見たその時点の device 全体。pin は `os::currently_pinned_bytes` の追跡範囲。各時点の標本であり、発生し得る一時領域の最大値は保証しない。

| 観測位置 | VRAM MiB | pinned MiB |
| --- | ---: | ---: |
| Vision 終了時 → LM への切替 | 1,979.88 → 973.88 | 64.02 → 64.02 |
| LM 読み戻し → 文章処理から復帰 | 24,839.88 → 967.88 | 64.02 → 0 |
| 映像 Encoder から復帰 → DiT 開始 | 1,169.88 → 967.88 | 408.02 → 0 |
| DiT から復帰 → 映像復号開始 | 969.88 → 969.88 | 0 → 0 |
| 映像復号直後 → 音声復号開始 | 6,753.88 → 1,331.88 | 64.02 → 0 |
| 音声復号直後 → render から復帰 | 1,331.88 → 969.88 | 64.02 → 0 |

T2VA では Vision、映像 Encoder の呼出しがなく、DiT 開始時は 967.88 MiB、pin は0。render 復帰時点には CUDA context が生存している。プロセス終了後の VRAM 残留は別に profile_mem で検査した。

## 異常系と sanitizer

[6か所の中断試験](evidence/phase-3b.3-8b/cancel-suite.log) で Vision、LM 転送、LM 実行、映像 Encoder、映像 Decoder、音声 Decoder のそれぞれで実際に cancel を発火した。転送は3回目、LM 実行は layer 2、他は対象 stage の5回目の launch。エラー時の公開出力は空。各ケースで中断、free、再試行 miss、続く hit を確認し、RGB・PCM・映像 latent が一致した。各 render 復帰時の追跡 pin は0。音声復号は実行中に cancel を要求し、復号後の検査で公開を止める。実行中 kernel の即時停止は保証しない。

| memcheck 対象 | 検査範囲 | 結果 |
| --- | --- | --- |
| [映像 Encoder](evidence/phase-3b.3-8b/vae-memcheck.log) | 単体 lifecycle、leak-check full | 0 errors、0 bytes leaked |
| [共有 C API](evidence/phase-3b.3-8b/cancel-memcheck.log) | VAE 中断、再試行、hit。launch-count 256、leak-check full | 0 errors、0 bytes leaked |
| [保存 Request の DiT](evidence/phase-3b.3-8b/leak.log) | res の完走、中断、再試行。`step_linear_kernel` 限定、leak-check full | 0 errors、0 bytes leaked。空き VRAM と pin が前後一致 |

CUDA kernel の変更はない。全 Pipeline の完全な sanitizer 検証は保留。今回の限定 memcheck で全 launch や未実施の racecheck、synccheck、initcheck の結果を代用しない。

## B5 後の構成と配布

実機検証に使った製品の終端は B4 切替の `7ef629f`、追加テストは `62acf5f`。全尺の通常5本と観測3本、短尺、中断、資源の結果を確認した後に B5 の削除を行った。[CMake の製品依存一覧](evidence/phase-3b.3-8b/closure-final.json) では SM70 の両 engine が registry.cpp を、H3 が pipeline.cpp、conditioning.cpp、volta.cpp と codecs_fp32.cpp を使う。Modern は従来の codecs.cpp に加え、共有の conditioning.cpp と標準の modern.cpp を使う。`git grep` で native と scripts に旧ファイル・型への参照は0件。過去の検証資料中の旧ファイルは [8A 終端のツリー](https://github.com/maestro-mu/tela-volta/tree/21fb3911294cf699e92474e4b6081590ec9f6165/native/src) にある。

- SM70 Release を [clean 後に再ビルド](evidence/phase-3b.3-8b/final-build.log)。CLI、libtela.so、libtela_engine.a は [B4 の SHA-256](evidence/phase-3b.3-8b/b4.sha256) と一致。[検査ログ](evidence/phase-3b.3-8b/install-check.log) は CLI と共有ライブラリの `H3Pipeline::render` を確認している。[観測用の再リンク](evidence/phase-3b.3-8b/relink.log) も3ファイルすべて同一。
- [CPU 13件](evidence/phase-3b.3-8b/cpu.log) は sampler oracle、Request、cache、registry を含み全件合格。[GPU L0 10件](evidence/phase-3b.3-8b/l0.log)、[Encoder shapes](evidence/phase-3b.3-8b/shapes.log)、[lifecycle](evidence/phase-3b.3-8b/vae.log)、保存 Request と短尺4本を再実行。[インストールした共有ライブラリでの通常生成と、保存入力の再確認](evidence/phase-3b.3-8b/after.log) も一致した。全尺は上記 B4 製品の実測で、同じバイナリを削除後にさらに全尺で反復してはいない。
- [install](evidence/phase-3b.3-8b/install.log) でヘッダー、assets、presets、BUSL-1.1 LICENSE、THIRD_PARTY_NOTICES、1Cat と CUTLASS の notices を比較。CLI の help と [DSO の依存解決](evidence/phase-3b.3-8b/load.log) を検査。C ABI v5、既存21 exports が起点と同じ。[C11 caller](evidence/phase-3b.3-8b/abi.c) の sizeof と公開関数が返すバイト数も一致。Linux x86-64 で picture 32、video 64、audio_ref 24、inputs 160、outputs 128、output_spec 32、progress_event 200。
- [style_scan](evidence/phase-3b.3-8b/style.log) は `--include-tests --strict` で差分フィルターなし。違反0、類似関数の参考表示は残る。[perf_lint](evidence/phase-3b.3-8b/perf.log) は strict で0件。`git diff --check` も確認。[strict-hot](evidence/phase-3b.3-8b/spills.log) は sm_70 の223項目中 hot spill 0。既存の build_rope_kernel 2件は cold 許可リスト内。
- 複数 module の境界は Simplicity、Maintainability、Extensibility で並行監査した。Unslop で指摘されたファイル名とコメントを修正し、設定候補と失敗時の guard を簡素化した。テストに tokenizer の実パス変更と B 成功後の再 hit を追加した。B5 の再監査で追加の要修正はなかった。

### Modern の結果を分離

SM86 向けの [Release 対象別コンパイル](evidence/phase-3b.3-8b/modern-final.log) は GCC 14.3 の `-O3 -Werror` を保持した。Registry の static / shared、Pipeline、conditioning、encode、Modern 設定、Request、Codecs、関連テストの計11オブジェクトが通った。別の `dit_sampler.cpp` の `build_h3_modes` は [起点](evidence/phase-3b.3-8b/modern-base.log) と同じ `-Werror=stringop-overflow` 2件で失敗した。**Modern Release 全体の build / link は未合格**。

[Modern Debug](evidence/phase-3b.3-8b/modern-debug.log) では警告をエラーとする設定を維持し、CLI、static engine、共有ライブラリをリンク。[ldd -r](evidence/phase-3b.3-8b/modern-load.log) に未解決なし。[CPU 8件](evidence/phase-3b.3-8b/modern-cpu.log) が合格した。`volta_contract` は [起点のテスト本体でも SM70 専用の family・trajectory が未解決](evidence/phase-3b.3-8b/contract-red.log) だった。Modern のこの target がリンクするのは GPU 能力側の実装なので、SM70 専用の拒否・FP32 binding 等の検査をその実装があるビルドに限定した。SM70 では全検査を維持し、Modern の3 family は `engine_registry` で確認した。Modern GPU と Windows 実機は未実施。

## 残件と次の承認

8B は上位制御を統合した。重みの配置や実行順の違いは [移行計画](refactor-migration-plan.md) に残した。切り戻すときは B5 で削除したソースを先に戻し、その後に呼出側の変更を逆順で戻す。過去の比較用バイナリと fixture は保持する。

1. **8C** は依頼者の本成果物レビュー・承認後。最初に `check_weights` の4投影と `linears_for` を照合し、Refiner INT8、condition と FP32 状態を守って loader、residency、scratch、50 block と step 制御、sampler へ順に進める。Qwen の carve_weights と MappedEmbeds も残る。
2. 共有 Result への移行時は音声を未補正で返し、復号側で `Request::audio_scale` に従って一回だけ補正する。trajectory 内の補正と `Codecs::decode(const dense::TrajectoryResult&, ...)` の一時境界を同時に廃止する。受入条件は補正後入力と生 PCM、復号 PCM、MP4 の一致、SM70 の非公開契約の維持。
3. **8D** に CMake の SM70 早期 return と重複 target、配布と最終回帰を残す。8B は Ref2VA プロジェクト全体の完了判定ではない。

[既存の未達](phase-3b.3-7.1-report.md) は継続。Refiner strict、Block49 raw / row / LSE、Video VAE Encoder の対 ComfyUI 相対 L2 は未達。Qwen Vision / LM の外部互換性基準は未設定、Official golden は未取得。全 Pipeline の sanitizer、Modern 全体と実機、Windows 実機、音声の最終聴感評価は保留する。
