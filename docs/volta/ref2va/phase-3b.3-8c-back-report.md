# Phase 3B.3-8C 後半　DiT の実行制御、sampler と Qwen Loader の共通化

2026年12月14日。**C4〜C6 を実装し、依頼者レビュー待ち。** 既存の H3Pipeline から、Modern と SM70 が同じ Refiner・評価・反復制御を使う。SM70 の文章と DiT は FP32 を保ち、Audio VAE の入力を作る位置で倍率を補正する。Qwen の重み配置と埋込行の読取りも共有した。固定短尺4条件の診断126件と全尺5本の全フレーム、音声、MP4 が一致した。前半比の最大増加は 0.347 秒。ピーク VRAM は前半と同じで、最大 27,494 MiB。**8D は未着手。** 8C 後半のレビュー・承認後に、ビルドの統合と最終回帰を行う。

- 対象は `maestro-mu/tela-volta` の `feature/volta-ref2va`。[開始](https://github.com/maestro-mu/tela-volta/commit/72aaeed76b6181a11f379565acbf15290f7bba41) は `72aaeed76b6181a11f379565acbf15290f7bba41`、[製品終端](https://github.com/maestro-mu/tela-volta/commit/69346adb7ee32b67b9f0e6d394817492e0b094e3) は `69346adb7ee32b67b9f0e6d394817492e0b094e3`。[差分](https://github.com/maestro-mu/tela-volta/compare/72aaeed...69346ad)と[再現手順・証拠](evidence/phase-3b.3-8c-back/README.md)を参照。
- [検証記録の終端](https://github.com/maestro-mu/tela-volta/commit/680f16e45334f18ec970803662f2c5002ae1f632)は `680f16e45334f18ec970803662f2c5002ae1f632`。この報告書、前半の承認追記と計画・設計4件の更新を含む次の文書コミットが提出終端。検証後の製品変更はない。
- [前半](phase-3b.3-8c-front-report.md)の製品終端は `1fc1f08c811e39e767659bb26290aa44a08429c3`。本家 API の調査基準は `f4f5c6826248d4812e9b5c1dc8a3da10e865e13b`。本家の全面取り込みは行っていない。
- 前半の C1〜C3 は依頼者承認済み。全尺約450秒で約2秒（約0.44%）の増加を許容するという判断により、前半の速度判定も合格。後半の比較は前半を直接の基準とし、[8B](phase-3b.3-8b-report.md) からの累積も確認した。数値、品質、リークの条件には変更がない。

## 制御をどこへ移したか

前半で重みと作業領域の所有を揃えた段階では、trajectory に独自の層順序と反復処理が残っていた。音声も SM70 だけが倍率補正済みの結果を返していた。同じ修正を複数経路に入れる必要があり、復号時に二度補正する危険があった。

| 変更 | 共有側が決めること | backend に残す理由 |
| --- | --- | --- |
| C4 `cfbc8d9` | [run_refiner](../../../native/src/models/h3/dit_execution.h) が condition 投影、Refiner の順番、最終 Norm を決める | FP32 残差、condition の W16A16、Refiner の INT8 W8A16、動的スケーリング、丸めと数値 status を維持する |
| C4 `cbea2ba` | 同じファイルの `modulation_at`、`evaluate`、`run_dit_blocks_eager` が時刻、埋込、50層の常駐・Ring 選択と lease、進捗、両 head を制御 | SM70 は既存の A16、Attention、Norm、MLP、有限性検査を実行。BF16 は capture や head 選択、Graph の既存経路を維持する |
| C5 `20d8cfb` | [run_denoise_loop](../../../native/src/models/h3/dit_sampler_internal.h) が評価番号、substep、`step_sampler` と履歴の更新を管理 | [標準の呼出し元](../../../native/src/models/h3/dit_sampler.cpp) が CFG、window、step cache、更新後通知を扱う。SM70 は更新前の X0 と既存の計測を扱う |
| C5 `9ac8fd3` | `download_result` と [model::Result](../../../native/src/models/h3/dit.h) が未補正 latent を保持。[標準](../../../native/src/models/h3/codecs.cpp)・[SM70](../../../native/src/models/h3/codecs_fp32.cpp) の復号入力で同じ関数を使用 | SM70 の映像は FP16、音声は FP32。標準の公開用音声と SM70 の非公開契約を維持 |
| C5 `d6684b2` | [trajectory.cpp](../../../native/src/models/h3/trajectory.cpp) の診断入力も Request と同じ実行経路へ | 固定 fixture の検査・変換と時刻・行の一致確認に限定。計測は `TrajectoryStats` に分離 |
| C6 `69346ad` | [weight_layout.h](../../../native/src/models/qwen3vl/weight_layout.h) と [EmbedReader](../../../native/src/models/qwen3vl/sequence.h) が LM の配置と必要な埋込行の取得を共有 | mmap の範囲と転送計画、Vision と LM の寿命、FP32 演算は [f32.cpp](../../../native/src/models/qwen3vl/f32.cpp) が管理する |

C4 は `DitModel<State>`、`DitBuffers<State>` と `InputBuffers<State>` を使い、`assign_modulation`、`embed_layout_inputs`、`project_output` に同じ Request を渡す。参照行は `engine_row` で評価に参加し、生成対象は `output_segment` で選ぶ。参照は生成 noise と sampler history に入らない。DiT 内の audio sigma、倍率を考慮した速度変換、FP32 accumulation と非有限値の検査を維持した。CUDA kernel の変更はない。

C5 は `eval_schedule` と `nfe_count` を使う。両 sampler とも初期 noise が必要で8段、NFE 8。全尺の生成部1組は 11,672,320 B。LCM は途中 noise が host 7組、device 1組、履歴0。res_multistep は途中 noise 0、履歴1組。既存の `step_coeffs`、`stage_step_noise` と `steps::linear` で更新し、次に必要な場合だけ履歴を push する。

[FP32 側](../../../native/src/models/h3/dit_render_fp32.cpp)は予算検査、prepare、stream と一時領域、演算の呼出し、trace と計測を持つ。単独の step loop や層順序は持たない。`TrajectoryInput`、`run_trajectory`、`TrajectoryResult` と補正済み音声専用の Codecs overload を削除した。診断出力のための同期・コピーは通常 CLI の性能比較に使わない。step 末尾の status 検査と記録に既存の `Workspace::finish()` 呼出しが2回残る。転送・同期を増やさず従来値を照合し、重複の削減は別の性能変更に分ける。

## Audio Latent の比較位置

`Result::audio` は sampler 最終値のまま返す。`unscale_audio_latent` が `Request::audio_scale` に応じた逆数を各復号入力に一度掛ける。固定入力の倍率は 12/3 で4。標準の公開用音声、upscale、診断用 `audio.safetensors` はそれぞれ未補正値から作る。標準は音声 latent を公開し、SM70 の `tela_get_audio_latent` は空を返す。

[音声の比較記録](evidence/phase-3b.3-8c-back/audio-text.json)では、短尺4条件の旧 `latent-7.safetensors` の packed 末尾にある音声部分を新しい未補正 Result と比較した。旧 `audio.safetensors` と比較したのは補正後の値と実際の Decoder 入力。さらに圧縮前 PCM と AAC 復号後の f32le を比較した。全尺の旧記録は補正後のハッシュである。新しい未補正値を直接記録し、倍率補正後の一致と、逆変換で元のビット列に戻ることを確認した。旧全尺の未補正値は直接採取していない。

## Qwen の配置と検査

`carve_weights` を削除。両方の loader が `Placer`、`walk_host_layers`、`walk_dense_layer` を使う。`LmPlan` が投影群ごとの形式、shape とコピー範囲を決める。INT8 ConvRot と FP32 scale、Norm、bias の view を配置し、mmap の必要範囲を `PinnedUploader` で転送する。融合する群の中で形式が混ざった場合は拒否する。[実装テスト](evidence/phase-3b.3-8c-back/logs/text.log)は BF16、INT8、投影群ごとの混在を FP64 と比較し、相対 L2 はいずれも 0.000116 未満だった。

`MappedEmbeds` を [共通 metadata](../../../native/src/models/qwen3vl/embedding.cpp) と EmbedReader へ統合。固定表は BF16 の 151936×5120。必要な token 行を取り出し、演算入力で FP32 に広げる。表全体の FP32 コピーは持たない。画像付きでは2 slot の Ring から Vision を実行し、Merger と DeepStack 3組の特徴だけを残して重み・scratch を解放する。次に LM を配置し、結果を読み戻す。文章単独の呼出し元による解放位置も維持した。prefix KV、Graph と saliency capture の範囲は変更していない。

- C6 前後の [LM 読戻し](evidence/phase-3b.3-8c-back/logs/qwen-after.log)で、50層の codes、scale、Norm の900件、24,394,777,600 B を checkpoint と全バイト比較した。
- [切替前](evidence/phase-3b.3-8c-back/logs/qwen-before.sha256)と[切替後](evidence/phase-3b.3-8c-back/logs/qwen-after.sha256)で91個の FP32 ファイルと toy のファイルが一致した。[Phase 6](phase-3b.3-6-report.md) の既存47件には画像入力、位置補間、Vision 27層、Merger、DeepStack、LM 初期状態と6層が含まれる。今回の前後比較は LM の残り44層にも拡大した。独立 [FP64 Oracle](evidence/phase-3b.3-6/oracle.json) の数値は当時の結果であり、外部互換の新しい閾値は設けていない。
- マグは180行、特徴60行とタグ62行。FP32 `[180,5120]` の SHA-256 は `f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c`。toy boat の FP32 `[91,5120]` は `8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770`。ともに既存 Native payload と一致した。

## 短尺と全尺

sweet の Tesla V100 PCIe 32 GiB、CUDA 12.9、GCC 14。固定モデル、prompt、参照画像は [入力照合](evidence/phase-3b.3-8c-back/logs/inputs.log) と [8A の基準](evidence/phase-3b.3-8a/baseline.json) に従った。24 fps、CFG 1、明示 sigma 列、8 steps、shift 12/3、Dense、Graph off、LoRA なし。seed はマグ 703033、toy boat 702026。

320×192、22 frames の [4条件](evidence/phase-3b.3-8c-back/short.json)を [C4](evidence/phase-3b.3-8c-back/logs/c4-suite.log)、[C5](evidence/phase-3b.3-8c-back/logs/c5-suite.log)、[C6](evidence/phase-3b.3-8c-back/logs/short-suite.log) で照合。毎回126件がバイト一致した。Refiner 出力、置換後の参照、全 step の prediction、latent、該当する履歴を比較。Embedding、Block 0・24・49、head の内部状態は既存の17行ずつのサンプル診断で、全行の隠れ状態の一致までを主張しない。

| 条件 | 短尺の診断数 | 短尺 MP4 SHA-256 |
| --- | ---: | --- |
| Ref2VA LCM | 26 | `e60092db71d5b92160b7b56f49738c7cbf7fc859480284dc9fd4f0467f50504f` |
| Ref2VA res_multistep | 42 | `bd8ef05e1b95c0dde38a9e32f60699a09801a9c51bf70bace32189c97658fc56` |
| T2VA LCM | 25 | `f97b7f3ced4a50563c93bc1fd0b4fa6373a9c4b81597c3f9533be41556c53d9e` |
| T2VA res_multistep | 33 | `f619ee02c57042cd51607e07c4c54de5b7712c6f2f2eb7452176607243d5250f` |

[Modulation の直接比較](evidence/phase-3b.3-8c-back/logs/modulation.log) は4件の Request を読み、旧 `assign_modulation(request, sigmas[i])` と共有 `modulation_at(request, evals[i])` を各8段で照合した。時刻、range、行ごとの割当、両 head の index、行指定の有無が一致。マグは全734行、toy は全585行。[埋込行の検査](evidence/phase-3b.3-8c-back/logs/rows.log) でもマグの token ID に対応する全120行の BF16 を checkpoint、mmap、ファイル読込みで確認し、RoPE と行対応を C6 前後の実行と照合した。

640×1152、141 frames の通常 CLI は5本。全705フレームの RGB24、各本 376,832 個の有限な復号 PCM 値、時刻、MP4 が保存済み基準と一致した。[観測版の3本](evidence/phase-3b.3-8c-back/logs/series.log)も同じ MP4 で、[7条件の境界](evidence/phase-3b.3-8c-back/boundary.json)は前半の記録と一致した。これには補正後の Decoder 入力、圧縮前の RGB と PCM、タグ、転送量も含む。

| 条件・通常 CLI 回数 | MP4 SHA-256 |
| --- | --- |
| [Ref2VA LCM 2回](evidence/phase-3b.3-8c-back/lcm-full-decoded.json) | `bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af` |
| [Ref2VA res_multistep 2回](evidence/phase-3b.3-8c-back/res-decoded.json) | `3a55915ddf684cb4fa51c72f798f55fc0e7b605700442c4e0f2bc25c07c9f744` |
| [T2VA LCM 1回](evidence/phase-3b.3-8c-back/toy-decoded.json) | `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92` |

各条件の5フレームと等倍 crop を目視した。赤いマグの縁と湯気、青いボートの向きの変化を確認した。ボートは端のフレームで一部が画面外に出る。同じフレームの基準画像でも確認できる。全尺の連続再生による目視、本人の最終聴感評価は未実施。媒体はリポジトリに含めない。

## 性能と容量

**改訂した速度基準に合格。** 通常 CLI の [process wall](evidence/phase-3b.3-8c-back/performance.json) を秒で示す。2回の条件は算術平均、差は丸め前の値から求めた。直接の増加は最大 0.347 秒、8B からの累積は最大 1.526 秒（0.340%）。この反復数で小幅な高速化を断定しない。

| 条件 | 8B | 前半 | 後半の各回 | 後半平均 | 前半比 | 8B 比 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Ref2VA LCM | 451.646 | 453.035 | 452.779 / 453.196 | 452.987 | −0.047 | +1.341 |
| Ref2VA res_multistep | 451.960 | 453.338 | 453.314 / 453.352 | 453.333 | −0.005 | +1.373 |
| T2VA LCM | 448.973 | 450.152 | 450.499 | 450.499 | +0.347 | +1.526 |

通常 CLI の stage 平均を秒で示す。upload は load の内数。前半と比べ prompt は 0.219〜0.270 秒短く、denoise は 0.286〜0.659 秒長い。denoise で最大約 0.16%。回数、転送、配置、同期点を照合し、追加の評価、重み再読込み、block 内の確保や同期は見つからなかった。変動の原因を特定したとはいえない。

| 条件 | prompt | DiT load | upload | denoise | 映像復号 | 音声復号 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8c-back/logs/lcm-full-profile.log) | 2.634 | 2.293 | 1.695 | 413.338 | 31.648 | 0.743 |
| [Ref res](evidence/phase-3b.3-8c-back/logs/res-profile.log) | 2.626 | 2.420 | 1.680 | 413.692 | 31.607 | 0.740 |
| [toy LCM](evidence/phase-3b.3-8c-back/logs/toy-profile.log) | 2.432 | 2.376 | 1.688 | 411.121 | 31.627 | 0.714 |

`profile_mem.py` の各条件の最大値を MiB で示す。全5本で swap、終了後の VRAM 増加、孤児 process は0。プロセス VRAM は前半と同じ。V100 32 GiB、既定 1 GiB の余白で収まった。

| 条件 | プロセス VRAM | デバイス全体 | ホスト RSS | 書込み cold / warm |
| --- | ---: | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8c-back/lcm-full-memory.json) | 27,494 | 28,425.8 | 19,921.92 | 2.85 / 2.85 |
| [Ref res](evidence/phase-3b.3-8c-back/res-memory.json) | 27,494 | 28,425.8 | 19,843.99 | 2.88 / 2.88 |
| [toy LCM](evidence/phase-3b.3-8c-back/toy-memory.json) | 27,454 | 28,385.8 | 19,891.01 | 7.97 / 未実施 |

書込みはプロセス群のサンプリング値。warm は両方 10 MiB 以下。別の wait4 記録でもそれぞれ 2,990,080 B、3,022,848 B。cgroup 値は取得できず、toy は反復1回で warm 判定を行わない。

### 観測版の内訳

下表は別のリンクで各条件を1回観測した値。各 step の wall、埋込、block、head、sampler の時間と各境界の累積バイトは [performance.json](evidence/phase-3b.3-8c-back/performance.json) の `observed` に収録した。

| 条件 | Refiner ms | step wall 秒の範囲 | Arena B | Scratch B | DiT H2D B |
| --- | ---: | --- | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8c-back/logs/observed-lcm-full.log) | 13.39 | 51.462〜51.803 | 728,952,588 | 7,564,058,112 | 20,305,949,964 |
| [Ref res](evidence/phase-3b.3-8c-back/logs/observed-res.log) | 13.37 | 51.483〜51.783 | 728,952,588 | 7,564,058,112 | 20,224,243,724 |
| [toy LCM](evidence/phase-3b.3-8c-back/logs/observed-toy.log) | 11.78 | 51.279〜51.416 | 723,707,400 | 7,527,642,880 | 20,304,095,828 |

- 3条件とも Heap 20,208,156,672 B、50層常駐、Ring 0 B、重み転送 20,206,999,648 B、DiT D2H 11,672,848 B。Ref の H2D 差は 81,706,240 B で LCM の途中 noise 7組に等しい。
- マグの Vision 開始から完了まで約151 ms。LM 転送開始から LM 実行開始までは約 2.09〜2.11 秒、読戻し点まではさらに約 0.39 秒。デバイス使用量は Vision 完了で 1,980 MiB、切替時 974 MiB、LM 24,840 MiB、文章返却時と DiT 開始時は 968 MiB。toy の観測点は文章処理一括であり、Vision は使わない。
- 各境界で見た pin の最大はマグ 427,843,584 B、toy 67,125,248 B。conditioning 完了、DiT 前後、返却時はいずれも0。測定点間の瞬間最大値は含まない。

## 通知、中断と再利用

[保存 Request のテスト](../../../native/tests/volta/ref2va_request.cpp) は sampler 更新前の FP32 device pointer を callback の間だけ使い、同一 CUDA stream で映像 X0 を取得する。各8回の値を保存した prediction と全要素で比較し、最終 Result と packed latent の映像・未補正音声も照合した。[LCM](evidence/phase-3b.3-8c-back/logs/lcm-x0.log) と [res_multistep](evidence/phase-3b.3-8c-back/logs/request.log) で一致。後者は中断、非対応 Graph の拒否、再試行まで行い、空き VRAM は前後 33,057,669,120 B、pin は両方0だった。[保存済み入力の再読込み](evidence/phase-3b.3-8c-back/logs/saved-suite.log)で映像が直接生成と一致した。

[C API](../../../native/tests/volta/ref2va_api.cpp) は step 0〜7、各 block 1〜50、計400回の block 通知、X0 8回、stage 6回と順番を検査する。

- [samplers](evidence/phase-3b.3-8c-back/logs/samplers.log) で LCM → res_multistep → LCM が同じ結果に戻った。最終 X0 内の cancel は復号・完了通知前に停止し、部分出力を公開しない。`free_vram` 後の再試行は miss。履歴更新後の通算53ブロック目の cancel では、前回成功済みの入力で hit を確認した。
- [lifecycle](evidence/phase-3b.3-8c-back/logs/lifecycle.log) で T2VA → Ref2VA → T2VA、画像の内容とサイズ、prompt、checkpoint・tokenizer の再設定を確認。予算不足を拒否し、変更画像を用いた DiT 中断、再設定失敗では前回成功済みの cache が残った。失敗した候補は公開されず、成功した再試行で更新された。
- Qwen では Vision block、Vision 終了後、LM 転送、LM 実行で個別に中断した。各回の使用量は 1,014,890,496 B に戻り、再試行の文章 SHA-256 は同じ。非対応の capture を拒否した。

[6か所の中断](evidence/phase-3b.3-8c-back/logs/cancel-suite.log)は Vision、LM 転送、LM 実行、Video Encoder、映像 Decoder、音声 Decoder の各段階で実行した。[DiT 転送失敗](evidence/phase-3b.3-8c-back/logs/transfer.log)では39回の H2D 成功後に40回目を失敗させた。いずれも拒否後の再実行で miss、次に hit を確認した。失敗注入は観測用バイナリに限定した。

[2段の安全試験](evidence/phase-3b.3-8c-back/logs/final-trajectory.log)では50常駐の eager、対応済み Graph、chunk 行数を半減した再計画、47・49常駐、Ring 1 / 2 slots、Refiner 退避が同じ映像・音声 latent を返した。Ring は 385,617,408 / 771,234,816 B。予算不足、pin 不足、転送中断を検査し、明示 pin 要求の失敗が pageable へ切り替わらないことを確認した。空き VRAM は前後 33,036,697,600 B、pin は両方0。参照付き・res の未対応 Graph は従来どおり拒否した。

## ビルド、ABI と検査範囲

- sweet は SM70 単独 Release。前半と同じ警告設定、ccache、最大4並列で対象をビルドした。途中で更新時刻が古いファイルの同期により増分リンクが失敗した。変更ファイルを再コンパイルし、[最終 clean build](evidence/phase-3b.3-8c-back/logs/clean-suite.log)と直前の CLI、共有ライブラリ、エンジン、観測用リンクが同じハッシュであることを確認した。
- [CPU 13件](evidence/phase-3b.3-8c-back/logs/cpu.log)は sampler Oracle、保存・cache、配置を含む。[GPU L0 10件](evidence/phase-3b.3-8c-back/logs/l0.log)、[Encoder L1](evidence/phase-3b.3-8c-back/logs/shapes.log)、[Video Encoder](evidence/phase-3b.3-8c-back/logs/vae.log)、[Pipeline](evidence/phase-3b.3-8c-back/logs/pipeline.log) が通った。CTest は skip なし。
- [SM70 strict-hot](evidence/phase-3b.3-8c-back/logs/spills.log) は223件で hot 0、既知の cold 2。`style_scan.py . --include-tests --strict` は差分指定なしで規則違反0。表示される[重複候補](evidence/phase-3b.3-8c-back/logs/style.log)は残っている。[perf_lint](evidence/phase-3b.3-8c-back/logs/perf.log) は strict 違反0。`git diff --check` とリンク・JSON も確認した。
- memcheck は [Video Encoder lifecycle](evidence/phase-3b.3-8c-back/logs/vae-memcheck.log)、[VAE 中断と再試行](evidence/phase-3b.3-8c-back/logs/cancel-memcheck.log)の先頭256 launch、[保存 res の lifecycle](evidence/phase-3b.3-8c-back/logs/leak.log)の `step_linear_kernel` を対象に、エラー0、リーク0 B。全 Pipeline の全 kernel を網羅する検査は未実施。
- [Vision の検査](evidence/phase-3b.3-8c-back/logs/extra-san.log)で memcheck、initcheck、synccheck のエラー0、racecheck の hazard 0。小型 LM の [memcheck](evidence/phase-3b.3-8c-back/logs/lm-memcheck.log) もエラー0、リーク0 B。
- DiT は通常、Refiner 退避、20種の不正入力を拒否した直後の再試行で [GPU から読んだ配置表](evidence/phase-3b.3-8c-back/logs/views.log) が [前半の全740件](evidence/phase-3b.3-8c-front/views.tsv) とバイト一致した。Condition は BF16、Refiner は INT8。拒否後の VRAM と pin を確認した。
- C ABI v5、動的 export 21件、構造体サイズ、RUNPATH、公開ヘッダ、assets、presets、ライセンスと notices を確認。[インストール版の共有ライブラリ](evidence/phase-3b.3-8c-back/logs/after.log)を使った C API が通常 CLI と同じ短尺 LCM を返した。

### Modern

[SM86 単独の設定](evidence/phase-3b.3-8c-back/logs/modern-config.log)は mandarin、CUDA 12.9、GCC 14.3、`TELA_WARNINGS_AS_ERRORS=ON`。前半で未達だった [Release](evidence/phase-3b.3-8c-back/logs/modern-release.log) も [Debug](evidence/phase-3b.3-8c-back/logs/modern-debug.log) と同様に通常 CLI、エンジン、共有ライブラリまでビルド・リンクした。両方とも `ldd -r` で未解決 symbol なし。既存21件と Qwen 関連4件が [Debug 25/25](evidence/phase-3b.3-8c-back/logs/modern-debug-25.log)、[Release 25/25](evidence/phase-3b.3-8c-back/logs/modern-25.log) で通った。全テスト target の一括ビルド、Modern GPU の動作と Windows 実機は未検証。

GCC の `build_h3_modes` の問題は、[起点](evidence/phase-3b.3-8c-back/logs/sampler-start.log.errors) と [C5 の移行後](evidence/phase-3b.3-8c-back/logs/sampler-c5.log.errors) で同じ2件を再現した。最適化時にベクタの再確保へインライン展開された書込みを `-Werror=stringop-overflow` が報告した。候補は既定、QKV、branch、linear streaming と head group 最大2通りの計6個まで。独立した `44f27c5` で `reserve(6)` を加えて再確保を避けた。順序、選択条件、警告設定を維持し、[同じ Release コンパイル規則](evidence/phase-3b.3-8c-back/logs/sampler-reproduce.log) で通過した。

## 引き継ぎと切り戻し

- 前半から引き継ぐ数値上の課題は Refiner strict、Block 49 の raw / row / LSE、Video VAE Encoder の対 ComfyUI 相対 L2（0.00264715、上限 0.002）の未達。Qwen Vision / LM の外部互換性の合否基準は未設定。Official golden は未取得。今回の Native 同一性の結果でこれらを合格へ変更しない。
- 設計時に単純さ、保守性、拡張性を並行監査し、実装後に Unslop で共有関数の呼出し元、所有者、診断の分離を再点検した。保存ファイルの長さ検査を `7aa34d1` で補い、Modulation と埋込行の直接比較を追加した。
- 数値差が見つかった場合は、まず該当する境界の直前の revision で同じ入力を再生する。取り消す範囲は依存する変更を含めて新しい順に戻す。C6 は配置と埋込管理を一組、C5 は旧制御の撤去を先に戻してから Result と Codecs の音声契約を一組で扱う。GCC 対処は独立している。今回、原因不明の数値差はなかった。
- [8D の範囲](refactor-migration-plan.md) は CMake の SM70 早期 return と重複 target の解消、ISA ごとのソース選択、install・配布と最終回帰。今回は実行ファイルに必要なソースの追加に留めた。Spark-H3、W4A16、LoRA、複数参照、新規 sampler、未対応 Graph の有効化は含めていない。8D の承認と Ref2VA 全体の完了判断は別途必要。
