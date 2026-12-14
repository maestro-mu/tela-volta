# Phase 3B.3-8D　ビルドの統合と最終回帰

2026年12月14日 JST　`maestro-mu/tela-volta` / `feature/volta-ref2va`　**依頼者が 8D と v0.1.0 の正式リリースを承認**

SM70 と Modern のライブラリ、Engine、CLI、テスト登録、配布を一つの CMake 構成に統合した。H3Pipeline の修正を両方のビルド定義に反映する手間がなくなった。ビルド先は引き続き構成ごとに分ける。SM70 には引き続き FP32 状態、A16 演算、固定の Attention 実装と VAE の精度別処理が必要である。今回変更した C++ はビルド済み backend の宣言だけ。数値処理、モデル制御、入力、許容誤差を変更していない。

- [開始](https://github.com/maestro-mu/tela-volta/commit/84680f06f3e5b5ea6efcc2d6008bb9b4473067fd) は `84680f06f3e5b5ea6efcc2d6008bb9b4473067fd`。C4〜C6 の承認を `cffb73a` で記録した。直接の比較基準は [8C 後半](phase-3b.3-8c-back-report.md) の製品 `69346adb7ee32b67b9f0e6d394817492e0b094e3`。
- [製品終端](https://github.com/maestro-mu/tela-volta/commit/855a8e992c907f2329560e6a34036cf938c6c580) は `855a8e992c907f2329560e6a34036cf938c6c580`。[製品ハッシュ](evidence/phase-3b.3-8d/production.sha256)は両ホストのソースと照合。ビルド検査と手順の終端は `b61b933312dca8fd79fd44811df936116cd39404`。最終回帰の証拠と本報告・[全体総括](completion-report.md)を含む[承認対象](https://github.com/maestro-mu/tela-volta/commit/8a6b4a87026af7604c0939021d6ee3783700ad1e)は `8a6b4a8`。製品終端以降の native 差分はない。
- [再現手順](evidence/phase-3b.3-8d/README.md)に、既存 fixture の参照先、手元で実行できる記録検査、実機でのコマンドを記載した。過去の比較媒体は上書きせず、媒体・テンソル・モデルは提出物に含めない。

## D1〜D6 の変更と切り戻し

| 単位 | 変更内容と確認 |
| --- | --- |
| D1 `8c3971a` | [CMake File API での調査](evidence/phase-3b.3-8d/dependencies.md)。CLI と共有ライブラリから到達するソース、静的 Engine、H3、Qwen、診断とテストの推移依存を記録 |
| D2 `b088147` | 6個の Volta 専用ライブラリを標準の所有者へ移し、構成ごとに必要なソースを選択。両構成の製品パスと test 実行ファイル名が同じ。SM70 で両製品と診断3本をリンクし契約試験に合格 |
| D3 `a0ad6eb` | Engine の object、依存と CLI を共有。SM70 で契約試験、C API 試験のリンク、21 exports と未解決 symbol の有無を確認 |
| D4・D5 `e97c683` | テスト登録と install を共有。最初のリンクで `volta_video_plan` が音声 checkpoint も検査すると分かり、Audio VAE 依存を明示した。全対象を再リンクして [CPU 13件](evidence/phase-3b.3-8d/logs/d45b-cpu.log)、GPU 11件の登録、[導入済み CLI 短尺](evidence/phase-3b.3-8d/logs/d45-smoke.log)を確認 |
| D6 `855a8e9` | 専用早期 return と VoltaPipeline.cmake を撤去。アーキテクチャ別名の展開を拒否判定と backend 情報で共用。依存検査を強化し、別ディレクトリで製品を再ビルド |

切り戻し時は該当変更以降を D6 → D4・D5 → D3 → D2 の順に戻す。D2 のマクロと capability は一組で扱い、旧キャッシュに別構成を混ぜずに再構成する。D1 の記録は比較に利用できる。

### ターゲットの責務

| 旧 SM70 | 現在の共有ターゲット | 選択の境界 |
| --- | --- | --- |
| tela_core、tela_volta | tela_core、tela_kernels、tela_gpu、tela_vram、tela_common | OS・RAII、演算、実機と precision、予算、checkpoint を分離。SM70 は限定した kernel リストと [VoltaDense.cmake](../../../native/cmake/VoltaDense.cmake) の固定 Attention を使う |
| tela_volta_nn | tela_nn | bounds と norm_layer は共有。SM70 は f32 の Linear、Norm、MLP、Modern は標準 NN と LoRA |
| tela_volta_dit | tela_common、tela_h3_dit | sampler と graph の基盤、配置と入出力を共有。SM70 の dense、dit_fp32、dit_render_fp32、trajectory は型別の処理と検査を担当 |
| tela_volta_text | tela_qwen3vl、tela_common、tela_h3_pipeline | Vision・LM の精度別実装を選択。tokenizer は common、H3 の prompt_format は Pipeline が所有 |
| tela_volta_codecs | tela_kernels、tela_common、tela_h3_video_vae、tela_h3_audio_vae | Conv と tile を分離。SM70 は静止画 Encoder、半精度映像 Decoder、共有の FP32 音声 |
| tela_volta_pipeline | tela_plan、tela_engine_util、tela_h3_pipeline | SM70 の plan は options だけ。Request、pack、conditioning、Pipeline は共通。codec と機能検査は対応分だけリンク |
| 独立した Engine と CLI | tela_engine_core_obj、tela_engine_core、tela_engine_deps、tela_engine、tela、tela-cli | engine.cpp を一度コンパイルし、C API は静的・共有の定義を分ける。tela_engine_core は registry を含まない試験用の静的構成 |

[SM70 の移行前](evidence/phase-3b.3-8d/before-70.json)は10 target・106単位・103パス、[移行後](evidence/phase-3b.3-8d/after-70.json)は17 target・105単位・103パス。小さな標準ライブラリに分かれ、engine.cpp の二重コンパイルが消えた。[SM86 の移行前](evidence/phase-3b.3-8d/before-86.json)と[移行後](evidence/phase-3b.3-8d/after-86.json)は21 target・187単位・185パス。製品のソース集合は両方とも不変で、共通87パス。8A、8B からの増減は D1 の表を参照。関数単位の実行範囲はソース数から判断できない。

[標準 CMake](../../../native/CMakeLists.txt) の `TELA_SM70` は ISA 選択用の変数。段階別の `TELA_VOLTA_FOUNDATION`、`TELA_VOLTA_DIT`、`TELA_VOLTA_PIPELINE` を廃止し、全段が揃う SM70 は `tela_gpu` の PUBLIC `TELA_VOLTA_DENSE` を消費側まで伝える。内部ヘッダー、静止画制限、契約試験の条件を揃えた。部分構成を検査する `gpu::Build` は従来どおり。[compiled_backends](../../../native/src/gpu/capability.cpp) がビルド内容を返し、実機の Facts、[pick](../../../native/src/gpu/profile.cpp) の precision、H3 の要求検査がそれぞれ実行可否を決める。

`TELA_H3_ONLY` は SM70 の registry.cpp だけに適用。SeedVR2、RelayVSR、量子化 export、RefMod 構築、Codec gazer を SM70 に公開しない。Modern の family と codec の探索は保持した。`TELA_HAVE_SM120_ARCH` は 120 系オブジェクトを組み込む場合の tela_kernels 内だけ。[Volta.cmake](../../../native/cmake/Volta.cmake) には診断 CLI 3本と追加テストが残る。共通の `tela_test_support` と `tela_add_test` で警告、include、引数、ラベルと GPU の RESOURCE_LOCK を扱う。モデル等が必要な6本は明示実行。CI と scripts に旧ライブラリ名の利用はなく、従来の手動 dispatch と `volta` ラベルを維持した。

## ビルドと配布

[SM70 の記録](evidence/phase-3b.3-8d/build-70.json)と[SM86 の記録](evidence/phase-3b.3-8d/build-86.json)にはコンパイラ、コンパイル規則、製品ハッシュ、新旧で一致した全 CTest 名・ラベルを収録した。Linux、CUDA 12.9、CMake 4.2.3、ccache を使用。Release は新規ディレクトリで開始。両構成でテスト無効の Release もリンクし、有効時の CLI、静的 Engine、共有ライブラリとバイト一致した。

| 構成 | 構成・コンパイル・リンク | install と実行 |
| --- | --- | --- |
| sweet SM70 Release | [Unix Makefiles、最大4並列](evidence/phase-3b.3-8d/logs/build.log)。通常製品と全テスト・診断をリンク | [CPU 13/13](evidence/phase-3b.3-8d/logs/cpu.log)、[L0 10/10](evidence/phase-3b.3-8d/logs/l0.log)、[Encoder L1 1/1](evidence/phase-3b.3-8d/logs/shapes.log)、V100 と配布物を確認 |
| sweet SM70 Debug | [製品と engine_core をリンク](evidence/phase-3b.3-8d/logs/debug-build.log)、テスト無効 | install、CPU・GPU 実行は未実施 |
| mandarin SM86 Release | [Ninja、2並列](evidence/phase-3b.3-8d/logs/modern-build.log)。CLI、Engine、共有、W4A4、validate と NVML の bench をリンク | install と [CPU 25/25](evidence/phase-3b.3-8d/logs/modern-25.log)。GPU 未実施 |
| mandarin SM86 Debug | [同じ製品とツールをリンク](evidence/phase-3b.3-8d/logs/modern-debug-build.log) | [CPU 25/25](evidence/phase-3b.3-8d/logs/modern-debug-25.log)。install、GPU 未実施 |
| SM75、89、120 | [構成とコンパイル規則](evidence/phase-3b.3-8d/logs/arch.log)を照合。120 は専用4本を追加 | ビルドと実機は未実施。SM75 には Modern のモデル実行許可がない |

CPU と GPU の上記件数に skip はない。SM86 は外部 checkout を指定せず GCC 14.3、警告エラー化を有効にした。`44f27c5` の [build_h3_modes](../../../native/src/models/h3/dit_sampler.cpp) の `reserve(6)` を保持し、Release の `-O3 -Werror` で警告抑制を追加していない。旧配布物を作る際、Ninja で `tela` が出力実行ファイルを指し共有ライブラリが不足した。`libtela.so` を明示して再ビルド・install し、[手順](../../SM70.md#build)にも反映した。

**不正構成**　[固定 revision と13件の拒否](evidence/phase-3b.3-8d/logs/invalid-config.log)を確認。未指定、片側指定、両方の revision 違い、サブディレクトリ指定、tracked 変更、未追跡ヘッダー、混在指定を含む。旧版の `git diff` は[未追跡ファイルを受け入れた](evidence/phase-3b.3-8d/logs/untracked-before.log)。新規則は configure 時に Git ルート、HEAD と status を確認する。Git が無視するファイルや configure 後の変更を継続監視する仕組みはない。依存の自動取得はない。CUDA 13 は実物がないため、12.9 のコンパイラ検出後に 13.0 を模擬して拒否分岐を検査した。

**ABI と install**　[SM70](evidence/phase-3b.3-8d/logs/install-audit.log) は新旧19ファイル。[SM86](evidence/phase-3b.3-8d/logs/modern-audit.log) は16から18ファイルで、LICENSE と THIRD_PARTY_NOTICES.txt を追加した。SM70 の 1Cat / CUTLASS のライセンス、Modern の libtela_w4a4.so を保持。両方で公開ヘッダー、assets、presets、CLI help、NEEDED と RUNPATH、C ABI v5 と21 exports を照合した。C11 から確認した picture、video、audio_ref、inputs、outputs、output_spec、progress_event は順に 32、64、24、160、128、32、200 B。Linux の共有ライブラリは version script と `--no-undefined` を使用。配布後は CLI が `$ORIGIN/../lib:$ORIGIN`、ライブラリが `$ORIGIN`。新旧の配布物と新製品の Release・Debug は `ldd -r` で未解決なし。Windows manifest の指定は残し、実機は未確認。

[導入済み CLI と C API](evidence/phase-3b.3-8d/logs/installed-suite.log) を別の作業場所で起動した。ビルド先、ソースの assets と presets を退避し、クライアントの libtela.so が install/lib から解決されることを確認。両方とも短尺 Ref2VA LCM の基準 MP4 と一致した。

## 数値と映像・音声

[入力ハッシュ13件](evidence/phase-3b.3-8d/logs/inputs.log)を実行前に照合した。sweet の Tesla V100 PCIe 32 GiB、Eros INT8、Qwen3-VL INT8、24 fps、明示した8段の sigma 列、CFG 1、shift 12/3、Dense、Graph off、LoRA なし。赤いマグの静止画は seed 703033、青いボートの文章は seed 702026。短尺と全尺のマグは encode cache off、全尺のボートは従来の既定値。

320×192、22フレームの [短尺4条件](evidence/phase-3b.3-8d/short.json)を保存基準と比較し、さらに [8C 後半の実測との直接比較](evidence/phase-3b.3-8d/short-direct.json)で126ファイル、MP4、復号後の音声が一致した。FP32 TextStates、参照 latent、packed Request、Refiner、埋込、Block、head、全段の prediction と latent、該当する history と noise、最終映像・音声 latent を比較した。埋込、Block 0・24・49 と head の内部診断は各17行のサンプル。全隠れ状態を保存した検査ではない。

| [短尺試験](evidence/phase-3b.3-8d/logs/short-suite.log) | 診断数 | MP4 SHA-256 |
| --- | ---: | --- |
| Ref2VA LCM | 26 | `e60092db71d5b92160b7b56f49738c7cbf7fc859480284dc9fd4f0467f50504f` |
| Ref2VA res_multistep | 42 | `bd8ef05e1b95c0dde38a9e32f60699a09801a9c51bf70bace32189c97658fc56` |
| T2VA LCM | 25 | `f97b7f3ced4a50563c93bc1fd0b4fa6373a9c4b81597c3f9533be41556c53d9e` |
| T2VA res_multistep | 33 | `f619ee02c57042cd51607e07c4c54de5b7712c6f2f2eb7452176607243d5250f` |

全尺は 640×1152、141フレーム。通常 CLI の5本で全705フレームの RGB24、各本 376,832 個の有限な復号 PCM 値、時刻と MP4 を照合した。過去の基準を保持し、T2VA res_multistep は従来どおり短尺だけを比較した。

| 全尺 | 回数 | MP4 SHA-256 |
| --- | ---: | --- |
| [Ref2VA LCM](evidence/phase-3b.3-8d/lcm-full-decoded.json) | 2 | `bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af` |
| [Ref2VA res_multistep](evidence/phase-3b.3-8d/res-decoded.json) | 2 | `3a55915ddf684cb4fa51c72f798f55fc0e7b605700442c4e0f2bc25c07c9f744` |
| [T2VA LCM](evidence/phase-3b.3-8d/toy-decoded.json) | 1 | `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92` |

全尺3条件のフレーム 0、35、70、105、140 の並びと中央フレームの等倍 crop を目視した。赤いマグの縁と立ち上る湯気、青い船体の回転を確認。冒頭・末尾で船の一部が画面外になる点も基準と同じ。全尺の連続再生による目視、依頼者の最終聴感評価は未実施。

## 通常 CLI の性能と資源

[集計](evidence/phase-3b.3-8d/performance.json)は `profile_mem.py` から測ったプロセスの経過秒数。2回の条件は算術平均、差分は丸め前の値から計算した。観測用の再リンク、失敗注入、メモリ検査や復号比較の時間を含めていない。

| 条件 | 8B | 8C 後半 | 8D 各回 | 8D 平均 | 直接差 | 8B 比 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Ref2VA LCM | 451.646 | 452.987 | 452.369 / 453.647 | 453.008 | +0.021 | +1.362 |
| Ref2VA res_multistep | 451.960 | 453.333 | 453.050 / 453.564 | 453.307 | −0.026 | +1.347 |
| T2VA LCM | 448.973 | 450.499 | 449.833 | 449.833 | −0.666 | +0.861 |

**速度は承認済みの許容内。** 約450秒に対し直接の増加は最大0.021秒、8B からの累積は最大1.362秒（0.302%）。いずれも約2秒の範囲内。試行数が少ないため、小差を高速化とは判定しない。

| 工程平均、秒 | prompt | DiT load | うち upload | denoise | 映像復号 | 音声復号 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8d/logs/lcm-full-profile.log) | 2.625 | 2.400 | 1.704 | 413.205 | 31.614 | 0.733 |
| [Ref res](evidence/phase-3b.3-8d/logs/res-profile.log) | 2.628 | 2.457 | 1.703 | 413.728 | 31.629 | 0.724 |
| [toy LCM](evidence/phase-3b.3-8d/logs/toy-profile.log) | 2.421 | 2.182 | 1.681 | 410.600 | 31.656 | 0.760 |

最長工程の denoise は 8C 後半比で順に −0.133、+0.035、−0.521 秒。Ref LCM の DiT load は平均 +0.107 秒で、今回は2.274秒と2.526秒だった。ロード回数・payload・転送量は別途確認した。反復間の差の原因は特定していない。

| 通常 CLI 最大値、MiB | プロセス VRAM | デバイス全体 | ホスト RSS | 書込み cold / warm |
| --- | ---: | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8d/lcm-full-memory.json) | 27,494 | 28,425.8 | 19,921.80 | 2.85 / 2.85 |
| [Ref res](evidence/phase-3b.3-8d/res-memory.json) | 27,494 | 28,425.8 | 19,844.82 | 2.88 / 2.88 |
| [toy LCM](evidence/phase-3b.3-8d/toy-memory.json) | 27,454 | 28,385.8 | 19,892.79 | 4.72 / 未実施 |

プロセス VRAM は3条件とも 8C 後半と同じ。32 GiB の V100 で既定の 1 GiB の余裕を維持した。全5本で swap、終了時の VRAM 増加、孤児プロセスはいずれも0。表のピークと書込みはサンプリング値。Ref の2回目の wait4 書込みも 2,990,080 B と 3,022,848 B で 10 MiB 以内。toy は1回なので warm 判定から除外した。

### 観測用バイナリの結果

通常 CLI の測定後、同じ製品オブジェクトに観測器を追加して全尺3条件を各1回生成した。[全尺の記録](evidence/phase-3b.3-8d/logs/full-suite.log)でも MP4 が一致。[短尺と全尺の7条件](evidence/phase-3b.3-8d/boundary.json)で、8C 後半とチェックポイントごとの値、転送量、pin の記録が一致した。DiT と復号の間では未補正の `model::Result::audio` と、`unscale_audio_latent` が倍率4を一度戻した Decoder 入力を別々に照合した。圧縮前の RGB24 と PCM も一致した。

| 全尺、バイト | Arena | Scratch | DiT H2D | DiT D2H |
| --- | ---: | ---: | ---: | ---: |
| [Ref LCM](evidence/phase-3b.3-8d/logs/observed-lcm-full.log) | 728,952,588 | 7,564,058,112 | 20,305,949,964 | 11,672,848 |
| [Ref res](evidence/phase-3b.3-8d/logs/observed-res.log) | 728,952,588 | 7,564,058,112 | 20,224,243,724 | 11,672,848 |
| [toy LCM](evidence/phase-3b.3-8d/logs/observed-toy.log) | 723,707,400 | 7,527,642,880 | 20,304,095,828 | 11,672,848 |

全条件 NFE 8。全尺は50ブロック常駐、Heap 20,208,156,672 B、重み payload 20,206,999,648 B、Ring 0 B。マグの H2D 差は LCM の途中 noise 7組 × 11,672,320 B。res は途中 noise なしで直前の予測1組を保持する。観測点での pin 最大はマグ 427,843,584 B、ボート 67,125,248 B。conditioning 完了時、DiT の前後と返却時はいずれも0。区間内の瞬間最大値は測っていない。評価・配置と転送量の一致、モデル・kernel ソース未変更から、追加の再読込み、同期、転送は見つからなかった。全 CUDA API のトレースを行ったわけではない。

[Modulation](evidence/phase-3b.3-8d/logs/modulation.log) は4件の保存 Request の全8評価で割当と行を照合した。マグ734行、ボート585行。[マグの埋込行](evidence/phase-3b.3-8d/logs/rows.log) は BF16 の読取り2方式と RoPE、行対応を確認し、どちらの記録も 8C 後半と一致した。

## 中断、再試行と再利用

SM70 Release の CPU 試験には sampler Oracle、保存・復元、cache、型と配置を含めた。SM86 は前回と同じ25件を選択し、registry、model loader、residency、sampler Oracle、Qwen も対象とした。以下の実機試験は sweet の既存の `/tmp/tela-volta-phase2a.lock` を使い、開始前と終了時に競合と解放を確認した。故障注入用の共有ライブラリは配布物から分離した。

| 試験 | 確認した挙動 |
| --- | --- |
| [Pipeline](evidence/phase-3b.3-8d/logs/pipeline.log) | `--request-only` で旧 BF16 と FP32 の Request を読み、tokenizer の明示指定と解放を検査。通常生成は CLI と C API で別途実行 |
| [保存済み入力](evidence/phase-3b.3-8d/logs/saved-suite.log) | 7.1 の LCM と res_multistep の映像 latent は直接生成とビット一致。[LCM](evidence/phase-3b.3-8d/logs/lcm-x0.log) と [res](evidence/phase-3b.3-8d/logs/request.log) で各8回の X0 と prediction を照合。res の中断と再試行の前後で空き VRAM は 33,057,669,120 B、pin は0。映像と音声が一致 |
| [公開 C API の切替](evidence/phase-3b.3-8d/logs/samplers.log) | LCM → res_multistep → LCM で元の結果を再現。res の最終 X0 で中断し、復号と完了通知前に停止。通算53ブロック目でも中断し、再試行で成功済みの cache を再利用。正常時はブロック400回、X0 8回、stage 6回の順序を確認 |
| [公開 C API の寿命](evidence/phase-3b.3-8d/logs/lifecycle.log) | T2VA → Ref2VA → T2VA、prompt、同一バッファ内の画素変更、縮小、checkpoint と tokenizer の再指定で hit / miss を検査。予算 `1gb` を拒否後に自動計画へ復帰。中断と再設定失敗で以前の cache が残り、成功時にのみ更新 |
| [拒否](evidence/phase-3b.3-8d/logs/reject.log) | 保存入力と sampler の衝突、未対応 Graph、sigma 等を拒否。C API でも複数参照、Spark、CFG 変更等を拒否。`quant=text=bf16` の再設定は該当ファイル不在で停止しており、この試行だけではロード後の判定は分からない |
| [Video Encoder](evidence/phase-3b.3-8d/logs/vae.log) | 不正形状、動画、INT8、Graph、予算、数値異常、処理中断の後に同じ出力を再現。pin は0に回復 |
| [6か所の中断](evidence/phase-3b.3-8d/logs/cancel-suite.log)と[転送失敗](evidence/phase-3b.3-8d/logs/transfer-suite.log) | Vision、LM 転送、LM 実行、映像 Encoder、映像と音声の Decoder を個別に中断。DiT は39回の成功後に40回目の H2D を失敗させた。全7件で再試行は miss、続く実行は hit。どちらも短尺 LCM の RGB、PCM と一致 |

[2段の DiT 診断](evidence/phase-3b.3-8d/logs/trajectory-suite.log)で、全50ブロック常駐の eager と Graph、行数を半減した再計画、47・49ブロック常駐、Ring 1・2スロット、Refiner 退避で同じ映像・音声 latent を確認した。Ring は 385,617,408 B と 771,234,816 B。転送の中断、VRAM と pin の不足を検査し、pin 必須時は不足をエラーとして返した。ウォームアップ後と終了時の空き VRAM は 33,036,697,600 B、pin は0。通常の Ref2VA と res_multistep は Graph off のまま。

### Compute Sanitizer の範囲

- [映像 Encoder の lifecycle](evidence/phase-3b.3-8d/logs/vae-memcheck.log)、[VAE での中断と再試行](evidence/phase-3b.3-8d/logs/cancel-memcheck.log)の先頭256 launch、[保存 res の初回・中断・再試行](evidence/phase-3b.3-8d/logs/leak.log)の `step_linear_kernel` で memcheck と leak-check を実行。エラー0件、リーク0 B。保存 res の空き VRAM は前後 32,948,617,216 B、pin は0。[初回と再試行の映像・音声](evidence/phase-3b.3-8d/logs/checked-latents.sha256)は通常の短尺診断とファイル単位で一致した。
- [Vision の L0](evidence/phase-3b.3-8d/logs/sanitizer-suite.log) は memcheck、initcheck、synccheck のエラー0件、[racecheck](evidence/phase-3b.3-8d/logs/racecheck.log) の hazard と警告0件。[小規模 LM](evidence/phase-3b.3-8d/logs/lm-memcheck.log) の memcheck もエラー0件、リーク0 B。全 Pipeline の全カーネルを網羅した検査は行っていない。

### 重みの配置と反復

[DiT の配置](evidence/phase-3b.3-8d/logs/views.log)は常駐、Refiner 退避、破損や形式不正20件を拒否した直後の再試行で検査した。GPU から読み出した型、形状、サイズと重みのハッシュが、3回とも [8C 前半の740件](evidence/phase-3b.3-8c-front/views.tsv) と一致した。不正入力では VRAM と pin を回収し、正常入力の転送量はどの配置でも 20,206,999,648 B だった。

[Qwen の確認](evidence/phase-3b.3-8d/logs/qwen-after.log)では LM の900テンソル、24,394,777,600 B を照合した。マグの内部診断91ファイルとボートの文章出力の [SHA-256](evidence/phase-3b.3-8d/logs/qwen-after.sha256) は 8C 後半と同じ。Phase 6 と比較可能な47ファイルも一致。非対応の capture を拒否し、Vision、切替、LM 転送、LM 実行の中断後は使用量が毎回 1,014,890,496 B に戻った。再試行時の文章ハッシュは同じで pin は0。

[独立した反復試験](evidence/phase-3b.3-8d/logs/repeat-suite.log)でも、全常駐 Graph と47常駐 eager を続けて各2段実行し、映像・音声の latent が一致した。両回とも終了時の空き VRAM は 33,036,697,600 B、pin は0。これで CTest 外のモデルや fixture を指定する実行ファイル6本を全て試した。選択したモードと日時は[実行手順](evidence/phase-3b.3-8d/gates.sh)と[実行記録](evidence/phase-3b.3-8d/logs/progress.log)を参照。

## コンパイル結果と静的検査

- [SM70 の strict-hot](evidence/phase-3b.3-8d/logs/spills.log) は15個の CUDA オブジェクト、223件で hot 0、許可済みの cold 2。[新旧の逆アセンブル結果](evidence/phase-3b.3-8d/cuda-70.json)ではオブジェクト自体のハッシュが10個変化したが、`cuobjdump --dump-sass` の出力は15個とも一致した。関数を含まない l2 も1個に数えた。
- 追加で行った **SM86 strict-hot は未達**。[変更前](evidence/phase-3b.3-8d/logs/old-spills.log)と[変更後](evidence/phase-3b.3-8d/logs/modern-spills.log)とも1,280件中 hot 5、許可済みの cold 6。hot は NVFP4 の乱数生成2件、DiT RoPE、INT4 SwiGLU、W4A8 sign-magnitude 各1件。新旧の検査 JSON と [CUDA オブジェクト65個](evidence/phase-3b.3-8d/cuda-86.json) は全てバイト一致した。既存 kernel の修正や検査の除外は行っていない。
- [style_scan](evidence/phase-3b.3-8d/logs/style.log) は `--include-tests --strict`、差分指定なしで対象4区分の規則違反0。[perf_lint](evidence/phase-3b.3-8d/logs/perf.log) の strict 違反も0。style の重複候補は構造2組、別ファイルの同名関数40件、7行一致9組。Qwen の型変換や別 family の同名処理を含み、自動判定だけで統合していない。

## アーキテクチャ監査と本家との整合

Phase 8 開始時の `6343e85` と製品終端を比較した。設計時は Simplicity、Maintainability、Extensibility を並列で監査し、統合後に Unslop で製品差分、呼び出し元と条件を再点検した。今回の native 変更は5ファイル、追加377行・削除541行。減少行数だけでは判断せず、下表の所有者と実行経路を調べた。

| 観点 | 開始時の問題 | 現在の構造と残す差 |
| --- | --- | --- |
| 単純さ | registry_dense.cpp、pipeline_dense.cpp、DensePipeline、DenseCodecs と独立ビルドで修正箇所が重複 | 旧実体と専用早期 return は消えた。CLI と C API が同じ registry、H3Pipeline、Codecs を使う。FP32 実装の bind、実行、解放を精度別に残す |
| 保守性 | 独自の Upload / BlockData、DiT の層順序、step loop、補正済みの音声 Result を別管理 | [重みと状態](../../../native/src/models/h3/dit.h)、[評価](../../../native/src/models/h3/dit_execution.h)、[反復と結果](../../../native/src/models/h3/dit_sampler_internal.h)を共用。旧型と独自 loop を撤去。trajectory は要求検査と fixture 変換を担当。事前計画と計測は GPU 側に残す |
| 拡張性 | Qwen の配置、埋込表と上位ターゲットに機能追加を二重反映 | [配置規則](../../../native/src/models/qwen3vl/weight_layout.h)と EmbedReader を共有。Vision / LM の寿命、FP32 と BF16 の精度境界、A16、Attention、Conv は backend に残す。新規 family は registry とリンク、要求検査を揃えて追加する |

残る類似処理には異なる要件がある。標準の Graph・prefix・先読みと SM70 の段階別解放は、重みの寿命と再計画の前提が異なる。両 Codecs の復号準備や Qwen の転送手順をさらに共有するときは、pin、失敗時の回収と数値を再検証する。静的・共有の C API は公開属性が異なり、診断 CLI と wrappers は通常の配布対象外。既知の `Workspace::finish()` 重複は同期を変えるため次の性能作業に残した。不適合デバイス時の `require_model` の旧メッセージには Dense 統合前の説明が残る。実行可否の判定は従来どおりで、案内文の更新は後続候補とした。

[ローカルの merge-tree](evidence/phase-3b.3-8d/upstream.json) は本家の固定基準 `f4f5c6826248d4812e9b5c1dc8a3da10e865e13b` と共通祖先 `857a995` を使用。両側の変更パスの重なりと競合は、8開始時が53件と15件、8D 開始時が59件と20件、製品終端が59件と21件。8D で加わった競合は native/CMakeLists.txt。標準の所有者に変更を集めると上流と同じファイルを触るため、競合数が減るとは限らない。

本家の `tela_cli_support`、Ideogram4、任意の Roofline、SM75 用 BLAS を取り込む際は CLI の二重コンパイルを避け、選択した family、capability、Engine 依存と登録を揃える。既存の Conv・Video Encoder、Qwen、DiT、Pipeline、保存 Request とテストは、機械的にマージできる場合も型、寿命、未対応の拒否を再確認する。この比較は端点同士の三方向解析であり、マージ後ビルドや rebase の再現ではない。8D の比較作業では実ブランチへの取り込み、本家 PR、main・tag の操作は行っていない。

## 8D の判定と保留事項

**2026年12月14日、依頼者は 8D を正式に承認した。** 短尺・全尺で Native の基準出力と一致し、V100 32 GiB で最終数値回帰、性能、メモリ管理の各条件に合格した。これにより Ref2VA の機能実装とアーキテクチャ整理がともに完了し、Tela Volta v0.1.0 の正式リリースが承認された。以下の保留事項と判定基準は維持する。

- 数値面では Refiner strict、Block 49 の raw / row / LSE、Video VAE Encoder の対 ComfyUI 相対 L2（0.00264715、上限 0.002）が未達。Qwen Vision / LM の外部互換性基準は未設定。Official golden も未取得。[既存の課題と参照先](completion-report.md)を引き継ぐ。今回の一致は同じ Native 実装の再現性に限る。
- SM86 の既存 hot spill 5件は別途調査が必要。Modern の全テストのビルド・実行、Modern GPU と Windows の実機、実際の CUDA 13 での拒否、全 Pipeline の完全な sanitizer は未検証。構成とリンクで確認できる範囲を超えて合格とはしていない。
- 音声の最終聴感評価は依頼者の確認待ち。生成した映像・音声はソースリリースに含めない。
