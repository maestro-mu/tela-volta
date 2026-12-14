# H3 の実装と統合対象

## 8D の所有関係

[8B](phase-3b.3-8b-report.md) と [8C 前半](phase-3b.3-8c-front-report.md)は承認済み。前半の時間差は全尺約 450 秒あたり約 2 秒の許容内。以下は [C4〜C6](phase-3b.3-8c-back-report.md) の承認後に [8D](phase-3b.3-8d-report.md) でビルドを統合した現行経路。通常入力と保存 Request の双方で CLI と C API が同じ family と H3Pipeline を使う。

| 入口・資源 | 共有箇所 | SM70 で選ぶ処理と残作業 |
| --- | --- | --- |
| 登録、probe、export | [registry.cpp](../../../native/src/engine/registry.cpp)、[model_spec](../../../native/src/models/h3/pipeline.h) | `TELA_H3_ONLY` で H3 のみ。裸の2キーを probe して動画と音声を返す。非搭載機能は明示拒否 |
| configure と render | [H3Pipeline](../../../native/src/models/h3/pipeline.cpp)、[RenderState](../../../native/src/models/h3/pipeline/internal.h) | 設定候補と確定、進捗、復号判定、結果、解放を共有。SM70 は DiT を render 内に限定。標準の設定計画・export は [modern.cpp](../../../native/src/models/h3/pipeline/modern.cpp) |
| 検査、キャッシュ、packing | [conditioning.cpp](../../../native/src/models/h3/pipeline/conditioning.cpp)、[request.cpp](../../../native/src/models/h3/request.cpp)、既存 Cache と pack | [volta.cpp](../../../native/src/models/h3/pipeline/volta.cpp) で制限を検査。候補 Cache を成功時だけ公開。保存時は読み取り後に sampler と内容を再検査 |
| Codecs と stage の寿命 | [stages.h](../../../native/src/models/h3/stages.h) の Codecs、Encoders、Decoded | [codecs_fp32.cpp](../../../native/src/models/h3/codecs_fp32.cpp) が FP32 Qwen、FP16 映像、FP32 音声を順次実行。標準は [codecs.cpp](../../../native/src/models/h3/codecs.cpp) で先読み・保持を制御 |
| 投影とファイル | [H3Linears](../../../native/src/models/h3/dit_linears.cpp)、[checkpoint](../../../native/src/models/common/checkpoint.cpp)、detail::Load | [stored_formats](../../../native/src/models/h3/checkpoint.cpp) で主200本、Refiner 4本ずつ、condition 1本を区別。保存形式を転送から forward まで維持 |
| 重みと配置 | [WeightStorage、Weights、DitModel](../../../native/src/models/h3/dit.h)、[stored linear と Ring 供給](../../../native/src/models/h3/dit_store.cpp) | [dit_fp32.cpp](../../../native/src/models/h3/dit_fp32.cpp) が固定常駐数と pin 予算を検査。Heap に本体、診断時に限り tail と Refiner を退避。旧 Upload、WeightOffset、BlockData は削除 |
| 活性と一時領域 | [DitBuffers と Slots の配置](../../../native/src/models/h3/dit_sampler_internal.h) | `DitModel<float>` と FP32 Workspace を render 内で保持。標準の BF16 Model と状態の二重確保なし |
| Refiner と DiT 評価 | [dit_execution.h](../../../native/src/models/h3/dit_execution.h) で投影、Refiner、埋込、常駐・転送の選択、各 head の行選択と予測を共有 | [dit_render_fp32.cpp](../../../native/src/models/h3/dit_render_fp32.cpp) は FP32 Workspace、数値検査、イベントと trace を管理。標準の Graph・差分評価は従来の対象だけ |
| sampler と結果 | [run_denoise_loop、download_result](../../../native/src/models/h3/dit_sampler_internal.h) と [Result](../../../native/src/models/h3/dit.h) | 更新前 X0 は callback の間だけ借用。両 backend とも未補正音声を返す。復号時に `unscale_audio_latent` を1回適用。SM70 は音声 latent 非公開 |
| 診断 | [trajectory.cpp](../../../native/src/models/h3/trajectory.cpp) で固定入力を Request に変換・検査 | 同じ `dense::denoise` を呼ぶ。時間・転送量・数値 status は `TrajectoryStats` に分離。独自の step 進行は廃止 |
| Qwen | [weight_layout.h](../../../native/src/models/qwen3vl/weight_layout.h) の配置、[embedding.cpp](../../../native/src/models/qwen3vl/embedding.cpp) の metadata、[sequence.h](../../../native/src/models/qwen3vl/sequence.h) の EmbedReader と列処理 | [f32.cpp](../../../native/src/models/qwen3vl/f32.cpp) で BF16 行の必要分を参照。Vision を解放してから LM に切替。FP32 と W8A16、転送の中断・解放を維持 |
| ビルド | [CMakeLists.txt](../../../native/CMakeLists.txt) でライブラリ、Engine、CLI、登録関数と配布を一度定義 | [VoltaDense.cmake](../../../native/cmake/VoltaDense.cmake) は Attention の依存検査、[Volta.cmake](../../../native/cmake/Volta.cmake) は診断と追加テスト |
| 製品の依存 | [SM70](evidence/phase-3b.3-8d/after-70.json) は17 target、105単位・103パス。[SM86](evidence/phase-3b.3-8d/after-86.json) は21 target、187単位・185パス | [統合前との比較](evidence/phase-3b.3-8d/dependencies.md) で両構成のパス集合を維持。70 の engine.cpp の重複コンパイルを解消 |

`DensePipeline`、`DenseCodecs`、`pipeline_dense.cpp`、`registry_dense.cpp`、`TrajectoryResult`、`run_trajectory`、`carve_weights`、`MappedEmbeds` は廃止した。以下は 8A の比較時点の記録。表の B、C1〜C6、D はいずれも[依頼者承認済み](completion-report.md)。

## 8A 調査時の構造

比較起点は [fork 6343e85](https://github.com/maestro-mu/tela-volta/tree/6343e85c71520737e4aae600e4b2f82e639328f4)。[初回調査](codebase-survey.md)の 9adff02 と [当時の設計](architecture-design.md)を実装済みの仕様として扱わない。以下の「標準」は起点にある本家由来の Modern 実装。移動済みの関数はこの版の名前で記し、現行本家との差を末尾に示す。パスは原則 `native/src/` 相対で、H3 内は `models/h3/` を省く。

## 1　実行境界

[Engine](../../../native/src/engine/engine.cpp) の前後と中央の Request は既に共有されている。両者の `family()` は同じシンボルを定義し、ビルドが片方を選ぶ。実行中に二つの Pipeline を載せ替えてはいない。

| 時点 | [標準 H3Pipeline](../../../native/src/models/h3/pipeline.cpp) | [SM70 DensePipeline](https://github.com/maestro-mu/tela-volta/blob/6343e85c71520737e4aae600e4b2f82e639328f4/native/src/models/h3/pipeline_dense.cpp) |
| --- | --- | --- |
| set の前半 | `probe_model → validate_control → validate_options`。接頭辞・q_weight・画像専用も判定。環境・既定値、head、adapter、control 等を検査 | 同じ入口から裸の QKV weight と audio patch weight の組のみを判定。`checked` が parser、schedule、VAE、全50ブロックの4投影、文章の実形式を検査 |
| configure | `resolve_options → pick_profile → plan_configure`。再利用・再分岐・再読込みを分け、`ConfigureStage` から `commit_configure`。同一 GPU の総入替えは先に解放し、失敗時に ready を落とす | `checked` を再実行。新しい Options、DenseCodecs、Cache、GPU 名を局所構築し、成功ごとに世代を進める。DiT の重みは render 時に読む |
| render の入口 | `check_inputs`、実効 CFG 等を `RenderState` に保持。request ポインタがあれば read、通常は `resolve_inputs → run_conditioning_and_pack` | `check_input` は空でない request 名を判定。通常は geometry の上限と復号 shape を確認、単一画像の条件と sampler を検査。保存時は read 後の sampler、CFG、型、layout も検査 |
| 進捗と中断 | `ProgressRelay`、`attach_dit_progress` は NFE・窓数・常駐数・preview を反映。`run_dit` の一時 progress を guard で解除 | `emit` と `TrajectoryOptions`。全50 block 常駐、step は0始まり、block 通知は1始まり。X0 は更新前の device view。保存時は encode/decode 通知なし。境界と block で中断 |
| 完了 | `run_dit → decode_outputs`。window、二段、途中停止の分岐あり。条件付きで audio latent も公開。Cache は各 piece の成功時に更新 | `dense::denoise` の後、直接入力のみ映像→音声を順次復号。公開 latent は映像だけ。最終 cancel 検査後、cache 有効な直接入力だけ staged を move し DONE を通知 |
| 解放 | `free_vram` は stream 完了、graph 破棄、heap 退避、Codecs 破棄。`release_vram/release_resources` は prefault 停止、drain、cache・model 破棄、ready 解除 | `free_vram` は文章 GPU を解放し cache を残す。基底 `release_vram` は例外を閉じて free を呼ぶ。他の GPU 所有者は render 内の局所変数。最終的な host 所有は破棄・再設定まで |

`detail::set` は profile 決定前に probe を使用し、`commit_engine_state` は configure 後に spec を使用する。device 変更時は旧 device で `teardown_pipeline` して stream を再作成する。`detail::render` は cancel flag を貸し出し、`CancelReset` で解除し、結果を engine に保持する。[C API](../../../native/src/engine/c_api.cpp) の `guarded` は例外をエラー文字列と戻り値へ変換し、`tela_cancel` は atomic に要求を書く。進捗ポインタは所有権を渡さない。

## 2　共通化マトリクス

分類は起点での判断。KEEP-SHARED は両経路で使用、REUSE は既存の標準処理を移行先でも利用、EXTRACT は純粋な共通部分、ADAPT は型や所有権の調整、KEEP-BACKEND は演算依存、REMOVE は移行後の廃止、DEFER は対象外を示す。各行の「維持」は削除予定なし。「型」は FP32 状態への影響、「資源」は追加・保持・解放対象。検査名の詳細は[移行計画](refactor-migration-plan.md)を参照。

### Engine・Pipeline・Registry

| 分類 / 期 | SM70 の現在地 | 標準の対応 | 必要な変更 | 型 | 資源 | 先行条件 | 検査 | 削除条件 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KEEP-SHARED / B | engine/c_api.cpp guarded, tela_render, tela_free_vram | 同一 | v5 と error 境界を維持 | float latent | last_result を engine が所有 | なし | 21 exports・sizeof・失敗後出力 | 維持 |
| KEEP-SHARED / B | engine/engine.cpp set, render, teardown_pipeline | 同一 | device 変更と cancel の順序を維持 | 変化なし | 旧 stream で drain | なし | set 失敗・close・再試行 | 維持 |
| EXTRACT / A | pipeline_dense.cpp family.probe, DensePipeline::spec | pipeline.cpp family.probe, H3Pipeline::spec | pipeline.h の model_spec に3通りの値を集約、キー判定は分離 | 無関係 | 値のみ | config.h | probe 拒否・全能力・公開寸法 | 両 caller で個別初期化を削除 |
| ADAPT / B | engine/registry_dense.cpp builtin_families, try_quantize_encoder, build_refmod, codec_gazer_available | engine/registry.cpp 同名 | 登録とリンク対象を一致させる。H3 単独、非対応は明示拒否 | 変化なし | 未提供シンボルを参照しない | build 能力 | 各 family・export 拒否・リンク | 両構成で単一登録後に専用定義を削除 |
| KEEP-SHARED / B | gpu/capability.cpp compiled_backends, require_model、gpu/profile.cpp pick | 同一 | build と実機の積を使い、保存形式は checkpoint で確定 | fp32_state を維持 | residency=keep | probe | cc と機能の拒否表 | 維持 |
| ADAPT / B | checked, check_input, check_sampler, dense::check_request | validate_options, resolve_options, pipeline/encode.cpp check_inputs | 生入力・保存後に分けて H3 の制約を検査。重複した I/O の削減は別に測る | BF16 旧入力だけ拡張 | 不正時は重み転送前に停止 | capability | Graph、shift、負文、旧形式、sampler 衝突 | 拒否範囲一致後に重複検査のみ |
| REUSE / B | DensePipeline::configure の局所変数 | ConfigureSnapshot, ConfigurePlan, ConfigureStage, commit_configure | 計画・確定の枠を利用。遅延 load と世代更新を別 action にする | dtype を key に含める | 二重常駐禁止 | stage 所有の分離 | reload 失敗、旧 cache、device | 標準の枠を維持 |
| ADAPT / B | render の emit, on_block_done, on_step_x0 | pipeline/internal.h ProgressRelay, attach_dit_progress | 共通メタデータを設定、通知点と pointer 寿命は保持 | X0 は float | event から stream を借用 | NFE 確定 | 順序・件数・最終 X0 中断 | 通知列一致後に個別組立を削除 |
| ADAPT / B | free_vram と基底 release_vram | park_heaps, release_resources | 再試行用の解放と破棄を分ける | 状態を再変換しない | graph、pin、VA、cache | device 確定 | warm、free、teardown、例外 | 旧 owner 不要時 |
| REMOVE / B | DensePipeline, registry_dense.cpp | H3Pipeline, registry.cpp | H3 の入口を一つにする | backend を明示 | Pipeline は1個 | 上記と Codecs、DiT 呼出境界 | CLI/API 全尺・保存・拒否 | 実行・試験両方の参照がゼロ |

### Conditioning・Codecs

| 分類 / 期 | SM70 の現在地 | 標準の対応 | 必要な変更 | 型 | 資源 | 先行条件 | 検査 | 削除条件 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KEEP-SHARED / B | stages.h Prompt, Encoded, geometry.cpp geometry, pack.cpp pack, request.cpp read/write | 同一 | 既存の型、行順、保存形式を利用 | TextStates が BF16/FP32 の一方を所有 | Request が配列を所有 | なし | 旧形式・破損・再保存 | 維持 |
| KEEP-SHARED / B | sheets.cpp fit_vision_sheet, encode_sheets | Codecs::encode_prompt/encode_sheets から利用 | Vision 寸法と VAE 寸法を分離したまま使用 | latent は float | fit RGB は局所、Arena は借用 | geometry | 画素、tag、参照 hash | 維持 |
| ADAPT / B | DenseCodecs::condition の Encoders と staged.refresh | pipeline/encode.cpp make_encoders, run_conditioning、cache.cpp load_or_encode_pieces | 共通 refresh の外側で確定時点を保持。Result は Encoded 参照 | dtype・幅・backend・世代 | staged が pack まで生存、余分な複製禁止 | configure | miss/hit、異画像中断、再設定 | 成功時 commit の一致後に個別配線を削除 |
| ADAPT / B | DenseCodecs::encode_prompt、Fp32Encoder、Tokenizer | codecs.cpp Codecs::Impl の Encoder + Close、prompt_encode.cpp | format_clip/sheets とタグを再利用、型別所有を選択 | FP32 のまま Prompt へ | 文章単独は caller が release_gpu、画像は run の guard | cache key | 180行、Vision 60行、タグ62行、文章単独 | 全終了経路を確認後に DenseCodecs を削除 |
| KEEP-SHARED / B | video_vae_encode.cpp vae::Encoder::load/encode | 同じ Encoder | 静止画、FP16、既存 budget の制約を保持 | half 内部、float 出力 | 短命の Encoder と scratch | fit | L1 shapes、実画像、cancel | 維持 |
| KEEP-BACKEND / B | video_vae_fp16.cpp Fp16Decoder::decode、conv/compat/leaf.cu | vae::Decoder, ImageDecoder、kernels/conv/convolve.cu | 標準 decode 順序から型別に呼ぶ | half・FP32 加算維持 | 映像解放後に音声 | DiT 終了 | RGB24 と peak | 維持 |
| ADAPT / B | audio_vae::DecoderHostModel::load(Math::fp32), decode | Codecs::Impl と prefetch の Math::tf32 | 同じ API の演算指定と入力倍率を明示 | FP32 PCM | 専用 scratch、有限性検査 | 音声倍率を1回に固定 | audio latent、PCM 全標本 | 専用制御のみ一致後 |
| REUSE / B | stage の局所解放 | Codecs::start_prep, finish_encode, finish_decode, PrefetchGuard | guard と drain の順序を使う。SM70 の overlap と preload は無効 | 変更なし | future 完了後に owner 解放 | typed Codecs | 中断・例外・pin 記録 | 既存 guard を維持 |
| DEFER / B | 動画・音声参照、複数画像、window 等を拒否 | pipeline/{encode,inpaint,upscale}.cpp、encode_guides/sound | 標準機能のみ維持 | 未規定 | 未確保 | 別途承認 | 拒否・出力なし | 削除対象外 |

### DiT・Sampler

| 分類 / 期 | SM70 の現在地 | 標準の対応 | 必要な変更 | 型 | 資源 | 先行条件 | 検査 | 削除条件 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ADAPT / C | trajectory.h denoise(Request), TrajectoryInput | dit_sampler.cpp prepare, render, upload_request_inputs | Request を正本に view を型別 bind、旧 fixture は入口で変換 | text.fp32() と text.bf16() を分離 | 借用先は render 内 | B の run_dit | text/cond/positions 一致 | 旧 overload は試験・アプリ移行後 |
| ADAPT / C | trajectory.cpp run_trajectory の condition, refiner_bound | dit.cpp run_refiner, measure_dit_scratch | 投影→2層→RMS の制御を共有、計画と実行を同じ形式で選択 | float hidden、A16 | 共通 Workspace、identity 表 | loader の形式確定 | 文章投影、refined、strict 判定 | 専用の2層 loop は中間一致後 |
| KEEP-SHARED / C | timestep.cpp assign_modulation, layout.cpp regroup/output_segment | init_render_tables, capture_head_outputs | 行と時刻の割当てを再利用 | row_mod は int32 | 最大時刻数で確保 | Request | 非連続行、参照60行 | 維持 |
| KEEP-SHARED / C | dit_io.cpp embed_layout_inputs, project_output | evaluate_with_capture から同じ実体化を使用 | State ごとの丸めと参照の範囲を保持 | float の row_t は拒否、出力 float | InputBuffers は view | layout | embed と head の行順・時刻 | 維持 |
| ADAPT / C | trajectory.cpp の step 内50 block と Ring::lease | dit.cpp run_dit_blocks_eager, run_dit_blocks, run_block_impl | block 順・lease・通知を共有し plan と block 実行を分離 | float h と BF16 h | 前計画、block 内確保なし | typed buffers | 全行、block 0/24/49、cancel | 同じ順序と転送を確認後 |
| KEEP-BACKEND / C | dense.cpp Block::run, Workspace::finish、nn/f32、kernels/attn/compat | plan と nn::Linear / nn::Mlp、標準 attention | Dense、Norm、A16、数値 status を既存実装で実行 | FP16 operand、FP32 累積・状態 | workspace を再利用 | pick_block | Oracle、wide、非有限、spill | 維持 |
| ADAPT / C | trajectory の resident block replay | dit_graph.h WarmShapeKey / GraphKey | 型・配置・世代・アドレスを含め、移動で無効化 | 型間 replay 禁止 | graph が参照中の領域を保持 | residency | 対応構成のみ eager 一致、参照/res 拒否 | 旧キーは再計画一致後 |
| REUSE / C | check_schedule、sigmas と step_mods | common/sampler.h eval_schedule, nfe_count、dit_sampler.cpp run_denoise_loop | 単段の評価列を利用、未対応の CFG 等を入口で除外 | sigma float | 計画を loop 外へ | 対応範囲 | 1/2/8 段、NFE=8 | 評価列の個別巡回は同一性確認後 |
| KEEP-SHARED / C | dit_sampler_internal.h StepHistory、dit_step.cpp step_sampler | 標準も同じ更新を呼ぶ | d1/d2、push、終端、noise_count を保持 | x、予測、履歴は float | LCM 途中 noise 1組、res 履歴最大1組 | 生成部の長さ | sampler_oracle、初回 null・終端・全段 | 維持 |
| ADAPT / C | run_trajectory の X0→更新→有限性検査 | run_denoise_loop の mask / cache / 更新と後続通知 | 通知位置、cancel、既存同期点を維持。StepNoiseStage は任意 | 参照は更新しない | 二重 staging を避ける | history と eval | 53 block 中断・retry | 共通 step loop 後 |
| ADAPT / B→C | TrajectoryResult video/audio, steps | dit.h Result、Codecs::decode、H3Pipeline::render | audio の座標系と公開可否を固定 | SM70 返却時に既に ÷4 | vector は move | 出力契約 | PCM と非公開 audio latent | 二重補正がない時に個別返却を削除 |
| REMOVE / C | run_trajectory 内 load→refine→step の制御 | load, prepare, render | 診断保存を production の呼出側へ隔離 | FP32 trace 維持 | 通常時に trace 確保なし | 上記全項目 | 旧 fixture、実モデル、性能 | 専用進行の参照なし、診断維持 |

### Loader・Residency

| 分類 / 期 | SM70 の現在地 | 標準の対応 | 必要な変更 | 型 | 資源 | 先行条件 | 検査 | 削除条件 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KEEP-SHARED / C | dit_linears.cpp linears_for, dit.h H3Linears | dit_weights.cpp load も同一 | 4投影の寸法を使用。checked の手書き表は別途解消 | 重み記述のみ | host metadata | key prefix 確認 | 全ブロック・extra key | 正本を維持 |
| ADAPT / C | common/checkpoint.cpp linear_format、Upload::raw | detail::check_linear, resolve_tensor, quant::verify_convrot_256 | root、shape と形式検査を共有、許容 schema と scale 検査を保持 | I8 codes + F32 scale | mmap 所有を借用より長く | descriptor | 不正 scale/metadata/mixed | 同一入力集合で個別検査を削除 |
| ADAPT / C | Upload::add/linear, WeightOffset::bind, BlockData::bind | load_linear, load_non_block_weights, Weights, Block | 群別の保存・実行形式を計画に明記 | bias、Norm、RoPE の丸め維持 | 固定→Refiner→主ブロック、256 B 境界 | 検証済み metadata | codes、scale、bias、payload | 全群の byte 比較後 |
| ADAPT / C | fixed.linear と refiners[i].storage | plan_dit_residency, load_refiner_pinned, materialize_bf16_linear | resident/退避の見積りと bind を同時修正 | INT8 を BF16 化しない | host shadow と転送量を計測 | 群別の計画 | 両配置、refined、OOM | BF16 固定経路への依存を解消時 |
| KEEP-SHARED / C | core/arena.h Arena, Slots、core/bump.h Bump、vram::usable_bytes | layout_dit_slots, eval_dit_modes | 同じ部品で生存区間を再計画 | sizeof(State) で測る | scratch と永続域を分離 | dtype・shape | 容量、alias、予算不足 | 維持 |
| ADAPT / C | Arena weights, ring_arena、WeightSource | Model::heap/branch_heap, stream_dit_blocks, prepare_dit_plan | 一つの重み owner から resident と tail を供給 | 変換なし | VMM、host shadow、pin、spill | 一致する offsets | 常駐50、少数常駐、grow/shrink | 二重常駐解消後 |
| REUSE / C | Ring::prefetch/lease、PinnedUploader | core/ring.cpp, pinned_uploader.cpp | 既存の FIFO と drain を使用 | bytes を保持 | slot 消費完了後に再利用 | 供給元寿命 | 中断・転送失敗・pin 復元 | 部品を維持 |
| REMOVE / C | trajectory.cpp Upload, BlockData, 個別 copies 列 | detail::Load, Weights, Heap | 所有・転送を上記へ移す | 再量子化禁止 | 旧 host 変換配列の廃止 | resident と tail が両立 | load 回数、peak、bit-exact | 全 loader 経路移行後 |
| ADAPT / C | qwen3vl/f32.cpp carve_weights, projection, MappedEmbeds | qwen3vl_weights.cpp、qwen3vl.cpp run_pass / run_lm_layers | 検査・配置を共有し、行読出しと stage 制御を保持 | 埋込 BF16 行、LM 状態 FP32 | Vision 終了後に LM 常駐、特徴のみ引継ぎ | B の owner | 全層、DeepStack、再読込み、peak | 同じ型・生存期間で個別計画を削除 |
| DEFER / C | pick_block が LoRA、Spark 等を拒否 | lora::open, attach_branches, plan | 標準の管理機構を維持し受付を拡張しない | 追加形式なし | branch 域を増やさない | 別途承認 | 未対応エラー | 削除対象外 |

### ビルドと配布（8A 時点の移行対象）

[構成別の全ソース](evidence/phase-3b.3-8a/closure.json)は sweet の CMake File API の codemodel-v2 で `tela` と `tela-cli` から依存を辿った。Linux Release で SM70 は10 target、99コンパイル単位・96パス、SM86 は21 target、182単位・180パス。共通パスは81。これは生成された構成の集合で、Modern の全コンパイル成功や静的ライブラリの全関数の使用を意味しない。個別 test・standalone ライブラリ・外部ヘッダーはこの集計の外。

| 分類 / 期 | SM70 の現在地 | 標準の対応 | 必要な変更 | 型 | 資源 | 先行条件 | 検査 | 削除条件 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KEEP-SHARED / D | native/CMakeLists.txt tela_core | 同一 | OS 別選択、Heap、Ring、Uploader を維持 | bytes | 基盤 RAII | なし | CPU、OS 互換 | 維持 |
| KEEP-BACKEND / D | cmake/VoltaDense.cmake、tela_volta | tela_kernels、tela_gpu | ISA 別リスト、固定 revision と clean 検査を維持 | A16、FP32、compat | 片方だけリンク | CUDA 12.x、SM70 単独 | 依存欠落・混在拒否、spill | 演算は維持 |
| ADAPT / D | Volta.cmake tela_volta_nn / dit / text / codecs | tela_nn, tela_common, tela_vram, tela_h3_dit, tela_qwen3vl, tela_h3_video_vae/audio_vae | 共通ソースを一度定義、FP32 leaf と静止画制約を選択 | 型別実体を分離 | 不要な kernel・モデルを除外 | C 完了 | 構成別 closure、test link | 重複 target は全依存移行後 |
| ADAPT / B→D | VoltaPipeline.cmake tela_volta_pipeline | tela_engine_util, tela_h3_pipeline | B で H3 と登録の必要箇所だけ選択し D で一本化 | H3 のみ選択 | 二重リンク回避 | 登録と拒否実装 | 未定義 symbol なし | 旧リストの参照なし |
| REMOVE / D | VoltaPipeline.cmake の foreach(tela_engine tela), tela-cli | tela_engine_core_obj, tela_engine_deps, tela_engine, tela, tela-cli | engine.cpp を再利用し、static と shared の可視性を維持 | ABI v5 | CLI 出力名 tela | B・C | 21 exports、RPATH、実行 | 両構成で同一 target 定義後 |
| ADAPT / D | Volta.cmake と VoltaPipeline.cmake の test 登録 | tela_add_test, tela_test_support | shared CPU と L0 の登録を統合、asset 依存 test は明示実行 | fixture 維持 | GPU lock | 依存分離 | CPU 13・L0 10 以上、skip なし | 旧登録は被覆確認後 |
| ADAPT / D | VoltaPipeline.cmake install | CMakeLists.txt install | bin、lib、include、assets、presets、LICENSE、第三者 notices を保存 | 変化なし | install tree | 固定 1Cat・CUTLASS | 実体の比較、installed CLI | 重複規則のみ配布一致後 |
| REMOVE / D | CMakeLists.txt:158–161 include 後 return | 通常 target 群 | 共通定義から source を選ぶ。modern の再帰 glob を SM70 に流さない | 型別 graph を保護 | 不要な family をリンクしない | 全行の移行 | clean configure/build/install | SM70 の選択と拒否が独立して成立後 |

標準の kernel glob は attn/conv の compat を除外する一方、linear/compat/a16.cu と norm/f32.cu は今回の SM86 リストにも入る。ソースが選択されることと、FP32 の経路が実行されることは別である。SM70 では FOUNDATION / DENSE / DIT / PIPELINE の定義が `gpu::compiled_backends` に届くこと、DENSE が Video Encoder の still-only 制約にも届くことを追う。現状の標準 build は SeedVR2 と RelayVSR を含む。標準の `tela_w4a4`、bench、validate まで SM70 に広げない。

## 3　本家との差分

[比較記録](evidence/phase-3b.3-8a/upstream.json)と[再計算コード](evidence/phase-3b.3-8a/upstream.py)。2026-12-13 JST に main を読取専用で照会し、タグ・追跡 ref を更新せず取得した。共通祖先は `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`。[旧調査](rebase-analysis.md)の main は `29465e3`、[Conv 取り込み台帳](upstream-integration.md)の API 基準は [86971e1](https://github.com/sfumato-ai/tela/tree/86971e180abe7de497b12c3e2086f2e1e2c603c0)、今回の main は [f4f5c68](https://github.com/sfumato-ai/tela/tree/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b)。比較の区間を分けた。

| 領域 | 86971e1 → f4f5c68（13 commit、10ファイル） | 共通祖先以降に本家で進んだ内容と移行判断 |
| --- | --- | --- |
| Pipeline | [encode.cpp](https://github.com/sfumato-ai/tela/blob/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b/native/src/models/h3/pipeline/encode.cpp) が split と stage 1 window の併用を専用 ValidationError で拒否し、単一窓化を表示。pack と dit_windowed の案内を修正 | 本家の spec/probe は supports_dials と supports_prompt_refs も設定。将来の取込み時は標準の値を新しい組立関数に移し、SM70 は明示拒否。窓の案内と検査を独自に書く必要はない |
| Codecs | codecs.cpp、stages.h は変化なし | [eval_codec_retention](https://github.com/sfumato-ai/tela/blob/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b/native/src/models/common/codec_retain.h) と prompt stream の device guard / drain が既にある。独自常駐判定を増設せず、将来この方針を照合。prompt-only 参照を VAE 入力と混同しない |
| Loader | dit_weights.cpp、Qwen weights は変化なし | 本家では condition bias に dial 加算と BF16 丸め。Refiner と condition への BF16 指定は残存。Qwen #299 の INT8 embedding・途中 tap は現 fixture の BF16 行読出しには不要 |
| Sampler | dit_sampler.cpp、common/sampler.* は変化なし。windowed は通知文のみ | 本家にも StepHistory と staged 更新、dial_shift の配置がある。fork の dit_step.cpp へ移した更新を重ねて復元しない。新 Request field を無視しない |
| Turing | [#343](https://github.com/sfumato-ai/tela/commit/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b) は blas_sm75.cu の BF16 GEMM tile、ゼロ・小値変換、int4_common.cuh の rank 32 補正を更新 | #235 由来の ldmatrix 等を SM70 へ転用できる根拠はない。状態型も異なる。#285 で廃止された finalize_moments は再作成不要。Conv API は既に -4 で追従 |
| Build | CMake 変更なし。#344 は Windows の .cu.obj 発見と demangle 不可時の警告を追加 | [標準 CMake](https://github.com/sfumato-ai/tela/blob/f4f5c6826248d4812e9b5c1dc8a3da10e865e13b/native/CMakeLists.txt) には tela_cli_support、Ideogram4、SM75 ソース、任意の roofline が既にある。CLI 支援用の独自 target は不要。SM70 の抽出対象と本家の新依存を区別 |

共通祖先から双方が変更したパスは53。起点と API 基準、起点と現行 main の `git merge-tree --write-tree --name-only` はいずれも同じ15件が競合した。8件は Conv 2ファイル、Codecs、Video Encoder、Qwen、DiT sampler と windowed、plan/make。2件は pack と modulation の試験、5件は CI・規約・文書。自動結合される CMake、ModelSpec、Request、profile も機能公開や配置の意味を再確認する。これは端点の3方向比較で、rebase の再生結果や統合後のビルドを検証したものではない。
