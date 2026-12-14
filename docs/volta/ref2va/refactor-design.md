# 8A　H3 の統合設計

**既存の H3Pipeline に制御を戻す。** 選択はビルドごとに一度、実行可否は実機と checkpoint で確認する。[8A 当時の DensePipeline](https://github.com/maestro-mu/tela-volta/blob/21fb3911294cf699e92474e4b6081590ec9f6165/native/src/models/h3/pipeline_dense.cpp) は移行中の比較に使い、[8B](phase-3b.3-8b-report.md) で廃止した。設計の出発点は 8A。8C 前半は全尺約 450 秒に対する約 2 秒の許容を含めて依頼者承認済み。各段階の実施状況は[移行計画](refactor-migration-plan.md)を参照。

## 選択の根拠

[調査表](refactor-inventory.md)で、Engine の `Family` と `Pipeline` のインターフェース、Request と sampler 更新が既に両方で使われていることを確認した。差が大きいのは `H3Pipeline` が `model::Model` を値で保持し、configure 時の weight load、prefetch、decode scratch、heap 解放まで直接参照する点である。現在の SM70 は encode と denoise の間で所有を切り替える。単に factory を差し替えると未リンクの関数を参照し、同時常駐量も変わる。

| 案 | コード上の根拠 | 移行コストと性能リスク | 判断 |
| --- | --- | --- | --- |
| 1　既存 H3Pipeline へ型別に直接接続 | `pipeline.cpp::run_dit` は `prepare` と `render_windowed`、`decode_outputs` は Model の heap と Codecs の具体型へ依存 | 一括切替の範囲が大きい。誤った BF16 upload、LM と DiT の同時常駐、未対応の prefetch が起き得る | 最終形として採用。一括置換は見送る |
| 2　上位制御を段階抽出 | `pipeline/encode.cpp` の自由関数、`RenderState`、`Encoders`、`ConfigurePlan` に合わせて共通部分を戻せる | 各段階で両 caller と試験を更新する。比較期間は二つの入口が残る。実行中の二重所有を避けられる | **移行方法に採用**。既存 H3Pipeline を残し、移した側を同じ段階で消す |
| 3　Model / Codecs に overload を追加 | `dit_io.cpp` に実在する2型の実体化、`Fp32Encoder::encode` に入力別 overload がある | 局所変更は小さいが、型だけ足しても lifecycle と step loop は残る。全 Buffers の二重化は容量増 | 投影・入出力・型付き所有の境界だけに限定 |

## 移行後の呼出しと所有

```mermaid
flowchart TD
  E["CLI / C ABI v5 → Engine → registry"] --> P["H3Pipeline · configure / render / free / release"]
  P --> C["Conditioning · Codecs · Cache"]
  C --> R["Geometry → pack → Request"]
  P --> S["保存 Request の read と検査"]
  S --> R
  R --> L["Model · 重みの解釈 / 配置 / residency"]
  L --> D["prepare → render → evaluate → step_sampler"]
  D --> O["Codecs · 映像と音声の復号 / 結果の公開"]
  C --> T["型付きの Encoder / Decoder"]
  O --> T
  D --> M["Modern · BF16 hidden と既存 plan"]
  D --> V["Volta · FP32 hidden / A16 / compat Attention"]
```

順序は依存関係を表す。Modern の configure 時の先行 load、保存 Request の復号省略、SM70 の stage 順を維持する。

1. **入口**　`engine/registry.cpp` に family 登録を集約する。非搭載の family と export 本体への参照を登録単位で外し、既存の拒否理由を残す。SM70-only か Modern かは target の選択で決まる。H3 の能力表、`gpu::require_model`、`gpu::pick_block` はそれぞれモデルの出力契約、バイナリと GPU の適合、演算の受付を担当する。probe に CUDA 初期化を持ち込まない。
2. **実体の選択**　`pipeline.cpp` の private な H3Pipeline と `pipeline/internal.h` の値型を利用する。共通の設定・入力判定・段階遷移・成功時の確定は一つの呼出順に置く。両 build で必要な引数だけを `Options`、`RenderState`、`Request`、stream、cancel の型で受ける。具体的な重み準備・実行・解放は選択したソースに配置し、8B の SM70 では既存 `dense::denoise(Request)` を呼ぶ。標準だけの window、control、二段処理は標準の実行部に残す。両実装を常に参照する runtime 分岐は SM70 のリンクを壊すため避ける。
3. **設定**　`plan_configure` の action から必要な差分のみを構築する。SM70 では model 解析結果・世代・cache と codec owner を成功時に一緒に確定する。現行は sampler だけの変更でも世代が進む。Modern の keep/rebranch/reload と再設定失敗時の ready 状態を維持する。総入替えで二組の重みを持てない場合は旧 device で先に drain、失敗後は再設定まで render を拒否する。
4. **符号化**　`Codecs::Impl` の内側で build に合う具体的な Encoder / Decoder を所有する。既存の `Encoders` へ借用させ、`fit_vision_sheet`、`encode_sheets`、`Cache::refresh`、`engine::pack` を通す。SM70 は Vision → LM → Video Encoder → DiT → Video Decoder → Audio Decoder の順。文章だけなら Vision と Video Encoder を省く。Vision 特徴は LM の注入まで保持し、Vision の大きな作業域を LM に持ち越さない。LM 単独成功時は明示 release、画像・例外時は既存 guard で片付ける。
5. **確定と失敗**　`Cache::Result::encoded` は借用。SM70 は staged の寿命内で pack し、失敗・cancel なら破棄、成功時だけ公開する。既存の staged copy を増やさない。Modern の piece 単位の更新・任意の overlap は維持する。prompt の key は identity、blob 版、dtype、幅、backend、世代、行数指定、入力と各参照の digest を含む。別 backend の結果を hit にしない。pending future と uploader を先に drain し、stream 完了前に view の元や pin を捨てない。
6. **解放**　`free_vram` は再試行可能な状態を保ち、`release_vram` は device 切替と破棄用に分ける。後者は noexcept。graph と plan の無効化を pointer の変更より前に行う。callback の借用は呼出期間だけ。C API の error と cancel の解除は Engine に残す。

## 8A で固定する公開能力

内部の [pipeline.h](../../../native/src/models/h3/pipeline.h) の `ModelVariant` は出力契約の3通りを表す。動画には音声がある。静止画の**入力**可否は `supports_image` の意味に含めない。

| variant | 選択元 | 画像出力 | 動画 / 音声 | ControlNet | fps |
| --- | --- | --- | --- | --- | ---: |
| image_only | 標準の audio 無し | 可 | 不可 | 不可 | 0 |
| image_and_video | 標準の audio 有り | 可 | 可 | 可 | 24 |
| video_only | SM70 の対象 checkpoint | 不可 | 可 | 不可 | 24 |

`family().probe` と `Pipeline::spec` が同じ `model_spec` を使う。全種で H3、50 blocks、32画素単位、latent 24 channels。標準は `has_any_key` と実際の `weights.has_audio`、SM70 は裸の2キーを維持する。`check_control_options` の仮の検査用 spec は用途が異なり対象外。profile の `fp32_state` と実測した保存形式を優先し、SM70 の `precision.dense/sparse` に入る列挙値だけから演算を選ばない。

## 重みと状態を取り違えないための契約

[承認済みモデルのヘッダー集計](evidence/phase-3b.3-8a/metadata.json)は [入力ハッシュ](evidence/phase-3b.3-7/inputs.log) の Eros-Max と Qwen を対象に、値を読まず形式と寸法を分類した。

| 群 | 固定モデルの保存形式 | [標準 loader](../../../native/src/models/h3/dit_weights.cpp) の実行形式 | 8C の契約 |
| --- | --- | --- | --- |
| 主50層の4投影 | 200本 I8、各行 F32 scale | `plan_dit_residency → stream_dit_blocks → load_linear`。保存と target が一致し fold がなければ copy、条件付きで borrow 可能。異形式や fold では変換があり得る | 保存バイトと scale をそのまま使用。全ブロックの形式一致を検査 |
| Refiner 2層の4投影 | 8本 I8、計770,703,360要素 | Modern の計画は既定の BF16。常駐時 `load_linear`、退避時 `load_refiner_pinned → materialize_bf16_linear` で BF16 化 | 各ブロックの `formats.refiner[i]` と scale を保持。codes だけで 735 MiB → 1,470 MiB となる変換を回避。差は配置・scale・scratch を除く算術値 |
| condition_proj | BF16 5376×5120 | 同じ BF16 固定。今回の重みに I8→BF16 変換はない。別の I8 入力では変換対象 | `formats.condition` を独立して渡し、FP32 文章を W16A16 へ。状態型は維持 |
| LM と embedding | Q 投影50本 I8、埋込は BF16 151936×5120 | 標準の `load_host_layers` と `run_pass` は prefix、tap、readback の寿命も持つ | `MappedEmbeds` はファイルを借りて必要行を読む。投影群の codes、scale、融合順を `carve_weights` と照合。全埋込の FP32 複製を作らない |

[C1〜C3 の実装](phase-3b.3-8c-front-report.md)では `H3Linears` を列挙の正本とした。共通の `linear_format` と `verify_convrot_256` に加えて、SM70 では裸の root、comfy_quant の既知のバイト列、各行 scale の正値と有限性を要求する。Modern は従来の JSON 検査と overlay 解決を使う。C6 の Qwen は下記の配置を使う。

`linear::Weight` はポインタと形状の view。[WeightStorage](../../../native/src/models/h3/dit.h) が Heap、Weights、転送元に必要な所有権を保持する。`detail::Load` が I8 / scale をファイルから借り、変換分を転送完了まで host に保持する。AdaLN bias は `checkpoint::adaln_bias` で BF16 丸め後の float、Norm と patch/head 重みは BF16、patch/head の出力 bias は float。失敗時も stream を drain してから一時領域を破棄する。

[共通の配置](../../../native/src/models/h3/dit_weights_internal.h)はブロックごとの必要量を決め、指定した常駐数で view を割り当てる。[SM70 の計画](../../../native/src/models/h3/dit_fp32.cpp)では通常50常駐、診断時の tail は Ring の1〜2 slot。VMM 単位に切り上げた Heap、Slots peak、Workspace scratch、Ring を合計し、free、外部利用を差し引いた cap、既定1 GiB の余白を適用する。希望常駐数を満たさなければ拒否する。Modern の自動退避・graph・LoRA 計画は従来どおり標準の Model に残す。

`DitModel<State>` と `DitBuffers<State>` で hidden、文章の型を分け、[配置関数](../../../native/src/models/h3/dit_sampler_internal.h)を共有する。SM70 での condition 入力は Refiner 出力と領域を再利用する。FP32 Workspace は `nn::Ctx::measure` と主ブロック・Refiner の必要量を確認してから確保する。実行中に不足分を追加確保しない。

## 8C 後半の実行制御

[実測の範囲](phase-3b.3-8c-back-report.md)は SM70 の固定条件。Modern の分岐を残し、利用できる機能は従来の検査で決める。

- [共有評価](../../../native/src/models/h3/dit_execution.h)の `run_refiner` が condition、Refiner 各層、最終 Norm の順を決める。FP32 は W16A16、W8A16、動的スケーリング、FP32 accumulation と既存の数値検査を使う。標準の BF16 演算は標準の Model に残す。
- `modulation_at` は評価点の sigma と step を `assign_modulation` に渡す。FP32 は全 step を先に計画する。`evaluate` が `embed_layout_inputs`、block 群、`project_output` と速度変換を順に呼ぶ。`run_dit_blocks_eager` が50層の順番、常駐と Ring の分岐、lease の寿命と進捗の位置を決める。Modern の Graph、区間実行と capture は既存の経路に限定する。参照行は評価に参加し、生成 latent、noise、history は出力区間だけを使う。
- [共有 loop](../../../native/src/models/h3/dit_sampler_internal.h) が評価番号、substep、`step_sampler`、`StepHistory` を管理。Modern の CFG、window、cache と更新後通知は従来どおり。SM70 は更新前に同じ stream 上の FP32 X0 を callback 中だけ貸す。中断時は後続の更新と候補 cache の公開を行わず、転送・演算の完了を待って解放する。
- LCM と res_multistep は各8段で NFE=8。全尺生成部は 2,918,080 要素、1組 11,672,320 B。LCM は途中 noise が host 7組、device 1組、履歴0。res は途中 noise 0、前回予測1組。初回 d1 は null。次の更新に必要な履歴だけを保持する。初期 noise は両方に要る。
- `download_result` が未補正の映像・音声を [model::Result](../../../native/src/models/h3/dit.h) に戻す。DiT 内の audio sigma・速度変換と復号入力の倍率補正を分け、両 Codecs で `unscale_audio_latent` を1回だけ呼ぶ。倍率は `Request::audio_scale` に従う。標準の公開用コピーと診断ファイルも各自の値を補正し、Result を二重補正しない。SM70 では音声 latent を引き続き公開しない。
- [trajectory.cpp](../../../native/src/models/h3/trajectory.cpp) は Request の検査と固定 fixture の変換を担当する。診断と製品は同じ [FP32 呼び出し元](../../../native/src/models/h3/dit_render_fp32.cpp) から共有制御に入る。時刻、転送、status は完了後に `TrajectoryStats` として渡す。

## C6 の Qwen 配置と寿命

[weight_layout.h](../../../native/src/models/qwen3vl/weight_layout.h) の `Placer`、`walk_host_layers`、`walk_dense_layer` が投影、codes、scale、bias、Norm と view の並びを決める。FP32 の `LmPlan` は投影群ごとの形式とコピー元・先を保持し、mmap から必要な範囲を `PinnedUploader` で転送する。融合する投影の形式混在は拒否。Modern の prefix、tap、saliency の所有者は変更しない。

[EmbedReader](../../../native/src/models/qwen3vl/sequence.h) は [共通 metadata](../../../native/src/models/qwen3vl/embedding.cpp) を使い、必要行だけを mmap またはファイルから取得する。SM70 では BF16 行を読み、FP32 の演算入力へ広げる。画像特徴と DeepStack は共有の列処理で置換・注入する。画像付きでは Vision 転送と演算を完了し、重みと scratch を解放してから LM を配置。TextStates を読み戻し LM も解放する。文章単独では呼び出し元の解放境界を維持し、DiT と重ねない。

## 8D で統合したビルド

[標準ターゲット](../../../native/CMakeLists.txt) に共通ソースを置き、モデルごとに追加分を選択する。ビルド構成、実行可否、精度の選択は次の順で決まる。

1. CMake は CUDA のアーキテクチャを展開し、SM70 単独か Modern かを決める。`TELA_SM70` は内部の選択値。SM70 は CUDA 12.x、固定した外部ソース2組と限定列挙した kernel を使う。Modern の 120 系専用オブジェクト、Spark や LoRA は SM70 へ入れない。
2. `tela_gpu` は [compiled_backends](../../../native/src/gpu/capability.cpp) の根拠を持つ。SM70 は全段が常に揃うため `TELA_VOLTA_DENSE` のみを公開依存に伝える。DiT と Pipeline の内部ヘッダー、Encoder の静止画制限、テストが同じ選択を使う。Modern の cubin、PTX、exact、family は private。実行時は実機の Facts と Build で capability を検査し、[pick](../../../native/src/gpu/profile.cpp) が precision と residency を決める。
3. `tela_engine_deps` は H3 と利用可能な family を結線する。SM70 の `TELA_H3_ONLY` は registry.cpp だけに設定し、両方の ABI から未対応の family・機能を拒否する。`tela_engine_core_obj` で Engine の実装を共用し、C API は静的用と共有用に別々にコンパイルする。
4. 標準の `tela_add_test` は引数を受け取り、モデル指定が必要な `manual` を既定の CTest から分離する。配布の差は Modern の独立 W4A4 ライブラリと SM70 の外部ライセンス2本。[再現手順](../../SM70.md#build)を参照。

## 設計監査

規約の3観点を並行に確認した。Simplicity は3値の型と共通関数1個に絞り、個別キー検査を維持する。Maintainability は cache の確定点、再設定時の世代、旧 device での解放、音声倍率を移行条件にした。Extensibility は追加 family を自動登録せず、保存形式の群別計画と graph 無効化を条件にした。いずれも設計への判断であり、8B 以降の実装や検証の承認は含まない。
