# 初期Ref2VA モデル要件 — Phase 3B.3-1

2026-12-13 JST。現行Native T2VAはEros-Max INT8と追加LoRAなしで動作確認済みである。初期Ref2VAも、対象checkpointを固定し、**追加LoRAを必須にせず `--lora none` を明示する**方針とする。これはファイル名からの推測ではなく、既存checkpointのheader metadata、配布元資料、追跡済み設定を照合した判断である。画像1枚・LCM8・DenseによるNative Ref2VAの動作や品質を今回実証したわけではない。

## 1. 固定する構成

| 項目 | 初期要件 |
| --- | --- |
| checkpoint | Eros-Max v1.0、8stepTurbo、Ref2VA orthfix、INT8 |
| file | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` |
| 過去full-file SHA256 | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| bytes | 20,197,375,632 |
| 入力/出力 | 通常の参照画像1枚＋文章、Native映像＋新規生成音声 |
| sampler/演算 | CFG1、LCM8 steps、Dense、FP32状態、W8A16 |
| 文章/Decoder | INT8 convrot Qwen3-VL、FP16 Video VAE、FP32 Audio VAE。file/hashはbaseline manifest参照 |
| hardware | Tesla V100 32 GiB、SM70 |
| 追加LoRA | 初期必須ではない。`--lora none`。対象モデルを変えた場合は再判定 |

## 2. 実checkpointのheader確認

sweet上の既存checkpointから、8 byteの長さfieldと97,496 byteのJSON headerだけを読み取った。合計**97,504 bytes**で、重みtensor payloadの読み取り、全体hashの再計算、GPUへのloadはしていない。file statのサイズは上記台帳と一致する。サイズとheader一致だけでは、全payloadの現在のSHAを再検証したことにならない。

| header identity | SHA256 |
| --- | --- |
| JSON header 97,496 bytes | `19e6cc1ab8f0bf0cc397d271aa58d75dd611c5ed320da3295824d4a4025f7bf3` |
| 長さfield＋header 97,504 bytes | `5b4b2e65a8cc8712ac1348475ef60a2de07b08216ed75289ce25cd65092f70ea` |

`__metadata__`の全9項目は次のとおり。

| key | value |
| --- | --- |
| `shape_merge_source_a` | `minimax_h3_ref2va_pruned_bf16.safetensors` |
| `shape_merge_source_b` | `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` |
| `shape_merge_alpha` | `1.0` |
| `shape_merge_subsystem_pattern` | `<default>` |
| `shape_merge_subsystem_source` | `a` |
| `shape_merge_output_dtype` | `bf16` |
| `shape_merge_stages` | `none(linear)` |
| `description` | `H3 LoRA merge (orthogonal=False, global_normalize=False)` |
| `ref2va_orth_patch` | `B25-49 mlp.fc1/fc2 orthogonalized vs Sulphur-3 (strength=1.0, source=minimax_h3_ref2va - minimax_h3_fl2va_pruned rank-256)` |

schemaは948 tensors、F32 208、BF16 324、I8 208、U8 208。映像と音声の出力重みを持ち、tensor名に独立したLoRA/adapterは見つからなかった。metadataの`shape_merge_output_dtype=bf16`はmerge段階の記録で、現在のcheckpoint全体がBF16という意味ではない。

このmetadataは、8stepTurbo由来の本体とRef2VA向け補正の適用記録である。rank-256という記載や`description`にLoRAという語があっても、実行時に別のLoRA fileを要求する宣言ではない。一方、headerの自己申告だけで品質・loader互換性を保証せず、以下の独立した設定・配布元資料も照合した。

## 3. 設定・配布元との照合

| 証拠 | 内容 / 限界 |
| --- | --- |
| [sweetのモデル台帳](https://github.com/maestro-mu/sweet/blob/0fdeeebbd6e0121bb97d180eca9052244d1c0a83/workflows/h3-image-erosmax-llamacpp-models.json) | 対象fileとSHA256がT2VA保存manifestに一致 |
| [sweetのモデル運用記録](https://github.com/maestro-mu/sweet/blob/0fdeeebbd6e0121bb97d180eca9052244d1c0a83/docs/h3-image-erosmax-llamacpp-2026-12-03.md#L49) | standalone full checkpointとして扱い、標準H3の4step Turbo LoRAを8stepTurbo本体へ重ねないと明記 |
| [追跡済みEros API設定](https://github.com/maestro-mu/sweet/blob/0fdeeebbd6e0121bb97d180eca9052244d1c0a83/workflows/erosmax-v1-orthfix-v100-api.json) | 対象checkpoint、参照画像、CFG1、生成音声を接続。LoRA/patch追加nodeなし。ただしEuler/simple8、NVFP4文章EncoderでありNative LCM8/INT8/Denseとは異なる |
| [固定revisionの配布元モデルカード](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/README.md) | 8stepTurbo版と追加turboを使うraw版を区別。v1ではLCMを含む設定を案内するが、このNative構成の実証ではない |
| [同一revisionの配布file](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors) | 公開LFS SHA256とsizeが履歴台帳に一致。モデル本体は取得していない |

sweetの根拠は保存済み・追跡済みの再利用設定と台帳であり、ComfyUIの個人履歴や私的生成物は使っていない。上記sweet commitは`0fdeeebbd6e0121bb97d180eca9052244d1c0a83`。台帳SHA256=`46cd53e8ccdb5893cd41845ddb5c855001af358493ac9c8e2125cb0a43518035`、API設定SHA256=`6328086a2b7aee34621a2373a730dedb34fad5bd7dbf95161917399a13053306`、運用記録SHA256=`f6c3b68d32e38700d34144010488346e37ae29a6b44eca1c5e03b99a9e920368`。

配布元snapshotは`e2411fbe43e7a4629e271aba9aad68fe3a5c0137`。モデルカード7,076 bytesのSHA256は`43ad266b8e414d419f69165ddfc699644194b1494052fc56624f4ca397aab8e4`。小さいmetadata/cardを読んだだけで、新規モデルは取得していない。

## 4. Tela presetとの関係

現行`native/presets/default.txt`はSingularity＋Pika向けで、Eros固有の必須LoRA表ではない。共有`engine/options.cpp::parse_with_auto_preset()`は明示checkpoint/presetがあると自動default presetを適用しない。`apply_lora()`は`none/off`でLoRAと自動preset由来countを消す（[固定source](https://github.com/maestro-mu/tela-volta/blob/d240ed5b636604ec6d0da3f10eb98e7d4a5e1c88/native/src/engine/options.cpp)）。

初期Ref2VAではcheckpointを明示し`--lora none`を指定する。標準pruned H3に追加するPika/4step Turboや、任意のmotion/realism LoRAをEros本体の必須要件へ転用しない。追加LoRA対応のために現行f32 Linearの拒否検査を解除する必要は、このモデル要件調査からは生じない。

## 5. 開発計画への反映と残るgate

追加LoRA演算を初期Ref2VAの前提Phaseへ昇格する必要はない。一般LoRA/branch/foldの共有化は後続機能として残す。別checkpoint・別preset・必須adapterが指定された場合は、そのsource/target/強度/適用方式を固定し、必要なLinear/head/bias/branch演算とOracleを実装計画へ追加する。

モデル要件を満たしても、現行SM70 Pipelineは参照・Visionを拒否する。Reference Conditioning、Video Encoder、Vision/LM/deepstack、FP32型境界、共有Pipelineへの接続は [implementation-plan.md](implementation-plan.md) の後続Phaseで必要である。画像1枚・LCM8・Denseの数値品質、生成品質、速度、V100 32 GiB適合、本人視聴は実装後のgateとして残す。
