# H3 の分割実行 v1

[Phase 1 の実測と比較結果](volta/distributed/phase1.md)

通常の `tela render` と公開 C ABI v5 は引き続き利用できる。この CLI は単一ホスト上でのファイル受け渡し用。A と C は SM70、B は SM70 で検証する。Modern の実機検証・転送・課金制御は別工程。

## 入力と生成物

| コマンド | 読むもの | GPU で行う処理 | 保存先 |
| --- | --- | --- | --- |
| `prepare` | prompt、任意の画像1枚、DiT ファイルの SHA-256 とヘッダ、Qwen3-VL INT8、Tokenizer、画像がある時だけ Video VAE | 文章・画像条件の符号化。CPU で pack、乱数と schedule を確定 | Request と `job.json` |
| `denoise` | Request、`job.json`、登録済み DiT 1本 | Refiner と全 DiT ステップ。SM70 は FP32 状態、W8A16 | 最終 AV と `result.json` |
| `decode` | AV、両 JSON、Video VAE、音声があれば Audio VAE | FP16 動画復号後に FP32 音声復号 | FFmpeg による MP4、任意の生データ |

v1 の登録プロファイルは Eros-Max orthfix INT8、Dense、CFG1、shift 12/3。CUDA Graph、Spark、reuse は off。通常生成と同じ LCM または `res_multistep` の全 schedule を使う。生成音声付きの T2VA と Ref2VA のみを許可する。LoRA、DWD、窓分割、複数段、始終フレーム、マスク、負のプロンプトは対象外。B では入力・サンプラー・段数・CFG・シフトを指定できない。

## sweet での再現

[SM70 の固定依存](SM70.md#build)を使う。作業ディレクトリには空きのあるディスクを選ぶ。Git アーカイブの場合もビルド元の完全な SHA を `TELA_SOURCE_REVISION` に設定する。A と B は同じ SHA を使う。保存済みの実測ジョブをそのまま再生する場合は対応する実装コミットをチェックアウトしてビルドする。文書の更新で HEAD が進んだ場合もジョブに記録した SHA は変えない。

```bash
set -euo pipefail
umask 077
export PATH=/usr/local/cuda-12.9/bin:$PATH
src=$PWD
work=$(mktemp -d "$HOME/tela-distributed.XXXXXXXX")
mkdir "$work/tmp" "$work/job"
export TMPDIR=$work/tmp
ln -s "$src/native/assets" "$work/assets"
cmake -S native -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DTELA_TESTS=ON -DTELA_SOURCE_REVISION="$(git rev-parse HEAD)" \
  -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat"
cmake --build "$work/build" --parallel 4 --target tela-cli test_split test_engine_request
ctest --test-dir "$work/build" --output-on-failure --no-tests=error -R '^(split|engine_request|volta_latent_cli)$'
cd "$work"
run() {
  python3 "$src/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py" "$work/build/tela" "$@"
}
models=$HOME/ComfyUI/models
fixture=$HOME/tela-phase3b3-3/fixture
dit=$models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
video=$models/vae/minimax_h3_video_vae_fp16.safetensors
audio=$models/vae/minimax_h3_audio_vae_fp32.safetensors
opts=(--checkpoint "$dit" --models "$models" --sampler lcm --steps 8 --cfg 1
  --shift 12/3 --spark off --reuse off --audio generate --lora none
  --quant dit=int8 --quant text=int8 --quant vae-video-enc=fp16 --quant vae-video-dec=fp16
  --cuda-graph off --encode-cache off --prompt "@$fixture/prompt.txt"
  --ref "$fixture/reference.png" --seed 703033 --size 320x192 --frames 22)
run prepare "${opts[@]}" --output-request job/request.safetensors
run denoise --request job/request.safetensors --checkpoint "$dit" -o job/av.safetensors
run decode --latent job/av.safetensors --video-vae "$video" --audio-vae "$audio" \
  --raw-dir job/raw -o job/out.mp4
```

`--checkpoint` には実ファイルのパスを渡す。`--models` は A の他のファイルの探索に利用する。B はプロファイルに登録した SHA-256 に対して DiT 全体を照合する。C は VAE をそれぞれ独立に照合する。CLI から任意のダイジェストを指定する機能はない。モデル名やパスを JSON から開くこともない。プロファイルの対応表は [split.cpp](../native/apps/tela/split.cpp) を参照。

比較スクリプトには Python 3.11 以上を使う。通常のレンダーを別途1回実行して比較する場合は、同じ作業ディレクトリで以下を実行する。`--capture-dir` は新しいディレクトリを指定する検証用オプションで、生成物に受領記録は付かない。

```bash
run render "${opts[@]}" --capture-dir ref -o full.mp4
python3 "$src/scripts/verify_h3_split.py" ref job > comparison.json
```

## ファイル契約と再試行

- 1ジョブ1ディレクトリ。途中のファイルは `.partial` ディレクトリに書く。SHA-256、形状、値を確認してからファイルを公開し、最後に JSON を公開する。既存出力と競合した場合は失敗する。中断で残った一時ファイルや JSON のない生成物を成功扱いしない。停止を確認後に別の新規ディレクトリで最後に検証できた境界から再開する。C で失敗したら、検証済み AV と両 JSON を保持して新しい出力パスと必要なら新しい `--raw-dir` で C だけを再実行する。
- JSON は CLI が作る形式のまま保持する。ジョブ ID は Request の SHA-256、seed、モデル、コミット、形状等の記録から導出する。受領記録は完全性照合用で、発行元の認証は別途必要。Request は入力由来の機密データとして扱う。v1 ではジョブディレクトリとモデルを処理中に書き換えない。
- Request は既存 v1 の27項目。CFG1 は内部規約の無効値 0 として復元する。レイアウトの行マップと計画は segments、positions、tags から再構成する。通常の v2 読み書きは維持する。分割時は無条件分岐、拡張レイアウト、非ゼロ clean、マスク、未対応制御情報を拒否する。初期値と各 step noise は保存値を使い、B で seed から再生成しない。単一ファイル 1 GiB、ヘッダ 64 KiB、RGB 3 GiB を分割実行の上限にした。
- `tela_av_latent_v1` の video は F32 `[24,T,H/16,W/16]`。audio は F32 `[32,2,audio_t]`。音声は `take_latents` で倍率を戻した状態で、C はそのまま受け取る。時間方向は `vae::decode_frame_count` を利用し、H3 の生成可能なフレーム数に限定する。24 fps、音声は40 Hz の tick 数×800、32 kHz ステレオ。SM70 は全サンプルを FFmpeg へ渡し、映像の長さで切り詰めない。
- 旧 AV はジョブ記録のない別ディレクトリに限り `decode --legacy` で復号できる。映像のみなら `--audio-vae` を省く。音声テンソルがあるときだけ必須。旧形式ではファイルの出所とモデルの組み合わせを事前に確認する。音声なしの通常 SM70 生成は引き続き非対応。

## Modern への引き継ぎ

Phase 2 で承認を得た後、同じソース SHA の別ディレクトリで CUDA 13.x、`-DCMAKE_CUDA_ARCHITECTURES=120`、`-DTELA_SOURCE_REVISION=<同一SHA>`、Release、`--target tela-cli` を指定する。Volta の CMake ルートやバイナリを混ぜない。構成は [native/CMakeLists.txt](../native/CMakeLists.txt) の実装による。

- CMake 3.28 以上、CUDA runtime、cuBLASLt、Threads、同梱 CUTLASS と cpp-httplib 等を使う。CMake 3.31 以上では特殊化した `_120a` 単位に `120f-real` を設定する分岐がある。1Cat と SM70 固有の Linear、Attention、Convolution 実装は対象外。任意の codec_gazer は B の入力要件に含めない。CLI 自体は他機能のコードもリンクする。
- `engine::Options::stage` は検証前に設定する。B は `pipeline/modern.cpp::resolve_options` でチェックポイント解決後に戻り、`H3Pipeline::stage_configure` と `stage_weights` で codecs、conditioning cache、text prefault を省く。`read_split` の検証後、`adapt_modern_text` は F32 の文章のみ BF16 に最近接偶数丸めし、変換後に非有限値があれば失敗する。既存 BF16 は維持する。通常の Modern `render --request` の入力規約は変えない。
- B は推論時の CC 120、INT8、最大 32 GiB を確認して既存の `model::prepare` と `model::render` に渡す。プランが予算に収まらない場合は B のみ失敗させる。SM70 の W8A16 に対して Modern は W8A8 で、Dense の内部 attention 精度は実際の GPU profile で確認する。元ファイルを変更しないので SM70 比較にも同じ Request が使える。
- 承認後の最小試験はこの短尺の Request と job.json を使った B の置換と sweet での C。Eros-Max のロード互換性、実カーネル、常駐数、ピーク、driver、速度と品質は未確認。別 GPU の合否にビット一致を流用しない。AV の相対 L2・cosine・最大絶対誤差、RGB の PSNR・SSIM と時間方向の連続性、音声の有限性・聴感・同期を測り、許容値は別途合意する。
