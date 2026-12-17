# H3 分割実行 Phase 1 実測報告

2026-12-17 JST、sweet の Tesla V100-PCIE-32GB、CC 70、driver 580.196.07、CUDA 12.9.86、GCC 14.3.0、CMake 4.2.3、SM70 Release。

**同一ビルドで一体生成と A → B → C の Request、AV、RGB24、ステレオ PCM が全バイト一致した。** 旧 CLI の Request 再生と C API の中断・再試行も通過した。検証対象は短尺の再現性とモデル依存の分離。ネットワーク転送、異種 GPU の精度、速度改善は未測定。

- [ビルドと CLI の再現手順](../../DISTRIBUTED.md)
- [全テンソルの shape、dtype、実バイト数、SHA-256](comparison.json)
- [各実行の計測値、受領記録、バイナリ識別情報](stages.json)

## 分岐と測定条件

`git fetch` 後の `origin/feature/volta-optimization` は `99cb8307ab7ea80867a9d9ee32d4056ff9e7dd76`。既存の `feature/distributed` はなかった。Windows の専用 worktree で同名ブランチを作り、sweet の `~/tela-distributed.bfxvi9JS` に LF のアーカイブと差分を展開した。他作業の worktree、ビルド、モデル、GPU 設定は変更していない。各実行は既存 `locked.py` のサービス稼働状況・GPU 使用量確認と `/tmp/tela-volta-phase2a.lock` の排他下。重いビルドと GPU 計測を分離した。

| SHA | 内容 |
| --- | --- |
| `5642c36` | 復号の共通化と単独 CLI。旧 AV の復号試験はこの変更の開発ビルドで実施 |
| `634ebe9c2c7c1d7636bb877532e8760d8c6cbb4f` | 同一バイナリの一体レンダー1回と分割実行、公開 API、旧 replay、再復号 |
| `f1a2732995e43827affca483e46f9d6b72a2f903` | 保存済み NFE の確認、未使用の既定 schedule ログの除去、公開直前の再照合、確保量の上限と CLI 拒否試験を追加。分割のみ再検証 |

一体レンダーの `--capture-dir ref` は pack 検証直後の Request、既存 writer による AV、圧縮前の RGB と PCM を副次保存した。A と B は同じコードの CLI。B は `bwrap` で通常の home を隠し、読取専用の CLI と DiT、ジョブディレクトリだけを home 内に公開した。C は CLI、ジョブディレクトリ、VAE だけを公開した。各工程は `strace -f -qq -e trace=%file` を使用。A では DiT、Qwen、Tokenizer の3ファイル、画像・prompt、Video VAE の読取を確認した。Audio VAE は開かず、DiT の GPU ロード前に戻った。B で Qwen、Tokenizer、VAE、元入力へのアクセスは0件。C は Request、DiT、Qwen、Tokenizer を開いていない。B と C のネイティブ実行ファイルは通常 CLI でもあり、他工程のコードもリンクしている。

固定入力は既存の赤いマグ1枚。画像 SHA-256 は `fedc5b65b2987e09797a979c5f04020c2bb309cc8a3a96d33583025b16b486fa`、prompt は `bddd32637ed4a236f79031b15a0f8d7461a39e6b91a2e248eaa3418741519771`。seed 703033、320×192、要求22フレーム、LCM 8段、CFG1、shift 12/3、Dense、DiT W8A16、INT8 text、FP32 状態、生成音声。Graph、reuse、Spark、encode cache、LoRA は off。T2VA は CPU pack 往復で確認した。今回の実機一体比較は Ref2VA のみ。

## 比較

| 内容 | バイト数 | 結果 |
| --- | ---: | --- |
| Request v1 | 5,436,975 | ヘッダ2,048 Bを含む27項目すべて一致 |
| AV v1 | 170,968 | ヘッダ216 B、video 161,280 B、audio 9,472 Bが一致 |
| RGB24 | 4,055,040 | 22フレーム全画素一致、22枚のハッシュは互いに異なる |
| 32 kHz PCM | 236,800 | 各チャンネル29,600サンプル、全59,200値有限かつ一致 |
| MP4 | 39,836 | H.264 + AAC、ハッシュも一致 |
| job.json / result.json | 1,097 / 1,153 | 最初の分割ジョブの受領記録。時刻計測等は比較対象外 |

Request の text は F32 [180,5120] で3,686,400 B、cond_video は [60,96] で23,040 B。video は [24,7,12,20]、audio は [32,2,37]。初期値・初期ノイズ・clean に加えて、追加ノイズは7組、映像1,128,960 B、音声66,304 B。mask は両方0 B。9個の sigma と layout、tags、sampler、各 scalar はファイルに含む。`layout::regroup` が再構築する行対応は CPU テストでも検証した。動画は24 fpsで0.916667秒、音声は0.925秒。SM70 の既存 FFmpeg 経路は末尾の差を切り捨てない。通常と分割で一致した。

## リソース測定

最初の同一ビルド。コマンド全体を `time.monotonic`、RSS は子プロセスの `ru_maxrss`、VRAM は約150 ms間隔の `nvidia-smi` デバイス全体を測定した。各回の直前・終了後は764 MiB。サンプリング値は瞬間最大値を見逃し得る。内部ピークとプロセス単位の値は [計測記録](stages.json) に分けた。

| 実行 | 壁時計 秒 | 内部処理 ms | VRAM MiB | 最大 RSS KiB |
| --- | ---: | --- | ---: | ---: |
| 一体 | 13.865 | encode 3,041.62、sample 8,032.79、decode 1,912.60 | 24,948 | 20,287,088 |
| A | 94.862 | encode 3,034.60、pack 8.37 | 24,948 | 1,112,832 |
| B | 99.539 | sample 8,526.03 | 20,856 | 20,182,444 |
| C | 28.626 | decode 1,636.11 | 6,012 | 817,576 |

分割の壁時計合計は約223.03秒。A と B で各20,197,375,632 Bの DiT を全面照合し、C は5,207,808,496 Bと605,254,808 Bの各 VAE を照合する。ファイルアクセス追跡、起動、入出力も含む。B の実際のサンプリングは8.53秒なので、短尺では照合のコストが支配的。ハッシュキャッシュは今回導入していない。比較対象の一体レンダーではこの追加の照合を行わない。将来は読み取り専用モデルの事前登録と改変検出を組み合わせて償却できるか検討する。

最終実装 `f1a2732` の分割再実行は A 94.727秒、B 99.327秒、C 28.495秒。B は `source=request sampler=lcm nfe=8 shift=12/3` を出力し、実測ステップ数と照合した。Request、AV、RGB、PCM、MP4 は先の基準と再び完全一致した。実測ファイルの `job` が初回、`verified` と `A2/B2/C2` が修正後に対応する。入力や重みを変更せず、同じ保存済み基準を使用した。動作確認後の GPU 使用量は開始前と同じ764 MiBで、ロックを解放した。

## 互換性と失敗経路

- 分岐元の CPU CTest は15/15、変更後は16/16、skip 0。追加した `split` は F32→BF16 の偶数丸め・符号付きゼロ・丸めオーバーフロー・非有限値、既存 BF16 の無変換、AV の型・形状・メタデータ・切断・末尾余剰・音声なしを検査する。`engine_request` には生成音声つき F32 テキスト、非ゼロ clean の拒否を追加。`volta_latent_cli` はオプション衝突など20ケースを追加した。
- GPU CTest は `kernels_conv_prepare`、`volta_a16`、`volta_video_ops`、`volta_ref2va` の4/4、skip 0。全 GPU テストや新カーネルの測定は行っていない。CUDA カーネルの演算に変更はない。
- `render --request` は8.440秒で終了し、AV は分割 B と全バイト一致。`test_volta_pipeline --request-only` で公開 C API、未知フィールド拒否、FP32/BF16 の中断後再試行と解放を確認した。`nm -D --defined-only` による `tela_*` 21シンボルは分岐元と同一。公開 struct とヘッダは無変更。
- 複製したジョブで既存出力、受領記録の迂回、ハッシュ不一致、形式入替え、重複領域、過大ヘッダ、欠損 checkpoint、作成途中の出力を拒否した。改変テストの最初の試行では sampler の文字を壊したため名前の検査で先に失敗した。有限の video 値の下位ビットだけを変えた再試験でハッシュ拒否も確認した。
- 映像のみの AV は161,424 B。Audio VAE を公開せず復号して音声ストリームのない MP4 17,143 B を得た。RGB は一体生成と一致。音声付き旧 AV 13,062,112 B は 640×1152、158フレーム、24 fps、32 kHz stereo 各210,400サンプル、34.109秒で復号した。旧素材には同条件の基準 RGB/PCM がなく、数値同一性は短尺で検証した。
- `profile_mem.py --repeat 2` で保存 AV の復号のみ再実行した。両回とも RGB と PCM が一致し、GPU PID peak 5,248 MiB、swap 0、VRAM leak 0、孤児0。warm の書込量は4.36 MB。FFprobe による stream 検査、FFmpeg の全ストリーム読出し、5フレーム一覧と等倍 crop の作成まで行った。人による視聴・品質承認は含まない。
- `style_scan.py . --include-tests --strict` のルール違反0件。構造的重複の参考表示は残る。`perf_lint.py --strict` は0件。`check_spills.py ../build --strict-hot` は284エントリ、hot 0、許可済み cold 2。V100 で Modern の CUDA 演算は行っていない。GCC 14 の `-fsyntax-only` で SM70 定義を外した14個の C++ 翻訳単位が通った。CUDA 13 のコンパイル、リンク、SM120 でのロードと32 GiBへの収容は未検証。

## 実行コマンドと変更箇所

[再現手順](../../DISTRIBUTED.md)の `opts`、CMake 定義と次のコマンドを使用した。記録されたビルドと同一のバイナリを作る場合は上表の該当するソースを使い、Git アーカイブの CMake では `-DTELA_SOURCE_REVISION` を明示する。sweet には `build.sh`、`run.sh`、`final.sh`、`post.sh`、`repeat.sh`、`monitor.py`、`modern.py` とログを保存した。GPU 実行は既存のガードを使用する。

```bash
cmake --build "$work/build" --parallel 4 --target tela-cli tela \
  test_engine_request test_split test_volta_contract test_volta_pipeline test_volta_ref2va_api \
  test_volta_ref2va test_kernels_conv_prepare test_volta_a16 test_volta_video_ops \
  test_volta_spark test_engine_pack test_engine_geometry test_layout_regroup test_text_precision \
  test_text_states test_engine_cache test_sampler_oracle test_model_blob_store test_model_modulation \
  test_volta_vision_tokens test_volta_video_plan
CUDA_VISIBLE_DEVICES="" ctest --test-dir build -L cpu --no-tests=error --output-on-failure
guard=$src/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
python3 "$guard" ctest --test-dir build --no-tests=error --output-on-failure \
  -R '^(kernels_conv_prepare|volta_ref2va|volta_video_ops|volta_a16)$'
python3 "$guard" build/test_volta_pipeline "$dit" "$models" "$fixture/prompt.txt" api \
  "$HOME/tela-phase3a/build-phase3a/safety-fixture/inputs.safetensors" --request-only
run render --request job/request.safetensors --checkpoint "$dit" --models "$models" \
  --sampler lcm --spark off --reuse off --cuda-graph off --quant dit=int8 --quant text=int8 -o replay.safetensors
cmp ref/av.safetensors replay.safetensors
```

| `native/` 以下の変更 | 内容 |
| --- | --- |
| `CMakeLists.txt`、`apps/tela/{main.cpp,cli.h,render.cpp,split.cpp,split.h}` | CLI、受領記録、モデル照合、診断用副次保存、Modern の互換 CUDA ソース除外 |
| `src/engine/{options.h,engine.cpp,engine_internal.h,split.h}` | 内部 API だけに工程を渡し、モデル検証前に役割を確定 |
| `src/models/h3/{codecs_fp32.cpp,geometry.cpp,stages.h,split.cpp}` | canonical 復号、時間軸の共有、AV 解析、変換 |
| 同 `{options.cpp,pipeline.cpp,pipeline/volta.cpp,pipeline/modern.cpp,dit.h,dit_sampler.cpp}` | pack 後の保存、B の codec・prefault 省略、Modern worker の予算検査 |
| 同 `{request.cpp,request.h,dense_request.cpp,dense_request.h,trajectory.cpp,trajectory.h}` | 既存 Dense 検査を共通化、分割プロファイル検証、空の音声ノイズ数の確保前照合 |
| `tests/cpu/{engine_request.cpp,split.cpp}`、`tests/volta/latent_cli.cmake` | CPU 往復、変換、破損、オプション拒否 |

ほかに `scripts/verify_h3_split.py`、`docs/SM70.md`、`docs/DISTRIBUTED.md` と本報告・計測 JSON を追加または更新した。raw、映像、音声、重み、Request は sweet に保持した。RunPod 操作、モデル取得、外部へのデータ転送、push、PR、マージは実施していない。
