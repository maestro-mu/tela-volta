# Phase 3B.3-7　静止画1枚からの Native Ref2VA

2026-12-13 JST、`maestro-mu/tela-volta` の `feature/volta-ref2va`。開始は `8de1848ae919c4177506fdf0395e05799113ccd0`、実装終端は `e46ef089eabffe4f6874bd9093aa6584be7a0825`。本家の API 調査基準は `86971e180abe7de497b12c3e2086f2e1e2c603c0`。以後の証拠と文書の commit は実測バイナリの版と区別する。[実行・照合手順](evidence/phase-3b.3-7/README.md) に過去の比較対象と再実行用コマンドをまとめた。

## 判定と確認方法

**Phase 3B.3-7 の機能的完了候補。** 通常の `tela render --ref` と C ABI v5 の両方が、文章と静止画1枚から音声付きの動画を生成できる。sweet の Tesla V100 32 GiB で通常 CLI を2回実行し、640×1152・141フレームの MP4 がバイト単位で一致した。全処理は 452.5427 / 453.1494 秒、device 全体のピークは 28,427.8 MiB。比較に使った過去の固定条件だけが ComfyUI 由来で、今回の推論は両 Encoder も含めて Native で完結する。

**依頼者による視聴と成果物レビューは未了**。既存の数値保留を維持する。Phase 3B.3-8 の着手、main への統合、release tag の作成は行っていない。

### 本人確認用の動画

sweet の `/home/mune/tela-phase3b3-7/run/release.mp4` が通常 CLI の1回目。2回目は同じディレクトリの `release_00001.mp4`。同所の `release-strip.png` は先頭から最後までの5フレーム、`release-crop.png` は70番の等倍中央部。Git に媒体・テンソル・重みを含めていない。

sweet に接続できる Windows の PowerShell で次を実行すれば、ユーザー自身の Downloads に取得して再生できる。別名保存が必要なら先に変数を変更する。

```powershell
$clip = Join-Path $env:USERPROFILE 'tela-3B3-7-mug.mp4'
scp sweet:/home/mune/tela-phase3b3-7/run/release.mp4 $clip
Get-FileHash -Algorithm SHA256 $clip
Start-Process $clip
```

照合する SHA-256 は `bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af`。sweet の再生環境があれば `ffplay -autoexit /home/mune/tela-phase3b3-7/run/release.mp4` でも確認できる。

赤いマグと持ち手の形、テーブル、湯気、画角の安定、静かな室内音と雨、声・音楽の混入や音割れを確認してほしい。コンテナの時刻検査だけでは、内容に即した同期や聴感は判断できない。

## 変更した入口と共有範囲

開始時点では [通常 CLI が画像を拒否](evidence/phase-3b.3-7/before.log)し、保存 Request と同時に渡した参照は無視していた。画像を読む既存の CLI と `tela_inputs` を使い、同じ DensePipeline の中で次の経路を選ぶ。実行例は [SM70 手順](../../SM70.md#single-image-ref2va)、実際の引数は [env.sh](evidence/phase-3b.3-7/env.sh) と [C API テスト](../../../native/tests/volta/ref2va_api.cpp) にある。

| 入力 | 処理 |
|---|---|
| 文章だけ | T2VA。画像用の Encoder は呼ばない |
| 文章と静止画1枚 | RGB24 の `sheets[0]`、`sheet_count=1`、`window_mask=0`。旧 `sheet` と幅・高さでも可。CLI が両方を設定する場合は同じポインタ・寸法を要求 |
| 保存 Request | 従来の latent 出力。保存済み BF16 文章を読むときだけ FP32 へ拡幅。CLI 引数の確定時と SM70 入力検査で生の参照との競合を拒否 |

参照はクリップ全体の条件。単画像出力を表す `supports_image` は false を維持した。RGB24 の領域長は C ABI にないため、呼び出し側が連続した幅×高さ×3 バイトを render 終了まで保持する。各辺は 1–32768。空ポインタ、count の矛盾、非有限・負の面積指定、出力の32画素整列違反、非対応の latent 形状を拒否する。`--ref reference.png:320x192` は面積指定で、元画像の比率に沿って32画素単位に合わせる。入力と出力の解像度は独立している。

`checked()` で構成を検査し、画像があるときは `check_input()` で INT8 DiT・文章、LCM 8 step、Graph OFF を要求する。試験は CFG1、shift 12/3、Dense、audio generate。ABI の cfg_scale は 0–1 でガイダンス無効。映像 Encoder は既定 FP16 で明示 INT8 を拒否する。複数参照、動画・音声参照、先頭・末尾固定、窓指定、CFG2、LoRA、Spark、reuse、Prefix KV、W4A16、参照編集、Native Audio Encoder は対象外。画像出力や先頭フレーム固定、文章中の Picture 表記だけで参照入力を代替する処理はない。

### Codecs、所有権、解放

- 現行の `Codecs::encode_prompt` から `fit_vision_sheet`、`Codecs::encode_sheets` から `engine::encode_sheets` を切り出した。modern と SM70 は [同じソース](../../../native/src/models/h3/sheets.cpp) で Lanczos による入力整形、scratch の計画と VAE 呼び出し、浮動小数点の参照 latent 化を行う。modern の複数画像・窓・prefix の制御は元の所有者に残した。
- `run_conditioning_and_pack` には modern の Model、重みの常駐管理、窓、制御入力、Codec の依存がある。SM70 の [既存 Pipeline](../../../native/src/models/h3/pipeline_dense.cpp) は同じ `engine::geometry`、`Cache::refresh`、`engine::pack` を使う。画像専用の別 Pipeline は追加していない。
- `DenseCodecs` は `Fp32Encoder` と tokenizer を所有する。modern の BF16 Encoder は別の静的型。整形済み画像が所有する RGB を `Picture` が一時参照し、`format_sheets` と `format_clip` を通す。Vision の出力と DeepStack 特徴を LM に渡し、FP32 の TextStates、tags、keep、vision_rows を所有する Prompt を返す。W8A16/W16A16 と FP32 加算を維持した。
- `Codecs::finish_encode` / `finish_decode` が担う寿命管理は SM70 では同期とスコープで行う。Vision と LM は別々に完了し、画像付きは `Impl::run` の scope guard、文章のみは成功時の `release_gpu` で解放。Video Encoder は FP16 の共有 `vae::Encoder` と Arena を1回の miss だけ所有する。SM70 Conv と既存の stream drain を使用する。文章と画像を並列に処理する callback は設定していない。
- 参照は FP32 のまま Request に渡す。DiT は全50ブロックを常駐させて8 step 実行し、host に video と正規化済み audio を返して解放。次に `vae::Fp16Decoder`、最後に FP32 Audio Decoder と Arena を使う。stage 間の先読み・同時常駐は無効。device guard、転送完了待ち、既存の数値検査、C API の例外境界を維持した。DiT、sampler、noise、kernel は変更していない。
- `tela_get_audio_latent` は既存の仕様どおり空を返す。公開出力は video latent、RGB24、stereo PCM。内部の audio latent は検証時だけ `denoise` の返り値を記録した。公開 ABI の拡張はない。

### Cache の識別と失敗時の扱い

独自の文章専用 PromptCache を削除した。`model::conditioning_identity` を共有し、解決済みの checkpoint、モデル群、Text Encoder、Video VAE、tokenizer のパスと精度を含める。成功した configure ごとに Encoder・Cache を入れ替え、weight generation を進める。同名 checkpoint の運用中の上書きを監視する機能はない。変更後は再構成する。

| 部分 | `Cache::compute_piece_digests` に渡す情報と再利用 |
|---|---|
| 画像 | identity、枚数、順序、入力寸法、VAE と Vision それぞれの処理寸法、RGB 全バイト。面積指定は処理寸法に反映。prompt の編集だけなら再利用可能 |
| 文章 | 画像 digest、prompt、出力寸法とフレーム数、既存形式の版、FP32・5120、backend `volta-a16/vae-fp16/lanczos`、weight generation など。画像変更時は Vision も再生成 |

`Cache::refresh` は部分ごとに更新するため、render 内の候補にだけ実行する。encoder callback は呼び出し時に渡し、入力 view を cache 内に残さない。全段成功後の move で公開する。失敗時は直前の有効な cache が残る。hit でも host 側の候補コピーが発生する。OFF 時は空の候補で bypass し保存しない。新しい永続 cache を設けず、BF16 blob 形式も変えていない。破損・dtype・backend・generation の検査は既存の共有テストを使う。

## 固定入力と短尺の照合

[13ファイルの SHA-256](evidence/phase-3b.3-7/inputs.log) を照合した。DiT は `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`、Qwen3-VL 32B INT8 ConvRot、Video VAE FP16、Audio VAE FP32、同梱 tokenizer。保存済みの赤いマグの PNG と英語6節の prompt を使用した。CLI の `@file` は末尾の LF を取り除くので、Bash の `IFS= read -r -d ''` で読み、LF を含む525バイトをそのまま1引数で渡した。C API は同じファイルをバイナリで読む。モデル取得、外部 Encoder の呼び出しは行っていない。

320×192、22フレーム、24 fps、seed 703033。全尺も同じ seed と [9個の knots](evidence/phase-3b.3-7/env.sh) で LCM8 を実行した。最初の比較は `--encode-cache off`。通常版の [CLI](evidence/phase-3b.3-7/final-cli.log) と [C API](evidence/phase-3b.3-7/final-api.log) で、[Phase 3B.3-6 の条件 D](evidence/phase-3b.3-6/short.json) と同じ MP4 を出力した。以下の SHA-256 は比較したバイト列を区別して記載する。

| 境界 | SHA-256 |
|---|---|
| 入力画像の RGB24 | `98075bd4b8fe4c5786a883e829a54aa65fdd9ae329c9cc52efa1e4ad26433f75` |
| FP32 TextStates [180,5120] | `f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c` |
| Video Encoder の出力 [1,24,1,12,20] | `035f33611d7c39e6c240ea5f464d5575335212deedf431ca0d41f9e786cf61ea` |
| pack 後の参照 [60,96] | `792712e17f9326f91863e721a2b47b611fb3667bd1d79bdf03517b25d6e6beaf` |
| Request ファイル全体 | `f30b3c4ef24a683b369fb0552381eb8a77ed29487850b880b121e88f8563e58e` |
| 最終 video latent | `7cd9531e05299482d1fec4b0ab57598091ec642d8d22d8d010cd104f0402d1fa` |
| 最終 audio latent | `5e1605504670b1326f1c2ccb3d063ce0558ddf274405e65016ed3ae257171e92` |
| 圧縮前 RGB24 | `0ea83845286434bef4e42080cacdd9bb82f760c600d1da25638a721aa2b21aa5` |
| 圧縮前 stereo FP32 PCM | `c8d7df7f559b91c45e6809a36d7003e147282cb5744355ddb690cd4b22ef1196` |
| MP4 | `e60092db71d5b92160b7b56f49738c7cbf7fc859480284dc9fd4f0467f50504f` |

中間比較には同じ Release オブジェクトを GNU ld の `--wrap` で再リンクした。[CLI](evidence/phase-3b.3-7/short-cli.log) と [C API](evidence/phase-3b.3-7/short-api.log) 両方で [Request、25個の中間・最終ファイルと MP4](evidence/phase-3b.3-7/short.log) を `cmp` した。1-step 比較は通常の8 step の最初の prediction・latent と参照を D-one と照合した。8 step の全 prediction・latent、参照、抽出した block、head、embed、attention scales、refiner 出力も D-eight と同じ。ホスト上の参照は前後のハッシュ、デバイス上の参照は終了時の readback で確認した。

[行構成](evidence/phase-3b.3-7/rows.log)は Vision タグ62行のうち実特徴60行を置換し、180行を保持。論理順は文章 [0,180)、参照 [180,240)、音声 [240,314)、映像 [314,734)。`layout::regroup` 後は文章、音声74、映像420、参照60の順で `engine_row[180]=674`、参照は [674,734)。位置、tags、初期・各段の noise、shift と sigma 列が Request ごと一致した。`assign_modulation` の異なる時刻数は初回2、以降3。C API で400 block、8回の device x0、6個の stage 通知の順序を検査し、latent は24×7×12×20、出力は22フレーム、音声は32 kHz の2チャンネルで各29,600サンプルだった。

### ピーク報告の回帰と修正

Encoder の解放後だけでメモリを読むと、短尺の `tela_outputs.peak_bytes` が過小になる。新しい試験を修正前のライブラリに対して実行すると [21,757,820,928 バイトの報告で失敗](evidence/phase-3b.3-7/peak-before.log)した。INT8 LM の全層の射影重みだけで 24,379,392,000 バイトが必要になる。既存の同期直後に `Fp32Trace::on_stage_done` で Vision と LM、VAE の解放直前にも使用量を記録し、修正後は 26,046,496,768 バイト。これは各時点の device 全体の使用量の最大であり、プロセス単独の連続計測とは異なる。先の映像・音声・Request の照合は修正後にやり直した。

## 全尺 Native Ref2VA

640×1152、141フレーム、24 fps、seed 703033。通常 CLI の独立した2プロセスを [profile_mem.py](../../../scripts/profile_mem.py) で起動した。両方とも Encoder は miss。生成結果の [ファイル SHA-256](evidence/phase-3b.3-7/release.log) は両回とも `bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af`。

[全尺の Request 比較](evidence/phase-3b.3-7/request.json) で保存版と異なるのは27項目のうち `text` と `cond_video` のみ。残り25項目は形状、dtype、バイト列が同じ。初期 noise、7回の step noise、sigmas、shift、positions、segments、tags、sampler を含む。Native の文章・画像条件は短尺と同一。30,950行の内訳は文章180、参照60、音声470、映像30,240行。参照の先頭は論理行180、engine 行30,890。各 step の時刻の個数は短尺と同じである。

[同一 C API engine の短尺→全尺→短尺](evidence/phase-3b.3-7/switch.log) では、解像度・長さの変更で文章が miss、画像だけ hit した。全尺の公開出力は640×1152、141フレーム、24 fps、stereo 32 kHz、各188,000サンプル。通常 CLI 2回、修正前の補助 CLI 2回、修正後の C API 計測版の計5本の MP4 が同一だった。3回の内部観測で video latent [1,24,42,72,40] と audio latent [1,32,2,235] もそれぞれ同じ SHA-256 になった。通常版 CLI には内部 latent を書き出す変更を加えていない。最後の短尺は先頭の短尺と RGB24、圧縮前 PCM、video latent がビット一致。3回とも render から戻った時点で device 使用量 1,016,987,648 バイト、pinned は0だった。

### 復号と技術的な媒体確認

[全フレームの SHA-256 と復号統計](evidence/phase-3b.3-7/media.json) を記録した。Native 2回の MP4、全141枚の RGB24、AAC 復号後の全 PCM が一致した。両ストリームとも開始 0、長さ 5.875 秒。H.264 は 24 fps、AAC は32 kHz stereo。各フレームの表示時刻は映像が理論値から最大 0.34 µs 未満、音声はサンプル位置と一致した。音声は公開出力の各188,000サンプルに対し、FFmpeg で AAC を末尾まで展開すると各188,416サンプル。両方式に同じ416サンプルの余りがあり、PCM の比較とハッシュにはこの末尾も含めた。

| 比較項目 | 今回の Native | 保存済み ComfyUI conditioning ＋ Native DiT / 復号 |
|---|---:|---:|
| 異なるフレーム数 | 141 / 141 | 141 / 141 |
| 隣接フレームの RGB 絶対差の平均（0–255） | 0.9074 | 0.8932 |
| PCM RMS | 0.008206 | 0.008499 |
| PCM 絶対ピーク | 0.250804 | 0.290906 |
| PCM の非有限 / 絶対値1以上 | 0 / 0 | 0 / 0 |

保存結果を分母とした相対 L2 は video latent **0.362625**、audio latent **0.135254**、PCM **0.389920**。PCM の Pearson 相関は **0.921879**。RGB は **PSNR 18.8064 dB、SSIM 0.786701**。[計算方法](evidence/phase-3b.3-7/compare.py) は FFmpeg の RGB24、全画素の MSE とピーク255、SSIM は各色・各フレームで 7×7 一様窓、母分散、境界3画素を除いた平均とした。この比較は異なる Encoder からの出力差を測っている。

- **映像**　全141枚を復号し、先頭を0とした 0 / 35 / 70 / 105 / 140 番の strip、70番の中央 320×320 の等倍 crop を両方式で比較した。赤いマグ、右の丸い持ち手、濃い飲み物、木のテーブルと固定画角は安定しており、湯気が上へ動く。人物、全黒のフレーム、目立つ色飛びや大きな形状崩れは確認しなかった。Native の隣接フレーム平均絶対差は最小 0.256、最大 1.358。単純な絵の参照は光沢のある実写風の質感に変わる。窓枠と机の位置には比較対象とのずれがあり、背景は指示の deep focus よりぼけている。
- **音声**　両方の5.875秒を16 kHz モノラルに変換して試聴した。弱い雨に似た連続音に、中盤で短く連なる水音が重なる。声、歌、はっきりした音楽やクリッピングは認めなかった。遠い雨だけを期待すると水音が目立つ。原音 stereo での音場、映像と同時に再生したときの印象は本人の判断を要する。技術確認と品質承認を分けた。

### 時間とメモリ

sweet の Tesla V100 PCIe 32 GiB、SM70-only Release。[主測定の JSON](evidence/phase-3b.3-7/release-memory.json) と [内部時刻](evidence/phase-3b.3-7/release.log) の対象は `build-sm70/tela`、SHA-256 `dbd68349145d46a3729a080d71419b3d51329fec5995b78694658b1c8f0634d6`。1回目と2回目を cold / warm と呼ぶのはツールの区分で、OS のファイルキャッシュは消去していない。既存の常駐サービスは停止せず、待ち数、health、GPU の利用状況を共通 lock 内で前後に確認した。

| 端から端までの処理 | 1回目（秒） | 2回目（秒） |
|---|---:|---:|
| プロセスの起動から終了まで | **452.5427** | **453.1494** |
| Vision ＋ LM | 2.8415 | 2.8487 |
| 参照 Video VAE、モデルの準備・解放を含む | 0.2546 | 0.2334 |
| conditioning 全体 | 3.0962 | 3.0822 |
| 共有 Request の pack | 0.3394 | 0.3260 |
| DiT load | 2.1147 | 2.1157 |
| うち weight upload | 1.7007 | 1.6985 |
| denoising 8 step | 412.9906 | 413.3619 |
| DiT 呼び出し全体 | 415.2905 | 415.9193 |
| 映像 decode | 31.4752 | 31.4658 |
| 音声 decode | 0.6822 | 0.6922 |

段階別の値には包含関係がある。2回の平均は 452.846 秒。[Phase 3B.3-3](phase-3b.3-3-report.md) の T2VA 448.9132 / 449.1740 秒より平均 3.80 秒、固定 Request Ref2VA 449.8042 / 449.9380 秒より平均 2.97 秒長い。後者には Encoder 生成時間が含まれない。[Vision/LM 単体](phase-3b.3-6-report.md) 約2.874秒、[Video Encoder 単体](phase-3b.3-5-report.md) 約0.059秒はロードや前処理の範囲が異なる。単体の合計から実用時間を推定していない。

| `profile_mem.py --repeat 2` | 1回目 | 2回目 |
|---|---:|---:|
| 起動前の device 使用量（MiB） | 931.8 | 931.8 |
| プロセス VRAM ピーク（MiB） | 27,496 | 27,496 |
| device 全体ピーク（MiB） | 28,427.8 | 28,427.8 |
| host RSS ピーク（MiB） | 19,942.12 | 19,941.71 |
| swap ピーク / VRAM 残留（MiB） | 0 / 0 | 0 / 0 |
| 書き込み（MiB） | 2.85 | 2.85 |
| major fault / 孤児プロセス | 0 / 0 | 0 / 0 |

32,768 MiB に対する device の観測上の余裕は 4,340.2 MiB。プロセスに 50G の RAM 上限を指定し、2回目の書き込みは指定した上限（10 MB）以内。書き込みは OS のプロセス I/O 統計で、SSD の物理書き込み量までは分からない。RSS ピークは反復で増えず、終了時の残留も見られなかった。長時間稼働する任意のサービスの無漏洩までは結論できない。

### 内訳を取った補助実行

[ピーク報告の修正前の計測版](evidence/phase-3b.3-7/initial-binaries.log) は `1a88782` の Release オブジェクトを使用した。[2回の wall](evidence/phase-3b.3-7/native-memory.json) は 452.0461 / 452.8533 秒。[境界ログ](evidence/phase-3b.3-7/native.log) によると `tela_open_ex` は 0.2963 / 0.2980 秒、`write_output_media` は 0.9932 / 1.0375 秒。前者は engine を開く時間で、後続の重み転送は各段階に入る。Vision 本体は 0.1605 / 0.1559 秒、LM 転送開始から initial までは 2.2084 / 2.2087 秒、initial から readback までは 0.3887 / 0.3874 秒。2回とも全尺の video / audio latent の SHA-256 と MP4 が一致した。

| 8 step の wall（秒） | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 修正前計測版 1 | 51.247 | 51.538 | 51.660 | 51.590 | 51.647 | 51.566 | 51.519 | 51.618 |
| 修正前計測版 2 | 51.504 | 51.678 | 51.697 | 51.753 | 51.695 | 51.597 | 51.604 | 51.635 |
| 修正後 C API 全尺 | 51.592 | 51.763 | 51.797 | 51.718 | 51.810 | 51.732 | 51.602 | 51.602 |

境界での `cudaMemGetInfo` と `os::currently_pinned_bytes` の例を示す。補助実行1回目の値を MiB に換算した。pinned は Tela が追跡するホストのページ固定量のサンプル。全期間の絶対最大値や OS 全体のロック量までは測定していない。

| 観測点 | device 使用量（MiB） | pinned（MiB） |
|---|---:|---:|
| render 入口 | 965.9 | 0 |
| Vision 完了 / 切替 | 1,979.9 → 973.9 | 64 → 64 |
| LM readback / 文章処理の終了 | 24,839.9 → 967.9 | 64 → 0 |
| VAE encode 終了 / conditioning 完了 | 1,169.9 → 967.9 | 408 → 0 |
| DiT 内の観測最大 / 戻り | 28,153.9 → 969.9 | 0 → 0 |
| video decode 戻り / audio decode 入口 | 6,753.9 → 1,331.9 | 64 → 0 |
| audio decode 戻り / render 終了 | 1,331.9 → 969.9 | 64 → 0 |

CUDA の device 内部サンプルと `profile_mem.py` のプロセス別・GPU 全体のサンプルでは採取時刻と集計方法が異なる。両 Encoder と DiT の同時常駐を避け、最も重い DiT の前に両 Encoder 用の大きな領域が解放される。

## 失敗時の動作と回帰

### C API と cache の試験

[CLI の失敗試験](evidence/phase-3b.3-7/cli.log) は13通り。欠落・破損画像、ゼロ寸法、複数枚、窓指定、動画、音声、Graph、先頭固定、CFG2、保存 Request と画像・動画・音声の各競合を拒否し、出力を残さなかった。[C API の統合試験](evidence/phase-3b.3-7/lifecycle-final.log) では、異常時にフレーム・latent・音声を返さず、次の成功でエラーが消えることも検査した。

| 同じ engine で変更した条件 | 観測した結果 |
|---|---|
| 初回と同じ画像・文章を旧 sheet 入力で指定 | 文章 / 画像とも hit。圧縮前 RGB、PCM、video latent が初回と一致 |
| 文章のみ変更し、その後元に戻す | いずれも文章 miss、画像 hit。戻した結果は初回と一致 |
| 同じファイルから読んだ同一ポインタの RGB 先頭1バイトを変更 | 文章・画像とも miss。生成結果が変化。画像名やポインタだけで判定しない |
| 画像の面積指定を160×96相当に変更 | 両方 miss。元に戻して初回結果に一致 |
| checkpoint のパス変更、続いて tokenizer の不正な reload | 再構成で両方 miss。失敗した reload 後は元の設定で hit。許可済みの同一重みへの別名で検査し、別の実重みへの切替は未実施 |
| 1 GiB の予算、誤った入力・未対応設定 | 明示失敗し、設定を戻して同じ engine で生成。別の [pipeline 試験](evidence/phase-3b.3-7/pipeline.log) で24 GiB 制限と保存 Request の retry も検査 |
| 文章のみ→静止画1枚→文章のみ | 前後の文章のみの結果が一致。画像を戻した時も初回と一致 |
| 更新候補を作った後、DiT の3番目の block 通知で cancel | 未完了の候補は公開されず、`tela_free_vram` 後に直前の正常な入力で hit |

INT8 以外への実モデル切替は検証していない。`quant=text=bf16` のこの構成でのエラーは、該当モデルが存在しないため。共有の `text_precision`、`engine_cache`、`model_blob_store` で FP32 と BF16、backend、generation、破損や並行読み書きの処理を検査した。SM70 の画像 cache は engine 内のメモリだけを使うため、破損したディスク上の画像 cache の読み込み経路は存在しない。

[Vision](evidence/phase-3b.3-7/cancel-vision.log)、[LM 転送](evidence/phase-3b.3-7/cancel-upload.log)、[LM 実行](evidence/phase-3b.3-7/cancel-lm.log)、[Video Encoder](evidence/phase-3b.3-7/cancel-vae.log)、[Video Decode](evidence/phase-3b.3-7/cancel-video.log)、[Audio Decode](evidence/phase-3b.3-7/cancel-audio.log) は呼び出しを観測し、転送3回または kernel 起動5回の直後に公開 `tela_cancel` を呼んだ。各ケースで出力を破棄し、`tela_free_vram`、同一 engine で miss から再計算、hit で再利用、解放と close を実行した。全12回の成功時の RGB と PCM が短尺基準に一致した。中断は協調的で、特に audio decode の実行中に受けた要求は処理から戻った時点で反映される。進行中の kernel が即時停止する契約はない。

### ビルド・安全性・未実施範囲

[構成・ライブラリと revision](evidence/phase-3b.3-7/provenance.log) を保存した。sweet 上の CUDA 12.9.86、GCC 14.3、CMake 4.2.3。1Cat / CUTLASS は指定 revision の clean tree。GPU は共通 lock と稼働確認の下で直列実行し、重い build を重ねていない。ディスク上の作業領域と ccache を使い、最大4並列とした。

| 検査 | 結果 |
|---|---|
| [SM70 Release](evidence/phase-3b.3-7/build.log)、[C ABI](evidence/phase-3b.3-7/identity.log) | 指定 target を build。v5、既存21 exports を起点と比較して一致。公開ヘッダーを維持 |
| [CPU](evidence/phase-3b.3-7/cpu.log)、[V100 L0](evidence/phase-3b.3-7/l0.log)、[Encoder L1](evidence/phase-3b.3-7/encoder-l1.log) | 12/12、10/10、1/1。skip なし。[Video Encoder lifecycle](evidence/phase-3b.3-7/vae.log) も実機で実施 |
| [Hot spill](evidence/phase-3b.3-7/spills.log) | SM70 の223件、hot 0、従来の許可済み cold 2 |
| Vision L0 | [memcheck](evidence/phase-3b.3-7/memcheck.log)、[initcheck](evidence/phase-3b.3-7/initcheck.log)、[synccheck](evidence/phase-3b.3-7/synccheck.log) のエラー0、[racecheck](evidence/phase-3b.3-7/racecheck.log) の hazard 0 |
| lifecycle の memcheck | [Video Encoder](evidence/phase-3b.3-7/vae-memcheck.log) と [C API の VAE 中断→retry→hit](evidence/phase-3b.3-7/leak.log) はいずれもエラー0、報告されたリーク0バイト。後者は `--launch-count 256 --leak-check full` に限定 |
| [Host ASan / UBSan](evidence/phase-3b.3-7/asan.log) | [対象ソース](evidence/phase-3b.3-7/host.sh) に計装。text_precision、engine_cache、C API 短尺を実行し、報告なし。MP4 も通常版と一致。静的リンクした依存全体や CUDA device コードの計装は対象外 |
| [style](evidence/phase-3b.3-7/style.log) / [perf](evidence/phase-3b.3-7/perf.log) | `--diff` なし、テスト込みの strict と perf lint で規則違反0。構造的重複の参考表示2組は残る。差分の空白と JSON も検査 |

modern の最初の target 指定は、依存先の [既存 Attention で SM75 の命令制約により失敗](evidence/phase-3b.3-7/modern-order-only.log)した。生成済みのコンパイルコマンドで対象だけを実行し、[変更した共有処理、CLI、テスト、関連 Qwen を含む18オブジェクト](evidence/phase-3b.3-7/modern.log) を確認した。C++ は警告をエラー扱い、Qwen CUDA は SM75 / SM86。modern の全体 build、リンク、実機実行、Windows、全 Pipeline の racecheck / synccheck、複数 GPU、未対応の参照 Graph は合格範囲に含めない。

### 保存済みの固定 Request

同じビルド場所で起点と実装終端を比べると、`test_volta_ref2va_request` はファイル全体が同一だった。過去の -3 と -6 の別ビルドでは ELF の `.text` は一致し、実行ファイル全体の SHA-256 は異なる。今回は省略せず [全尺を eight モードで再実行](evidence/phase-3b.3-7/fixed.log)した。`full-request.safetensors` を入力に、8段階の prediction と latent を含む25ファイルすべてが [-3 の実測](evidence/phase-3b.3-3/full-tensor-comparison.json) とビット一致した。この再実行は通常の数値方針を使っており、strict の判定は維持する。固定版の媒体比較には、この同じ latent から過去に復号した MP4 を使った。

### Toy boat の T2VA

実装終端の通常版で文章のみ、seed 702026、640×1152、141フレーム、LCM8、既定の cache 設定で実行した。[プロセス全体](evidence/phase-3b.3-7/toy-memory.json) は **449.8290秒**。過去2回の平均から +0.7854秒（+0.17%）。プロセス VRAM 27,454 MiB、device 全体 28,385.8 MiB、RSS 19,914.38 MiB、書き込み 4.72 MiB、swap・VRAM 残留・孤児ゼロ。過去の VRAM と同じ範囲で、実用上の大きな速度低下は観測しなかった。最終版の通常 T2VA は1回の測定であり、小さな差の有意性は評価しない。-6 の449.4954秒は当時の最終修正前の測定だった。

- [同一オブジェクトでの内部照合](evidence/phase-3b.3-7/toy-observed.log) で FP32 文章 [91,5120] の SHA-256 は `8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770`。全尺 video / audio latent とも [-3 の基準](evidence/phase-3b.3-3/t2va-tensor-comparison.json) にビット一致。
- [既存の入力生成テスト](evidence/phase-3b.3-7/toy-request.log) を最終版の Encoder と pack にリンクし、inputs と Request を -2 の保存ファイルと `cmp` した。両方が一致し、Request の SHA-256 は `c8ad4e4a6bce95b89ed8287e7964a7fa69370d7e80907dae222759d798e76e76`。
- [通常 CLI](evidence/phase-3b.3-7/toy.log) と計測版の MP4 は `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`。[全141枚の RGB24、復号 PCM、コンテナ](evidence/phase-3b.3-7/toy-media.json) は過去の基準に一致した。5枚の strip、等倍 crop とモノラル化した音声も確認した。


## 引き継ぐ判断

[3B.3-3 と -3.1](phase-3b.3-3.1-report.md) の Refiner strict は未達。[Video VAE Encoder](phase-3b.3-5.1-report.md) の対 ComfyUI relative L2 は **0.002647150 > 0.002**。Block49 の旧 raw / row / LSE も未達。Official golden は未取得。[Qwen Vision / LM](phase-3b.3-6-report.md) の外部互換性は判定基準未設定。これらの既存の閾値・結果を変更していない。同一経路でのビット一致は異なる Encoder 間の合格基準には使わない。

事前の Simplicity、Maintainability、Extensibility 監査では、Request と raw 参照の競合、文章のみの cache、部分更新、旧 sheet との整合、型と対応精度の境界が指摘された。CLI / Pipeline の両方での拒否、cache 候補の一括反映、共有の画像処理と型別の所有で対処した。実装後の見直しではピーク報告の問題を修正した。新規の公開 API、恒久的な診断用のファイル出力、独立した Ref2VA エンジンは増やしていない。

| 項目 | 今回 | 3B.3-8 への引き継ぎ |
|---|---|---|
| `pipeline_dense` / `registry_dense` | T2VA と Ref2VA は同じ DensePipeline に入る。公開 CLI と C API も共通 | modern の Pipeline、registry との二重管理を解消。precision と capability の選択を backend に限定 |
| `trajectory` | 既存の参照行、FP32 DiT、sampler をそのまま使用 | 独立した loader、常駐計画、block・step 制御、sampler と重み管理を共通化 |
| `carve_weights` / `MappedEmbeds` | FP32 LM の配置と必要な埋め込み行の読出しを維持 | 共有 loader / residency との接続、所有と view の寿命、転送中断と再計画を検証 |
| PromptCache と Codecs | 独自 PromptCache を廃止。identity、fit、sheet encode、Cache、pack を共有 | 型別 owner は残る。FP32 状態を保ったまま共通の prepare / finish と失敗時の commit に集約 |
| CMake | 画像処理の同一ソースを両 build に登録。実データ依存の C API 試験を追加 | Volta の早期 return、`tela_engine`、共有ライブラリ、CLI、テストの重複定義を整理し、ABI・install・license を再検査 |

3B.3-7 の正式承認には依頼者のレビューと視聴判断を要する。プロジェクト全体の完了には、さらに [3B.3-8 の構造的完了](implementation-plan.md) が必要になる。
