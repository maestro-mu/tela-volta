# Phase 4F.1C の再現と検算

[報告](../../phase-4f.1c-report.md) ・ [実験用コード](../../../../../scripts/volta/eros/) ・ [入力分割](split.json) ・ [変換台帳](ledger.json)

## 計測対象と入力

- 基点 `f39b485e21f3b87d5bd78c9c5598e6245e9b3e30`。製品変更と回帰試験は `2402332b1dc9bc755543bc123a53295c897e3fd1`。校正・初回短尺 W8・修正前 W4 は基点、修正後の短尺 W4・全尺は修正版。修正対象は W4 専用。W8 の短尺両方と全尺の主条件2方式は [4E](../phase-4e/README.md) の MP4 と SHA-256 を照合する。
- sweet の Tesla V100 PCIe 32 GiB、SM70、driver 580.196.07、CUDA 12.9、GCC 14、Release。既設の 1Cat `d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2` の clean tree を使用。標準 Python 3.14 と、既設の PyTorch 2.10.0+cu126、NumPy 2.5.4、Pillow 13 のある Python を使い分けた。FFmpeg、ffprobe、libx264、drawtext が必要。
- [4F.1B の環境変数](../phase-4f.1b/README.md) に加え、`TOY` は 3B.3-8D の既存 `run/toy.mp4`。固定 T2VA のテキストは 4E と同じ CRLF、マグ・tokenizer は LF。既存の許可済み非マグ Ref2VA 固定 Request がないため、船の既存映像の第0フレームを 320×192 に中央クロップし、参照付きの既存経路に通す。船のテキストは校正時だけ構図を近景に変える。校正の2入力と評価の船は同じ題材であり、独立した3場面ではない。マグの画像・テキスト・ノイズ・保存 Request を校正に使わない。
- 実験対象のファイルは sweet 内の新しい非公開作業ディレクトリに置く。原本の SHA-256 は [4F.1B](../phase-4f.1b/inputs.sha256) と照合する。原本は読取専用 mmap で開き、GPU へ読み出す。PyTorch の非書込 NumPy 警告は CPU のビュー生成時に出た。元のビューへの書込みは行わない。

## 手順

この版の Git 追跡ファイルを LF で `source/` に展開する。コマンドはその親から実行する。Python の最適化は無効にする。ディスクの空き、他ジョブ、関連プロセスを確認する。実測開始時の空きは約82 GiB。大型ビルドと GPU 試験を同時に実行しない。個々の GPU ジョブは既存の [locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) を用いる。これは `/tmp/tela-volta-phase2a.lock` の非待機排他と実行前後の稼働確認を行う。

```bash
set -euo pipefail
umask 077
mkdir tmp private public logs
ln -s "$PWD/source/native/assets" assets
lab4=$PWD/source/scripts/volta/eros
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export lock=$PWD/source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
export CHECKPOINT MODELS FP64_PYTHON SAFETY FIXTURE TOY CUTLASS FMHA
mkdir -p "$HOME/tela-phase4f1c/review"
REVIEW=$(mktemp -d "$HOME/tela-phase4f1c/review/$(date +%Y%m%d-%H%M%S).XXXXXX")
export REVIEW
sed -i 's/\r$//;s/$/\r/' source/native/tests/fixtures/volta_t2va.txt
source source/docs/volta/optimization/evidence/phase-4f.1b/lab.sh
export PYTHONPATH=$prior:$lab
sha256sum "$CHECKPOINT" "$SAFETY/inputs.safetensors" "$FIXTURE/short-request.safetensors" >inputs.sha256
diff -u <(cut -c1-64 "$lab/inputs.sha256") <(cut -c1-64 inputs.sha256)
sha256sum -c inputs.sha256 >before.log
cmake -S source/native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS" -DTELA_VOLTA_FMHA_ROOT="$FMHA"
cmake --build build --parallel 4 --target tela-cli test_volta_w4a16
python3 "$lab4/relink.py"
compile "$lab/inspect.cpp" -o inspect
compile -shared "$lab/probe.cpp" -o probe.so
locked python3 "$lab4/inputs.py"
locked "$FP64_PYTHON" "$lab4/convert.py" 4 >logs/convert.log 2>&1
locked "$FP64_PYTHON" "$lab4/convert.py" >>logs/convert.log 2>&1
python3 "$lab4/assemble.py" >logs/assemble.log 2>&1
locked build/test_volta_w4a16 --linear
locked python3 "$prior/experiment.py" small
```

`convert.py` は全体を作り直さず、完了した射影を `private/converted` に1組ずつ残す。既存の組は seed、原本の各成分、split、コード、入力 RMS、保存値のハッシュを再検査する。実測では4組で一度終了し再開した。中断後は引数なしの変換から再開できる。ハッシュ不一致なら停止する。検査途中の一時ファイルは再使用しない。ファイルを新規作成して閉じ、再読込検査、製品 schema 検査、原本照合を経て、同じファイルシステムの別名へ上書き不可で確定する。別の GPU・BLAS・SVD 実装でのバイト一致は仮定しない。

```bash
bash "$lab4/series.sh" short >logs/short-run.log 2>&1
# 短尺を確認。異常時は長時間の測定を保留する。
bash "$lab4/series.sh" first
"$FP64_PYTHON" "$lab4/pairs.py" mug dense spark_cache
bash "$lab4/checks.sh"
bash "$lab4/series.sh" observed
bash "$lab4/series.sh" repeat
bash "$lab4/series.sh" pressure
python3 "$lab4/summary.py"
python3 "$lab4/verify_input.py"
sha256sum -c inputs.sha256 >logs/verified.log
python3 "$lab4/export.py"
```

修正前の失敗を再現する場合は、別のビルドに基点の `w4.cu` と修正版のテストを組み合わせて `--linear` を実行する。短尺の初回失敗記録は `private/before/short_{boat,mug}_w4`。修正版だけの再測定では初回失敗記録との比較を省略する。実測では初回ペアごとに再生検査後すぐに `pairs.py` も実行した。通常計測の開始から終了までは `run.py` の親プロセスで monotonic clock を使い、約20 ms 間隔の NVML PID・デバイス使用量、プロセス RSS の最大値、swap を採取する。観測版は `relink.py` で計測用コピーだけを再コンパイルする。各演算の status 転送と同期を含み、性能集計から外す。

## 記録の読み方

- `integrity.log` は同じ入力一覧を用いた開始前と全工程後の SHA-256 照合。`before.sha256` と `after.sha256` はそれぞれ修正前と修正後のバイナリである。`movies.csv` の `short_*` は `private/`、それ以外は `$REVIEW/` からの相対パス。復号結果は短尺を `short.json`、全尺を `decoded.json` に記録した。同じハッシュの複製は1回検査した。
- `reserve*.json` の CUDA 使用可能量は byte、NVML は MiB。別プロセスの全域書込み後に小さい方の空きから通常 Dense W4 の PID ピークを引く。512 MiB 未満なら CLI を起動せず終了する。CLI が開始したときの予算拒否、OOM は別の結果として扱う。`mug_retry_*` は解放後の通常 W4、`mug_rollback_*` は通常 W8 への切戻し。

- `cal_{t,r}.csv` は主射影に入る FP32 の RMS、絶対最大、非ゼロ絶対最小を各 step ごとに記録。列別二乗和の実体は非公開。各入力の全行を合算し、平方根を取って smooth を決める。変換台帳の `weight` は保存した値を展開して元座標に戻した全要素の誤差。独立検算は CPU FP64 の [4F.1A oracle](../phase-4f.1a/oracle.py) を使う。
- `projections.csv` と `outliers.csv` は W8 の短尺両入力の各 step から8行、計128行。固定列は 0,1,7,8,31,32,255,256 と端を含む等間隔64列の和集合。各射影種別で実装差と再量子化差の相対 L2・絶対差最大、重みの相対 L2・絶対差最大を選んで全列を追加検算。添字は0起点。`scope=both` の `max_sample` 0–63 は船、64–127 はマグ。`strict_batch` は128行全体の status。Strict 拒否は合格に含めず、別の Diagnostic 実行で値を調べる。
- `*-warnings.csv` は各演算の警告の和集合。-1 は Condition と Refiner。MLP の chunk は同じ step・block・演算内で0から数える。各演算直後の2語を取得して、Condition からの累積 OR を製品の残留 status と照合した。`fc2-floors.csv` は短尺の6桁の入力統計と BF16 係数から復元した近似値。最初の不合格までは修正前の出力と直接比較した。
- `short-analysis.log` は初回失敗後の再解析。初回失敗、CRLF、コメント修正前、BLAS 4スレッドの個票は当時の記録で、修正済みコードだけの再実行では生成されない。`convert.log` は初回4組と再開時の同じ4組、最終組と終了結果を抜粋した。
- `*-stats.json` の入力は各項の要素数と SHA-256。連続する7個の映像・音声ノイズは順に step 間の入力。`*-latent.csv` は scheduler 後、音声倍率補正前の FP32 全要素。誤差の分母は W8。音声の `decoded_scale_max` だけを4で割った。`*-hidden.csv` は短尺の各 block の全行。異なる Attention 方式同士の距離を W4 の誤差には用いない。
- `*-media.json` は両原本・左右版のストリームと復号後のハッシュ、音声両チャネルの RMS、絶対値1以上の PCM 値数、完全無音の100 ms 区間数、各フレームの PTS とサンプル連続性検査後の終端差。領域別の隣接フレーム絶対差と二階差は8 bit RGB 単位。湯気や物体の動きも含む。視聴による採否判定とは別に扱う。
- `stages.csv` は観測版。区間中のサンプルがない場合は空欄。設定時の `check` と実ロードの `load_check` はそれぞれファイルを開いて形式とテンソルを検査する。`load`、`load_check`、`load_rest` の和が DiT ロード。`text` は Vision 込み、`video_encode` では同時に生きている重みも数える。デバイス全体と対象 PID の値を区別する。

## 公開記録だけでの検算

このディレクトリで `python3 -B verify.py` を実行する。Python 標準ライブラリと同じリポジトリの測定用スクリプト・4F.1B の比較対象を使用する。スクリプトは LF に揃えて SHA-256 を取る。計測コード、全射影のキーと変換条件、Strict 棄却、同じ入力での比較、通常3回の時間とピーク、動画台帳の整合を検査する。原本との再比較・復号には sweet のファイルが必要。メディアと生テンソルは非公開。

実測時は短尺の途中で指数補正を入れ、全尺観測前に `codecs_fp32.cpp` の計測用コピーへ stage 境界と音声倍率の記録を追加した。再現用コードはこの最終版。短尺だけは古い観測版のため個別の VAE 境界と倍率出力がない。短尺の音声は既存 H3 の倍率4を用いた。通常版のバイナリはコメント修正後の再ビルドでも一致した。実測は first → 回帰試験 → observed → repeat → pressure の順。各測定の開始終了時刻は同一ホストの monotonic ns で記録した。
