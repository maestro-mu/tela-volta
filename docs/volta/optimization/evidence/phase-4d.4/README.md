# Phase 4D.4 の検算と再実行

[報告](../../phase-4d.4-report.md) ・ [製品経路の試験](../../../../../scripts/volta/dense/product/) ・ [4C.4 の比較元](../phase-4c.4/README.md) ・ [4D.3 の比較元](../phase-4d.3/README.md)

## 公開値の検算

このディレクトリで Python 3.10 以上の標準ライブラリを使って `python3 -B verify.py` を実行する。assert を使うので `-O` は不可。数値と単体計測だけの検算は `--numeric`。完全な検算では隣の 4C.4 と 4D.3 の個票、3B.3-7 の switch.log を読み、出力ハッシュ、試行数、経路、状態、scratch、計測順、CSV の行と集計、テスト結果、公開ファイルの SHA-256 を照合する。改行は LF に正規化する。原本からの再計算には sweet に保管した入力と出力が必要。

- [identity.json](identity.json) の base は製品と native test を確定したコミット。Git blob との照合は native 全体と profile_mem.py。Windows で作成した archive はテキストの CRLF を含み、比較には LF 正規化も使用した。バイナリ識別子は実行時のファイルに対する SHA-256。固定依存の clean-tree とライセンスの検査・転記は従来の CMake を維持した。
- [focus](focus.csv)、[edges](edges.csv)、[shapes](shapes.csv)、[real](real.csv) は順に 2、30、4、12 ケース。全行で policy と補正 head 数を記録。各ケース・policy に対し、Legacy と各候補を eager 同士と Graph 同士で比較し、さらに全 3 方式で eager と同じ Graph の 2 回目を比較する。計 7 行。packed は比較右辺が使うべき K 配置。FP16 は K を論理順で比較し、Q/V は同順の 32 bit 単位で比較する。指数と誤差情報、出力、自然対数 LSE、符号付きゼロ・NaN payload もビット比較する。各 diff 列は一致なら 0。
- pre_words は V 復元直前に比較した FP32 要素数。Graph 同士の比較で既存の attended イベント直後にテスト用 D2D コピーを差し込む。拒否時の未定義な中間結果、空形状、eager では 0。拒否時も最終公開値と status は比較する。保存済み 12 件では 4C.2B の step 2・7 × block 0/24/40/45/48/49 の 3 head ずつを使い、保存指数も照合した。
- [timing.csv](timing.csv) は計測外で各方式を 2 回 warm-up。通常と補正 15 head を別々に計測し、3 方式の開始順を毎回 1 つずらす。行数ごとに 6 周、30,950 行は 12 周。CUDA Event により attend の前から finished までを prepared と attended で区切った。独立した合成入力であり、CLI の試行には数えない。
- [normal.json](normal.json) は通常 CLI の時系列。ラベルの先頭は A が Dense、B が Spark 再計算、C が Spark Cache。2 文字目は L が Legacy、D が Demand、K が Demand-K。数字は反復番号。AK3 と CK3 は環境変数を解除して既定を検査した。wall は秒、stage は ms、VRAM は MiB、NVML の温度・クロック・電力等は最小・平均・最大。4C.4 と同じ profile_mem の親プロセスで計測した。
- [details.json](details.json) は通常版とは別の観測プロセス。4C.4 の relink.py と observe.cpp をそのまま利用し、製品ライブラリには観測機構を追加していない。観測器の pin は observer_host_bytes で区別する。[steps.csv](steps.csv) は step ごとの ms。status=0 は linear、attention、epilogue、warnings の全てが 0。[blocks.csv](blocks.csv) は GPU kernel ごとの区間和。区分は [4C.4](../phase-4c.4/README.md) と同じ。H2D、D2H、D2D、観測器の時間は処理時間の和から除く。[routes.csv](routes.csv) は指数補正と Spark の選択。観測版の nvprof trace で実際の full のテンプレート引数も検査する。
- [vram.csv](vram.csv) は観測版の約 20 ms 間隔の NVML 値。時刻を nvprof と対応付け、extract_tiles の 2 つ前、直前と直後の cudaMemGetInfo、最初の step イベント、最終 step イベント直後の同 API、denorm_pack_tiles 直前、最後の finalize_frames 直後、unnorm 直前、最後の同 API を区間端とする。文章・画像処理終了から参照画像の VAE、DiT 終了から映像復号、映像終了から音声復号までの解放・ロード区間は to_sheet、to_video、to_audio に分ける。NVML のプロセス別とボード全体の取得には時差がある。境界付近の解放待ちや前段の残存を含み得る。通常版のピークと混ぜない。GPU 全体には常駐クライアントが含まれる。
- [media.json](media.json) は通常版の全 MP4 を 4C.4 の同設定 1 本目とバイト比較し、それぞれ全フレームを RGB24、全音声をステレオ PCM float32 little endian に復号した結果。末尾の AAC padding も含む。latent は観測版の最終 video・補正前後の audio を各設定の 4C.4 原本と比較し、ハッシュを details に記録する。通常版と観測版は MP4 一致を確認する。
- [tests.json](tests.json)、[short.json](short.json)、[spills.json](spills.json) は回帰試験、短尺の比較、cuobjdump の結果。全体の件数に加え、列挙した Attention の kernel ごとにレジスタ、スタック、ローカルメモリ、STL/LDL を記録する。smem は静的領域だけ。switch は同じ C API engine で短尺・全尺・短尺を順に生成し、エンコード前の RGB・PCM・video latent を 3B.3-7 と照合する。switch の peak_bytes は API から得た GPU 使用量で、通常のプロセス別 NVML と集計方法が異なる。

## sweet の実行手順

sweet の許可済み入力と固定の 4A・4C.2B・4C.4・8D 各保存物を読む。空き容量のあるディスクに専用ディレクトリを用意し、専用 worktree の追跡済みファイルだけを source に展開する。worktree から `git ls-tree -r HEAD native scripts/profile_mem.py` の結果を 4c4-tree.txt に置く。基準の source は [identity.json](identity.json) を参照。CPU テスト用のマグの prompt と qwen2-tokenizer は Git blob の LF を維持する。Windows の archive では改行の変換に注意し、stage.py で SHA-256 を照合する。短尺 T2VA のみ、volta_t2va.txt に 4C.3 実行時と同じ CRLF を使用した。LF 正規化後の SHA-256 は 4A と同一。固定 fixture は [4A の台帳](../phase-4a/identity.json)、短尺は [4C.3](../phase-4c.3/smoke.sh) と同じ。モデル等は取得しない。以下の変数のパスを既存の保存内容に合わせる。

```bash
set -euo pipefail
umask 077
export PATH=/usr/local/cuda-12.9/bin:$PATH TMPDIR=$PWD/tmp
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p tmp
# 専用の展開先でのみ、短尺 T2VA のファイルを実測時の改行に合わせる
python3 - <<'PYTHON'
from pathlib import Path
import hashlib
p = Path("source/native/tests/fixtures/volta_t2va.txt")
data = p.read_bytes().replace(b"\r\n", b"\n")
assert hashlib.sha256(data).hexdigest() == "c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5"
p.write_bytes(data.replace(b"\n", b"\r\n"))
PYTHON
p=source/scripts/volta/dense/product
export MODELS=$HOME/ComfyUI/models
export CHECKPOINT=$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture PRIOR=$HOME/tela-phase3b3-8d/run
export SAFETY=$HOME/tela-phase3a/build-phase3a/safety-fixture
export REQUEST_INPUTS=$HOME/tela-phase3b3-2/fresh-fixture/inputs.safetensors
export CAPTURES=$HOME/tela-phase4c2b.OlL673gl/private
cmake -S source/native -B build -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DTELA_TESTS=ON -DTELA_VOLTA_CUTLASS_ROOT=$HOME/tela-phase2c-cutlass \
  -DTELA_VOLTA_FMHA_ROOT=$HOME/tela-phase2c-1cat
cmake --build build --parallel 4 --target tela-cli test_volta_component test_volta_spark \
  test_volta_ref2va_api test_volta_trajectory_api test_volta_integration test_volta_trajectory \
  test_volta_pipeline test_volta_ref2va
python3 "$p/stage.py"
bash "$p/regress.sh" build gpu
lock=source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
python3 "$lock" python3 -c 'import subprocess,run
c=run.command("A1")
c[c.index("640x1152")]="320x192"
c[c.index("141")]="22"
subprocess.run(["bin/tela",*c,"run/warmup.mp4"],check=True)'
cmp run/warmup.mp4 "$HOME/tela-phase4c4/run/warmup.mp4"
bash "$p/regress.sh" numeric
bash "$p/series.sh" AL1 AD1 AK1
bash "$p/regress.sh" sanitizer memory trajectory short
bash "$p/series.sh" CL1 CK1 BL1 BK1 AK2 AD2 AL2 CK2 CL2 AD3 AL3 AK3 CL3 CK3
bash "$p/series.sh" ALp ADp AKp BLp BKp CLp CKp
bash "$p/regress.sh" api
python3 "$p/gates.py" cdc11906a21ac8d77dab45bad1a209ff23b5d1bb
python3 collect.py media details
```

GPU 実行ごとに既存の locked.py で `/tmp/tela-volta-phase2a.lock` を保持し、前後の idle と終了を検査する。重いビルドは計測と重ねない。nvprof は一般権限で実行する。公開対象は public の CSV/JSON のみ。trace・バイナリ・モデル・テンソル・生成物・個人パス入りログを登録しない。データ更新時は検算対象ファイルを LF 正規化して evidence.sha256 を作り直す。
