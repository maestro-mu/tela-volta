# Phase 4C.2B の再現と監査

[技術報告](../../phase-4c.2b-report.md) ・ [4C.1 Oracle](../phase-4c.1/README.md) ・ [4C.2A](../phase-4c.2a/README.md) ・ [4A の観測版](../phase-4a/README.md)

## 保存結果の監査

リポジトリ内のこのディレクトリで `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリで [入力とソース](sources.sha256)、数値条件、各11回の計時、演算数、counter、Sanitizer、実モデルの36組と分位点、latent hash を照合する。[実行結果](audit.log)。元テンソルからの数値再計算は下記の実機手順で行う。

- [pack.py](pack.py) は [fixtures.py](../phase-4c.1/fixtures.py) の11形状に定数タイルの対照を追加する。`raw` は FP32 [H,3,R,128]、`qkv` は FP16 [3,padded,H,128]。`kv` は FP16 [2,H,W,128]、`bias` は FP32 [H,W] の自然対数単位。W はタイル数 N を16の倍数に切上げる。`モード.bits` は uint32 [H,N,ceil(N/32)]、LSB から1が未選択。時刻や絶対パスは決定性の比較対象外。
- [l0.cu](l0.cu) は4C.2A の同名ファイルを基に、既存 [mask.cuh](../phase-4c.2a/mask.cuh) を直接 include する。A は K128 Dense、M は K64 Mask-only、S は M の後に [add_summary](summary.cuh) を実行する。`./l0 forced p20 S` は単発、標準入力でケース名を渡すと全条件を実行し `data` 以下に結果を残す。GPU の実行は常に [gpu.sh](gpu.sh) の排他下で行う。既知の合成ファイルだけを入力とする。
- [numeric.csv](numeric.csv) の rel、cos は同一 head・modality の抽出行の連結、abs と peak は最大絶対差と参照ピーク、lse は最大絶対差。空欄は未定義。`observe` は比較だけを行う。全零は零出力と LSE で判定する。[rounding.csv](rounding.csv) の各列は全尺20%の抽出行の二乗和。分母は同じ reference_sq を使う。
- [events.csv](events.csv) は warm-up を除いた通常計測。S の exact_ms と summary_ms は1本目と2本目の CUDA Event 区間。map_ms は ID と count、bitmap_ms は補集合の転送。[performance.py](performance.py) が比較ごとのタイル数と有効行数を再構成する。summary_ctas は計算を行った CTA の数、summary_tiles は16行×16代表のブロック数。`padded_flop` は端も含むタイル上限、`mma_flop` は既存 K 末尾の PV 32列単位の短縮を反映する。
- [quality.csv](quality.csv) は step・block・head・Top-K・modality ごとの記録。各方式の rms は対 Dense 比、improvement は相対 L2 の減少率、selected と omitted は Dense の確率質量の行平均、distance は query と anchor のユークリッド距離の平均。route は抽出した非 sink query タイルと選択候補の全組。sink 専用群は改善率と順位付け対象を空欄とした。[quality.json](quality.json) の分位点は min、5%、50%、95%、max の順。各 head の route_quantiles は抽出前の 472² 候補。

## 実機の準備

sweet、V100 PCIe 32 GiB、CUDA Toolkit 12.9.86、GCC 14.3、Python 3.14.4、NumPy 2.3.5。固定 checkout の [1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170) と [CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) を使う。[BUSL-1.1](../../../../../LICENSE) と [第三者 notice](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。ディスク空きと RAM を確認し、RAM 上の /tmp にはデータを置かない。重いビルドと GPU 計測を並行しない。すべて通常ユーザーで開始する。

```bash
set -euo pipefail
umask 077
repo=/path/to/tela-volta
phase=docs/volta/optimization/evidence
e=$repo/$phase/phase-4c.2b
WORK=$(mktemp -d "$HOME/tela-phase4c2b.XXXXXXXX")
cd "$WORK"
df -h .
free -h
mkdir source tmp
git -C "$repo" -c core.autocrlf=false archive c6d3fb2a35d11fb8b3357c25ed7ce32faeabdf2f | tar -xf - -C source
cp "$e/"{*.cu,*.cuh,*.cpp,*.py,*.sh,sources.sha256} .
export PATH=/usr/local/cuda-12.9/bin:$PATH TMPDIR=$PWD/tmp
export CAT_ROOT=$HOME/tela-phase2c-1cat CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD/source/$phase/phase-4c.1
sha256sum -c sources.sha256
for dir in "$PYTHONPATH" "$PWD/source/$phase/phase-4c.2a"; do (cd "$dir" && sha256sum -c sources.sha256); done
python3 "$PYTHONPATH/test_oracle.py" 2>&1 | tee cpu.log
python3 test_summary.py 2>&1 | tee summary-tests.log
python3 -u "$PYTHONPATH/fixtures.py" | tee fixtures.log
python3 -u pack.py
python3 cpu_time.py
```

`fixtures.json` の QKV・写像・mask の SHA-256 は4C.1と照合する。今回の残差の違いは報告書を参照。Q/K/V の指数を元 FP32 から確認するので `pack.py` を省略しない。実モデルをこの合成試験の入力ディレクトリに置かない。

## 観測版と回帰用ビルド

```bash
base=source/docs/volta/ref2va/evidence
bash "$base/phase-3b.3-8d/configure.sh" tests70 70 Release ON \
  -DTELA_VOLTA_FMHA_ROOT="$CAT_ROOT" -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
mapfile -t targets < <(ctest --test-dir tests70 -N -L cpu | awk '/^ +Test +#/ {print "test_"$3}')
cmake --build tests70 --parallel 4 --target test_volta_ref2va_request test_volta_component "${targets[@]}"
ctest --test-dir tests70 --output-on-failure --no-tests=error -L cpu | tee cpu-tests.log
python3 relink.py | tee relink.log
bash capture.sh 2>&1 | tee capture.log
python3 -u quality.py
```

[relink.py](relink.py) は GNU ld の `--wrap` で [observe.cpp](observe.cpp) と既存の Release オブジェクトをリンクする。[capture.sh](capture.sh) は [承認済み入力](../../../ref2va/evidence/phase-3b.3-7/inputs.log) と [4A の Native Request](../phase-4a/full.log) を SHA-256 で固定し、既存の [locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) を使用する。`private` の新規作成が必要。承認済み Request がなければこの手順を中止する。動画・音声のデコードは行わない。

生データは sweet の専用領域内に限定する。`step-block-head.fp32` は [3,30950,128]、`.i32` は Q 行指数、K 行指数、V head 指数の順。`.rows.npy` の行番号が Spark 行、4列が論理行、engine 行、Q/K 指数。modality は論理境界で特定する。持ち出すのは [取得確認](capture.json) と [quality.py](quality.py) の統計だけ。重み、Request、`private`、`data`、バイナリ、媒体、raw trace は Git に含めない。

## GPU と限定プロファイル

```bash
bash build.sh "$PWD/source" >build.log 2>&1
bash gpu.sh smoke >smoke.log 2>&1
bash gpu.sh bench >bench.log 2>&1
python3 performance.py
python3 -u numeric.py >compare.log
python3 rounding.py | tee rounding.log
bash gpu.sh regression >regression.log 2>&1
grep -E 'Test +#|100% tests|Passed|Test command|Test timeout|^before|^end |^after |MiB|no experiment process' regression.log | cut -c1-240 >focused.log
bash gpu.sh sanitize >sanitize.log 2>&1
(cd source && python3 scripts/perf_lint.py --strict && python3 scripts/style_scan.py . --include-tests --strict)
```

[build.sh](build.sh) は固定版、SM70、SASS と strict-hot を検査する。GPU 共通 lock は `/tmp/tela-volta-phase2a.lock`。空きと競合を事前確認し、既存のジョブは停止しない。Nsight Compute の利用は [provenance.log](provenance.log)、[build.log](build.log) と実際のバイナリ、依存、計測対象の合成ファイルを照合した後に限る。今回の l0 は `6cb662132635c6aba13a282105b3b2a4a47c67116dca4c314f5ce2d158db8908`。再ビルド時はパス等により変わり得る。

```bash
sha256sum l0 /usr/local/bin/ncu
readelf -d ./l0
ldd ./l0
dpkg-query -S "$(realpath /usr/local/bin/ncu)"
# Verify the executable, package, source and input hashes before continuing.
export BENCH_SHA256=$(awk '$2=="l0" && length($1)==64 {print $1}' build.log)
bash gpu.sh counters >counters.log 2>&1
python3 extract.py
bash gpu.sh repeat >repeat.log 2>&1
bash gpu.sh final >final.log 2>&1
python3 -B verify.py | tee audit.log
```

[counters.sh](counters.sh) は限定 sudo の対象を `/usr/local/bin/ncu` と検証済み独立ベンチに絞る。専用 TMPDIR、clock-control none、cache-control all、kernel replay。forced の M で54 CTA を確認し、本計測では M の先頭、S の2本目を各指標群で1起動ずつ取得する。[extract.py](extract.py) は kernel 名と grid を照合する。権限や他の profiler のために計測できない場合は欠測として扱う。保存結果の監査は72値すべてを要求する。`repeat` はプロセスを12回独立に起動し、先頭を除いた11回で転送時間を確認する。通常計時と replay、反復検査は別集計。登録ログは作業パスやアドレス、行末空白等を整理した。
