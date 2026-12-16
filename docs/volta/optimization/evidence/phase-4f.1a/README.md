# Phase 4F.1A の独立試験を再現する

[報告書](../../phase-4f.1a-report.md) ・ [集計](summary.csv) ・ [全要素の比較](exhaustive.json) ・ [条件付き外挿](estimate.json)

このディレクトリに独立試験と測定結果をまとめた。製品からの呼出し、checkpoint 読込み、モデル取得、生成はない。GPU の比較対象は基点 `fc27a8bf1c3ce30438bc68283c04e31ccad1c685` の Release ライブラリ。[ソースの SHA-256](sources.sha256) と [計測バイナリの SHA-256](binaries.sha256) を記録した。後者はビルド先やリンク環境で変わり得る。

## 保存結果の検算

Linux のリポジトリ直下で実行する。Python 3.10 以上、NumPy を使う。LF のファイルを使い、Python の `-O` は付けない。検算は一時ディレクトリに出力する。

```bash
set -euo pipefail
d=$PWD/docs/volta/optimization/evidence/phase-4f.1a
work=$(mktemp -d "$HOME/w4-check.XXXXXXXX")
cp -R "$d/." "$work/"
cd "$work"
sha256sum -c sources.sha256
python3 summarize.py --inputs >recomputed.json
diff -u "$d/estimate.json" recomputed.json
diff -u "$d/summary.csv" summary.csv
OPENBLAS_NUM_THREADS=1 python3 oracle.py
sed 's|  replay/|  |' replay/identical.sha256 | sha256sum -c -
cp replay/{bench,first}.json .
python3 summarize.py >second.json
diff -u replay/estimate.json second.json
diff -u replay/summary.csv summary.csv
```

`--inputs` は全形状の入力を再構成し、各配列を引数順に連結した SHA-256 を [全要素試験](exhaustive.json) と照合する。省略すると乱数の再生成を飛ばす。CPU の SVD と浮動小数点の末尾は BLAS により異なり得る。保存値の再集計では [summarize.py](summarize.py) が形状、回数、誤差、status、Graph、sanitizer、SASS、spill、常駐 byte 数を検査する。

## V100 で取り直す

sweet の既存 CUDA 12.9.86、driver 580.196.07、GCC 14.3、ccache、Python 3.14.4 を使用した。標準 python3 は NumPy 2.3.5。全要素の FP64 行列積には既設の NumPy 2.5.4 と OpenBLAS を使った。両者で入力 hash が一致する。既存の [SM70 ビルド条件](../../../../SM70.md) と [共通 lock](../../../ref2va/evidence/phase-3b.3-5/locked.py) を使う。実験用ディレクトリは容量に余裕のあるディスク上に新設する。モデルや個人の入力は不要。

以下はこの成果物を含む commit を checkout した Linux での例。基点のソースと試験コードを分ける。実施時は既設ビルドで個別実行した後、新規の作業ディレクトリで [run.sh](run.sh) を通して再測定した。[再測定個票](replay/bench.json) と [同一だった8ファイルの hash](replay/identical.sha256) を保存した。同一ファイルは親ディレクトリの内容を共有する。

```bash
set -euo pipefail
umask 077
base=fc27a8bf1c3ce30438bc68283c04e31ccad1c685
d=docs/volta/optimization/evidence/phase-4f.1a
work=$(mktemp -d "$HOME/tela-phase4f1a.XXXXXXXX")
mkdir "$work/source" "$work/tmp"
git -c core.autocrlf=false archive "$base" | tar xf - -C "$work/source"
cp "$d/"{*.py,*.sh,*.cu,*.cuh,*.cpp,sources.sha256} "$work/"
cd "$work"
sha256sum -c sources.sha256
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
e=source/docs/volta/ref2va/evidence
bash "$e/phase-3b.3-8d/configure.sh" build 70 Release ON \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
cmake --build build --parallel 4 --target test_volta_a16
bash run.sh build "$HOME/venvs/comfy-v100/bin/python"
python3 "$e/phase-3b.3-5/locked.py" ctest --test-dir build -R '^volta_a16$' --no-tests=error --output-on-failure
```

既設の同一ソースのビルドを使う場合は configure と build を省き、`run.sh` 第1引数にその build ディレクトリを指定する。今回は 4E の `native/src` と `native/tests` が基点と一致することを確認し、既設アーカイブをリンクした。CPU 13 件は全対象をビルド済みの同じ構成で `ctest --test-dir build -L cpu --no-tests=error --output-on-failure` を実行した。実測時は過去のログを保つため CTestTestfile.cmake を専用の tests にコピーした。第2引数は全要素照合に使う Python。既定は python3。システムの参照 BLAS では時間がかかる。スクリプトは実施した各コマンドを再実行用にまとめたもの。出力は過去の計測に上書きしない。

## 読み方

- [oracle.py](oracle.py) は 256 通りの byte、group 境界、独立な行列変換、誤った補正の対照、合成 ConvRot W8 からの変換を検査する。[cpu.json](cpu.json) の再量子化誤差はこの合成例の値。
- [experiment.py](experiment.py) は seed を `70401 + N + K` に固定し、FP32 入力を生成して W8 と W4 に共用する。実サイズは独立に発生させた重みを使い、各形式についてそれ自身の数学的な出力と比較する。先に [小規模試験](small.json)、[代表 QKV](first.json)、次に [全形状の時間個票](bench.json) を採取する。実サイズの即時照合は 9 行と 70 または 71 列。これに加えて [exhaustive.py](exhaustive.py) が 1,024 出力列ずつ全要素を FP64 で再計算する。
- [probe.cu](probe.cu) は ctypes 専用。データ・重み・一時領域を別の Arena で所有する。計測版では 5 回の warmup 後に 15 回測定し、同じ形状を W8、W4、W4、W8 の順で実行。各形式 30 点の中央値と全体時間の p10/p90 を示す。`ms` は順に重み、入力、主積、補正、出力、全体。W8 の重み区間には prepare から Trace.weights までの status 初期化と整合検査も含む。W4 の出力時間は指数復元と最終検査の和。H2D、D2H、初回探索、Graph capture・再生、CPU 照合は時間外。計測後の Graph は同じ binding、同じ入力で再生し、上書き前に出力と status を汚して全ビットを照合する。
- `memory` は byte 単位。payload は重み本体、aligned は常駐用 Bump、scratch は展開と一時領域、io は FP32 入出力と status 等。resident_delta、allocation_delta、warm_delta はそれぞれ重み確保後、全確保後、warmup 後の cudaMemGetInfo の空き減少量。summary.csv は最初の組の値を MiB で示す。全体ピーク、専有率、帯域カウンタは測っていない。
- [トレース](trace.log) は計時と別の nvprof 実行。[audit.py](audit.py) が SQLite の実行順から主積と補正の symbol を選ぶ。[capture.cpp](capture.cpp) は [4A の CUPTI callback](../phase-4a/reference.cpp) を再利用し、同じ形状を別途実行して一時ディレクトリに取り出したモジュールだけを [SASS 検査](../phase-4a/sass.py) に渡す。[audit.json](audit.json) の corrections.case は products の 0 始まりの index。モジュールと nvvp は配布しない。ログの作業パスは相対化した。
- [build.sh](build.sh) は SM70 のみに限定し、独立実装と製品 A16 の両オブジェクトに strict-hot を適用する。[ビルド](build.log)、[memcheck](memcheck.log)、[initcheck](initcheck.log)、[synccheck](synccheck.log)、[racecheck](racecheck.log)、[CPU](cpu-tests.log)、[製品 A16](a16.log) を参照。
