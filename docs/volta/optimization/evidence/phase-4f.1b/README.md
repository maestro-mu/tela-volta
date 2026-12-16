# Phase 4F.1B 再現手順と測定記録

[報告書](../../phase-4f.1b-report.md) の Linear・block ベンチマーク、配置と trajectory の測定時点は `a3a0a158fa93b324dd20e7932456d19995d24bb8`。続く `27b6f0291a6291f7bfd995ed86b99e79376fe69d` で CPU の契約試験を追加。最終版 `bf7a0de69496bec246aae7f34615b3e3d23c2a6e` では共通ヘッダーのファイル名を変え、CLI・共有ライブラリ・CTest を再ビルドした。CPU・GPU・Sanitizer・C API・CLI 測定は再実行した。旧版に静的リンクした計測 probe と最終版の GPU テストで、W4 の7個を含む A16 の20個のカーネルすべての [SM70 命令列](sass.log) が一致した。基点は `a6666401da57799fdaba54009a2f1dbb50149219`。[実行ファイルの SHA-256](binaries.sha256) と [入力の SHA-256](inputs.sha256) を記録した。2026-12-16、sweet の Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14、Release、SM70 単独で実施。

## 測定値だけを検算する

Linux、Python 3.10 以上で repository 直下から実行する。標準ライブラリだけで [4F.1A](../phase-4f.1a/README.md) の初回・再測定と比較できる。`-O` は使わない。

```bash
set -eu
lab="$PWD/docs/volta/optimization/evidence/phase-4f.1b"
work=$(mktemp -d)
cp "$lab"/{bench,small,exhaustive}.json "$lab"/w{4,8}.log "$work/"
(cd "$work" && python3 "$lab/summarize.py" >estimate.json)
diff -u "$lab/estimate.json" "$work/estimate.json"
diff -u "$lab/summary.csv" "$work/summary.csv"
```

- [probe.cpp](probe.cpp) は 4F.1A と同じ Python 側の入口から製品 `nn::f32::Linear::forward` を呼ぶ。実行前に measure と実使用量を比較する。Strict、5回 warmup、順序を入れ替えた2組各15回の CUDA event 中央値。毎組で graph replay と eager の全出力を照合する。`bench.json` の `ms` は順に重み準備、入力準備、主積、status 集約、主積後から出力確定まで、全体。4F.1A の低 rank 専用の区間は製品側では分割せず、[summary.csv](summary.csv) では第4・5列の時間をサンプルごとに加算して `post_ms` とした。全体の中央値は各区間中央値の和とは限らない。
- [summarize.py](summarize.py) は `small.json` と `exhaustive.json` が 4F.1A の記録と JSON 値で一致することを検査する。実サイズは4射影 × 2行数 × W4/W8。M=30,950 は 4,096 行を7回と残り 2,278 行。QKV と out の重み準備は先頭の1回分、fc1 と fc2 は全 chunk 分を数え、50 block × 8 回に換算する。`incremental_s` は製品 W4 と独立版初回 W4 の差。
- [observe.sh](observe.sh) は実験ディレクトリ内に `dense.cpp` のコピーを置き、既存の eager 呼出位置に [observe.inc](observe.inc) を挿入してリンクする。Refiner 後、最初の main block だけを実行する。入力の復元を計測区間の外に置いて3回 warmup、15回計測。最後に状態を保存して block 1 の前で止める。計測用コピーは CLI、ライブラリ、CTest に入らない。
- [eros.py](eros.py) は入力・map・AdaLN・RoPE の W4/W8 間のバイト一致を確認し、実験した4射影と block 全体を独立に FP64 で再計算する。`implementation` は同一の格納値を使う FP64 との差、`requant` は両形式の FP64 同士の差。`combined` は両方の GPU 出力の差。`rel` は差の L2 ノルムを参照の L2 ノルムで割った値、`maximum` は最大絶対誤差。局所実装の上限は射影 0.001、block 0.005。再量子化後の品質判定には用いない。

## 実機で再実行する

空き容量と RAM に余裕のあるディスク上の専用ディレクトリで行う。`source` にこの版を LF で checkout し、[SM70 手順](../../../../SM70.md) の clean な固定 revision の CUTLASS と 1Cat、既設 CUDA と ccache を使う。標準 python3 は NumPy 2.3.5、`FP64_PYTHON` は NumPy 2.5.4 と OpenBLAS のある既設 Python。元の Eros-Max INT8 と固定された2つの保存 Request が必要。別モデルの取得や生成物の公開は行わない。

| 環境変数 | 指定する絶対パス |
|---|---|
| `CHECKPOINT` | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` 原本 |
| `MODELS` | 既設の H3 モデルと tokenizer の root |
| `SAFETY` | 102行の T2VA safety fixture があるディレクトリ。`inputs.safetensors` を使用 |
| `FIXTURE` | 734行の Ref2VA fixture。`short-request.safetensors` と既存 `prompt.txt` を使用 |
| `FP64_PYTHON` | 上記の Python 実行ファイル |
| `CUTLASS`、`FMHA` | 固定した依存ライブラリのソース |

```bash
set -euo pipefail
umask 077
mkdir -p tmp
export PATH=/usr/local/cuda-12.9/bin:$PATH TMPDIR=$PWD/tmp
export CHECKPOINT MODELS SAFETY FIXTURE FP64_PYTHON
cmake -S source/native -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DTELA_TESTS=ON -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS" -DTELA_VOLTA_FMHA_ROOT="$FMHA"
cmake --build build --parallel 4
bash source/docs/volta/optimization/evidence/phase-4f.1b/run.sh
```

[run.sh](run.sh) は実行した工程を新規ディレクトリで再現するためにまとめたもの。個別再試験に使ったディレクトリの末尾は異なる。GPU 試験は [既存の lock と稼働検査](../../../ref2va/evidence/phase-3b.3-5/locked.py) を通す。競合時は実行しない。まず [schema.py](schema.py) が新規ファイルを排他的に作り、原本は読取専用で開く。疎な約11 GB のファイルに非量子化成分と Refiner をコピーし、main は正の scale とゼロの code・残差から始める。`convert` が書き換える射影は block 0 の4本だけ。再実行では同じ名前のファイルを再利用しない。

[export.py](export.py) は許可リストにあるログと統計だけを `export/` に書く。ローカルパスを環境変数名に置換し、C API ログは backend・判定・終了状態に絞った。原本・試作重み・中間テンソル・出力 latent を含めない。`verified.log` は入力3点の実行後の hash 照合。CLI の測定は保存 Request のみで、プロセスの cold/warm は OS ページキャッシュを消去していない。
