# Phase 4A 計測の再現

[報告書](../../phase-4a-report.md)の数値は sweet の同一 V100 で採取した。製品は GitHub の `v0.1.0^{commit}` に対応する `3a664079bd522853fb722d61335f62cb15504358`。以下はこの fork のリポジトリ直下で開始する。既存のモデル、比較対象、固定 checkout を変更しない。計測出力や raw trace は専用ディレクトリ内に残す。

## Git にある集計の確認

Python 3.10 以上の標準ライブラリで実行できる。[analyze.py](analyze.py) が3回の wall と資源量、テレメトリ、各 step、400 block、GEMM 数、status、数値比較、時間収支を検査し、論理バイト、実効 FLOPS と処理時間の上限を再計算する。

```bash
set -eo pipefail
d=docs/volta/optimization/evidence/phase-4a
python3 "$d/analyze.py" | diff -u "$d/analysis.json" -
```

## 新しい計測

[SM70 の前提](../../../../SM70.md)、[Phase 8D の比較手順](../../../ref2va/evidence/phase-3b.3-8d/README.md)、[入力台帳](../../../ref2va/evidence/phase-3b.3-7/inputs.log)を使う。sweet の既設 CUDA 12.9、GCC 14、GNU ld、Unix Makefiles、ccache、FFmpeg と専用の空きディスクが必要。トレースの読取りには Python の sqlite3 と同じ CUDA の CUPTI ヘッダーが必要。

次の例はリポジトリのあるマシンで実行する。計測時は sweet の `~/tela-phase4a` を使用した。再実行では出力先を新設し、過去の出力に重ねない。

```bash
set -euo pipefail
base=3a664079bd522853fb722d61335f62cb15504358
d=docs/volta/optimization/evidence/phase-4a
git archive "$base" native scripts tools LICENSE THIRD_PARTY_NOTICES.txt docs/volta/ref2va/evidence |
  ssh sweet 'set -eu; umask 077; mkdir ~/tela-phase4a-replay; cd ~/tela-phase4a-replay; mkdir source tmp run; tar -xf - -C source'
scp "$d/"{*.cpp,*.py,*.sh} sweet:tela-phase4a-replay/
```

以降は sweet 上で行う。各 GPU コマンドは [既存の lock ラッパー](../../../ref2va/evidence/phase-3b.3-5/locked.py)を通す。開始前と終了時に GPU 利用率、常駐クライアントの種類とメモリ、待ち件数とヘルスだけを検査する。lock は `/tmp/tela-volta-phase2a.lock`。他のジョブが動いている場合は実行しない。

```bash
set -euo pipefail
umask 077
cd ~/tela-phase4a-replay
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH PYTHONDONTWRITEBYTECODE=1
e=source/docs/volta/ref2va/evidence
lock=$e/phase-3b.3-5/locked.py
bash "$e/phase-3b.3-8d/configure.sh" build-sm70 70 Release ON \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" >configure.log 2>&1
cmake --build build-sm70 --parallel 4 --target tela-cli >build.log 2>&1
sha256sum -c "$e/phase-3b.3-7/inputs.log" >inputs.log
python3 "$lock" nvprof --query-metrics >metrics.txt 2>&1
bash run.sh warmup >warmup.log 2>&1
bash run.sh short >short.log 2>&1
bash run.sh baseline >baseline.log 2>&1
python3 source/scripts/check_spills.py build-sm70 --strict-hot --jobs 1 --all --json resources.json >spills.log
python3 relink.py >relink.log
```

[run.sh](run.sh) は環境、8区間の knots、prompt の末尾改行、seed、参照サイズを [7.1](../../../ref2va/evidence/phase-3b.3-7.1/env.sh) と [7](../../../ref2va/evidence/phase-3b.3-7/env.sh) から継承する。通常3回の [baseline.py](baseline.py) は8Dの [CLI 引数列](../../../ref2va/evidence/phase-3b.3-8d/lcm-full-memory.json) の実行ファイルと出力先だけを差し替える。既存の [profile_mem.py](../../../../../scripts/profile_mem.py) の `run_once`、NVML、user scope を使用。RAM 上限50G、swap 0、20 ms ポーリング、同じ親プロセスで約0.5秒間隔の温度、SM とメモリのクロック、電力、GPU とメモリの busy 率も記録する。GPU 値には常駐分を含む。時刻は各 run 準備開始からの単調時計。数値は NVML の更新窓に従う。ピークはサンプル点での最大である。メモリ量の旧キー末尾 `mb` の単位は MiB。

[relink.py](relink.py) は [旧観測用リンク](../../../ref2va/evidence/phase-3b.3-8b/observe.py) と同じ GNU ld の手法を使う。[observe.cpp](observe.cpp) が `dense::denoise` の実行中だけ `linear::dense_gemm` の M/N/K と入出力・演算型を記録し、`Workspace::finish` の host 所要時間を測る。予約済み領域に記録し、実際の演算は Release オブジェクトに委譲する。既存の `TrajectoryStats` と Request の書出し、latent のハッシュ計算は denoise 終了後に行う。これらは計測版の sample とプロセス wall には含まれる。通常版にはリンクしない。

```bash
# legacy nvprof で既知の失敗を確認。終了コードと stderr も確認する。
if ! bash run.sh counters >counters.log 2>&1; then
  grep -F 'Internal profiling error 4212:27' counters.log
fi
cat counters.log
bash run.sh rates >rates.log 2>&1
bash run.sh probe >probe.log 2>&1
python3 trace.py probe
bash run.sh full >full.log 2>&1
python3 trace.py full
if ! bash counters.sh >range.log 2>&1; then
  grep -F 'CUPTI_ERROR_INSUFFICIENT_PRIVILEGES' range.log
fi
python3 "$lock" python3 sass.py >sass.log 2>&1
OPENBLAS_NUM_THREADS=1 "$HOME/venvs/comfy-v100/bin/python" -B collect.py
```

- nvprof の metrics 取得は終了12。`4212:27` だけでは原因を特定できないため、[counters.sh](counters.sh) で同じ形の GEMM に対して CUDA 12.9 付属の `range_profiling.h` を使う。[access.cpp](access.cpp) はコンテキストで初期化、サイズ照会と Enable を試し、[range.cpp](range.cpp) は計測構成に必要なカウンタ情報を読み出す。今回の失敗はセットアップ中で、リプレイは始まっていない。最初の診断では current context の設定と Profiler 初期化が足りず Enable が error 999 になったため、両方を明示して再確認した。
- [reference.cpp](reference.cpp) は独立した実機校正用。D2D は256 MiB の read と write を合わせる。GEMM は `dense_gemm` と同じ32 MiB workspace、seed 703033 の有限な FP16 データを使用する。1回の準備の後に同一バッファで CUDA Event 9回。最小の行列でも実機の L2 を超える。制御した cold-cache 実験や全アルゴリズム探索ではない。
- [sass.py](sass.py) は `check_spills.py` の結果と実トレースで選んだ関数を照合する。cuBLASLt の動的モジュールは校正プログラムだけで CUPTI のロード通知を取り、専用一時領域で `cuobjdump` を実行する。静的な命令種別と個数を保存し、一時 cubin は終了時に削除する。初回は Attention の修飾名中の gemm もライブラリ検索対象に含めたため不一致を検出した。Tela 本体はオブジェクト側で、ライブラリ関数だけを校正側で照合するよう修正し再検査した。
- [collect.py](collect.py) は既存の [復号・比較関数](../../../ref2va/evidence/phase-3b.3-7/compare.py) を使用する。短尺では8Dの通常 CLI、Native Request、DiT 出力、全尺では同じ8Dの通常 CLI、[7の Native Request](../../../ref2va/evidence/phase-3b.3-7/request.json)、8Dの [観測用 latent](../../../ref2va/evidence/phase-3b.3-8d/logs/observed-lcm-full.log) と比較する。参照ファイルのパスは各スクリプトを参照。

## トレースの読み方

[trace.py](trace.py) は CUDA 12.9 の既存 `nvprof` が生成した SQLite ファイルを読取り専用で開く。各実行の `run/{probe,full}/{stats,shapes}.json` が必要。`probe` は734行、`full` は30,950行。次の制約を検査してから出力する。

1. [製品のイベント配置](../../../../../native/src/models/h3/dit_render_fp32.cpp) と、8回ずつ現れる CUDA Event ID の順序を確認する。各 step で step 用5、head 用3、block 用51。block は0始まり、step は1始まり。直前の2イベントが Refiner。トレースの各 block 区間を製品の `cudaEventElapsedTime` と照合する。
2. loop の host 範囲は初回の step 開始イベントの発行から、最終 step の経過時間取得に続く `cudaMemGetInfo` 終了まで。native の `denoise_ms` と差を照合する。活動の時刻は整数 ns の差を取ってから換算。重なった区間は和集合で1回だけ数える。GPU uncovered は kernel、memcpy、memset のどれも見えていない時間。CUDA Event 命令やプロファイラの影響も含み、ハードウェアが完全に休止した証明には使えない。process_cuda は最初の API から最後の API まで。
3. 各 kernel は1区分だけに割り当てる。roles は同じ活動を射影単位で再集計した別の切り口。両者を加えない。1回の GEMM ごとに実引数、pack の grid.x と対応を調べる。CUDA runtime / driver の ID は同じ Toolkit の `cupti_*_cbid.h` から解決する。各 kernel と launch API を correlation ID で対応付ける。CPU 側の呼出し・待ちと、同時に実行される GPU 時間は加算しない。分布の p95 は昇順の0始まりで floor((件数−1) × 0.95) 番目。

Git への採録対象は `baseline.json`、`telemetry.csv`、`identity.json`、`regression.json`、`captures.json`、`sass.json`、`{baseline,full,probe,rates,counters,range}.log`、`{probe,full}-{trace.json,steps.csv,blocks.csv,gemm.csv,kernels.csv}` と、`run/{probe,full}/stats.json` をそれぞれ `{probe,full}-stats.json` にしたもの。これらをスクリプトと同じディレクトリに置き、`python3 analyze.py >analysis.json` で再集計する。媒体、重み、テンソル、ライブラリ、nvprof データベースは含めない。
