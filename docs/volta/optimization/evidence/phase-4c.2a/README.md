# Phase 4C.2A の再現

[技術報告](../../phase-4c.2a-report.md) ・ [開発計画](../../implementation-plan.md) ・ [4C.1 の独立参照](../phase-4c.1/README.md)

## 保存結果の検算

このディレクトリで `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリのみで、[ソースのダイジェスト](sources.sha256)、ビルド、SM70 の spill、Sanitizer、全条件×11回の時間、タイル・有効行対、各 head の局所判定と集計、全尺 counter の CTA と HMMA、追加対照を照合する。計測済み記録の検算であり、数値を再生成する場合は次節を使う。今回の [検算ログ](final.log) は sweet、別途 WSL でも同じ結果を確認した。

| 記号 | 実装、入力、出力 |
|---|---|
| A | [既存 Dense](../../../../../native/src/kernels/attn/compat/kernel.cuh)、K128、FP32＋LSE |
| B | 固定 H3FMHA K64 Sparse、FP16、LSE なし |
| F / C | [新しい K64](mask.cuh) の FP32 のみ / FP32＋LSE |
| D | [4C.1 の FP64 参照](../phase-4c.1/oracle.py) に、準備済みの同じ FP16 operand と同じ mask を渡す |

## 版と配置

2026-12-14 JST、sweet、V100 PCIe 32 GB、CUDA 12.9.86、GCC 14.3、Python 3.12.16、NumPy 2.5.5。専用 worktree の開始時 HEAD と origin/feature/volta-optimization は [4d2193b](https://github.com/maestro-mu/tela-volta/tree/4d2193befd98a40e27db5574420d0a8eaf445c2f)。[v0.1.0](https://github.com/maestro-mu/tela-volta/tree/3a664079bd522853fb722d61335f62cb15504358) を維持。[Spark の調査基準](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark) は設計参照のみ。ライセンスは [BUSL-1.1](../../../../../LICENSE) と [第三者 notice](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。

- [1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3) と [CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) は既設の clean checkout を使う。直接編集や依存の取得を行わない。[build.sh](build.sh) は commit、clean 状態、Dense header と spill 検査器の Git blob を照合する。
- リポジトリは LF 改行で用意する。下記は sweet のディスク上に独立配置した例。今回の $WORK は ~/tela-phase4c2a.UpaOEtWg。新規実行時は空の別名を使う。データだけで約23 GiB、別にビルド領域とホスト RAM が必要。合成データ、実行ファイル、raw trace は成果物の対象外。
- GPU を使うコマンドは [gpu.sh](gpu.sh) から実行する。/tmp/tela-volta-phase2a.lock を開始から後処理まで保持する。空き30,000 MiB 以上、GPU 利用率0%を3回確認し、pmon で競合を調べる。既存ジョブは止めない。計測中に重いビルドを並行させない。

## ビルドと再生成

```bash
set -euo pipefail
umask 077
repo=/path/to/tela-volta
e="$repo/docs/volta/optimization/evidence/phase-4c.2a"
export CAT_ROOT="$HOME/tela-phase2c-1cat" CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PATH=/usr/local/cuda-12.9/bin:$PATH
PY=python3  # NumPy 2.5.5
WORK=$(mktemp -d "$HOME/tela-phase4c2a.XXXXXXXX")
cd "$WORK"
mkdir source tmp
export TMPDIR="$WORK/tmp"
git -C "$repo" -c core.autocrlf=false archive 4d2193befd98a40e27db5574420d0a8eaf445c2f | tar -xf - -C source
export PYTHONPATH="$WORK/source/docs/volta/optimization/evidence/phase-4c.1"
(cd "$PYTHONPATH" && sha256sum -c sources.sha256)
cp "$e"/*.py "$e"/*.sh "$e"/{l0.cu,mask.cuh,sources.sha256} .
sha256sum -c sources.sha256
"$PY" "$PYTHONPATH/test_oracle.py" 2>&1 | tee cpu.log
"$PY" -u "$PYTHONPATH/fixtures.py" | tee fixtures.log
cmp fixtures.json "$PYTHONPATH/fixtures.json"
bash build.sh "$WORK/source" > build.log 2>&1
bash gpu.sh smoke > smoke.log 2>&1
bash gpu.sh bench > bench.log 2>&1
"$PY" performance.py
"$PY" -u numeric.py | tee compare.log
bash gpu.sh sanitize > sanitize.log 2>&1
bash gpu.sh trace > trace.log 2>&1
"$PY" locality.py | tee locality.log
bash gpu.sh locality >> locality.log 2>&1
```

[fixtures.json](fixtures.json) のハッシュが照合対象。乱数・BLAS の違いで順位が変わった場合は別条件として扱う。[l0.cu](l0.cu) は検証用の既知入力専用で、標準入力から fixture 名を受けると全条件、引数3個なら1起動だけ行う。単一起動はファイル保存を行わない。全条件では data/各ケースにモードと実装ごとの .out と .lse を保存する。出力 [padded,H,128] は B のみ FP16、他は FP32。LSE [H,R] は FP32。padding は 0xff の保持を確認する。

- [numeric.py](numeric.py) は 4C.1 の [compare.py](../phase-4c.1/compare.py) から抽出行・grouped・判定を再利用。[numeric.csv](numeric.csv) の rel、cos は head・modality 内の比較行を連結。abs は最大絶対差、peak は参照ピーク、lse は自然対数での最大絶対差。空欄は未定義または未取得。[numeric.json](numeric.json) の二乗和は同じ抽出行で集計し、bit 差は全要素で検査する。
- [performance.py](performance.py) は 4C.1 の集計を4経路に拡張。[events.csv](events.csv) が通常計測の原票。warm-up は含まない。[追加対照](locality.py) は同じディスク上で合成 QKV と p20 を読み取り用に hard link し、別の fixed mask を生成する。[locality.csv](locality.csv) は性能専用で、通常の判定と分離した。
- [CPU 回帰](cpu-tests.log) と [GPU 回帰抜粋](focused.log) は別途下記で確認した。CI の実行範囲と区別する。

```bash
cd "$WORK"
bash source/docs/volta/ref2va/evidence/phase-3b.3-8d/configure.sh tests70 70 Release ON \
  -DTELA_VOLTA_FMHA_ROOT="$CAT_ROOT" -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
mapfile -t targets < <(ctest --test-dir tests70 -N -L cpu | awk '/^ +Test +#/ {print "test_"$3}')
cmake --build tests70 --parallel 4 --target test_volta_component "${targets[@]}"
ctest --test-dir tests70 --output-on-failure --no-tests=error -L cpu | tee cpu-tests.log
bash gpu.sh regression > regression.log 2>&1
(cd source && python3 scripts/perf_lint.py --strict && python3 scripts/style_scan.py . --include-tests --strict)
```

## Nsight Compute の限定実行

この段階は、独立 CUDA ベンチマークの内容・リンク先・合成入力と Nsight Compute パッケージを確認し、限定 sudo 計測が許可された環境でのみ行う。[確認した実体](provenance.log) と [当日の build.log](build.log) を参照。再ビルド時の実行ファイルのハッシュはパス等で変わり得る。未確認の l0 を実行しない。今回の l0 は `f291dfe9d75f0abe5ea487f1987dcbb6b1466911f403e9b457b602e13f0a205e`。

```bash
cd "$WORK"
cat build.log sass.log
sha256sum l0 /usr/local/bin/ncu
readelf -d ./l0
ldd ./l0
dpkg-query -S "$(realpath /usr/local/bin/ncu)"
export BENCH_SHA256=$(awk '$2=="l0" && length($1)==64 {print $1}' build.log)
bash gpu.sh counters > counters.log 2>&1
bash gpu.sh counters locality > locality-ncu.log 2>&1
python3 -B extract.py
python3 -B verify.py
```

[counters.sh](counters.sh) は共通 lock の所有と競合なしを確認し、ncu --query-metrics --chips gv100 --query-metrics-mode all で実名を検査する。各回 l0 のハッシュを照合し、最初は forced p20 C で CTA だけを測る。54 と一致した後、full dense A、full p20 B、full p20 C、full all C を指標群ごとに各1起動。追加対照は locality fixed C で7指標。起動のたびに clock-control none、cache-control all、replay-mode kernel、launch-count 1 を指定する。

[初回の非特権拒否と共用一時ファイルのエラー](access.log)、[専用 TMPDIR での成功](probe.log) を別記。sudo -n の対象は /usr/local/bin/ncu と引数の l0 に限定。スクリプト、記録ファイルへのリダイレクト、集計は一般ユーザー。ほかの profiler が動作しているときは実施しない。専用の $WORK/tmp/ncu.XXXXXXXX 以下に作られた空の nsight-compute-lock は終了時に通常権限で片付ける。共用の /tmp/nsight-compute-lock は変更しない。sudo 拒否や指標の欠測は取得成功と扱わない。保存済み版向けの verify.py は全151値を前提とする。

[extract.py](extract.py) は $WORK/tmp の少数の出力から実行ファイル名、grid、block、引数と kernel を確認し、Nsight の指標名・単位・値を [counters.csv](counters.csv) に保存する。各群は別の replay で、ログに混在する Event 時間は通常性能の集計に入れない。公開用ログでは作業パス、PID 等の表示、行末空白、進捗表示を整理した。GPU 設定や capability は変更しない。
