# Phase 4D.1 の再現と検算

[報告](../../phase-4d.1-report.md) ・ [L0 ソース](../../../../../scripts/volta/cta/) ・ [4C.2B の取得条件](../phase-4c.2b/README.md)

## 保存値の検算

リポジトリのルートで Python 3.10 以上を使い、`python3 -B scripts/volta/cta/verify.py` を実行する。標準ライブラリのみ。数値比較の条件と差分、反復の重複と欠落、順番、統計量、プロファイルの grid・CTA 数・HMMA 数・資源、テスト結果、[LF 正規化 SHA-256](evidence.sha256) を検査する。GPU 上の全配列の再比較には下記の実機と保存データが必要。

- [samples.csv](samples.csv) は 2 周の warm-up 後の CUDA Event 個票。position は 0 始まり、round ごとに先頭を 3 つ進める。[summary.csv](summary.csv) の paired_delta_ms は同じ round の候補 − 現行の中央値、faster_rounds は負となった回数。median_TFLOPS は論理 FLOP を中央値で割った値。
- [edges.csv](edges.csv)、[shapes.csv](shapes.csv)、[real.csv](real.csv) は現行に対する候補別の 32 bit 不一致語数。admission、warnings、corrected_heads は現行値。scale_diff は公開 Trace の Q/K head フラグと V 指数、scratch_diff は全行指数、FP16 ビット、active、bias、内部出力、診断用 double 等を含むゼロ初期化した作業領域。拒否時は未定義の内部出力領域を除く。公開出力と LSE は拒否時の NaN も比較する。reuse は Q の作業領域を内部出力に共用する条件。
- [oracle.csv](oracle.csv) は既存 [volta_component](../../../../../native/tests/volta/component.cpp) が出力した 49 件の raw / prepared 参照との誤差。全 8 起動のテスト出力をバイト照合し、同じ値を 1 組掲載した。同名の policy 試験は既存テストの実行順に対応する。[checks.log](checks.log) は検査結果と lock 区間の前後。[environment.json](environment.json) はコンパイル、カーネル別 SASS、spill、タイミング試行中の GPU 全体の約 500 ms 間隔の標本。ビルドパスの差でバイナリのハッシュは変わり得る。
- [counters.csv](counters.csv) は Nsight Compute の 1 カーネル単位。rep=1 は全条件、2 と 3 は全尺通常の追加対照。実行しない head の早期 return も含む。計測名と単位変換は [collect.py](../../../../../scripts/volta/cta/collect.py) を参照。DRAM は byte、eligible は scheduler 当たり、occupancy は active、Tensor は elapsed のピーク比。プロファイラ内部の再生を通常の反復数には含めない。

## sweet での独立実行

基準 `a93f81700cacb721a50968dae4902e1a657b8152` の native と scripts、同一 native からの Release・SM70 専用の既存ビルド（libtela_core.a と CPU テスト）、固定 1Cat / CUTLASS、CUDA 12.9.86、GCC 14.3、ccache、Python 3 を使用した。計測に使ったディスク領域は sweet の `~/tela-phase4d1.eRiQBgxw`。新規実行は別の空ディレクトリで行う。以下の repo は今回のコミットの LF checkout。既設の 4C.4 用ソースは CRLF を LF に正規化した上で基準の Git blob と照合した。新たなモデル取得、動画生成、サービス停止は行わない。

```bash
set -euo pipefail
umask 077
export SRC=$HOME/tela-phase4c4/source
build=$HOME/tela-phase4c4/build
export CORE=$build/libtela_core.a
export CAT_ROOT=$HOME/tela-phase2c-1cat CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
export CAPTURES=$HOME/tela-phase4c2b.OlL673gl/private
work=$(mktemp -d "$HOME/tela-phase4d1.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$repo"/scripts/volta/cta/*.{sh,py,cu,cuh,cpp} .
bash build.sh >build.log 2>&1
mkdir cpu
cp "$build/CTestTestfile.cmake" cpu/
ctest --test-dir cpu -L '^cpu$' --no-tests=error --output-on-failure >cpu.log
for stage in focus edges shapes timing real oracle sanitize; do
  bash gpu.sh "$stage" >"$stage.log" 2>&1
done
```

[build.sh](../../../../../scripts/volta/cta/build.sh) は固定依存の SHA と clean、入力の Git blob を確認し、最大 3 並列でビルドする。[generate.py](../../../../../scripts/volta/cta/generate.py) は元の notice を保つ一時ファイルを作業領域内だけに作る。変更前の leaf.cu はそのまま別オブジェクトとしてコンパイルする。リンク時の `--wrap` で dispatch だけを選択する。実行ごとに [gpu.sh](../../../../../scripts/volta/cta/gpu.sh) で既存 lock と idle を確認し、終了時の検査まで保持する。ほかの利用者が稼働中なら開始しない。

real は既存の 36 組の `{step}-{block}-{head}.fp32` と `.i32` をローカルに読む。Q、K、V は変換済み FP32 で、それぞれ [30950,128]。指数は Q 全行、K 全行、V 1 個。保管データがない環境ではこの試験を未実施として記録し、全件検証の成功には含めない。

## カウンタ取得と集計

一般権限でビルド内容、依存、`ldd l0`、`sha256sum l0`、合成試行の成功を確認してから、照合したハッシュを BENCH_SHA256 に指定する。今回の値は `8c5de89092125c426512abc353c09ffff6b5bfb3120c65c83d5fbff21a76c3c9`。再ビルド時はそのバイナリを確認する。[profile.sh](../../../../../scripts/volta/cta/profile.sh) は 4C.2D と同じ非特権シェル、専用 TMPDIR、ncu 本体と実行対象のハッシュ照合を用いる。限定 sudo は固定の /usr/local/bin/ncu と合成データを内部生成する l0 profile のみ。実データを引数に取らない。clock-control none、cache-control all、kernel replay。初めに 734 行の 3 本が各 672 CTA であることを検査する。

```bash
export BENCH_SHA256
bash gpu.sh profile >profile.log 2>&1
REPEAT=1 bash gpu.sh profile >repeat.log 2>&1
python3 -B collect.py
```

public/ に小さい表とログだけを抽出する。新規結果の集計は別の検証用 checkout で、今回の evidence を上書きせずに行う。phase-4d.1 に新規抽出したファイルだけを置き、リポジトリルートで `python3 -B scripts/volta/cta/verify.py --write` を 1 回実行すると summary.csv と evidence.sha256 を新規作成する。ソース派生物、バイナリ、raw ログ、モデルと入出力配列は登録しない。[ライセンス](../../../../../LICENSE) と [第三者表示](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。
