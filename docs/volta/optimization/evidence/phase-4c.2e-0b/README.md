# Phase 4C.2E-0B　PV の独立検証

[結果と停止理由](../../phase-4c.2e-0b-report.md) ・ [論文と公開実装](../../pv-precision-research.md) ・ [測定 JSON](summary.json) ・ [監査結果](audit.log)

**証拠の整合性と数値の合格は別に判定する。** k=15 と FP32 PV は旧 12 条件を満たし、新しい 334 条件で未達が残った。製品に組み込むコードや既存 fixture の更新は含めない。

## オフライン監査

このディレクトリで Python 3.10 以降の標準ライブラリを使う。4C.2C、4C.2D、4C.2E-0 の隣接証拠が必要。

```bash
python3 -B verify.py
python3 -B verify.py --require-pass
```

通常は 0、2 行目は数値未達のため 1 が期待値。旧 verify.py を元のディレクトリで実行し、旧未達 8 件、群集合、k=0 指標、境界、policy、half の中点、測定数、SASS、spill、Sanitizer、counter とハッシュを検査する。すべて LF に正規化する。manifest は自身と audit.log を除く本ディレクトリのファイルを対象とする。実モデルの入力や個別出力が必要な再計算は sweet で行う。

## 証拠の読み方

| ファイル | 対象 |
|---|---|
| [derive.py](derive.py)、[pv.cuh](pv.cuh)、[build.sh](build.sh) | 4C.2D と固定 H3 の非公開コピーだけに適用する変更。k=0 は保存済み l0。PV_K=-1 が FP32 SIMT、他は各固定指数。Dense は同じ製品ライブラリをリンクし 129 行の各 policy の出力を保存 |
| [tests.py](tests.py)、[attention.csv](attention.csv)、[policy.csv](policy.csv)、[limits.csv](limits.csv) | 前回の 6 入力、Spark 2 選択と Dense 1 選択。y0 / y128 は先頭と最終 query の非ゼロとなり得る成分、ln は自然対数 LSE。空欄は未定義または非該当。check は通常どおり全選択で代表処理を省き、dump は検査用に代表も生成 |
| [corpus.csv](corpus.csv)、[corpus-policy.csv](corpus-policy.csv)、[large.csv](large.csv)、[invalid.csv](invalid.csv) | 主要 4 方式×2,060 群。all_bits は当該入力の全行 O が旧版と一致、changed は該当抽出群で変わった成分数。全方式で有効 LSE の照合を実施。policy の bit_exact は各方式の normal と一致、invalidated は全有効 O / LSE が NaN。stage 列は Admission と Warnings の OR。invalid は 27 異常実行×4 |
| [micro.cu](micro.cu)、[micro.csv](micro.csv) | 16×16×16 で有効積を 1 個に限定。cast は GPU の半精度変換後、hmma は加算後の実測。CPU 比較は verify.py の struct で実施 |
| [trace.py](trace.py)、[sweep.py](sweep.py)、[sweep.csv](sweep.csv)、[sweep-policy.csv](sweep-policy.csv) | sweep_0〜333 は新規、334〜345 は既存入力。target は目標 −log₂ P、gap は実 operand での最大差、p は exp(−gap)。各 129 行を 1 群として判定し、3 tile の代表行に同じ群判定を併記。cast_zero は nonzero から zero への項数、mass は最終座標の消失質量、lost_y は脱落した符号付き寄与、delta は全 P 丸めによる予測差、bound はその絶対上限。k=15 の直接観測値から各倍率を模擬。FP32 exp がすでに 0 の項は含まない |
| [alternatives.csv](alternatives.csv)、[tiles.cu](tiles.cu)、[tiles.csv](tiles.csv)、[tiles-time.csv](tiles-time.csv) | alternatives は CPU で P の表現と積和を分離する対照。tiles は実測の小規模別 kernel。全体最大、局所最大、追加 TC、SIMT 残差、選択再計算を比較。extra は 3 行×3 区間中の追加処理数。時間は 1,038 CTA 全体の µs。全尺 Attention 比には使わない |
| [cancellation.csv](cancellation.csv) | cancel_order 14 条件について従来の独立 FP64 行列積と、math.fsum による分子と解析式の両方を照合。matrix_result は前者、new は後者。全方式の 129 行で同じ query と key 集合を使用。行列積で参照が 0 になる場合を含むため、旧試験 CSV は上書きしない |
| [k0](k0.bench.csv)、[k14](k14.bench.csv)、[k15](k15.bench.csv)、[fp32](fp32.bench.csv)、[カウンタ](counters.csv) | 4 条件×各 11 回。full は指数0、v は V のみ、qk は Q/K 補正、mixed は両経路。本文中の Summary 適用は merge_ms。summary_ms は代表作成。*.memory は同時確保時の要求バイトと空き容量。*.ptxas.log、*.sass.log、*.spills.json は各 binary の静的検査。実行命令数は counters.csv |
| [gpu.log](gpu.log)、[cpu.log](cpu.log)、[checks.log](checks.log)、[sanitizer.log](sanitizer.log) | lock 内の前後、CPU CTest、処理数、GPU component、Sanitizer。実行 host の絶対パス、既存アプリの識別子、Profiler PID は除外 |

## sweet での再現

固定の 1Cat / CUTLASS は [4C.2D と同じ配置](../phase-4c.2d/README.md)。PREV は tests70 を保持する 4C.2B、C は source と adapter のある 4C.2C、D は 4C.2D の実行領域、A は [4C.2E-0](../phase-4c.2e/acceptance/README.md) の非公開領域。D/data、A/data、A/plain、A/references の有効な保存結果と各入力が必要。A の references は旧 reassess.py で作られた独立 FP64 の値。新規 capture、モデル取得、Reblock は行わない。CUDA 12.9.86、GCC 14、Python 3.14、NumPy 2.3.5。同期や検証用のコピーを timing 区間に入れない。

```bash
set -euo pipefail
umask 077
export PREV=/path/to/4c2b C=/path/to/4c2c D=/path/to/4c2d A=/path/to/4c2e
here=/path/to/repo/docs/volta/optimization/evidence/phase-4c.2e-0b
work=$(mktemp -d "$HOME/tela-phase4c2e0b.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$here"/*.{py,cu,cuh,sh} .
source "$D/env.sh"
export PYTHONPATH="$PWD:$A:$PYTHONPATH"
bash build.sh >build.raw 2>&1
bash inspect.sh >inspect.raw 2>&1
bash trace.sh >probe.build 2>&1
bash regress.sh >cpu.raw 2>&1
for stage in bench numeric corpus micro regression sanitize sweep; do
  bash run.sh "$stage" >"$stage.raw" 2>&1
done
python3 -B tiles.py generate
bash run.sh tiles >tiles.raw 2>&1
python3 -B tiles.py check
python3 -B cancellation.py
bash run.sh extra >extra.raw 2>&1
bash run.sh counters >counters.raw 2>&1
bash tilecheck.sh >tilecheck.raw 2>&1
python3 -B collect.py
```

作業領域は disk 上の空ディレクトリとし、保存領域とは分ける。ccache、最大 3 並列でコンパイルする。全 GPU 段階で D/gpu.sh の lock と競合検査を再利用する。使用中は実行せず、既存プロセスは維持する。Profiler は [profile.sh](profile.sh) のハッシュ、synthetic input、一般ユーザーでの起動確認を通過した場合だけ、既存の sudo -n ncu を使う。D で検証済みの引数制限を維持するため専用ディレクトリの full に full または qk の合成入力を置く。集計は元の fixture 名で区別する。clock 制御を行わない。

collect.py が列挙した集計だけを public.tar.gz にする。実験ディレクトリ、実モデル配列、行写像、動的指数の列、派生した外部 header、バイナリ、raw ログは公開対象外。比較用の新しい空の証拠ディレクトリに集計と本手順・ソースを置き、隣に過去の証拠を保持した状態で `python3 -B verify.py --seal` を一度だけ実行し、続いて `python3 -B verify.py >audit.log` とする。既存 manifest の更新は禁止している。別測定では時間・ハッシュ・機器条件の差を明示する。
