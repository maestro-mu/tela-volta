# Phase 4C.2E-0C　選択的 PV の独立試験

[報告書](../../phase-4c.2e-0c-report.md) ・ [数値保証範囲案](../../pv-numerical-contract.md) ・ [0B の再現手順](../phase-4c.2e-0b/README.md) ・ [集計](summary.json)

## オフライン監査

同じ checkout の本ディレクトリで Python 3.10 以降の標準ライブラリを使う。隣接する 0B 以前の資料も必要。0B の監査を別プロセスで実行し、元の 334 条件と出力、従来の失敗、群集合、全零例外、最近接丸め、policy、性能標本、実機検査、ハッシュを確認する。

```bash
python3 -B verify.py
python3 -B verify.py --require-pass
```

1 行目は整合性 PASS で終了 0。2 行目は数値ゲート FAIL で終了 1 を期待する。元データの再計算には sweet の保存入力が必要。manifest は LF にそろえた全ファイルのハッシュで、manifest 自身と audit.log を除く。

## 集計の単位

- [oracle.csv](oracle.csv) は 334 条件と対照 12 条件の各 3 query tile。各 tile 内で Q と選択集合が同じことを検査し、GPU 出力の同一性も確認した。先頭行を 64、64、1 回使う。reference は同一 operand、fixed は GPU logit 固定、matrix は従来の FP64。出力は第 0 成分以外ゼロ。logit 観測は Exact の底 2 と自然指数、代表の bias 適用後を区別する。
- [wide.csv](wide.csv) は全 129 行を使った 1 群ごとの指標。k0、k15、fp32 は 0B 同一バイナリを再実行。retry32 と repair は k15 後の選択的 FP32 と FP64 補償加算。marked は k15 に基づく判定を対照にも併記。y と l の添字は行番号。new が同一 operand 参照の判定で、matrix と fixed はそれぞれ別参照での判定。floor と fixed_floor は各 RN32 を判定器へ渡した結果。exact は RN32 と GPU 出力の数値一致、additional はその差の参照ノルム比。exp_rel と cast_rel は 0B で測った p・α・分母から計算した未変換の分子と Rz の差、P 変換だけの差。k0 と k15 以外の cast は 0。再計算中の内部値を推定する列には使わない。空欄は未定義または該当なし。
- [ablation.csv](ablation.csv) は同じオンライン係数を使用した局所再計算と残差加算の CPU 対照。[extreme.csv](extreme.csv) は残り 3 条件の指数座標別比較。[cancellation.csv](cancellation.csv) は正の 1、小項、負の 1 を P、s、m で表し、各 6 順列。分割時は部分和を一旦単一値へ狭める。carry_across_ok は全項を一度に処理する対照。[sums-time.csv](sums-time.csv) は Python 呼び出し込みの ns。実 Attention の分割は別の [challenge.csv](challenge.csv) で検査した。forced64 は選択条件を上書きして全行を補正する。
- [corpus.csv](corpus.csv) は各方式の既存 2,060 群。all_bits と changed は旧 k0 との比較。GPU と FP64 の実 operand 比較に [承認済み判定器](../phase-4c.2e/acceptance/acceptance.py) を使用。実モデルは 1 組 24 query の 6 群で一部重複する。全選択と p20 で各 216 群。[attention.csv](attention.csv) の dense は 6 対照のみ。[limits.csv](limits.csv) は tiny / unit。
- [real.csv](real.csv) は 36 組×2。cast_zero と exp_zero は有効列の変換ゼロと exp 出力ゼロ、rescale_zero は旧質量を掛ける係数のゼロ。zero_mass は行ごとに正規化した消失質量の総和。max_E は P 変換だけの L2 上限推定の最大値。heads は該当組の 0/1、tiles は 64 行単位、channels は書き換え対象数、changed はビットの変化数。actual はデバイス上の圧縮件数。時刻列は通常ビルドの CUDA Event。risk_terms は比較した行で max abs V を使い、正規化した各 key の最大寄与が縮小座標で半 ULP 以下、復元座標で半 ULP 超となる数。ここで ULP は FP32 最小刻み。max_gap と相殺指標も比較行限定。実モデルの指数列・出力は非公開。
- [screen.csv](screen.csv) の母集団は wide が群、実モデルが行。tp/fp/tn/fn は k15 が同一参照を満たさないものを陽性とし、参照計算済みの tested だけで集計。wide は成分別 B、相殺指標 >4、gap ≥100 とその和集合。実モデルは head ごとの成分最大値を使う cast と、1 成分でも候補なら行全体を取る component、row と cast の和集合。head と tile は row を含む単位を丸ごと補正した場合の件数。実装の発動は row のみ。
- [policy.csv](policy.csv)、[wide-policy.csv](wide-policy.csv)、[corpus-policy.csv](corpus-policy.csv)、[large.csv](large.csv)、[invalid.csv](invalid.csv) は admission、warnings、出力・LSE の一致または無効化。check は全選択時に代表を作らず、dump は構造照合のため作る。*-counts.csv は非計測版の実際の補正件数と時間。numeric は dump と check の重複、代表生成の有無があるので発動率に使わない。
- k0、k15、fp32 と r0、r1、r10、r50、r100、r1000 は全尺相当の実測。r の数字は千分率で、検出の後、圧縮時に等間隔の ID に上書きする。body_ms は高速経路のみ、total_ms は補正を含む。互換列 restore_ms と check_ms は複数区間を含むので、内訳は末尾の peak_ms 以降を使う。empty_ms は空起動を 1 回追加した目安で、他の区間から差し引かない。*.memory は要求バイトと確保前後の空き。memory.json は別プロセス 2 回の監視。*.ptxas.log、*.sass.log、*.spills.json は SM70 静的検査、counters.csv は指定カーネル 1 launch の実測。

## sweet での再現

SM70、CUDA 12.9.86、GCC 14、NumPy と long double の仮数 64 bit 以上が必要。PREV、C、D、A は 0B と同じ 4C.2B、2C、2D、2E-0 の非公開作業領域。B は 0B の実行ディレクトリで、派生 header、実行バイナリ、0B の export と probe 測定、D/data と A/references を維持する。新規 capture は不要。作業は権限 0700 のディスク上で行い、過去の領域に出力しない。

```bash
set -euo pipefail
umask 077
export PREV=/path/to/4c2b C=/path/to/4c2c D=/path/to/4c2d
export A=/path/to/4c2e B=/path/to/4c2e0b
here=/path/to/repo/docs/volta/optimization/evidence/phase-4c.2e-0c
work=$(mktemp -d "$HOME/tela-phase4c2e0c.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$here"/*.{py,cuh,sh} "$here/parents.sha256" .
source "$D/env.sh"
export PYTHONPATH="$PWD:$B:$A:$PYTHONPATH"
bash build.sh >rebuild.raw 2>&1
cp rebuild.raw build.raw
bash inspect.sh >inspect.raw 2>&1
bash "$B/regress.sh" >cpu.raw 2>&1
(cd "$C/source"
 python3 -B scripts/perf_lint.py --strict
 python3 -B scripts/style_scan.py . --include-tests --strict
 python3 -B scripts/verify_seppia_sync.py
 python3 -B scripts/test_profile_mem.py) >lint.raw 2>&1
for stage in bench wide numeric regression corpus real challenge memory profile sanitize extra; do
  bash run.sh "$stage" >"$stage.raw" 2>&1
done
python3 -B precision.py
python3 -B controls_hp.py
python3 -B real.py prepare
python3 -B real.py
python3 -B selection.py
python3 -B collect.py
```

実測時は計測用 repair を先にビルドし、単一 head 計測の追加後に同一ソースの repair と observe を再ビルドした。[build.log](build.log) のハッシュを区別する。上の再現では 1 回のビルドを両方に使える。全 GPU 実行は run.sh が D/gpu.sh の共通 lock と競合検査を利用する。既存プロセスを維持し、再試行時も lock を再取得する。通常ユーザーで synthetic.sha256、実行ファイル、既存の profiler ハッシュ、動作を確認した後、profile.sh が D の検証済み sudo -n ncu 部分だけを利用する。

collect.py は許可した集計だけを格納する。private 作業領域のコピーは禁止。再取得した集計は過去と別の作業ツリーで照合する。新規の監査を封印する場合だけ、新しいディレクトリに本手順・ソースと集計を置き、旧証拠を隣接させて `python3 -B verify.py --seal` を 1 回実行し、`python3 -B verify.py >audit.log` とする。再測定でハッシュ、時間、VRAM 空き量が異なる場合は区別する。
