# Phase 0A 追加実験　I16E・I32の検算と再測定

[日本語報告](../../phase-0a-i16e-i32-report.md) · [評価](../../../../../scripts/volta/eros/w4_i16e_i32_quality.py) · [CPU試験](../../../../../scripts/volta/eros/test_w4_i16e_i32_quality.py) · [前回の実験](../phase-0a-nvfp4/README.md)

## Gitの記録だけで検算する

リポジトリ直下でPython 3.10以降の標準ライブラリを使う。Windowsは `python3` を `py` に読み替えられる。検査にassertを使うので、全手順で `-O` は指定しない。

```bash
python3 -B docs/volta/optimization/evidence/phase-0a/verify.py
python3 -B docs/volta/optimization/evidence/phase-0a-nvfp4/verify.py
python3 -B docs/volta/optimization/evidence/phase-0a-i16e-i32/verify.py
```

今回の [verify.py](verify.py) からも[前回の検算](../phase-0a-nvfp4/verify.py)を呼び出す。CSVのキー全組合せ、重複、行列数、元行・出力列の範囲、cosineとノルム、stepから素材、素材から両素材への合成、ピーク位置、全比較の中央値・改善数・勝敗・最悪値、前回4方式の全項目と成分ハッシュを検査する。列2320のL2・RMSE・最大値の関係を調べ、全列のピーク位置と突き合わせる。重み指標の合算、候補数、配列サイズ、入力の前後一致、実行版・CSVのSHA-256も確認する。GitのテキストはCRLFをLFに戻して照合する。元のテンソルからの再計算は下記の実測手順で行う。

## 開始状態と入力

2026年12月29日 JST。[AGENTS.md](../../../../../AGENTS.md) を確認した。指定基点、`feature/w4-nvfp4-quality` の開始HEAD、実測時HEADはすべて `83738a109caa0fc004c8676a01ba9e8b0e0dac12`。開始時の `phase-0a-nvfp4` は未保存変更なし。このworktreeに新規ファイルだけを追加した。評価・テストは未コミットで実行し、実行前後のハッシュを [summary.json](summary.json) の `before.files_sha256` と `after.files_sha256` に記録した。

| 実行版 | SHA-256 |
|---|---|
| w4_i16e_i32_quality.py | `ce4d8fa612927e69bbdd9f4a8e79c62c7a41e6ebc48679f4a696ee8d582b7b81` |
| test_w4_i16e_i32_quality.py | `2dd812fa85d8cb2aa6a3c57da7585a4fbb5ed88a765745fd59aa32fed97503e5` |

sweetの `~/tela-phase0a-i16e-i32.aBGR4HEF`（0700、開始時のディスク空き約15 GiB）を使用した。Python 3.14.4、PyTorch 2.10.0+cu126、NumPy 2.5.4、Tesla V100-PCIE-32GB、SM70、driver 580.196.07。前回と同じ既設環境で、[locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) が `/tmp/tela-volta-phase2a.lock` を排他取得し、サービスのキュー・稼働状態、GPU使用率とプロセスを確認した。

- [台帳](../phase-4f.1c/ledger.json) と[前回集計](../phase-0a-nvfp4/summary.json) に対し、W8、保存W4、校正2件の `sums.f64`、評価2件の `samples.f32`、各Requestの先頭21項と `ops.csv` を照合した。校正は `cal_t` と `cal_r` の計10,416行。再計算したRMSと保存BF16係数のSHA-256は `before.coefficients` と `after.coefficients`、ほかの入力は各 `inputs` にある。
- [Phase 4F.1c](../phase-4f.1c/projections.csv) で各種別の `scope=both`、`requant_rel` の最大と昇順25番目を確認した。indexは153、191、36、134、104、85、22、103。固定出力列は前回の70列または71列。Kは全次元。射影の選び直し、再校正、評価入力によるスケール調整は行わない。
- 保存済み短尺W8は320 × 192、22フレーム、Dense、LCM 8 step、CFG 1、shift 12/3。船T2VA（seed 702026）の元行は0, 83, 166, 250, 333, 417, 500, 584。マグRef2VA（703033）は0, 104, 209, 314, 418, 523, 628, 733。各8 step × 8行を船、マグの順に連結した。行の区分は[前回の保存レイアウト](../phase-0a-nvfp4/README.md)に従う。

## sweetで再測定する

Windowsのリポジトリ直下から基点のアーカイブと今回のスクリプトだけを転送する例。sweet側に毎回新しいディレクトリを作る。

```powershell
$base = '83738a109caa0fc004c8676a01ba9e8b0e0dac12'
$job = ssh sweet 'umask 077; mktemp -d "$HOME/tela-phase0a-i16e-i32.XXXXXXXX"'
if ($LASTEXITCODE -ne 0 -or -not $job) { throw 'mktemp failed' }
$archive = Join-Path .. ((Split-Path -Leaf $job) + '.tgz')
git -c core.autocrlf=false archive --format=tar.gz -o $archive $base
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
scp $archive "sweet:$job/base.tgz"
if ($LASTEXITCODE -ne 0) { throw 'archive transfer failed' }
scp scripts/volta/eros/w4_i16e_i32_quality.py scripts/volta/eros/test_w4_i16e_i32_quality.py docs/volta/optimization/evidence/phase-0a-i16e-i32/verify.py "sweet:$job/"
if ($LASTEXITCODE -ne 0) { throw 'script transfer failed' }
Write-Output $job
```

sweetにログインし、表示された新しい作業ディレクトリに移動してからBashで実行する。空き容量・GPU競合を確認し、既存ジョブを停止しない。旧資産は読取り専用とする。

```bash
set -euo pipefail
umask 077
df -h .
free -h
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=process_name,used_memory --format=csv
job=$PWD
mkdir repo read tmp
tar xzf base.tgz -C repo
repo=$job/repo
e=$repo/docs/volta/optimization/evidence
lab=$repo/scripts/volta/eros
dst=$e/phase-0a-i16e-i32
mkdir "$dst"
for name in w4_i16e_i32_quality.py test_w4_i16e_i32_quality.py; do
  sed 's/\r$//' "$name" > "$lab/$name"
done
sed 's/\r$//' verify.py > "$dst/verify.py"
sha256sum "$lab/"*i16e_i32_quality.py
py=$HOME/venvs/comfy-v100/bin/python
lock=$repo/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
export TMPDIR=$job/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=$e/phase-4f.1a:$e/phase-4f.1b
export CHECKPOINT=$HOME/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture
cd "$job/read"
ln -s "$HOME/tela-phase4f1c/private" private
ln -s "$e/phase-4f.1c" public
python3 -B "$e/phase-0a/verify.py"
python3 -B "$e/phase-0a-nvfp4/verify.py"
"$py" -B "$lab/test_w4_quality.py"
"$py" -B "$lab/test_w4_nvfp4_quality.py"
"$py" -B "$lab/test_w4_i16e_i32_quality.py"
time python3 -B "$lock" "$py" -B "$lab/w4_i16e_i32_quality.py" "$job/results" 2>&1 | tee "$job/results.log"
```

実測後の検算は同じセッションで行う。新規展開先に集計4ファイルだけをリンクする。

```bash
for name in results.csv steps.csv column2320.csv summary.json; do
  ln "$job/results/$name" "$dst/$name"
done
python3 -B "$dst/verify.py"
cd "$repo"
python3 -B scripts/style_scan.py . --include-tests --strict
python3 -B scripts/perf_lint.py --strict
```

## 実装と記録の読み方

1. [前回の評価コード](../../../../../scripts/volta/eros/w4_nvfp4_quality.py) の `residual()` で、各射影のW8をConvRotから戻し、`R = rotate(W8 × smooth − up @ down, H)` をFP64で計算した。rank 32・Walsh幅256を維持し、同じRから前回の `quantize()` で4方式を再計算、新規2方式も直接Rから作った。前回のグローバル変数と既存ファイルは変更していない。
2. I16EとI32はともに符号付きINT4、`base = max(max(v)/7, −min(v)/8)` で倍率1、0.975、0.95、0.925、0.90、0.85、0.80を順に試した。I32は幅32で [search()](../../../../../scripts/volta/eros/w4_quality.py) のBを採用し、候補を [2⁻²⁴, 65504] に制限してFP16に格納した。
3. I16Eは幅16。全群のbaseの最大値を、射影全体の正負の極値からFP64で算出した。`g = FP32(max(bmax/448, 1e−12))`、全ゼロ時は1。FP16を経由せず `FP32(base × ratio / FP64(g))` を非負E4M3に最近接偶数丸めした。有限飽和の上限448、最小正値2⁻⁹、0x7fは拒否。7倍率は降順なので同じコードは連続する。先頭だけを選択対象とし、隣接コードの追加探索はしない。復号局所値とgの積をFP64で使い、ゼロスケールなら整数もゼロにする。
4. 各候補で格納スケールを復号後にINT4を最近接偶数丸めで再計算し、[−8, 7] に制限する。残差のFP64二乗誤差和が最小の候補を選び、同点は先の候補を残した。偶数K列を下位、奇数を上位に置き、INT4は2の補数、N16は符号・絶対値で格納。パック後の配列からCPU FP64で復号し、`Wm = (rotate(Rm, H.T) + up @ down) / smooth`、`Ym = X @ Wm.T` をbiasなしで評価した。
5. 固定列とindex 153の列2320は別々に検査した。独立復号したRmと `Z = X/smooth` を使い、`rotate(Z,H) @ Rm.T + (Z @ down.T) @ up.T` と元座標の結果を比較。許容値は `1e−9 + 1e−11 × |基準値|`。列2320は旧固定列に含めない。

[results.csv](results.csv) と [steps.csv](steps.csv) は前回と同一の列定義。ノルムは `ref_l2` がW8、`output_l2` が各方式、`abs_l2` が差。`both` は検算用。分母ゼロは未定義、非有限値は実測を停止する。[column2320.csv](column2320.csv) の `peak_row` は列2320内の元行、`all_peak_row` と `all_peak_col` は同じstepの全列最大位置。すべて0始まり。

[summary.json](summary.json) の `projections[].methods` に各配列の型・バイト数・ハッシュ、局所スケールの最小・第1四分位・中央値・第3四分位・最大、回転後残差と復元重みの誤差を保存した。E4M3の分布はgを掛ける前の復号値。`search` は倍率選択数、丸め後に範囲外となった要素数と全要素に対する割合、I16Eの実候補数1～7の群数、非ゼロ群でのゼロスケール数。`aggregate` は8射影を合算した値。`scores` は相対L2と最大絶対誤差で分けた。旧目安の判定は新2方式の相対L2のB比だけに付けた。

## 実施結果

- 旧Phase 0Aの96行と前回の192行・512行の検算に合格。既存CPU試験は7件＋8件、新規は7件が合格した。新規試験初回は合成入力K=256で[旧fixture](../phase-4f.1a/oracle.py)のパック済み列128を参照できず、合成例だけをK=512に修正した。独立スカラー探索、符号別極値、FP32丸め順、E4M3境界、重複・同点、ゼロ・飽和、INT4全ニブル、非有限入力、16・32・256境界、チャンク1・3・7・11行、回転と列位置を検査した。
- 先行153と191は6.952秒と14.762秒。保存A、旧4方式のコード・局所および全体スケール・係数、前回の出力指標・位置、独立FP64を照合後、残り6射影を測った。全8射影で保存Aの391,372,800バイトが一致。前回の192行と512行はキーと非浮動小数点の項目が完全一致し、浮動小数点6項目の最大差は0（許容差 rtol=1e−12、atol=1e−12）。入力・実行ファイルの前後差は0。
- 固定列の独立計算との最大差は1.72804×10⁻¹¹（191、I16）、診断列は9.09495×10⁻¹²（153、I16E）。8射影の実測は142.236秒。前後照合と排他処理を含む実時間189.092秒、PyTorch最大割当2,360.14 MiB。GPU使用量は前後とも658 MiB。終了コード0。推論性能は測定していない。
- 新検算はsweetとWindowsで合格。どちらも `Verified 288 results, 768 steps, 96 column diagnostics, 192+512 prior rows.` を確認した。`style_scan.py . --include-tests --strict` は終了0で既存の類似コード表示あり。`perf_lint.py --strict` は違反0、終了0。製品コード、CUDA、loader、モデル、既存記録に変更なし。nativeビルド、CTest、spill、全層変換、checkpoint作成、再採取、生成、Phase 0B、RunPod、新規ダウンロード、push、PRは実施していない。
