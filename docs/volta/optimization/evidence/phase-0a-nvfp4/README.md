# Phase 0A 再試験　実測と検算の手順

[日本語報告](../../phase-0a-nvfp4-report.md) · [評価コード](../../../../../scripts/volta/eros/w4_nvfp4_quality.py) · [CPU試験](../../../../../scripts/volta/eros/test_w4_nvfp4_quality.py) · [検算コード](verify.py) · [結果](results.csv) · [step別](steps.csv) · [集計](summary.json)

## 非公開データを使わずに検算する

リポジトリのルートでPython標準ライブラリだけを使う。全コマンドで最適化オプション `-O` は使わない。Windowsでは `python3` を `py` に読み替えられる。

```bash
python3 -B docs/volta/optimization/evidence/phase-0a/verify.py
python3 -B docs/volta/optimization/evidence/phase-0a-nvfp4/verify.py
```

2026年12月29日の実行結果（抜粋）

```text
fixed N16/B median +22.489372% wins 8/8 worst +18.590382% (36, 'boat') pass
fixed I16/B median +28.086247% wins 8/8 worst +22.685784% (104, 'boat')
fixed N16/I16 median -8.714378% wins 0/8 worst -13.116377% (36, 'boat')
fixed B/A median +14.437688% wins 8/8 worst +9.003791% (134, 'mug')
all   N16/B median +21.648115% wins 8/8 worst +21.039448% (103, 'boat') pass
all   I16/B median +27.838362% wins 8/8 worst +27.401577% (103, 'boat')
all   N16/I16 median -8.630728% wins 0/8 worst -9.421866% (153, 'mug')
all   B/A median +11.982040% wins 8/8 worst +10.697424% (85, 'mug')
Verified 192 results, 512 steps, 96 prior rows, 36 prior A peaks.
```

[verify.py](verify.py) は重複と不足、旧選定、行数・列数、元の保存行と列の範囲、ノルムとcosineの整合、stepから素材、素材から全体へのノルムと最大位置の合成を調べる。旧Aは [固定24件](../phase-4f.1c/projections.csv) と[全列12件](../phase-4f.1c/outliers.csv) のピーク位置も照合する。4比較の改善率と判定をCSVから再計算し、入力の識別情報、A・Bの成分、重みの誤差、バイト数、実行ファイルとCSVのSHA-256を検査する。リポジトリのテキストは検算時にCRLFをLFへ戻す。実データからの出力再計算には下記の実測が必要。

## 基点、実行環境と入力

- `maestro-mu/tela-volta` の指定基点と、開始時のローカル `feature/w4-quality` の実際のHEADはともに `424c1c11efa6b69fb9286b4a80e12cd26ed6c6eb`。元の `tela-volta` はdetached `5d88f289c79ae001f0e01555d14fa8de6c267226`。両方とも未保存差分なし。[AGENTS.md](../../../../../AGENTS.md) を確認し、指定基点から専用worktree `phase-0a-nvfp4` とブランチ `feature/w4-nvfp4-quality` を作成した。専用worktreeの実測時HEADも指定基点と同じ。新規の評価コードとCPU試験は未コミットの状態で転送した。
- 実測版の `w4_nvfp4_quality.py` は `cbd1b32f3bf2de5d0fb007e90bc224ec2920530ef66fb58ba8dce1640c4853ec`、`test_w4_nvfp4_quality.py` は `9070b0cbbcfb994a1b6e5b28ec06ea6f54b1eed08a715380a9b06a7a1a6aff8d`。依存コード、排他処理、旧結果を含む12ファイルは [summary.json](summary.json) の `files_sha256` に記録した。
- sweetの `~/tela-phase0a-nvfp4.W6z5sYi8`（0700、ディスク空き約15 GiB）で実行。既設のPython 3.14.4、PyTorch 2.10.0+cu126、NumPy 2.5.4、Tesla V100-PCIE-32GB、SM70、driver 580.196.07。GPU排他には [locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) を使用。開始前にロックファイルはなく、同スクリプトの標準動作で `/tmp/tela-volta-phase2a.lock` を作成し、非ブロッキング排他を取得した。既存2サービスの状態、キュー、使用率、プロセス、使用量の確認が前後で成功。前後とも658 MiB、終了コード0。
- [旧手順](../phase-0a/README.md)、[台帳](../phase-4f.1c/ledger.json)、[分割](../phase-4f.1c/split.json)、[旧集計](../phase-0a/summary.json) に照らし、W8、既存W4、校正 `cal_t`・`cal_r` の `sums.f64`、船・マグの `samples.f32`、各 `ops.csv` とRequest先頭21項のハッシュを前後で照合した。`inputs` に結果を保存。校正は8 × (587 + 715) = 10,416行で、再計算したRMS、入力成分、保存BF16係数のハッシュも8射影すべて台帳に一致した。評価行は係数やスケールの選択に使っていない。

### 評価入力と行番号

Phase 4F.1cのW8、320 × 192、22フレーム、Dense、LCM 8 step、CFG 1、shift 12/3。[観測コード](../../../../../scripts/volta/eros/observe.h) の保存式は `(M-1)*j//7`（j = 0～7）。各stepの8行を時系列順に並べ、船64行にマグ64行を連結した。step、行、列はすべて0始まり。

| 素材 | seed | M | 各stepで保存した行 | 区間 |
|---|---:|---:|---|---|
| [船 T2VA](../phase-4f.1c/short_boat-stats.json) | 702026 | 585 | 0, 83, 166, 250, 333, 417, 500, 584 | テキスト0～90、音声91～164、映像165～584 |
| [マグ Ref2VA](../phase-4f.1c/short_mug-stats.json) | 703033 | 734 | 0, 104, 209, 314, 418, 523, 628, 733 | テキスト0～179、音声180～253、映像254～673、参照画像674～733 |

区間は保存済みW8 Requestの要素数と [H3の次元](../../../../../native/src/models/h3/config.h)、[regroupの順序](../../../../../native/src/models/h3/layout.cpp) から復元した。テキストは465,920または921,600を5,120で、音声は2,368を32で、映像は40,320を96で、マグの参照は5,760を96で割るとMと一致する。テキスト区間の個々のトークンの意味までは推定しない。船は音声を1行も含まず、マグでは209行目だけを含む。

## sweetで実測を再現する

新しい作業ディレクトリで実行する。下記はリポジトリのルートから、基点のアーカイブと今回のPythonファイルだけを転送する例。実験資産や過去の実測先には書き込まない。sweetでディスク空き、RAM、GPUの使用状況を確認し、競合時は開始しない。

```powershell
$base = '424c1c11efa6b69fb9286b4a80e12cd26ed6c6eb'
$job = ssh sweet 'umask 077; mktemp -d "$HOME/tela-phase0a-nvfp4.XXXXXXXX"'
if ($LASTEXITCODE -ne 0 -or -not $job) { throw 'mktemp failed' }
$archive = Join-Path .. ((Split-Path -Leaf $job) + '.tgz')
git -c core.autocrlf=false archive --format=tar.gz -o $archive $base
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
scp $archive "sweet:$job/base.tgz"
scp scripts/volta/eros/w4_nvfp4_quality.py scripts/volta/eros/test_w4_nvfp4_quality.py docs/volta/optimization/evidence/phase-0a-nvfp4/verify.py "sweet:$job/"
Write-Output $job
```

sweetにログインし、表示された新規ディレクトリへ移動してからBashで実行する。ファイルは実測時のLFに揃える。旧CPU試験・新CPU試験は非公開ファイルを読み込まない。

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
dst=$e/phase-0a-nvfp4
mkdir "$dst"
for name in w4_nvfp4_quality.py test_w4_nvfp4_quality.py; do
  sed 's/\r$//' "$name" > "$lab/$name"
done
sed 's/\r$//' verify.py > "$dst/verify.py"
sha256sum "$lab/"*nvfp4_quality.py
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
"$py" -B "$lab/test_w4_quality.py"
"$py" -B "$lab/test_w4_nvfp4_quality.py"
time python3 -B "$lock" "$py" -B "$lab/w4_nvfp4_quality.py" "$job/results" 2>&1 | tee "$job/results.log"
```

実測後の検算は同じBashセッションで行う。新規の展開先に今回の3ファイルだけをリンクする。

```bash
for name in results.csv steps.csv summary.json; do
  ln "$job/results/$name" "$dst/$name"
done
python3 -B "$dst/verify.py"
cd "$repo"
python3 -B scripts/style_scan.py . --include-tests --strict
python3 -B scripts/perf_lint.py --strict
```

## 変換、復号、記録

1. [旧評価](../../../../../scripts/volta/eros/w4_quality.py) の `INDICES`、`selection()`、`samples()`、`fixed_columns()`、`validate_inputs()`、`search()`、`pack()`、`metrics()`、`judge()` を再利用した。[convert.py](../../../../../scripts/volta/eros/convert.py) から入力と台帳の照合処理を、[oracle.py](../phase-4f.1a/oracle.py) からConvRot行列Cと正規化Walsh行列H、BF16展開、回転、W8の独立計算を利用した。
2. `W8 = rotate(int8_weight × row_scale, C.T)`、`L = up @ down`、`R = rotate(W8 × smooth − L, H)`。保存済みのrank 32、BF16係数を共有し、FP64で最大512出力行ずつ計算した。全方式が直接同じRを使う。回転幅は常に256。1射影分のRをGPU上に保持し、N16の全体スケールを射影全体の絶対最大値から一度だけ決定した。
3. Aは幅256で `max(max(R)/7, −min(R)/8)` の1倍。Bは幅256、I16は幅16で1、0.975、0.95、0.925、0.90、0.85、0.80倍を順に試す。各候補を [2⁻²⁴, 65504] に制限し、FP16で格納した値で割り、最近接偶数丸めで [−8, 7] に制限した。全方式でFP64の群ごとの残差二乗誤差和が最小の候補を使い、同点では先の候補を残した。
4. N16は [形式定義](../../../../../native/src/kernels/linear/nvfp4_format.h) と[重み量子化処理](../../../../../native/src/kernels/linear/nvfp4_quant.cu) を参照。`g = max(amax/(6×448), 1e−12)` はFP32、全ゼロ時は1。16要素の絶対最大値bをFP32にし、`b/(d×g)` をd = 6、5、4、3.5の順に非負E4M3へ最近接偶数丸めし、448に有限飽和させた。最初の勝者を固定し、そのコードの−1、+1を順に試す。範囲外と重複を除外し、0x7fは拒否する。復号したsとgをFP64に広げ、`R/(s×g)` をE2M1の ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} へ最近接偶数丸めし、飽和させた。s = 0は復元値0。要素の重みは全て1。製品版のFP32探索とのビット一致は仮定せず、クリップ探索、HSVD再推定、追加のHadamard16、SM120の並べ替えは行わない。
5. 偶数K列を下位、奇数列を上位ニブルに格納。N16は符号ビット付きコード `uint8[N,K/2]`、局所 `uint8[N,K/16]`、全体 `float32[1]`。CPUで格納バイトを復号してRmを作り、`Wm = (rotate(Rm, H.T) + L) / smooth`、`Ym = X @ Wm.T`、`Y8 = X @ W8.T` をFP64、biasなしで評価。固定列は符号・指数・仮数を別に展開し、`Z = X/smooth` から `rotate(Z,H) @ Rm.T + (Z @ down.T) @ up.T` で照合した。全体スケールは低ランク項に掛けない。

### 記録の読み方と試験結果

- [results.csv](results.csv) は8射影 × 4方式 × 船・マグ・両方 × 固定・全列。[steps.csv](steps.csv) は8射影 × 4方式 × 2素材 × 8 stepで全列のみ。`ref_l2` はW8、`output_l2` は各方式、`abs_l2` は差のFrobeniusノルム。`rel_l2` は差をW8で割った値。`peak_scene/step/row/col` は最大絶対誤差を取る素材、step、元の行、元の出力列。分母ゼロは未定義、非有限値は実行を中止する。
- [summary.json](summary.json) の `projections[].methods` に残差と復元重みの誤差、共通係数を除くバイト数、成分ハッシュ、ゼロ数、局所スケールの最小・第1四分位・中央値・第3四分位・最大を記録。N16はgを掛ける前の復号値。`ratio_counts` はINT4各倍率の選択数。`scores` は素材等重みの改善率と判定。事前の進行目安を適用する主比較はN16対B。
- [旧検算](../phase-0a/verify.py) 96行、[旧CPU試験](../../../../../scripts/volta/eros/test_w4_quality.py) 7件、新CPU試験8件が合格。全16コード、非負E4M3の127有限コード、全境界とその両隣、ゼロ、同点、飽和、外れ値、ニブル、非有限入力、チャンク1・4・9行、独立スカラー探索256群、固定列の独立計算、ピーク位置を検査した。
- 先行153・191はそれぞれ5.186秒、10.426秒。既存Aの全バイト、旧A・Bのハッシュと出力、全方式の固定列を照合してから36、134、104、85、22、103を順に測定。8射影の測定は100.370秒、入力の前後照合とロック処理を含む実時間は147.806秒。PyTorchの最大割当は2,360.14 MiB。推論時間・推論用VRAMの測定は行っていない。
- 独立FP64計算との絶対差は最大1.72804×10⁻¹¹（191、I16）。要素ごとの許容値 `1e−9 + 1e−11 × |基準値|` に対する最大比は0.006751。旧A・Bの96行で相対L2、絶対L2、基準ノルム、cosine、最大絶対誤差の差はすべて0。新検算はsweetとWindowsの両方で合格。
- `style_scan.py . --include-tests --strict` は終了0。既存の類似コードの表示あり。`perf_lint.py --strict` は違反0、終了0。製品コード・カーネルは変更せず、nativeビルド、CTest、spill、全層変換、checkpoint出力、入力再採取、動画生成、Phase 0Bの再実行は行っていない。環境変更、新規ダウンロード、RunPod利用、push、PR、外部公開なし。
