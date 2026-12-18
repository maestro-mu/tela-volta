# Phase 0B　再現手順と検算

[結果と判断](../../phase-0b-report.md) · [0Aの基準](../phase-0a/README.md) · [4F.1cの実験配置](../phase-4f.1c/README.md) · [検算スクリプト](verify.py)

## 保存した数値だけを検算する

リポジトリ直下で以下を実行する。Python 3.10以降の標準ライブラリで動作し、GPU、モデル、非公開データを使わない。assertを使うため `-O` は付けない。

```bash
python3 -B docs/volta/optimization/evidence/phase-4f.1c/verify.py
python3 -B docs/volta/optimization/evidence/phase-0a/verify.py
python3 -B docs/volta/optimization/evidence/phase-0b/verify.py
```

4F.1cの動画記録38件、0Aの96行、0BのA・B・X計144行を検査する。0Bの検算では重みの台帳、倍率ごとの件数、採用条件、旧モデルの記録との整合、最終latentの各指標、hiddenの行別寄与と警告差を再計算する。モデル実体の再読込、CUDA出力やメディアの再測定は下記の実機作業に含まれる。

| 確認項目 | この測定での値 |
|---|---|
| B / Xの全列改善率中央値 | 11.982040% / 12.544873% |
| Xで最大絶対誤差がBより5%超増えた組 | 6/16 |
| 変換台帳、MSE減少率 | 200射影、22.867611% |
| W8に対する相対L2の旧→新 | 映像 0.349539 → 0.280303、音声 0.388492 → 0.541423 |
| 旧W4と比べて警告ビットが増えた箇所 / 消えた箇所 | 6 / 7 |

## 開始時点と実験環境

2026年12月18日 JST。専用worktree `C:/Users/mune/tela_volta/phase-0a`、`feature/w4-quality`。開始時のHEADと追跡先は `8fb7f589ca0efac1e9b42aa6a67a2784d4bc0b9c`、`git diff --stat 8fb7f58` は空、未追跡ファイルなし。測定はこのベースのLFアーカイブに実験用スクリプトを追加して行った。実装をまとめたコミットは `e62121fd736a93278cb0244b11a4f1af32063072`。製品のCUDA、ABI、loader、既存の実行ファイルは変更していない。

- sweetの実験ディレクトリは `/home/mune/tela-phase0b.Xp4EBwjs`、モード0700。`work/` に新モデル、再開用台帳、生成コマンドと生データ、`out/` にこのディレクトリのCSV・JSON、`logs/` に各工程のログを保管した。モデル、動画、テンソル、観測用バイナリをGitに含めていない。
- Tesla V100-PCIE-32GB 1枚、SM70、driver 580.196.07、CUDA 12.9、GCC 14、ccache、既設のPython 3.14.4、PyTorch 2.10.0+cu126、NumPy 2.5.4、ffmpeg、ffprobe。GPU工程では [locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) が `/tmp/tela-volta-phase2a.lock` を取得し、開始前と終了後に既存サービスとGPUの空きを確認した。終了時のアイドル使用量764 MiB。他ジョブの停止、設定変更、並行ビルドは行っていない。
- ディスク空きは開始時32,680,423,424 B、変換直前32,567,595,008 B、確定後21,563,940,864 B、短尺の保存後15,889,928,192 B。中間の全射影を別ファイルに積み上げず、同じファイルシステムに旧W4のコピー1本を作った。再実測にはモデル1本分に加え7 GiB以上の空きが必要。**保存直後の空きではもう1組の作成はできない。** 数値の検算には追加のモデル領域は不要。

## 入力と同一性

[4F.1cの分割](../phase-4f.1c/split.json) · [旧台帳](../phase-4f.1c/ledger.json) · [0Aの入力ハッシュ](../phase-0a/summary.json) · [0Bの事前記録](preflight.json)

| 入力 | SHA-256 |
|---|---|
| W8原本、下記 `CHECKPOINT` | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| 旧W4、`private/eros-v1-orthfix-w4-r32.safetensors` | `2d0b65215537d6fcc5d4b0a740b23e5641e3652345d93c5fea1208506a0605cd` |
| 船の評価用テキスト、4F.1c当時の改行を含む | `b6ea131695fd5a8d35926d607b6a4722c114230acf9c8722e4fd31bbaa3b1990` |
| 旧W8、`short_boat_w8/post.f32` | `c14a158b913f399150f8471c4a7f6f3587290135ea795c79b768bff0f26f81c4` |
| 旧W4、`short_boat_w4/post.f32` | `96e7e884dd51326b3f22746656d22d1b5c0a6ce48f0dee8dcd9f78378fc30f87` |

0Aの校正2件 `cal_t`（704100）・`cal_r`（704101）の列別二乗和を [convert.py](../../../../../scripts/volta/eros/convert.py) で再確認した。評価は船T2VA（702026）とマグRef2VA（703033）のW8保存行。各stepの行位置は `floor((M−1)j/7)`、`j=0…7`、船M=585、マグM=734。各64行、入力次元は全て使う。8射影のindexは153、191、36、134、104、85、22、103。旧台帳の4種別それぞれの最大と昇順25番目を再確認した。新たにDiTを実行したのは船T2VAの新W4だけ。

## sweetで実測を再現する場合

以下は**新規実験を行う場合**の手順。上記の実験ディレクトリへの再実行はしない。4F.1cの非公開測定データと同じビルド、資産がsweet上に存在し、ディスクに余裕があることを確認する。リポジトリ直下で `git -c core.autocrlf=false archive --format=tar.gz -o ../phase-0b-repro.tgz HEAD` を実行し、sweetの新しい非公開ディレクトリに `base.tgz` として転送する。以下のBashはそのディレクトリを起点に、同じシェルで順に実行する。

```bash
set -euo pipefail
umask 077
job=$PWD
old=$HOME/tela-phase4f1c
repo=$job/source
e=$repo/docs/volta/optimization/evidence
lab=$repo/scripts/volta/eros
py=$HOME/venvs/comfy-v100/bin/python
lock=$repo/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
mkdir source tmp out logs
tar xzf base.tgz -C "$repo"
export TMPDIR=$job/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=$e/phase-4f.1a:$e/phase-4f.1b:$lab
export MODELS=$HOME/ComfyUI/models
export CHECKPOINT=$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture PATH=/usr/local/cuda-12.9/bin:$PATH
ln -s "$old/private" private
ln -s "$e/phase-4f.1c" public
ln -s "$old/source/native/assets" assets
df -B1 .
sha256sum "$CHECKPOINT" private/eros-v1-orthfix-w4-r32.safetensors \
  private/short_boat_w{8,4}/{hidden.f32,post.f32,ops.csv,short.mp4,samples.f32} \
  private/short_mug_w8/samples.f32 "$old/source/native/tests/fixtures/volta_t2va.txt" \
  "$old/inspect" > logs/inputs.sha256
python3 -B "$e/phase-4f.1c/verify.py"
python3 -B "$e/phase-0a/verify.py"
"$py" "$lab/test_w4_quality.py"
"$py" "$lab/test_w4_phase0b.py"
```

[0AのCPU試験](../../../../../scripts/volta/eros/test_w4_quality.py) 7件と [追加試験](../../../../../scripts/volta/eros/test_w4_phase0b.py) 3件を実行した。独立なNumPy計算、追加3倍率が選ばれる例、同点、INT4のパック往復、採否の境界、未変更領域の符号付きゼロとヘッダーの差を検査した。

### 変換、事前照合、確定

```bash
python3 "$lock" "$py" "$lab/w4_screen.py"
"$py" "$lab/w4_short.py" preflight
df -B1 .
python3 "$lock" "$py" "$lab/w4_all.py" --limit 2
python3 "$lock" "$py" "$lab/w4_all.py"
python3 "$lock" "$py" "$lab/w4_all.py" --finish "$old/inspect"
df -B1 .
```

- [w4_screen.py](../../../../../scripts/volta/eros/w4_screen.py) は [w4_quality.py](../../../../../scripts/volta/eros/w4_quality.py) の探索を使用する。FP64で最大512出力行ずつ処理する。`max(max/7, −min/8)` に倍率を掛け、`[2⁻²⁴, 65504]` に制限しFP16化する。その値で除算、最近接偶数丸め、`[−8, 7]` に制限して偶数列を下位に格納する。初めの7候補の最良値を保存してから追加3候補を評価する。格納値での二乗誤差が厳密に下がる場合だけ更新する。固定列は0Aの70列または71列。全列計算の該当列を独立なFP64参照と突き合わせる。
- [w4_all.py](../../../../../scripts/volta/eros/w4_all.py) は [screen.json](screen.json) で決まった方式1種類を使う。旧W4と別の一時ファイルに各射影の2成分を書き、fsyncと再読込後に `work/progress.json` を原子的に置き換える。再開時は入力、台帳、方式、スクリプトのハッシュ、完了分の成分ハッシュを検査する。保存完了前の射影は再処理する。既存の確定モデルや不整合な一時ファイルには上書きしない。
- 確定時は [assemble.py](../../../../../scripts/volta/eros/assemble.py) の `layout()` で期待ヘッダーを作り、旧・新とバイト比較する。全成分を再読込し、旧版と同じ `inspect` のハッシュを検証して `schema`、`w4` を通す。ファイル全体のSHA-256を求め、0400に設定し、同一ファイルシステム上の新しい名前にハードリンクして一時名を外す。[conversion.csv](conversion.csv) と [model.json](model.json) に記録する。
- [w4_short.py](../../../../../scripts/volta/eros/w4_short.py) の `preflight` は保存済みの短尺2本とテキスト、tokenizer、Encoder、VAE、旧バイナリ、seed、knotsを照合し、[旧latent](../phase-4f.1c/short_boat-latent.csv) の16件を再現する。実測では変換中に独立したCPU照合を行った。上の手順では直列にした。

### 観測と短尺1回

```bash
"$py" "$lab/w4_short.py" instrument
python3 "$lock" "$py" "$lab/w4_short.py" render
df -B1 .
"$py" "$lab/w4_compare.py"
sha256sum -c logs/inputs.sha256
sha256sum work/eros-v1-orthfix-w4-r32-phase0b.safetensors work/short_boat_new/short.mp4
```

[observe.h](../../../../../scripts/volta/eros/observe.h) の一致を確認し、4F.1cの観測用 `dense.cpp` のコピーだけを再コンパイルした。block 38のAttention outとゲート加算直後を追加保存する。その他のオブジェクトとリンク設定には既存のReleaseビルドを使った。最初のビルドでは最適化後のバイナリから出力ファイル名を文字列で確認できず、実行前に停止した。観測用関数に `gnu::noipa` を付けて再ビルドし、動的ライブラリと6個の出力名を確認後に生成した。[各オブジェクトのSHA-256](observer.json) を残した。

`render` は `inputs.args("boat", 4, False, True)` のモデルパスとプロンプトの参照先を指定し、モデル、実行ファイル、入力、空き容量を再確認する。`work/render.started` を排他的に作成し、既存の出力先や実行記録があれば起動しない。[実行記録](run.json) にステータスと各観測ファイルのハッシュ、[計時記録](wall.json) にCLI起動から終了までの実時間、約20 ms間隔のNVMLサンプルに基づくピーク等を記録した。実行前後で15ファイルのSHA-256が一致した。

### 集計ファイルと再検算

[比較スクリプト](../../../../../scripts/volta/eros/w4_compare.py) は保存済みの3軌道をCPUで処理する。実測時は初回比較後に `segments()` を追加し、この関数だけを同じ保存データに適用した。現行版は一度の比較で全表を生成する。出力を新規作成するため、既存の `out/` に対しては繰り返さない。

| 記録 | 座標と集計方法 |
|---|---|
| [screen.csv](screen.csv) | 8射影 × 3方式 × 固定列・全列 × 船・マグ・両方。重み指標と倍率別件数は射影・方式ごとに1行だけを集計する。`clip_rate` は丸め後にINT4範囲を外れた要素の比率 |
| [conversion.csv](conversion.csv) | 全200射影。`mse_a` と `mse` は回転後の重みの平均二乗誤差。`elements` で重み付けする。`seconds` は同期、転送、パック、Aの照合込み、`peak_bytes` はPyTorchの最大割当 |
| [latent.csv](latent.csv) | `post.f32` は8×42,688のFP32。先頭40,320要素が映像、残りが音声。`old_w8`、`new_w8`、`new_old` の後半が基準。全48行で差の二乗和、両者の二乗和、内積を保存。`decoded_scale_max` は音声だけ最大差を4で割った値 |
| [hidden.csv](hidden.csv) | `hidden.f32` は8×50×585×5,376のFP32。各blockのMLP後、3組で1,200行。[旧400件](../phase-4f.1c/short_boat-hidden.csv) の相対L2、cosine、最大絶対差、RMS比を照合 |
| [segments.csv](segments.csv) | block 36、37、38、39、40、48、49の2組をW8と比較。条件映像なしの `layout::regroup` 順でテキスト [0,91)、音声 [91,165)、映像 [165,585)。336行。各区間の差と基準の二乗和を足し、全行の相対L2を再確認 |
| [block38.csv](block38.csv) | `input_peak` は演算ログの入力、`sample_fp64_peak` は各軌道の保存8行×全列の出力を独立計算した値。CUDA実測とゲート直後の値は新W4のみ。旧2軌道の未観測欄は空欄 |
| [warnings.csv](warnings.csv) | step、block、演算、chunkで2,011件を対応させ、いずれかで警告のある行を収録。`added_old` は `new & ~old`、`removed_old` は `old & ~new` |
| [media.json](media.json) | 3本のMP4、全フレームと音声の復号ハッシュ、時間、RMS、ピーク、無音とクリップの検査結果 |

相対L2は `sqrt(diff_sq / ref_sq)`、cosineは `dot / sqrt(sum_sq × ref_sq)`、RMS比は `sqrt(sum_sq / ref_sq)`。直接計算した差の二乗和を使う。検算初版ではstep 0の小さい差を `x + y − 2 dot` から検査する際に桁落ちを検出した。恒等式の検算に限り、入力の二乗和 `x + y` の16 ULP以内とした。実測は最大2 ULP。採否の閾値、比較指標、保存した数値に変更はない。

別の実測で生成したCSVとJSONを検算する場合は、次のように展開済みのソース側に新しい検算用ディレクトリを作る。既存の結果は保持する。時間、観測バイナリや時間を含むJSONのハッシュには実行ごとの差があり得る。

```bash
check=$(mktemp -d "$e/recheck-0b.XXXXXXXX")
cp "$e/phase-0b/verify.py" out/*.csv out/*.json "$check/"
python3 -B "$check/verify.py"
cd "$repo"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
```

本件の検証は実験用PythonのCPU単体試験、既存記録との回帰検算、sweetでの変換・読込み・短尺観測、静的検査。製品の再ビルド、CTest、CUDA sanitizer、spill再計測、他GPU試験、CIは行っていない。短尺の観察は5フレームの比較と音声の試聴に限り、本人による視聴承認は未確認。
