# Phase 0A　再現と結果の検算

[日本語報告](../../phase-0a-report.md) ・ [結果CSV](results.csv) ・ [集計と入力記録](summary.json) ・ [評価](../../../../../scripts/volta/eros/w4_quality.py) ・ [CPU試験](../../../../../scripts/volta/eros/test_w4_quality.py)

## Gitの記録だけで検算する

リポジトリ直下で `python3 -B docs/volta/optimization/evidence/phase-0a/verify.py` を実行する。Python標準ライブラリだけを使う。[検算スクリプト](verify.py) はこの測定の96行について、旧記録からの選定、行数、列数、係数・重みのハッシュ、倍率の件数、誤差と改善率、素材ごとの集計、進行条件を検査する。非公開の重みやActivationから出力を再計算するにはsweetでの実測手順が必要。

```text
fixed B median 14.437688% / worst 9.003791%
all B median 11.982040% / worst 10.697424%
Verified 96 rows, 8 projections. B passes. C unmeasured.
```

## 開始状態と環境

- 2026年12月18日 JST。`maestro-mu/tela-volta` の `origin/feature/volta-optimization` は `6a61335b17f886c943a4616af0d1898b73b9a542`。SSHでのGitHub照会は公開鍵認証で失敗したため、HTTPSの `git ls-remote` とローカル追跡参照を照合した。開始・終了時とも同じSHA。元のcheckoutはdetached `5d88f28`、ローカルの開発ブランチは `a93f817` で45コミット遅れ。どちらも未保存変更なし。
- `feature/w4-quality` はローカル・リモートともに未作成だった。`git worktree add --no-track -b feature/w4-quality ../phase-0a origin/feature/volta-optimization` で専用のcleanな作業ツリーを作成。評価コードは `d7d6eb63a1e9573ff049360011ee5c8643b6d265`。分散実行側の作業ツリーやビルド先は使っていない。
- sweetの専用ディレクトリは `~/tela-phase0a.R608wAnk`、モード0700。開始時の空き31 GiB。AMD EPYC 7402、RAM 123 GiB、Tesla V100-PCIE-32GB 1枚、SM70、driver 580.196.07、既設Python 3.14.4、PyTorch 2.10.0+cu126、NumPy 2.5.4。PyTorchは既設 `comfy-v100` 環境。導入・設定変更なし。
- [locked.py](../../../ref2va/evidence/phase-3b.3-5/locked.py) が `/tmp/tela-volta-phase2a.lock` を排他取得し、既存サービスの稼働状況を前後で確認した。GPU使用量は前後とも764 MiB、終了コード0。GPUジョブの停止、並行ビルドは行っていない。

## 使用した既存データ

[Phase 4F.1cの再現手順](../phase-4f.1c/README.md) ・ [入力分割](../phase-4f.1c/split.json) ・ [変換台帳](../phase-4f.1c/ledger.json) ・ [観測処理](../../../../../scripts/volta/eros/observe.h)

4F.1cの短尺W8、320×192、22フレーム、Dense、LCM 8 step、CFG 1、shift 12/3を使用した。Requestは当時のCLIが構築したもの。保存Requestを読み込む別の回帰試験とは区別した。`summary.json` の `inputs.inputs` に、各 `stats.txt` の先頭21行（テキスト、step間ノイズ、初期値、条件、sigmas等の名前・要素数・SHA-256をLFで連結し末尾にLF）のSHA-256を記録した。4件は相互に異なり、評価2件の各項は旧公開記録とも一致した。

| 用途 | 既存ディレクトリ | seed | 1 stepの行数 M | 使用した行 |
|---|---|---:|---:|---|
| 校正・船T2VA、近景 | `cal_t` | 704100 | 587 | 全行の列別二乗和、8 step |
| 校正・船Ref2VA、同じ近景テキストと船の参照 | `cal_r` | 704101 | 715 | 全行の列別二乗和、8 step |
| 評価・船T2VA、元の構図 | `short_boat_w8` | 702026 | 585 | 0, 83, 166, 250, 333, 417, 500, 584 |
| 評価・マグRef2VA | `short_mug_w8` | 703033 | 734 | 0, 104, 209, 314, 418, 523, 628, 733 |

校正用の船と評価用の船は同系統の素材。マグは校正から除外した。校正2件の計10,416行から [convert.py](../../../../../scripts/volta/eros/convert.py) の `moments()` でRMSを検算し、8射影すべてで台帳の `rms_sha` と一致した。係数は既存W4から直接読み出した。評価は各stepの `floor((M−1)j/7)`、j=0…7。8 stepを時系列順に並べ、船64行の後にマグ64行を置く。[旧手順](../../../../../scripts/volta/eros/projections.py) と同じ位置から読み出す。

以下の全ファイルを読み取り確認し、実行前後でSHA-256が一致した。W8・W4は台帳とも一致。実データはsweetにのみ置く。

| ファイル | SHA-256 |
|---|---|
| W8 `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| W4 `eros-v1-orthfix-w4-r32.safetensors` | `2d0b65215537d6fcc5d4b0a740b23e5641e3652345d93c5fea1208506a0605cd` |
| `cal_t/sums.f64` | `26f0d97bbd106e1a1368a4a6bd0a8eafd66111a9b6f81ad71fe0bf3d54e5f4ca` |
| `cal_r/sums.f64` | `3636a4089e0ebeeb0a1bdd8edf81a22ab752869bc43b5b7eedba05918e3c8031` |
| `short_boat_w8/samples.f32` | `553c6f49bb889d052cab6d5c89354f86f4b95ef0da42bbd822ed024ebea6affd` |
| `short_mug_w8/samples.f32` | `99f25d9701d3e865fe479500030d31ccf60f19e6455cbcebbec56ffab4d12303` |

## sweetでA・Bを再測定する

`feature/w4-quality` の追跡ファイルをLFで展開する。Windowsから転送する場合はリポジトリ直下で `git -c core.autocrlf=false archive --format=tar.gz -o ../phase-0a-repro.tgz HEAD` を実行し、sweetの新しい非公開ディレクトリにこのアーカイブだけを転送する。下記はそのディレクトリを起点にしたBashの例。初回と同じ実験資産と既設環境を使い、古い実験ディレクトリには書き込まない。Pythonの最適化を無効にして実行する。

```bash
set -euo pipefail
umask 077
job=$PWD
mkdir repo read tmp
tar xzf phase-0a-repro.tgz -C repo
repo=$job/repo
e=$repo/docs/volta/optimization/evidence
lab=$repo/scripts/volta/eros
py=$HOME/venvs/comfy-v100/bin/python
lock=$repo/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
export TMPDIR=$job/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=$e/phase-4f.1a:$e/phase-4f.1b
export CHECKPOINT=$HOME/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
export FIXTURE=$HOME/tela-phase3b3-3/fixture
cd read
ln -s "$HOME/tela-phase4f1c/private" private
ln -s "$e/phase-4f.1c" public
"$py" "$lab/test_w4_quality.py"
python3 "$lock" "$py" "$lab/w4_quality.py" "$job/results"
sha256sum "$CHECKPOINT" private/eros-v1-orthfix-w4-r32.safetensors \
  private/cal_{t,r}/sums.f64 private/short_{boat,mug}_w8/samples.f32
diff -u "$e/phase-0a/results.csv" "$job/results/results.csv"
python3 -B "$e/phase-0a/verify.py"
```

同じ環境のCSVを比較する。異なるBLASやスレッド数ではFP64の末尾が変わり得る。`summary.json` の時間には実行ごとの差がある。出力先は毎回新しいディレクトリを指定する。スクリプトは重みファイルを書き出さない。

### 測定値の読み方

- `fixed` は0, 1, 7, 8, 31, 32, 255, 256と `np.linspace(0,n-1,64,dtype=int)` の和集合。出力幅5,376では0と255が重なるため70列、21,504と28,672では0だけが重なり71列。`all` は全出力列。両方とも入力次元は全て使う。
- `abs_l2` は出力差のFrobeniusノルム、`ref_l2` はW8の同ノルム、`max_abs` は要素ごとの最大絶対誤差。`improvement_pct` は百分率。`clip_rate` は全重み要素のうち丸め後に範囲外となった割合（0～1）。`groups_*` は倍率ごとの全グループ数。重みの指標は同じ射影・方式の各行に再掲し、素材・範囲をまたいで足さない。
- `summary.json` の `search.B.initial` と `selected` は回転後残差の二乗誤差の総和。Bの選択は全グループでA以下と確認した。`search.A` の目的値欄は未使用。`outputs` は格納形式にした各成分のSHA-256で、実体は含まない。
- GPUでFP64変換し、1回に最大512出力行と倍率1候補を評価した。`seconds` はCUDA同期で挟んだA・B変換、パック、CPU転送、バイト照合を含む時間。`peak_bytes` と `reserved_bytes` はPyTorchの割当・予約ピーク。`wall_seconds` は変換からCPU評価まで。`measurement_seconds` は入力全体の事前照合後、成分の照合を含む8射影の総時間。プロセス起動・入力照合・排他の前後確認を含む実時間は66.71秒。
- 先行のAttention out（153）は変換0.493秒、割当242.8 MiB、評価込み2.321秒。FC2（191）は0.434秒、475.1 MiB、4.178秒。どちらも照合成功後に残り6射影を測定した。

### 試験と修正履歴

1. CPU試験初回は、丸め用の例でBにも倍率1を期待して失敗。直接計算に照らしてBは0.95、同点のCは1.00を確認するよう修正した。
2. 最初の実機実行は全射影が71列という前提で変換前に停止。旧CSVと選択式の両方を調べ、70列の例を含む回帰試験を追加した。判定基準や列は変更していない。
3. CPU 6件合格後、A・Bを測定。実測版 `w4_quality.py` のSHA-256は `d6d948505b46201ef25d939066b858d707aa7802977df9040ee3d6c97e617a5c`。その後、任意のC用データ読込みと試験を追加した。A・Bの計算と判定は同じ。最終版はCPU 7件合格。ゼロ群、正負の外れ値、偶数丸め、FP16上下限、ニブル順、回転、B・Cの直接目的値、Request不一致、非有限値、分母ゼロ、進行条件を検査した。
4. `python3 scripts/style_scan.py . --include-tests --strict` と `python3 scripts/perf_lint.py --strict` は終了コード0。styleの既存類似コード表示は残る。製品とカーネルは変更しておらず、nativeビルド、CTest、spill、動画による品質試験は未実施。

## 方式Cの不足物と最小採取案

`cal_t` と `cal_r` の観測は `CALIBRATION` だけが有効で、`DETAIL` の `samples.f32` と `hidden.f32` は両方とも存在しなかった。残る `ops.csv`、`sums.f64`、`stats.txt` は集計値・ハッシュ、`post.f32` はscheduler後のlatentである。評価用hiddenや、別の回帰試験の `trajectory` と `request-*.safetensors` は校正の各ブロックへ入る状態を提供しない。対象部分だけを保存状態から再計算する経路は確認できなかった。

追加採取する場合は、船の校正2条件を同じ短尺W8設定でstep 0と1だけ実行し、各対象射影で `floor((M−1)j/31)`、j=0…31を保存する。2条件×2 step×32行で1射影128行、8射影合計31.5 MiB。先頭2 stepだけに偏る制約がある。従来の全8 stepでの校正とは区別する。今回はこの追加実行を行っていない。

別途採取した場合の読込口は `--calibration-dir DIR`。`DIR/cal_t` と `DIR/cal_r` にそれぞれ同じRequestの `stats.txt` 先頭21行と `153.f32` など3桁indexのファイルを置く。各ファイルはstep順・行順の `[2,32,K]`、little-endian FP32。採取側で行とseed、対象stem、旧観測値との一致を検証する。評価側ではRequestのハッシュ、サイズ、有限性、2条件の重複を検査し、入力ハッシュを記録する。採取機能は含まない。

## 変更したファイル

- `scripts/volta/eros/w4_quality.py` と `test_w4_quality.py` を追加した。
- `docs/volta/optimization/phase-0a-report.md` と、このディレクトリの `README.md`、`results.csv`、`summary.json`、`verify.py` を追加した。既存の記録は変更していない。
