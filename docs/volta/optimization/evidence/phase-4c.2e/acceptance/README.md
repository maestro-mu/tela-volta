# Phase 4C.2E-0　独立 Oracle の再評価と V100 対照

[4C.2D 追補](../../../phase-4c.2d-acceptance-addendum.md) ・ [旧監査](../../phase-4c.2d/audit.log) ・ [今回の監査](audit.log)

**数値ゲートは未達。** 過去の全群は新契約を満たした。新しい GPU 試験で FP32 に残るはずの出力が 8 条件で消失した。合成した負例を判定器が正しく拒否した件数には含めない。

## オフライン監査

このディレクトリで Python 3.10 以降を使う。標準ライブラリだけで実行できる。リポジトリ内の 4C.2D と 4C.2C の証拠も必要。

```bash
python3 -B verify.py
python3 -B verify.py --require-pass
```

1 行目は証拠の整合性を監査する。2 行目は実際の数値未達により終了コード 1 を返す。入力の欠落、重複、改変、意図しない合格、旧記録との不一致は検証エラーになる。ハッシュと旧監査の比較は LF に正規化する。[manifest](evidence.sha256) にコード、集計表、実行ログを収録した。監査で登録済みファイルを更新しない。

| ファイル | 読み方 |
|---|---|
| [acceptance.py](acceptance.py) ・ [boundaries.py](boundaries.py) ・ [boundaries.json](boundaries.json) | 旧 measure と承認済み判定。入力値は FP64 の hex、rn32_bits は符号込みの uint32。JSON の null と CSV の空欄は未定義。丸めの検算は整数の商・余りによる |
| [replay.sh](replay.sh) ・ [replay.log](replay.log) | 旧比較器を別領域で再実行し、保存した比較表とバイト照合。旧 audit.log も照合する |
| [reassess.py](reassess.py) ・ [reassessment.csv](reassessment.csv) ・ [limits.csv](limits.csv) | 旧 GPU dump から群ごとに再構成した R と出力の旧判定・新判定。ref_nz / rn_nz / out_nz は各配列の非ゼロ成分数。peak、rn_peak、out_peak は絶対値最大。LSE は自然対数の最大絶対差 |
| [controls.py](controls.py) ・ [run-gpu.sh](run-gpu.sh) ・ [gpu.log](gpu.log) | 新しい固定合成入力と V100 の実行。4C.2D の検証済みバイナリと共通 lock 手順を使用 |
| [attention.csv](attention.csv) ・ [policy.csv](policy.csv) | normal の群別数値と 3 policy の実行記録。exact_p16 / summary_p16 は分母と最大値を固定してそれぞれの確率だけを丸めた誤差、both_p16 は両者の合成、residual は GPU 誤差から両者の寄与を差し引いた残差。いずれも R の L2 ノルムで正規化。bit_exact は normal の O と LSE に対する一致、invalidated は拒否時の全有効成分 NaN |
| [references.json](references.json) | zero、edge の head 2、tiny、unit、新規合成対照の全出力参照。記載順に rows 行ずつ channel 0 の reference_hex と rn32_bits を反復し、残り 127 channel は +0。dimension は 128。実モデル配列は含めない |
| [cpu.log](cpu.log) | 4C.1、4C.2B と既存 SM70 build の CPU 試験 |
| [repeat.log](repeat.log) | 専用領域を分けた再実行で集計 6 ファイル、O / LSE 144 ファイルをバイト比較 |

## sweet での再実行

旧 [README](../../phase-4c.2d/README.md) の保存領域が必要。D には data、export、phase-4c.2c、cases.json、manifest.json、limits.csv、検証スクリプト、l0 を保持する。C は 4C.2C の source と比較器、PREV は 4C.2B の tests70 を含む。CUDA 12.9.86、GCC 14.3、driver 580.196.07、Python 3.14、NumPy 2.3.5。今回の実行は既存の SM70 専用バイナリの SHA-256 を固定した。再ビルドした別バイナリは別測定として扱う。

```bash
set -euo pipefail
umask 077
export PREV=/path/to/retained-4c2b C=/path/to/retained-4c2c D=/path/to/retained-4c2d
here=/path/to/repo/docs/volta/optimization/evidence/phase-4c.2e/acceptance
work=$(mktemp -d "$HOME/tela-phase4c2e.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$here"/{*.py,*.sh} .
bash replay.sh >replay.log
bash run-gpu.sh >gpu.raw 2>&1
sed -E '/^[0-9]+ .* MiB$/d' gpu.raw >gpu.log
source "$D/env.sh"
cp "$D/cases.json" .
python3 -B boundaries.py >boundaries.json
python3 -B reassess.py >assess.log
(
  python3 -B "$E/phase-4c.1/test_oracle.py"
  python3 -B "$E/phase-4c.2b/test_summary.py"
  ctest --test-dir "$PREV/tests70" --no-tests=error -L cpu --output-on-failure
) >cpu.raw 2>&1
sed '/^Test project /d' cpu.raw >cpu.log
```

`replay/data` は保存済み D/data への読み取り用リンク。そこで入力作成や GPU 実行を行わない。新規入力・出力は作業直下の data と plain/data に隔離する。最初の dump は全選択でも代表を生成し、次の check は全選択で代表を省く。どちらも別々に共通 lock を取得し、競合時は起動しない。再評価は GPU の実際の mask、bias、operand と指数を読み、[4C.1 の Spark](../../phase-4c.1/oracle.py) で全有効 key に対する単一 softmax を計算する。タイミングは検査コピーを含むため性能表には使用しない。

別の空ディレクトリで GPU 試験と再評価を繰り返す。最初の作業場所で `repeat` を 2 回目の絶対パスに設定し、次を実行する。両方のデータは sweet 内に限定する。

```bash
(
  for f in reassessment.csv references.json limits.csv attention.csv policy.csv boundaries.json; do
    cmp "$f" "$repeat/$f"
    echo "$f identical"
  done
  for dir in data plain/data; do
    n=0
    for f in "$dir"/*/D.*.{out,lse}; do
      cmp "$f" "$repeat/$f"
      n=$((n+1))
    done
    test "$n" = 72
    echo "$dir $n files bit-exact"
  done
) >repeat.log
```

sweet 内の references/*.npz に各群の FP64 参照、RN32 と FP64 LSE を保存する。実モデルの入出力、生の行写像、指数、GPU バイナリ、作業領域は転送しない。新たな計測を保存するときは、上表の集計とログのみ別の検証用チェックアウトの同じ相対位置に置き、manifest が存在しない新規ディレクトリで `python3 -B verify.py --seal` を一度だけ実行する。その後 `python3 -B verify.py >audit.log` で通常監査する。登録済み 4C.2D の証拠には書き込まない。
