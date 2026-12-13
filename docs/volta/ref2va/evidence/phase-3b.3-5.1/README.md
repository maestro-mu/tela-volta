# Phase 3B.3-5.1 の数値調査を再現する

[報告書](../../phase-3b.3-5.1-report.md)の診断用資料。正式な判定は [Phase 3B.3-5 の verdict.json](../phase-3b.3-5/verdict.json) の **FAIL**。このディレクトリの JSON は代替の合否基準ではない。

## リポジトリだけで確認する

リポジトリ直下で標準 Python を使う。assert を有効にする。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-5.1
python3 -B "$e/verify.py"
(cd "$e" && sha256sum -c SHA256SUMS)
```

[verify.py](verify.py) は元の [verify.py](../phase-3b.3-5/verify.py) が終了値1を返し、理由が保存判定と一致することを検査する。さらに8試行の各42点、上位10点の結合、正規化、エネルギー、局所比較、観測との整合を確認する。ここでの終了値0は記録の整合を意味する。

| ファイル | 内容 |
| --- | --- |
| [inputs.json](inputs.json)、[dispatch.json](dispatch.json) | [baseline](../phase-3b.3-5/baseline.json)、[limits](../phase-3b.3-5/limits.json)、保存入力、外部ソースと追加の観測経路。mean/std の全係数と各 shape は limits にある |
| [summary.json](summary.json) | `row_vs_column[候補][分母]` は全5,760要素の比較。`right_site_vs_comfy` は右 (2,6)、最終 (2,10) の全チャンネルが各点の二乗誤差に占める割合。`host_math_diagnostic` は CPU 試行の最終値 |
| [A](A.json)、[B](B.json)、[C](C.json)、[D](D.json)、[H](H.json)、[S](S.json)、[T](T.json)、[E](E.json) | 両タイルの20点ずつと結合後、最終値。`vs_native` の分母は保存済み Native、`vs_comfy` は固定 ComfyUI。各 SHA-256 は CDHW 順、最終値は BCTHW 順 |
| [replay.json](replay.json) | 各実装の実際の入力に比較用の正規化と SiLU を適用。各行の hash は内側の Native、ComfyUI の順。各 diff は数値が異なる要素数 |
| [local.json](local.json) | 右タイルの同一入力。y 区間は終端を含まない。`sum` は Native の FP32 和と外部対照の half 出力、`sum_rounded` は前者も half 化。`bias`、`residual`、`store` の参照は各境界の FP64 理想値。`native_vs_external` の分母は比較用 GPU 呼び出しの値 |
| [propagation.json](propagation.json) | 右タイルを別々に進めたときの (2,6) の差。`projection` は3×3各位置の重み付き入力差、残差と実測出力の関係。`peak_crs` は入力チャンネル・フィルタ行・列 |
| [points.json](points.json)、[stitch.json](stitch.json) | 固定の上位10要素と両タイルの実際の48成分。delta は Native − ComfyUI。`native_left` は左だけ、`native_right` は右だけを Native に置換。`blend_only` と `normalization_only` の比較先は同じ左右入力での Tela 順出力 |
| [run.log](run.log)、[repeat.log](repeat.log) | 専用ディレクトリでの一括再実行と先行試行の照合。数値13ファイルはバイト一致。作業ディレクトリ別に probe バイナリの hash と Oracle の絶対パスが異なり、dispatch の JSON キー順にも差がある。保存版は一括実行のもの |

## sweet で実験を再実行する

前回の [SM70 ビルドと採取手順](../phase-3b.3-5/README.md) で作成済みの `source`、`build-sm70`、`reference`、`traced` を読み取り用に使う。元の絶対パスで有効な compile_commands.json と link.txt を要する。実験時の親ディレクトリは `$HOME/tela-phase3b3-5`。既存 PyTorch venv、モデル、許可済みの固定素材と同じ版を使う。ネットワークから取得する処理はない。

以下はこのリポジトリ直下からの例。新しい専用ディスク領域を作る。実測で一時ファイルは約722 MiB。ビルドと GPU 実行を直列にし、GPU はすべて前回の [locked.py](../phase-3b.3-5/locked.py) で `/tmp/tela-volta-phase2a.lock` と稼働状態を確認する。ロック取得や空き確認に失敗した場合は実行しない。

```bash
set -euo pipefail
p=docs/volta/ref2va/evidence/phase-3b.3-5
work=$(ssh sweet 'umask 077; mktemp -d "$HOME/tela-phase3b3-5.1.XXXXXXXX"')
tar cf - "$p" "$p.1" "${p%5}4/shapes.json" "${p%5}4/history.json" |
  ssh sweet "cd '$work' && tar xf -"
ssh sweet "cd '$work' && bash -s" <<'REMOTE'
set -euo pipefail
umask 077
for d in source build-sm70 reference traced; do
  ln -s "$HOME/tela-phase3b3-5/$d" "$d"
done
e=docs/volta/ref2va/evidence/phase-3b.3-5.1
bash "$e/run.sh" 2>&1 | tee run.log
for j in A B C D H S T E local points propagation replay stitch; do
  cmp "$j.json" "$e/$j.json"
done
REMOTE
```

[run.sh](run.sh) の各工程は次のとおり。

1. [common.py](common.py) で hash、係数、両入力の tap を照合。[moments.cpp](moments.cpp) は固定形状専用の CPU 集計と affine。GPU と異なる `std::exp` の対照値も返す。
2. [probe.py](probe.py) は [same-input.py](../phase-3b.3-5/same-input.py) と同様に一時コピーのホスト側だけを計装し、既存の [host.py](../phase-3b.3-5/host.py) でリンクする。workspace の読取位置は固定した `compat/leaf.cu::carve` に依存する。[observe.py](observe.py) は [compare_reference.py](../phase-3b.3-5/compare_reference.py) の capture を独立プロセスで実行し、入力・出力を変えず観測する。CUDA 13 推奨の警告は専用 kitchen backend が無効になる環境のもの。
3. [replay.py](replay.py) と [local.py](local.py) が同一入力の検証を行う。右後段の Conv は各192行全数、conv_in の実測和だけ末尾1,024行。初層全数は [rounding.json](../phase-3b.3-5/rounding.json)、bias は [bias-probe.py](../phase-3b.3-5/bias-probe.py) と [bias.json](../phase-3b.3-5/bias.json) を併用した。
4. [experiment.py](experiment.py) は既存の [rounding.py](../phase-3b.3-5/rounding.py)、[compare.py](../phase-3b.3-5/compare.py)、本家 `conv64` を基にした試験専用の連続計算。cpuA〜cpuD はホスト指数関数、cpuH は half affine 後の CPU Torch 指数関数による予備対照。主比較 A〜E と H/S/T の定義は報告書第3節に記載した。
5. [spatial.py](spatial.py) が差の伝播と左右の混合を追い、[summary.py](summary.py) が前回の保存各71ファイルの集合 hash と全要素比較を再照合する。試行の tensor は実行先の `tmp/` だけに置き、Git には含めない。
