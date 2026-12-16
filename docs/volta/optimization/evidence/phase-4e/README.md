# Phase 4E の測定記録

[報告書](../../phase-4e-report.md) · [Phase 4D.4](../phase-4d.4/README.md) · [試験コード](../../../../../scripts/volta/dense/product/)

## 公開データの検算

Python 3.10 以上で、このディレクトリの `python3 -B verify.py` を実行する。標準ライブラリと隣の 4D.4 の記録を使用する。数値と単体測定だけなら `--numeric`。最適化による assert の無効化は禁止。ファイルの SHA-256 は改行を LF に正規化して計算する。

- `identity.json` の base は実測した native と試験ドライバを含むコミット。実行ファイル、モデル、固定入力、依存、ツールを識別する。4D.4 の基点は報告書に記載した。
- `focus.csv`、`edges.csv`、`real.csv`、`shapes.csv` は 3、40、12、4 ケース。それぞれ 3 policy × 3 Dense 指定 × 4 対。eager と graph は同じ Dense 指定で 1 CTA/head と tile を比較する。serial-replay と tiled-replay は各経路の eager と同じ Graph の 2 回目を比較する。fast 対象外では従来どおり Legacy。packed は K の格納順。rows は query 数。tail_N の N は key 数、prefix_only は本体 0 ＋ prefix 257、no_keys は総数 0。強制 tile も総数 0 では旧処理を使う。
- 差分は 32 bit 語単位。operand は Q/K/V の FP16、exponent_error は指数と診断時の誤差情報・v_peak、scale は公開トレースと summary 2 語を含む全フラグ、status は admission と warnings。graph の比較時には attended イベントで出力と自然対数 LSE を退避する。pre_words は退避した FP32 出力数、LSE 数は lse_words。pre_diff は両者を合算する。semantic は kernel 内で復元済み。拒否例は公開された NaN と status を照合し、未定義の内部出力を比較しない。
- `values.csv` は B=1、D=Dv=128、Normal、query 1 行で V のみを CUDA Event で計測した個票。Q/K の後から prepared まで。初めの 2 周は記録せず、12 周で開始順を交替する。scratch_B はこの形状の Component 全体の容量。
- `normal.json` は起動から終了までの通常 CLI。wall_s は秒、stages の *_ms はミリ秒。A は Dense、B は Spark 再計算、C は Spark＋Cache。L / D / K は Legacy / Demand / Demand-K と自動 V 選択。S は Demand-K と旧 V への切戻し。K3 では両設定を解除する。`media.json` は通常版の全 MP4 と復号後の RGB24、PCM float32。4C.4 原本とバイト比較し、4D.4 の同じ生成方式のハッシュとも照合する。
- `details.json`、`steps.csv`、`blocks.csv`、`routes.csv`、`vram.csv` は通常版と分けた観測実行。4D.4 と同じ区間と単位を使う。`launches.csv` は各 block の V 3 発の実時間を µs で示す。trace_values.py は CUDA Event 区間、関数名、grid、block、合計時間を検査する。Dense と Spark の mapped 処理を分ける。
- `latents.csv` は 4D.4 との直接比較。観測版の post.f32 の各 step の video、倍率補正前の audio の SHA-256 と比較したバイト数。通常版の MP4 も 4D.4 の同じ生成方式と直接比較した。
- `tests.json` は CTest、Sanitizer、メモリ、Graph、C API などの検査記録。`short.json` は短尺、`spills.json` は SM70 の全体集計と Dense の各 kernel。個人パス、モデル、raw tensor、媒体、nvprof 原本は公開しない。

## sweet での再測定

4D.4 の [準備と CMake コマンド](../phase-4d.4/README.md#sweet-の実行手順) を使う。上記 base の追跡ファイルをディスク上の専用領域の source に展開し、空の build を使用する。ccache と最大 4 並列、固定 revision の clean な 1Cat と CUTLASS、既存の許可済み入力を使用する。シェル、tokenizer とマグの prompt は LF、短尺 T2VA の fixture は 4D.4 と同じ CRLF。4c4-tree.txt は base での `git ls-tree -r HEAD native scripts/profile_mem.py`。4D.4 と同じ変数を設定し、CMake configure 後に次を実行する。

```bash
set -euo pipefail
p=source/scripts/volta/dense/product
mapfile -t tests < <(ctest --test-dir build -N | awk '/Test +#[0-9]+: / && $NF != "volta_encoder_shapes" {print "test_"$NF}')
cmake --build build --parallel 4 --target tela-cli test_volta_ref2va_api \
  test_volta_trajectory_api test_volta_pipeline "${tests[@]}"
python3 "$p/stage.py"
bash "$p/regress.sh" build all-gpu values v-sanitizer memory trajectory short
cmp run/ref2va.mp4 "$HOME/tela-phase4a/run/warmup.mp4"
cp run/ref2va.mp4 run/warmup.mp4
bash "$p/series.sh" AS1 AK1 CK1 CS1 AL1 AD1 CD1 CL1 BK1 AK2 AS2 CS2 CK2 CD2 CL2 AD2 AL2 AS3 AK3 CK3 CS3 AL3 AD3 CL3 CD3
bash "$p/series.sh" AKp BKp CKp
bash "$p/regress.sh" api
python3 "$p/gates.py" 1f7cba983cf095a8bcca0a402636d06cc89f8f60
python3 collect.py media details
python3 source/docs/volta/optimization/evidence/phase-4e/trace_values.py "$D4_PROFILES"
```

最後の trace_values.py はこの記録に同梱したものを使用する。D4_PROFILES は 4D.4 の観測版を保存した profiles ディレクトリ。`decoder.csv` は両 Phase の denorm_pack_tiles から finalize_frames までの V と Attention の kernel 実行時間を比較する。GPU は各コマンドの開始から後処理まで既存の locked.py で `/tmp/tela-volta-phase2a.lock` を保持し、他ジョブの有無を前後に確認する。通常版の試行番号、観測版、短尺が衝突しない新規領域で実施する。テストの未実行や数値の拒否は成功に集計しない。
