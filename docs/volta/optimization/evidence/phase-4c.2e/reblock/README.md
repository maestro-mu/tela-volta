# 4C.2E GPU Reblock 再現手順

[再開条件](../../../phase-4c.2e-restart.md) ・ [結果と制限](../../../phase-4c.2e-report.md) ・ [本家の調査](reuse.md) ・ [集計](summary.json) ・ [監査](audit.log)

## オフライン

Linux（WSL を含む）で checkout のこのディレクトリから `python3 -B verify.py` を実行する。標準ライブラリだけを使う。0C から旧監査も呼び、閾値、群、既知の失敗 ID、計測回数、Cache 履歴、実機ログ、LF 正規化した証拠の SHA-256 を確認する。0B と 0C は OS の Path ソート順に依存する。Windows ネイティブでは README の順序が異なる。旧監査の Numerical gate FAIL は保存済みの未達を示す。新監査の成功はその合格を意味しない。元の配列を使った再計算には sweet の非公開入力が必要。

## sweet

0B の手順で作成済みの PREV（2B）、C（2C）、D（2D）、A（2E acceptance）、B（0B）、HP（0C）の各 private ディレクトリを環境変数に指定する。PREV/private の既存 36 組、tests70 の libtela_core.a と CTest、D/data、A/references、B の派生ヘッダーと k15、HP/export が必要。固定依存が clean であることを build.sh が確認する。Linux、CUDA 12.9、GCC 14、NumPy、ccache、SM70 の既存環境で、source は開始 commit の LF checkout を用意する。Git archive の改行設定が違う場合、コードのハッシュが変わるため記録する。シェルは LF で実行する。

```bash
set -euo pipefail
umask 077
repo=/path/to/checkout
here=$repo/docs/volta/optimization/evidence/phase-4c.2e/reblock
work=$(mktemp -d "$HOME/tela-phase4c2er.XXXXXXXX")
cd "$work"
df -h .
free -h
mkdir source export
git -C "$repo" archive 7cf08c62bae812806539298ac3fdd12cbc86ad63 native/src native/include scripts | tar -x -C source
cp "$here"/*.{py,sh,cu,cuh,h} .
source "$D/env.sh"
bash "$B/regress.sh" >cpu.raw 2>&1
bash gpu.sh fixed >fixed.raw 2>&1
python3 -B inputs_rb.py >inputs.raw 2>&1
flock /tmp/tela-volta-phase2a.lock bash build.sh >build.raw 2>&1
bash inspect.sh >inspect.raw 2>&1
for stage in smoke cache compare bench sanitize memory real full extra profile; do
  bash gpu.sh "$stage" >"$stage.raw" 2>&1
  sleep 3
done
python3 -B collect_rb.py
```

毎回、ディスク上の新しい 0700 ディレクトリで実行する。共通 lock と使用率検査が通らないときは処理を停止し、他のジョブには干渉しない。既存の検証済み ncu のみ sudo を使う。profile.sh は再構築した合成データ 3 ファイル、実行バイナリ、ラッパー、profiler 本体をハッシュ照合する。公開候補は collect_rb.py の許可リストにある小さい集計だけ。private の data、tmp、ソース派生物、raw、モデルの出力・指数・置換を持ち出さない。

## データの読み方

- build.sh は 0B の独立 l0.cu に接続点を挿入し、元の Routing、Summary、スケーリング、k15、policy を再利用する。事前条件は FP32 の RMS/RoPE 済み Q/K、V、静的な sparse-first→engine 表。出力は engine 順。単一 device、単一 default compute stream、eager の検証用である。CUDA Graph、製品 dispatch、chunk、参照 KV の部分再利用は含めない。
- inputs_rb.py は元の engine 配列と保存済み logical 列を 2C のハッシュと再照合する。compare_rb.py と full_rb.py は完了後の score を CPU で二分し、同じ入力から 4C.1 の NumPy FP64 計算も独立実行する。位置差と 64 行 tile 所属差は後者に対する行数。structure_errors は前者、写像、指数、gather と scatter の assert 通過後のみ記録する。実モデル各行の実 head は case 末尾、head 列は単一 head 実行内の番号。
- real-groups.csv の stats_dense は元 FP32 入力、GPU が計算した丸め前の代表と mask からの近似。cpu_dense と gpu_dense は CPU 固定置換と GPU 置換で k15 を実行した最終出力の対 Dense 相対 L2。mass は元座標で選択した Exact key の softmax 質量。純映像と混合映像は従来の層別を固定し、映像全体と重複する。rel などの局所判定は実際の half・指数、選択 ID と補集合、代表、bias を使う。dense.csv は D 保存出力の再評価。
- corpus.csv、attention.csv、wide.csv、extra.csv は固定経路。wide の bit_exact は旧 probe 出力と k15、operand、mask、LSE の照合。fixed と fixed_floor は GPU logit 固定の別参照。追加の 14 件は 0C の fixture を再生成する。個々の失敗の原因は [0C](../../../phase-4c.2e-0c-report.md) に残した。
- timing.csv と各方式の CSV は同じ rep を結合する。4 回 warm-up 後の CUDA Event、単位 ms。reblock は hit では load、miss では計算と非同期 store の発行まで。inverse は map 生成を含み、partition_0～8 は各二分の境界選択と ID 書き出し。connected は gather 前から逆写像完了まで。cache.csv は別の 50 block 試験。pair.csv は現在の合成入力を変え、3 回目と 4 回目でそれぞれ止めた試験の比較。memory.json は旧 full 合成入力を identity 表で扱う別の 2 回ずつのプロセス監視。counters.csv の skip は同名 kernel の先行 launch 件数。
- 編集した検証コードと集計のハッシュを初回に記録する場合のみ新しい独立ディレクトリで `python3 -B verify.py --seal` を使う。既存の seal は上書きしない。
