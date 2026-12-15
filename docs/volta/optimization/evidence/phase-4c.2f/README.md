# 4C.2F 独立検証の再現

[報告](../../phase-4c.2f-report.md) ・ [4C.2E の基準と依存関係](../phase-4c.2e/reblock/README.md) ・ [受入条件](../../phase-4c.2e-restart.md)

## 公開値の監査

このディレクトリで `python3 -B verify.py` を実行する。標準ライブラリで旧表と既知の失敗 ID、各群、キャッシュ履歴、全標本、資源、カウンタ、集計と LF 正規化した SHA-256 を確認する。監査の成功には既知の数値未達が同じ結果で残っていることを含む。GPU 配列の比較そのものには非公開の実行領域が必要。`--seal` は新しい証拠一式の初回作成用で、既存の集計・ハッシュは上書きしない。

- [samples.csv](samples.csv) の各行は同じ反復の二つの Event 列を結合したもの。時間単位 ms。従来の `mode` は選択率、`cache` は置換の扱い。区間の対応は [4C.2E](../phase-4c.2e/reblock/README.md) と同じ。4 回 warm-up 後、pair 指定では偶数反復 A と奇数反復 B を各 11 回。グループ作成は convert_ms、融合した Summary は exact_ms に含む。merge_ms には残りの補正 head の処理と担当判定を含む。restore_scatter は finish_ms 内で、scatter 列には末尾の Event 間隔だけが残る。2 段同時計算では偶数段が子の方向と内積も計算し、奇数段の scores は選択した子の値を読む。区間の中央値の和と全体の中央値は一致するとは限らない。
- [allocation.json](allocation.json) は確保時の要求量とデバイス空き容量差。単位 byte。shared_bytes は Exact 単独の動的共有領域。融合版の内訳は報告を参照。`allocated` は requested、rb_scratch、map、engine_io、arena の合計から、共用時だけ borrowed、projection、engine 出力 1 面を引く。[memory.json](memory.json) は別プロセスのピーク。Pinned はホスト側。
- [summary.json](summary.json) は各群の最小・中央値・平均・最大と平均時間から計算した P、H。比較の基準は [4A の block 別実測](../phase-4a/full-blocks.csv) の step 列 3～8（1 始まり）。`saving_ms` は A 全体中央値から B 全体中央値を引いた値。`direct64` が事前指定の比較、`repeat2` と `repeat3` が同条件の別プロセス、`direct_pooled` は全 132 回。FP32 や mixed の単独 miss と Cache 平均を混同しない。
- [checks.log](checks.log) の identical は実行した cmp がすべて成功した後にだけ記録する。[全尺比較](full-parity.json) の値は照合したファイルの長さ。[隣接 CTA](neighbors.json) は実行順を保証しないオフライン指標。private 配列そのもの、hash、観測履歴は公開しない。公開したコード・バイナリの hash と合成入力の固定照合は別扱い。

## sweet 上での再実行

Linux、CUDA 12.9、GCC 14、ccache、NumPy と既存の固定依存を使う。PREV、C、D、A、B、HP を 4C.2E と同じ private ディレクトリ、R を完了した 4C.2E Reblock の private ディレクトリに設定する。R の source、生成済みヘッダー、connected.cu、rb、data/bench の旧検証結果を用いる。ソースの同一性は [base.sha256](base.sha256) で検査する。派生依存そのものは配布しない。Windows checkout で CRLF になった場合は git archive 等で LF にしてから実施する。既存の capture だけを使い、モデルのロード・連続 step 取得は行わない。

```bash
set -euo pipefail
umask 077
here=$repo/docs/volta/optimization/evidence/phase-4c.2f
work=$(mktemp -d "$HOME/tela-phase4c2f.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$here"/*.{patch,sh,py,cuh} "$here/base.sha256" .
bash initialize.sh
build_phase() {
  flock /tmp/tela-volta-phase2a.lock bash build.sh "$1" >build.raw 2>&1
}
run_stage() {
  bash gpu.sh "$1" >"$1.raw" 2>&1
  sleep 3
}
build_phase placement
run_stage local
build_phase attention
run_stage middle
build_phase movement
run_stage downstream
build_phase validation
run_stage regress
run_stage negative
build_phase guard
for stage in post finaltests sanitize memory profile real full; do run_stage "$stage"; done
(source "$D/env.sh"; python3 -B neighbors.py && python3 -B parity.py)
run_stage repeat
source "$D/env.sh"
python3 -B collect.py
```

毎回新規のディスク領域を使う。各 build は R の独立コードから指定段まで順番にパッチを適用する。固定 1Cat と CUTLASS の clean 検査、SM70 専用ビルド、共通 lock、稼働確認を維持する。競合時は開始しない。profile だけが 4C.2E の検証済み ncu ラッパーを使う。対象バイナリ、合成入力、ツールをハッシュ照合し、clock 設定を変更しない。実測時は段階ごとの変更から同一の CUDA ソースを生成した。上記の配布用パッチの最終適用結果は実測ソースと cmp 照合済み。作業領域名・debug 行情報により再ビルドのバイナリ hash は変わり得る。

- [placement](placement.patch) は強制 3 CTA の棄却版を含む。[attention](attention.patch) でこのエントリを外し、指数・診断・融合を比較する。[movement](movement.patch) で Reblock と I/O を追加する。いずれも計測用。最終候補は [validation](validation.patch) と [guard](guard.patch) まで適用する。guard は反復前の host 側の入力異常検査と静的サイズ検査。negative は guard 前の V NaN の問題を再現するための負例専用。post は修正後の拒否と最終 SASS 集計の一致を検査する。
- [fixed_input.py](fixed_input.py) は 0B の固定置換 runner に接続版と同じ変換・Attention 起動コードを入れる。固定 corpus で変わるのは評価対象の k15 実装。FP64/Decimal 比較、0C の参照、登録済み Dense と policy の判定器は変更しない。実モデルの接続経路は [compare_rb.py](../phase-4c.2e/reblock/compare_rb.py) で GPU 射影を再実行する。full は全行の構造を独立検査する。
- 接続版は eager、batch 1、default stream、post-RMS/RoPE の連続 3 面に限定。検証 dump 時は作業領域の重畳を外し、検証用の gather および論理順への読戻しを計時外で行う。check と本計測では共用を有効化する。Cache なし、direct、stage、固定置換は 4C.2E の所有者を継承。既存の Cache 単体試験と合成連続入力も再実行する。
- `public/` に集計のみを作る。オフライン監査には検証コード・README と先行 Phase の相対配置を維持する。private のデータ、バイナリ、raw、派生ソースは公開対象外。
