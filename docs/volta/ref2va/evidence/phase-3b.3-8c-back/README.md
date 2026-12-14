# 8C 後半の再現手順

[報告](../../phase-3b.3-8c-back-report.md)の数値を再検査するには、提出 revision のリポジトリ直下で次を実行する。Python の assert を有効にする。媒体、モデル、GPU は不要。

```bash
python3 docs/volta/ref2va/evidence/phase-3b.3-8c-back/verify.py
```

[production.sha256](production.sha256) は起点から変更した native ファイルをテストを含めて固定する。製品コード終端は `69346ad`。その後のテスト変更は保存 prediction と latent の長さの検査2行。CLI、共有ライブラリ、エンジンのハッシュは [b4.sha256](logs/b4.sha256)、観測版は [observe.log](logs/observe.log)。再リンクと通常プロセスの結果を分けた。

## sweet の準備

[前半の実機手順](../phase-3b.3-8c-front/README.md)の準備ブロックを使う。空き容量のある新しい専用ディレクトリに、起点 `72aaeed76b6181a11f379565acbf15290f7bba41` の `native scripts docs/volta/ref2va/evidence LICENSE THIRD_PARTY_NOTICES.txt` を展開する。後半の検査用スクリプトも同じ相対位置に置く。既存の CUDA 12.9、GCC 14、ccache、[固定の 1Cat と CUTLASS](../../../../SM70.md) を使う。以前のログや媒体は上書きしない。前半の手順の最後の `views.sh old` は省き、保存済みの比較表と診断 fixture を下記で参照する。

- [固定入力](../phase-3b.3-7/inputs.log)の検査は [inputs.log](logs/inputs.log)。[8A の比較条件](../phase-3b.3-8a/baseline.json)、[7 の明示 sigma 列](../phase-3b.3-7/env.sh)、[7.1 のオプション](../phase-3b.3-7.1/env.sh)と保存 Request を使う。マグは seed 703033、toy boat は 702026。短尺は cache off、全尺の toy は従来の既定値。24 fps、8 steps、CFG 1、shift 12/3、Dense、Graph off、LoRA なし。
- 3A の2段 fixture、3 のマグ、5 の RGB、6 の Vision/LM 診断、7.1 の短尺と全尺、8C 前半の toy 短尺基準と `views-old` が必要。保存した媒体・生のテンソル・重みは Git に含めない。
- GPU コマンドはすべて [locked.py](../phase-3b.3-5/locked.py) 内で `/tmp/tela-volta-phase2a.lock` を取得する。開始前と終了時の使用量・稼働確認を含む。重いビルドと計測を同じホストで重ねない。

```bash
set -euo pipefail
umask 077
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
e=source/docs/volta/ref2va/evidence
b=$e/phase-3b.3-8b
c=$e/phase-3b.3-8c-front
d=$e/phase-3b.3-8c-back
cp "$c/views.tsv" logs/old.tsv
ln -s "$HOME/tela-phase3b3-8c-front/run/views-old" run/
```

## 切替ごとの確認

専用ディレクトリの `source/native` を各行に示す revision に合わせる。変更したファイルはビルド前に更新時刻も進める。古い時刻で同期して一度リンクに失敗し、変更ファイルを再コンパイルして解消した。最終計測では clean build のバイナリを照合した。後からテストに配列長の検査を追加したため、最終版の saved 実行前に `7aa34d1` の `tests/volta/ref2va_request.cpp` を反映する。

| 製品 revision | 専用ディレクトリでのコマンド | 記録 |
| --- | --- | --- |
| `cfbc8d9` | `bash "$b/iterate.sh" refiner` | 通常 CLI の4本 |
| `cbea2ba` | `bash "$d/short.sh" c4 >logs/c4-suite.log 2>&1` | 前半の観測器、診断126件、通常 CLI 4本 |
| `20d8cfb` | `bash "$b/iterate.sh" loop` | 通常 CLI の4本 |
| `9ac8fd3` | `bash "$d/short.sh" c5 >logs/c5-suite.log 2>&1` | 新 Result の観測、診断126件、通常 CLI 4本 |
| `44f27c5` | `bash "$d/qwen.sh" before >logs/qwen-before.log 2>&1` | C6 前の Qwen。GCC 対処は Modern 側だけ |
| `d6684b2` | `bash "$b/iterate.sh" adapter` と `bash "$c/trajectory.sh" adapter >logs/adapter-trajectory.log 2>&1` | 旧制御の撤去後。後者の前に `test_volta_trajectory_api` を再ビルド |
| `69346ad` | `bash "$d/qwen.sh" after >logs/qwen-after.log 2>&1` | C6 後の Qwen。先に `tela-cli tela test_volta_text` をビルドし `python3 locked.py build-sm70/test_volta_text >logs/text.log 2>&1` |

[short.sh](short.sh) は前半の保存済み toy 基準を読み取り、[8A の比較](../phase-3b.3-8a/compare.py) と [8B の境界検査](../phase-3b.3-8b/boundary.py) を各切替で再利用した。同一の JSON は最終版を1組収録。C4 と C5 の個別観測は [c4](logs/c4/) と [c5](logs/c5/) に残した。[observe.py](observe.py) は観測用リンクに限り関数境界をラップする。旧版と比較する `trajectory audio` は復号入力相当、`decoder_audio` は実際の引数、`raw_dit_audio` は新 Result そのもの。復号入力相当をリクエスト倍率で戻した値も照合する。診断のためのコピー・同期とハッシュ計算は性能判定から外す。

[qwen.sh](qwen.sh) は [Phase 6 の観測コード](../phase-3b.3-6/probe.cpp) の一時コピーで LM の採取対象を全50層へ拡大する。[payload.inc](payload.inc) は小分けの D2H で投影ごとの codes と scale、Norm の全バイトを checkpoint と直接照合する。両実行の91個の f32 ファイルと toy のコンテナを比較し、Phase 6 にもある47件を個別に比較した。[compare.py](compare.py) は2実行の埋込行、RoPE、行対応、toy の各 tensor を照合し、短尺の旧 packed 最終値から補正前の音声を取り出して検査する。AAC は FFmpeg で f32le へ復号した。

## 最終版

```bash
bash "$d/gates.sh" build
bash "$d/gates.sh" clean >logs/clean-suite.log 2>&1
bash "$d/gates.sh" short >logs/short-suite.log 2>&1
python3 "$d/compare.py" >logs/audio-text.json
bash "$c/gates.sh" full >logs/series.log 2>&1
bash "$d/gates.sh" saved >logs/saved-suite.log 2>&1
for suite in core api memcheck cancel; do
  bash "$b/gates.sh" "$suite" >"logs/$suite-suite.log" 2>&1
done
bash "$c/trajectory.sh" final >logs/final-trajectory.log 2>&1
bash "$c/gates.sh" transfer >logs/transfer.log 2>&1
bash "$d/gates.sh" views >logs/views-suite.log 2>&1
bash "$d/gates.sh" sanitizer >logs/extra-san.log 2>&1
mkdir run/b5
cp run/lcm-cli.mp4 run/b5/lcm.mp4
bash "$b/after.sh" >logs/after.log 2>&1
```

- [gates.sh](gates.sh) の build と clean は [8B のビルド・install・ABI 比較](../phase-3b.3-8b/build.sh)を使う。clean で [strict-hot](spills.json) も検査する。saved は [modulation.cpp](modulation.cpp) で旧呼び出しと共有評価点の全時刻、範囲、行、head を比較し、[rows.cpp](rows.cpp) でマグの同一 token ID から取得した BF16 を mmap、ストリーム、ファイルの該当行で照合する。両方とも CPU で実行する。
- [前半の full](../phase-3b.3-8c-front/gates.sh) は通常 CLI で LCM 2回、res 2回、toy LCM 1回を `profile_mem.py` から起動。[全フレーム・PCM 比較](../phase-3b.3-8b/media.py)の後、観測版で各条件を1回ずつ実行する。書込量はプロセス群のサンプル値、wait4 と cgroup を区別する。プロフィールの peak はサンプリング値、割当量は観測時点の値。
- views は [前半の読み戻し](../phase-3b.3-8c-front/views.sh) の計測用引数を Stats に合わせ、20件の拒否後の retry、通常、Refiner 退避の TSV を [前半の全740件](../phase-3b.3-8c-front/views.tsv)と比較。`logs/views.log` は個別ログの `view ` 行を除いた記録と TSV の SHA-256。
- `logs/` から `short.json boundary.json audio-text.json spills.json` と各条件の `*-memory.json *-decoded.json` をこのディレクトリへ、対象ログを [logs](logs/) にコピーする。`python3 performance.py >performance.json` で集計し、`python3 verify.py` で比較する。ログ末尾の空白は除去する。

## mandarin

起点の `native` を `base/native`、製品終端を `source/native`、検証スクリプトを同じ相対位置の `source/docs` に置く。専用のディスク上に `tmp logs` を作成。CUDA 12.9、GCC 14.3、Ninja、ccache、SM86 単独、警告はエラーとして扱い、2並列にする。[modern.sh](modern.sh) の `debug release reproduce cpu` を順に Bash で実行する。`reproduce` は起点の失敗を確認し同じコンパイルオプションで最終版の成功を要求する。`cpu` は両構成で前半21件と Qwen 関連4件を実行する。Modern GPU と Windows での実行は含まない。
