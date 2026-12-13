# 8A の検証記録

[報告](../../phase-3b.3-8a-report.md)の実装終端は `6b77acf6fde5fbb58359465e9ebca5a5b5bb5a05`。sweet 上の専用ディスク領域は `~/tela-phase3b3-8a`。公開するのはコード、ログと集計値まで。テンソル、出力媒体、checkpoint は含めていない。

## 保存済み記録の検査

リポジトリのルートで 8A の版を使う。以下は CPU のみで、生成を伴わない。7.1 の [20ファイル](../phase-3b.3-7.1/source.sha256) は `6343e85` に対応し、製品版 `177e1428` の後に追加した二つのテスト更新を含む。8A の変更5ファイルは [source.sha256](source.sha256) に収録した。

```bash
set -euo pipefail
e=docs/volta/ref2va/evidence/phase-3b.3-8a
sha256sum -c "$e/source.sha256"
while read -r digest path; do
  git show "6343e85:$path" | sha256sum | grep -F "$digest"
done < "$e/../phase-3b.3-7.1/source.sha256"
python3 "$e/../phase-3b.3-7.1/verify.py"
python3 "$e/verify.py"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
git diff --check 6343e85 HEAD
```

[verify.py](verify.py) は build 前後のハッシュ、7.1 の exports、CPU / L0、4条件の入力・履歴・出力と実機ログの整合性を調べる。Modern の既知の失敗も検査する。バイト比較そのものは sweet 上の [gpu.sh](gpu.sh) と [compare.py](compare.py) で行った。Python の検査には最適化フラグを付けない。

本家比較は [upstream.json](upstream.json) の両端と共通祖先の Git オブジェクトがある環境で次のように再計算できる。現在の main が進んでも固定端点は変わらない。`merge-tree` は作業ツリー、index、branch を変更しない。

```bash
python3 "$e/upstream.py" | diff -u "$e/upstream.json" -
```

## sweet での再現手順

既存の [入力13件](../phase-3b.3-7/inputs.log)、[7.1 の環境設定](../phase-3b.3-7.1/env.sh)、旧版の観測用 CLI と比較資産を使う。必要な既存ディレクトリは 3B.3-2 の fresh-fixture、-3 の fixture、-5 の reference、-7 の run/short-cli、-7.1 の observed、run、logs。1Cat と CUTLASS は [固定版](../../../../SM70.md)を利用する。依存先が不足しているときは比較できない。

実測で行った起点のビルド、変更分の転送、対象テストのビルドと比較を次の手順にまとめた。実測では一部のテスト用 target も起点で事前にビルドし、CMake File API は再構成で取得した。比較先の上書きを避けるため、空きディスクと RAM を確認し、毎回新しいディレクトリを作る。以下は手元の bash から実行する。

```bash
set -euo pipefail
e=docs/volta/ref2va/evidence/phase-3b.3-8a
NEW=tela-phase3b3-8a-repeat-$(date +%Y%m%d-%H%M%S)
ssh sweet "umask 077 && mkdir '$NEW' && cd '$NEW' && mkdir source base tmp logs run"
git archive 6343e85 native scripts LICENSE THIRD_PARTY_NOTICES.txt docs/volta/ref2va/evidence |
  ssh sweet "cd '$NEW/source' && umask 077 && tar xf -"
git archive HEAD "$e" | ssh sweet "cd '$NEW/source' && umask 077 && tar xf -"
ssh sweet "cd '$NEW' && bash source/$e/build.sh base"
mapfile -t changes < <(git diff --name-only 6343e85 6b77acf -- native)
git archive 6b77acf -- "${changes[@]}" | ssh sweet "cd '$NEW/source' && umask 077 && tar xmf -"
ssh sweet "cd '$NEW' && bash -se" <<'SH'
set -uo pipefail
umask 077
a=source/docs/volta/ref2va/evidence/phase-3b.3-8a
(cd source && sha256sum -c "${a#source/}/source.sha256")
source source/docs/volta/ref2va/evidence/phase-3b.3-7.1/env.sh
python3 "$a/metadata.py" "$checkpoint" "$q" | diff -u "$a/metadata.json" -
bash "$a/build.sh" final >logs/build.log 2>&1
python3 "$a/mutation.py" >logs/mutation.log 2>&1
for suite in core short saved api; do
  bash "$a/gpu.sh" "$suite" | tee "logs/$suite-suite.log"
done
python3 "$a/compare.py" >logs/short.json
diff -u "$a/short.json" logs/short.json
SH
```

- [build.sh](build.sh) は SM70 Release の Unix Makefiles と ccache を使う。CLI、共有ライブラリ、DensePipeline オブジェクトの3組を同じパスで生成し、起点の複製と `cmp` する。別ディレクトリで生成した 7.1 のバイナリは [provenance.log](provenance.log) に別記。パスを含むバイナリのため、再実行時も同一作業先での前後比較を使う。[closure.py](closure.py) は製品2 target の推移依存を列挙する。
- [modern.sh](modern.sh) は Ninja が生成した Release のコンパイルコマンドを個別実行する。SM86 の全リンクや GPU 実行を伴わない。`dit_sampler.cpp` のエラーを別に記録し、未知のエラーや前後の診断差は停止条件とした。[mutation.py](mutation.py) は別の include 先とオブジェクトで画像出力を誤って許す版を作る。製品は書き換えない。
- [既存の lock 処理](../phase-3b.3-5/locked.py) は各 GPU コマンドの前に `/tmp/tela-volta-phase2a.lock` を排他的に取得する。その内側で待ち数、health、GPU 利用率と常駐プロセスの VRAM を前後に検査する。ビルドを終えてから GPU を使う。実測では全20回とも前後の使用量は 658 MiB。稼働中のサービスは変更していない。
- [短尺](short-suite.log)では [7 の観測用コード](../phase-3b.3-7/observe.cpp)を Release の実オブジェクトと再リンクし、同じ設定の通常 CLI でも出力した。Ref2VA は 7.1 の保存結果に対し、T2VA は 7.1 の観測版で今回作った比較用出力に対し、診断ディレクトリを `diff -qr` で比較した。T2VA の res は既存の 7.1 短尺 MP4 とも比較した。比較用出力は 8A の領域だけに作る。
- [short.json](short.json) の `file_list_sha256` は各診断ファイルの相対名と SHA-256 をキー順に JSON 化した値の SHA-256。`inputs` と `steps` はテンソル本体のハッシュ。`sheet` の hash は pack 前、`cond_video` は pack 後。raw は多重化前の RGB24 と float PCM。LCM は履歴を持たず、[診断の保存条件](../../../../../native/src/models/h3/trajectory.cpp)に従って段別の reference がない。最終 reference と Request の一致を確認した。res の Ref2VA は全8段の reference も確認した。
- [保存入力](saved-suite.log)の CLI は 7.1 の Request を sampler 指定なしで読む。公開される映像 latent を直接入力と比較する。音声 latent は内部の診断記録で比較した。[C API](samplers.log) から出力した res の MP4 は通常 CLI と `cmp` した。各試験の出力は [lifecycle.log](lifecycle.log) 等にあり、Git 上のログは行末空白と末尾の空行を除いた。
