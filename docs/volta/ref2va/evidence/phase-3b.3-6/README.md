# Phase 3B.3-6 再現手順

[報告書](../../phase-3b.3-6-report.md)の補足。sweet の既存環境と保存基準を読み取り、空のディスク領域に新規の作業ディレクトリを用意する。保存済み実測ディレクトリへの上書きは避ける。今回の実測場所は `~/tela-phase3b3-6`。モデル、私的なサービスデータ、出力 tensor や媒体は Git に含めていない。

## 準備

ローカルのリポジトリで差分と [対象ファイル](source.sha256) を照合する。sweet への展開には `git archive` を使用した。実測時は先に起点の source を同じ場所に展開し、[前回](../phase-3b.3-5/README.md)の SM70 Release configure と build を実行して `cp -a build-sm70 base` で退避した後、候補版のファイルを反映した。ソースパスが違うビルドどうしの SHA は基準にしない。

```bash
e=docs/volta/ref2va/evidence/phase-3b.3-6
sha256sum -c "$e/source.sha256"
git diff 6134f85 HEAD --check
python3 "$e/verify.py"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
# NEW は sweet の空ディレクトリ。source, tmp, logs, run を作成しておく。
git archive HEAD native scripts LICENSE THIRD_PARTY_NOTICES.txt docs/volta/ref2va/evidence |
  ssh sweet "cd '$NEW/source' && tar xf -"
git show affce5d:native/src/models/qwen3vl/vision_weights.cpp | ssh sweet "cat > '$NEW/tmp/before.cpp'"
git show 3da98b2:native/src/models/qwen3vl/f32.cpp | ssh sweet "cat > '$NEW/tmp/f32-before.cpp'"
git show 70dead6:native/tests/volta/text.cpp | ssh sweet "cat > '$NEW/tmp/text-before.cpp'"
```

## 実行

以降は sweet の新規作業ディレクトリ直下で実行。Shell は Bash。GPU コマンドはすべて [既存ラッパー](../phase-3b.3-5/locked.py) で包む。共通 lock を取得し、既存サービスの待ち数、health、GPU 利用率と常駐量を開始前と終了後に検査する。新たなデータ取得やサービスへの設定変更はない。既存の仮想環境の Python で `-B` を指定する。

```bash
set -euo pipefail
umask 077
source source/docs/volta/ref2va/evidence/phase-3b.3-6/env.sh
cp "$e/../phase-3b.3-5/locked.py" .
python3 "$e/freeze.py" >logs/fixture.json
cmp "$e/fixture.json" logs/fixture.json
bash "$e/checks.sh"
bash "$e/before.sh"
python3 locked.py "$b/test_volta_component" >logs/component.log 2>&1
python3 locked.py "$b/test_volta_text" >logs/text.log 2>&1
python3 locked.py "$py" -B "$e/reference.py" >logs/comfy.log 2>&1
python3 locked.py "$b/tela-volta-text" "$q" source/native/assets/qwen2-tokenizer source/native/tests/fixtures/volta_t2va.txt toy.safetensors
python3 locked.py "${probe[@]}" trace >logs/trace.log 2>&1
bash "$e/exercise.sh"
python3 locked.py python3 -B "$e/stages.py" "${probe[@]}" >logs/stages.log 2>&1
CUDA_VISIBLE_DEVICES="" "$py" -B "$e/oracle.py" >logs/oracle.json
bash "$e/short.sh"
"$py" -B "$e/compare-runs.py" >logs/short.json
bash "$e/gates.sh"
bash "$e/host.sh" >logs/asan.log 2>&1
bash "$e/t2va.sh" >logs/t2va.log 2>&1
bash "$e/identity.sh" >logs/identity.log
```

`freeze.py` は -2 の prewarm と fresh-fixture、-3 の fixture-manifest、-5 の保存 latent を照合する。-2 の入力 tensor 名は `text_states`。-3 の conditioning は `text`。U8 の量子化記述は 350 個を読み、全て同一であることを検査する。比較時は `reference.py` の専用プロセスで保存済み最終値と一致した境界を使い、保存済み conditioning は更新しない。

`probe.cpp` の trace は GPU 出力のダウンロードを伴うため速度検査から外す。bench は CUDA Event とステージ境界の空きメモリ、lifecycle は失敗後の再試行、effects は同じ文章で画像や特徴を変更する。通常推論では観測処理を指定しない。Vision 入力は -5 の RGB24 で、元 PNG を独立に展開した全要素を `oracle.py` で照合する。比較対象の A と C は -5 の実測ファイルを再読し、B と D は今回計算した。5 フレームと原寸の画像は作業領域にだけ置く。

## 計測の帰属

- 実装終端は `a59b9d9f8a18b0212b0cad870cac88b6fa25d552`。候補の [source.log](source.log) と [identity.log](identity.log) にソース、ツールチェーン、実行ファイル、固定済み依存と保存基準を記録した。上のコマンドは新規に検証する順序を示す。実測では短尺 DiT と全尺 T2VA の後にメモリ再利用・失敗処理を修正した。
- [render-identity.log](render-identity.log) は `9c12683` と同じ製品コードで全尺 T2VA を実測したときのバイナリ。比較用の test も含む。固定 Request の下流は開始時・計測時・最終版で変化していない。B・D の DiT と復号を実行した後、最終版で再生成した Request を含め、[recheck.log](recheck.log) は修正前後に共通する 53 個の SHA256 の照合結果。`tiles` は後で追加したためこの件数に含まない。新しく照合する場合は演算前後の各作業領域で `sha256sum run/*.f32 run/{B,D}.safetensors` を取り、それぞれの値を比較する。
- [before.log](before.log) は tap 検査を導入する前、[text-before.log](text-before.log) は数値エラー後の staging 解放を修正する前の失敗である。[capture-before.log](capture-before.log) は `70dead6` のライブラリで同じ [probe.cpp](probe.cpp) の lifecycle を走らせたときの失敗。修正後のログと区別した。旧版の検証には前記の 3 ファイルをそれぞれの commit から取り出す。
- [component.log](component.log) は D72 の行とプロセスの終了状態を抽出したもの。各行・head を含む全出力の生成には上記の `test_volta_component` を使う。[stages.py](stages.py) は既存の `profile_mem.GpuMonitor` で子 PID のみを計測する。行出力で区間を切り、次の行までのメモリ値を集計する。非常に短い区間では境界のずれや瞬間ピークの取りこぼしがあり得る。所要時間は [bench.log](bench.log) を使う。
- [verify.py](verify.py) は保存済みログと参照データの整合性を調べる。新しい GPU 実行や外部互換性の合否判定は含まない。Python の assert を有効にして実行する。ソース検算はこの Phase の実装終端または同じソースを含む文書 commit で行う。
