# 8C 前半の再現と記録

対象は [C1〜C3](../../phase-3b.3-8c-front-report.md)。製品コード終端 `1fc1f08c811e39e767659bb26290aa44a08429c3` の変更ファイルは [production.sha256](production.sha256) に固定した。リポジトリのルートで次を実行すると記録を再照合できる。モデルや GPU は使わない。

```bash
python3 docs/volta/ref2va/evidence/phase-3b.3-8c-front/verify.py
```

## 実機での再現

sweet の空きディスク上に新しい専用ディレクトリを作る。既存の実測先は上書きしない。CUDA 12.9、GCC 14、ccache、[1Cat と CUTLASS](../../../../SM70.md) の検査済み checkout を利用する。[8B の固定入力と実行条件](../phase-3b.3-8b/README.md)、[ハッシュ](../phase-3b.3-7/inputs.log)、[8A の記録](../phase-3b.3-8a/metadata.json)を引き継ぐ。7.1 の読み取り専用の基準媒体・診断ディレクトリと観測用バイナリ、8A の短尺、3A の2 step 安全試験用 fixture が必要。媒体・生成中間値と重み本体は Git に含めない。

最初は `b97dea8` の `native scripts docs/volta/ref2va/evidence LICENSE THIRD_PARTY_NOTICES.txt` を git archive で `source/` に展開する。このディレクトリの検証用スクリプトも相対位置を保って配置する。以後、製品を切り替えるときは指定 revision の `native/` を反映する。次のコマンドは専用ディレクトリから Bash で順に実行する。全 GPU 実行は [locked.py](../phase-3b.3-5/locked.py) 内で既存の `/tmp/tela-volta-phase2a.lock` を取得し、開始前と解放前に他プロセスと使用量を検査する。重いビルドは同一ホストの計測と重ねない。

```bash
set -euo pipefail
umask 077
mkdir -p logs run tmp base
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
e=source/docs/volta/ref2va/evidence
b=$e/phase-3b.3-8b
c=$e/phase-3b.3-8c-front
cp "$e/phase-3b.3-5/locked.py" .
sha256sum -c "$e/phase-3b.3-7/inputs.log" >logs/inputs.log
cmake -S source/native -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DTELA_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DTELA_WARNINGS_AS_ERRORS=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
cmake --build build-sm70 --parallel 4 --target tela-cli tela
cp build-sm70/{tela,libtela.so} base/
bash "$c/views.sh" old
```

### 切替時の検査

- [views.sh](views.sh) は旧版のみ `trajectory.cpp` の一時コピーに [old.inc](old.inc) を挿入する。共有版は [new.cpp](new.cpp) が製品 loader を直接呼ぶ。[views.h](views.h) は同一の GPU 読戻しで型・行・列・論理バイト・SHA-256 を出力し、C locale でソートして `cmp` する。全 TSV は同じため [旧版1本](views.tsv) と、実行別に TSV 本体を除いた[ログと digest](views.log)を収録した。旧版の JSON 中の処理時間は D2H を含み、性能比較から除外する。
- C1、形式計画、共有 loader への切替、Buffers の順で `bash "$b/iterate.sh" c1`、`formats`、`c2`、`c3` を実行する。各段階で [8B の4条件](../phase-3b.3-8b/smoke.sh) を比較する。C1 では test_volta_contract もビルドして直接実行する。共有 loader の導入時点 `e140437` で `bash "$c/views.sh" shared` と `STAGE_REFINER=1 bash "$c/views.sh" staged`。C2 と C3 は test_volta_trajectory_api もビルドし `bash "$c/trajectory.sh" c2`、`c3` で確認する。
- [red.log](logs/red.log) は C1 の scale 検査を起点のコードに適用した場合、[piece-red.log](logs/piece-red.log) は `302234a` の連続転送試験をその親に適用した場合、[pin-red.log](logs/pin-red.log) は `4d909fb` の主ブロック開始時の pin 検査をその親に適用した場合の失敗。変更後の対応する検査は [c1-cpu.log](logs/c1-cpu.log)、[checked-trajectory.log](logs/checked-trajectory.log)、[pin-green.log](logs/pin-green.log)。
- 旧型削除前は `c344f82` の SM70 で下記の前半を実施した。続く `232ad6c` は Modern 側のリンクを修正。[invalid.py](invalid.py) は一時フォルダに合成した20件を試験終了時に破棄する。`4d909fb` で pin 解放を確認してから旧型を削除した。`logs/checked/` は削除前の短尺と失敗注入。全尺は削除後の CLI に限定する。

```bash
bash "$c/gates.sh" build
bash "$c/gates.sh" short >logs/short-suite.log 2>&1
bash "$c/trajectory.sh" checked >logs/checked-trajectory.log 2>&1
bash "$c/gates.sh" transfer >logs/transfer.log 2>&1
bash "$c/views.sh" invalid
# 4d909fb
cmake --build build-sm70 --parallel 4 --target test_volta_trajectory_api
bash "$c/trajectory.sh" pin-green >logs/pin-green.log 2>&1
STAGE_REFINER=1 bash "$c/views.sh" green-staged
# c8f66d2
bash "$c/gates.sh" final >logs/install-check.log 2>&1
bash "$c/gates.sh" short >logs/short-suite.log 2>&1
bash "$c/gates.sh" full >logs/series.log 2>&1
for suite in core api saved memcheck cancel; do
  bash "$b/gates.sh" "$suite" >"logs/$suite-suite.log" 2>&1
done
bash "$c/trajectory.sh" final >logs/final-trajectory.log 2>&1
bash "$c/gates.sh" transfer >logs/transfer.log 2>&1
bash "$c/views.sh" final
STAGE_REFINER=1 bash "$c/views.sh" final-staged
mkdir run/b5
cp run/lcm-cli.mp4 run/b5/lcm.mp4
bash "$b/after.sh" >logs/after.log 2>&1
```

### 物理確保のタイミングを変更した後の再測定

削除直後の `c8f66d2` で上記の全試験を行った。通常 CLI と観測版の記録を [before-map](before-map/performance.json) に残した。続いて `bash "$c/timing.sh"` で開始版、時間を追加記録する CLI、製品 CLI を各2回、逆順も含めて短尺で照合した。[allocation.sh](allocation.sh) は単独の Arena / Heap で分割サイズを変えた試験。小さい分割の実行ではループを `-1,128,64,32,16,8,4,4,8,16,32,64,128,-1` に置き換える。実モデルの割当と解放順序は再現しないので、単独試験の値を CLI の速度としては使わない。

`712283b` で割当順序を変更し、`1fc1f08` でコード内のコメントだけを整理した。初回の run と logs を別に保存し、空の run と logs に旧版の `run/views-old` への参照と `logs/old.tsv` を用意する。最終版で次の順に実行する。

```bash
bash "$c/gates.sh" build
bash "$c/trajectory.sh" mapped >logs/mapped-trajectory.log 2>&1
bash "$c/views.sh" invalid
bash "$c/gates.sh" clean >logs/install-check.log 2>&1
# 以降は上記の short、full、core から after.sh までを再実行
bash "$c/timing.sh" >logs/timing.log 2>&1
sha256sum base/{tela,libtela.so} >logs/base.sha256
bash "$c/pair.sh" >logs/pair.log 2>&1
bash "$c/alloc_trace.sh" >logs/alloc-trace.log 2>&1
bash "$c/alloc_trace.sh" full >logs/alloc-trace-full.log 2>&1
```

`mapped` はコメント整理前。clean と全尺は整理後。両者の CLI・ライブラリ・観測用 relink のハッシュを照合する。個別の出力ログに加え、[初回の時間内訳](before-map/logs/timing.log)と[最終版](logs/timing.log)を保存した。プロファイルの再集計には、どちらの版でも同じ [performance.py](performance.py) を使い、初回分は `python3 performance.py --before` で 8B と比較する。

[pair.sh](pair.sh) は同日の時間変動を確認する追加の全尺 LCM 計測。どちらも同じ時点のキャッシュ条件に近づけるため、短尺6本の直後に、開始版と最終版を各1回、同一引数で順次起動した。通常の5回分とは別の JSON とログに保存し、平均には含めていない。[alloc_trace.sh](alloc_trace.sh) は追加診断の短尺・全尺各2プロセスに限り CUDA Runtime の確保・解放に要した時間を記録する。公開 API の 1 ms 以上の呼び出しと 128 MiB 以上の確保が対象で、Driver API の仮想メモリ操作は含まない。短尺は開始版から、全尺は最終版から起動する。初回の短尺ログでは clip 行を抽出していない。

### 計測の範囲

[8B build.sh](../phase-3b.3-8b/build.sh) の `b4` と `after.sh` の `b5` は既存スクリプトが使うファイル名。今回の [b4.sha256](logs/b4.sha256) は削除後の SM70 Release に対応する。削除前の [別のハッシュ](logs/checked/b4.sha256) と区別した。clean の前後で製品と観測用の再リンク結果を比較する。CPU は登録数に加え skip の有無を検査する。警告をエラーにする設定は 8B と同じく SM70 で OFF、Modern で ON。

- 通常 CLI の5プロセスは [8B full.sh](../phase-3b.3-8b/full.sh) と同じ引数。各条件で OS キャッシュを消さず、別プロセスで開始する。[probes.py](probes.py) は専用領域内だけで profile_mem の出力に PID、親子関係、PID 別の観測最大、ツリー最大時の内訳、wait4 と cgroup の実測を追加する。ツリーのピークと各 PID の最大値の合計を混同しない。RAM 50 GiB、swap と VRAM 残留 0、warm 書込 10 MiB 以下、OOM・異常終了・孤児なしの判定を変えていない。
- [観測用リリンク](../phase-3b.3-8b/observe.py) に準備時間、容量と転送失敗の注入を追加した。時刻はホスト側の経過時間、upload は CUDA event。明示方向の cudaMemcpy と cudaMemcpyAsync の成功分を集計する。外部ライブラリ内部、ドライバ内部、D2D は範囲外。注入は専用 DSO でのみ行い、通常の CLI と C API には混ぜない。
- 短尺は [8A compare.py](../phase-3b.3-8a/compare.py) で全診断ファイル、入力と sampler の組数・中間値、圧縮前の RGB と PCM、MP4 を照合する。[8B boundary.py](../phase-3b.3-8b/boundary.py) には T2VA の保存済み補正後音声から 8B が再復号した [pcm.log](../phase-3b.3-8b/pcm.log) を比較基準として渡す。この値は今回の実行の生 PCM 測定と区別する。全尺は [media.py](../phase-3b.3-8b/media.py) で毎フレーム、音声全体、PTS、有限性を確認する。
- ログは `logs/`、記録されたメモリ・境界・復号 JSON はこのディレクトリの直下に置く。[performance.py](performance.py) の標準出力が `performance.json` になる。通常の `processes` と観測専用の `observed` を分離した。観測バイナリの stage は render 起点の時刻と累計転送量。`dit` の差分は denoise 呼出し全体であり、純粋な反復の `denoise_ms` より範囲が広い。

### Modern とホスト

別ホスト mandarin のディスク上で同じ相対配置を作り、[modern.sh](modern.sh) の debug、capacity、release、baseline を順に実行する。Debug の初回は `232ad6c`、配置時期の変更後、共通ヘッダーの再ビルド、再リンクと CPU 検査を繰り返した。baseline には `b97dea8` の `native/src native/include native/third_party` を `base/` 以下に展開する。Release は Ninja の SM86、GCC 14.3、-O3、-Werror の実コマンドを使う。`build_h3_modes` のエラー行2件を開始時、[8B](../phase-3b.3-8b/sampler-final.log.errors)、今回で比較する。スクリプトの成功は既存未達との一致までを表し、Release の完走を意味しない。デバイス実行は行わない。

製品の root で `python3 scripts/style_scan.py . --include-tests --strict`、`python3 scripts/perf_lint.py --strict`、`git diff --check b97dea8` を実施する。style は diff 指定なしで走査する。表示上の clean 件数は規則違反で分類した結果。構造上の類似候補は参考出力として保存した。
