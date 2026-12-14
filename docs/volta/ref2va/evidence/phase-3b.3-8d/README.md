# Phase 3B.3-8D の検証を再現する

[8D 報告](../../phase-3b.3-8d-report.md)の根拠。製品は `855a8e992c907f2329560e6a34036cf938c6c580`、変更前は `84680f06f3e5b5ea6efcc2d6008bb9b4473067fd`。数値と速度の直接比較は [8C 後半](../phase-3b.3-8c-back/README.md) の `69346ad`。起点までの native の差は保存 Request 試験の長さ検査2行。検証スクリプトと証拠は後続コミットで収録した。

提出状態のリポジトリ直下で記録を検査できる。Python 3.10 以上、標準ライブラリのみ。既存の SM86 hot spill 5件を失敗のまま照合する。

```bash
python3 docs/volta/ref2va/evidence/phase-3b.3-8d/verify.py
```

## 比較用ビルド

各ホストで空き容量のあるディスクに新しい専用ディレクトリを作る。以下は提出ブランチの checkout から始める。実際の実行では sweet にも同じアーカイブを転送した。旧版の source で構成、ビルド、install を終えてから製品ソースを差し替える。旧版を再構成しない。新旧のビルド先、配布先と旧フェーズの実測ディレクトリは分離する。

```bash
set -euo pipefail
umask 077
repo=$PWD
work=$HOME/tela-8d-replay
mkdir "$work"
cd "$work"
mkdir source tmp logs run
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin
git -C "$repo" archive 84680f0 native scripts tools LICENSE THIRD_PARTY_NOTICES.txt | tar -xf - -C source
git -C "$repo" archive HEAD docs/volta/ref2va/evidence | tar -xf - -C source
e=source/docs/volta/ref2va/evidence
d=$e/phase-3b.3-8d
switch_source() {
  git -C "$repo" archive 855a8e9 native | tar -xf - -C source
  rm source/native/cmake/VoltaPipeline.cmake
  (cd source && sha256sum -c "../$d/production.sha256")
}
```

[configure.sh](configure.sh) は CMake File API の codemodel-v2 を要求する。[変更前の調査](dependencies.md)と [closure.py](closure.py) を参照。各検査は成功時の終了コードを確認し、CTest の Skip と Not Run を許容しない。Release は新規ビルドディレクトリを用い、ccache の利用を許す。

### sweet の SM70

[固定 checkout と CUDA 要件](../../../../SM70.md)を使用する。Linux、GCC 14、CUDA 12.9、Unix Makefiles。固定 checkout は `$HOME/tela-phase2c-1cat` と `$HOME/tela-phase2c-cutlass`。別名を使う場合は検証スクリプトのパスも揃える。ビルド中に GPU ジョブを重ねない。

```bash
sm70() {
  bash "$d/configure.sh" "$1" 70 "$2" "$3" \
    -DTELA_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
    -DTELA_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
}
sm70 old Release ON
cmake --build old --parallel 4 --target tela-cli tela
cmake --install old --prefix "$PWD/old-install"
python3 "$d/closure.py" old >logs/before-70.json
switch_source
sm70 build-sm70 Release ON
cmake --build build-sm70 --parallel 4
ctest --test-dir build-sm70 -L cpu --no-tests=error --output-on-failure >logs/cpu.log
grep -F '0 tests failed out of 13' logs/cpu.log
if grep -E 'Skipped|Not Run' logs/cpu.log; then exit 1; fi
cmake --install build-sm70 --prefix "$PWD/install"
sha256sum build-sm70/{tela,libtela.so,libtela_engine.a} >logs/b4.sha256
sm70 off Release OFF
cmake --build off --parallel 4 --target tela-cli tela
sm70 debug Debug OFF
cmake --build debug --parallel 4 --target tela-cli tela tela_engine_core
bash "$d/install.sh" 70 >logs/install-audit.log
bash "$d/reject.sh" >logs/invalid-config.log
python3 "$d/build-check.py" 70 >logs/build-70.json
python3 "$d/closure.py" build-sm70 >logs/after-70.json
python3 "$d/cuda-objects.py" 70 >logs/cuda-70.json
```

[依存拒否](reject.sh)では検証用コピーだけを変更する。旧版は 1Cat の H3 ヘッダーのディレクトリに未追跡の `extra.hpp` を追加しても [構成できた](logs/untracked-before.log)。同じ操作を含む [新しい拒否試験](logs/invalid-config.log) では、両 root を入れ替えて固定 revision の不一致も検査した。CUDA 13 は手元にない。実コンパイラの検出後に CMake の project フックでバージョン値を 13.0 に置いた検査に限定する。

### mandarin の SM86

Linux、GCC 14.3、CUDA 12.9、Ninja、2並列。Volta の外部ソースは指定しない。Ninja の `tela` は出力ファイルに解決されるため、共有ライブラリには `libtela.so` を明示する。

```bash
bash "$d/configure.sh" old 86 Release ON -G Ninja -DTELA_WARNINGS_AS_ERRORS=ON
cmake --build old --parallel 2 --target tela-cli libtela.so tela_w4a4
cmake --install old --prefix "$PWD/old-install"
python3 "$d/closure.py" old >logs/before-86.json
switch_source
bash "$d/modern.sh" >logs/modern-suite.log
bash "$d/architectures.sh" >logs/arch.log
python3 "$d/build-check.py" 86 >logs/build-86.json
python3 "$d/closure.py" modern >logs/after-86.json
python3 "$d/cuda-objects.py" 86 >logs/cuda-86.json
```

両方の Release で `python3 source/scripts/check_spills.py <old または modern> --strict-hot --jobs 1 --json <出力先>` を実行。どちらも終了1。[旧](logs/old-spills.log)と[新](logs/modern-spills.log)で同じ5件の hot spill を記録した。SM75、89、120 は [構成とコンパイル規則の検査](logs/arch.log)のみ。

## V100 の生成と安全性

[固定入力](../phase-3b.3-7/inputs.log)、[8A の manifest](../phase-3b.3-8a/baseline.json)、[7.1 の環境](../phase-3b.3-7.1/env.sh)を共用する。[8C 後半](../phase-3b.3-8c-back/README.md)と同じ承認済みモデル、fixture、保存 Request、7.1 と 8C 前半の比較媒体、前半の `views-old`、後半の `run` と `logs` が必要。過去の生成先は読み取り専用。以下は sweet の新規専用ディレクトリで実行する。GPU 実行は各回 [locked.py](../phase-3b.3-5/locked.py) を通し、同じホスト lock を保持して開始・解放前に稼働状態を確認する。

```bash
cp "$e/phase-3b.3-5/locked.py" .
sha256sum -c "$e/phase-3b.3-7/inputs.log" >logs/inputs.log
for name in prepare core short installed full saved api trajectory transfer cancel memcheck sanitizer views qwen repeat; do
  bash "$d/gates.sh" "$name" >"logs/$name-suite.log" 2>&1
done
for part in audio video; do
  for dir in result retry; do
    cmp "run/res1/result/$part.safetensors" "run/mem/$dir/$part.safetensors"
  done
  sha256sum run/{res1/result,mem/result,mem/retry}/"$part.safetensors"
done >logs/checked-latents.sha256
python3 "$d/short.py" >logs/short-direct.json
```

- [gates.sh](gates.sh) が以前の試験を呼ぶ。prepare は専用展開先に限り以前の観測スクリプトのオブジェクトパスを変更する。Qwen は新しい `tela-volta-text` のリンク列を使用。観測用リンクと故障注入を通常製品から分離する。
- installed はビルド先とソース内の assets、presets を一時退避し、別の作業ディレクトリから実行する。C API クライアントの実行ファイルを一時的に install/bin に置き、解決先が install/lib の共有ライブラリであることを確認する。
- short は7.1と前半の固定入力との全ファイル比較。[short.py](short.py) は8C後半の実測にも直接照合する。full は [profile_mem の記録拡張](../phase-3b.3-8c-front/probes.py) と [全フレーム・復号音声検査](../phase-3b.3-8b/media.py)を再利用し、計測5本の後に観測用3本を実行する。比較用 PCM のハッシュは 8B の既存記録を使用する。
- 対応するログを [logs](logs/) に、short、short-direct、boundary、spills、各条件の memory と decoded の JSON をこのディレクトリに収録した。末尾の空白は除去した。媒体、テンソル、重みは含めない。`python3 performance.py >performance.json` で通常 CLI と観測用を分けて再集計する。
- 比較用の本家コミットがローカルにある場合、リポジトリ直下で `TMPDIR=<ディスク上の作業先> python3 docs/volta/ref2va/evidence/phase-3b.3-8d/upstream.py 855a8e9` を実行して [merge-tree の記録](upstream.json) を確認できる。一時オブジェクトディレクトリを使い、index と参照は変更しない。
