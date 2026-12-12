# Phase 3B.3-2 evidence

2026-12-13 JSTの実行記録。判定・未実施範囲は[報告書](../../phase-3b.3-2-report.md)、集約値は`verification.json`に記載する。過去のbaseline manifestは更新していない。

`baseline-modern-release.log`のNinja出力にあった末尾空白1 byteだけ、Gitのwhitespace検査用に除いた。診断内容は同じで、remote原本のpathと正規化前後のSHA256は`log-normalization.json`に記録した。

## 対象と再現

source終端は`2ea9a9153b7849f5d9bf6f87fed842fe4bd18fd5`。推論binaryをbuildした`e41cfae`との差はCLI testのnamespace修飾のみ。sweet上のsource archiveは全1021 native fileを終端commitと照合した（`source-integrity.json`）。`source-changes.json`は開始commitからの59 fileの一覧である。

専用disk directoryはsweetの`/home/mune/tela-phase3b3-2`。以下の`work`はこのdirectoryを表す。既存モデル4本以外の取得・環境変更は行っていない。依存revision、compiler、binary SHA、C ABI照合は`provenance.json`、model/tokenizer SHAとprewarmは`prewarm.json`に保存した。

SM70は次の構成でconfigureした。buildは最大4並列、GPU計測とは直列に実施する。

```bash
cmake -S "$work/source/native" -B "$work/build-sm70" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DTELA_WARNINGS_AS_ERRORS=ON -DTELA_TESTS=ON \
  -DTELA_VOLTA_FMHA_ROOT=/home/mune/tela-phase2c-1cat \
  -DTELA_VOLTA_CUTLASS_ROOT=/home/mune/tela-phase2c-cutlass
cmake --build "$work/build-sm70" --parallel 4 --target tela-cli tela
ctest --test-dir "$work/build-sm70" --output-on-failure -L cpu --no-tests=error
```

CPU11件、L0の6件と`test_volta_pipeline`は、それぞれ必要なtest targetだけを追加buildした。旧版比較用は開始commitを別sourceへarchiveし、同じSM70構成で`tela-volta-trajectory`だけbuildした。開始時native treeと`6b3d916`の差分は空である。この再buildの時間を過去benchmarkへ上書きしていない。

`build-evidence-tools.sh`は`native-request.cpp`、`fresh-cache.cpp`と、実際の既存inpaint test関数を呼ぶ`inpaint-pack.cpp`をbuildする。`native-request encode`は実Native FP32 Encoderと共有packで新しいRequestおよび旧診断fixtureを作り、`run`はcanonical Requestでdenoiseする。

GPU作業前に独立サービスとの専有時間を依頼者が確保した。`gpu-verification.py`は既存`/tmp/tela-volta-phase2a.lock`をL0開始前から終了・cleanupまで保持し、開始時稼働情報も検査する。実際の全argv、終了code、wall時間は`gpu-commands.json`。sanitizerの6 suite ×4 toolは個別logを保存した。重いbuildやsanitizerを通常CLIの計測と並行実行していない。

## 測定・比較script

| script / 記録 | 用途 |
| --- | --- |
| `host-sanitizers.py` / `host-sanitizers.json` | 共有host sourceをASan/UBSan/LSanでbuild、7 suiteと期待FAILの2 guard mutation |
| `compile-caller-check.py` / `modern-callers.json` | modern Debug/SM86 compile databaseから変更caller38件をcompile。full link/実機は対象外 |
| `spill-read-check.py` / `spill-read-check.json` | CLI/library/6 L0 binaryでresource/SASS読取成功、非空、SM70を要求 |
| `profile-repeat-executed.py` | 実際の2回測定で読み込まれたwrapper。repoの`profile_mem.py`を使用 |
| `profile-repeat.py` | 再実行用。上記と同じ測定・prewarmで、CLIの自動連番outputの収集を修正 |
| `media-compare.py` / `media-comparison.json` | 2本の実CLI出力をlogの`out=`から特定し、旧baselineのMP4/RGB全141枚/PCMに照合 |
| `fresh-cache.cpp` / `fresh-cache.log` | 実際のfresh FP32 Requestの文章状態がdisk/memory cache hitでもbit-exact |
| `old-reader-check.py` / `old-reader.json` | 既存installed CLIが新FP32 Requestをdtype境界で拒否することを確認（非zero終了が期待結果） |
| `visual-evidence.py` / `visual-evidence.json` | frame 0/35/70/105/140 stripとframe70の1:1 crop、旧新版PNGも一致 |
| `provenance.py` / `provenance.json` | binary、clean pinned依存、21 exportsとABI v5 |

実行wrapperの最初のoutput収集はCLIの連番を追わず、2回目も最初のfileをaliasへcopyしていた。計測終了後、`media-compare.py`が**logに記録された2つの異なる実出力path**を読み、正しい各fileでaliasを置換して比較した。timed commandと計測値は変更していない。`profile-repeat-executed.py`を保持し、再現用wrapperには正しい収集を反映した。2つのaliasの一致だけを独立renderの証拠にはしていない。

profileの`cold/warm-1`はscriptのrun labelで、今回は両runとも全4モデルを事前hash/prewarmした。prewarmと出力copyはprocess wallの外側。`native-memory.json`の`_mb`はMiBである。stage時間は`native-repeat2.log`の`encode_ms/sample_ms/decode_ms/s`を使う。

大型Request/latent/media/PNGはGitへ追加しない。sweetの専用directoryと、閲覧用PNGはmandarinの`/home/mune/tela-phase3b3-2-artifacts`に保持する。PNG hash・抽出argvは記録した。画像の部分確認と、本人による全尺再生・視聴承認を区別する。
