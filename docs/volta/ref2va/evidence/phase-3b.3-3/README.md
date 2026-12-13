# Phase 3B.3-3 証拠と再現手順

報告の正本は[phase-3b.3-3-report.md](../../phase-3b.3-3-report.md)。実装前の設計監査、実装監査、GPU/CPUの実行、生成品質の本人承認は別のgateとして扱う。

## 保存範囲

作業領域はsweetのdisk-backed `/home/mune/tela-phase3b3-3/`。`source/`、`build-sm70/`、`tmp/`、`fixture/`、各生成結果とログを保持する。モデル・latent・PNG・MP4・PCMはGitへ追加しない。小さいmanifest、hash、実行argv、source hash、toolとlogをこのdirectoryへ保存する。

GPUは依頼者が他ジョブを投入しないことを確認済み。`gpu-run.py`が既存名の`/tmp/tela-volta-phase2a.lock`を開始前からchild終了・cleanupまで保持する。開始時はComfyUIの`GET /prompt`のqueue数とllamaの`/health`だけを確認し、非私的な`nvidia-smi`の稼働情報も記録する。履歴・workflow・入力・出力・認証情報のAPIは呼ばない。既存サービスの停止・解放は行わない。

ビルドはCUDA12.9/GCC14、SM70-only、ccache、最大4並列。1Cat/CUTLASSは既存固定revision・tracked cleanを確認する。CPUとoffline spill解析以外のGPU実行はlockを使う。重いビルドとGPU試験・計測を重ねない。

## 再現用directoryの準備

以下のargvは実測rootを使った記録であり、保存済みrootへ再実行しない。再現時はsweetのdisk上に別の空rootを作り、sourceを`007e7ed`から展開する。evidenceの全`.py` / `.sh` / `.cpp`をそのrootへ置き、`prompt.txt`を`fixture/prompt.txt`へcopyする。script内の作業prefix `/home/mune/tela-phase3b3-3`だけを新rootへ変更する。モデル・Phase 3B.3-2保存基準のpath、入力条件、hashは変更しない。以降のcwdはその新rootである。

`source/`には`native/`と`scripts/`を配置する。`tmp/`・`logs/`・`fixture/`を作成し、`TMPDIR`をdisk上の`tmp/`へ設定する。`changed-source-files.json`は`provenance.json`の`source_files[].path`をJSON配列として保存する。CMakeは次の実測設定を使う（`$task_work`は新root）。

```bash
cmake -S "$task_work/source/native" -B "$task_work/build-sm70" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DTELA_TESTS=ON -DTELA_WARNINGS_AS_ERRORS=OFF \
  -DTELA_VOLTA_FMHA_ROOT=/home/mune/tela-phase2c-1cat \
  -DTELA_VOLTA_CUTLASS_ROOT=/home/mune/tela-phase2c-cutlass
cmake --build "$task_work/build-sm70" --parallel 4 --target tela-cli tela test_volta_ref2va_request
```

CPU/L0のtarget名は`Volta.cmake` / `VoltaPipeline.cmake`で確認し、必要targetだけ追加buildする。実測Release全体をwarnings-as-errors buildとは表記しない。共通modern 5 sourceと、変更したVolta host 9 sourceは別途`-Werror`で検査する。

## Fixture

`reference-image.py`は、`maestro-mu/sweet`の追跡済み`create-h3-test-input.py`をそのまま再利用した専用mug画像生成器である。

```bash
/home/mune/venvs/comfy-v100/bin/python reference-image.py /home/mune/tela-phase3b3-3/fixture/reference.png
python3 gpu-run.py /home/mune/venvs/comfy-v100/bin/python reference-encode.py /home/mune/tela-phase3b3-3/fixture
bash build-evidence-tools.sh
```

実際のEncoder実行では`reference-encode-executed.py`相当のコードがconditioningを保存した後、末尾のrevision記録で変数名の衝突により失敗した。`conditioning-manifest.py`は保存済みtensorをCPUで検査し、同じtensorを再生成せずにmetadataを復元した。再現用`reference-encode.py`はその末尾のpath変数名を修正している。両sourceのhashを区別する。

文章はComfyUIから返されたF32 `[180,5120]`、Vision tag62行。FP32入力/residualと`full_precision_mm=True`の既存referenceを使い、BF16から展開した代用品ではない。Native FP32 Vision実装とは別である。Video VAE Encoderは既存FP16実装が返す正規化済みF32 latentを使用する。

`fixture-pack.cpp`は共有`engine::pack()`へ`Encoded::prompt/sheet`を渡す。参照のaugmentation、row mapping、Position、noise、step noise、scheduleを独自実装しない。short/fullともseed703033、LCM8、CFG1、shift12/3、LoRAなし、Graph OFF。画像は320×192固定、shortは320×192・22 frames、fullは640×1152・141 framesである。

再実行時に入力を変更しない。`fixture-manifest.json`のモデル・prompt・画像・conditioning・Request hashを照合する。大型ファイルの保存先もmanifestに記録する。

## 検証の入口

```bash
ctest --test-dir build-sm70 --output-on-failure -L cpu --no-tests=error
python3 gpu-run.py python3 gpu-gates.py
python3 source/scripts/check_spills.py build-sm70 --strict-hot --jobs 4
```

`test_volta_ref2va`は共有IOを独立FP64へ比較する。`test_volta_integration`は既存Block Oracleと参照による生成行への影響を検査する。focused sanitizerは`--reference-only`で参照条件を直接実行できる。元の閾値は変更しない。

`test_volta_ref2va_request <checkpoint> <request> <output-dir> one|eight|strict|diagnostic|lifecycle|zero-reference`は実モデルの固定Request試験である。`lifecycle`はcancel/retry、Graph拒否、VRAM/pin解放、参照不変性とbit-exactを検査する。`strict`と通常policyの結果を区別する。

`decode.cpp`は既存Native Video/Audio Decoderと`engine::write_clip()`だけを利用する。`render-fixed.py`は固定RequestのDiT processとNative復号processを順に実行し、`profile-repeat.py`はその全体を2回測る。通常T2VA CLIも同じprofilerと保存済みexact CLI条件で2回測る。各run前の4モデルfull-file hash/prewarm時間はrender wallから除外し、`fincore`でresidencyを記録する。

`mutation-build.py`の比較用実装では行mapping・tiny-sigma carryを意図的に壊し、新L0が失敗することを確認する。新CPU admission testは変更前production libraryでも失敗する。これらの期待された失敗を正常系のgateと混同しない。

## 証拠の解釈

準備中の失敗・未実施gateを消さず、最終のsource/binary hashと対応するlogを区別する。初期の新Block testは非同期完了前に読み取り、memcheck実行で数値比較が失敗した。試験に`Block::finish()`を追加してから再検証した。sanitizerのerror 0だけでその実行全体をPASSとは扱わない。

ComfyUI referenceを作れたこととNative Encoder実装、固定DiT生成とraw画像からの完全Native Ref2VA、画像stripの確認と本人の全尺再生・音声視聴承認は別の結果である。過去のBlock49 custom bar FAIL、official golden/full-model graph、modern/Windows実機等の保留も継続する。

## 全尺・最終sourceの対応

`gpu-final.py`が短尺とfocused sanitizer、`gpu-full.py`が全尺1-step・Ref2VA反復・T2VA回帰とCLI反復を順に実行する。いずれも`gpu-run.py`のlock内で起動する。`gpu-full.json`は各argvとexit code、`full-status.json`は中断からの再開に使う進行状態である。同じ出力directoryを上書きして再測定しない。

全尺の実測sourceは`007e7ed`に一致する。`measurement-provenance.json`と`source-integrity.json`でsource18件・binary・依存revision・C ABIを結び付ける。最後のtest修正は浮動小数点比較をbyte比較へ強めるだけで、production sourceは同一である。

`final-byte-check.py`は全尺workerの完了を検査し、元の測定test binaryを`test_volta_ref2va_request-measured`へ保存してからtestだけをbuildする。lock内でshort one/eight/lifecycleを実行し、全保存tensorを元の測定版へbyte照合する。更新するtest sourceは事前に`ref2va_request-final.cpp`として作業rootへ置く。`provenance.json`が最終test版、`measurement-provenance.json`が全尺実測版である。

最終`fixture-freeze.py --compare-only`は固定manifest・Request・probe入力を更新せず、保存済みshort出力のbyte比較だけを強化する。以前のCLI比較は数値`array_equal`だったため、dtype・要素数・payload bytesを確認する形で再検査する。MP4不一致や期待file欠落も非zero終了にする。以前のshort比較JSONは別名で保存する。

```bash
python3 gpu-run.py python3 gpu-full.py
# 全尺完了後。計測中にbuildやsource更新を重ねない。
python3 gpu-run.py python3 final-byte-check.py
/home/mune/venvs/comfy-v100/bin/python tensor-compare.py /home/mune/tela-phase3b3-3 full
/home/mune/venvs/comfy-v100/bin/python tensor-compare.py /home/mune/tela-phase3b3-3 t2va
```

`full-tensor-comparison.json`は全25保存fileの反復、1-stepと8-stepのstep0、およびdevice参照bufferを比較する。Block等のtraceは保存したsample範囲の比較であり、全hiddenの外部goldenではない。`t2va-tensor-comparison.json`は前Phaseの最終Video/Audio Latentに照合する。

媒体比較は専用成果物をローカルdiskへcopyした後に実施する。`media-compare.py <local-artifact-directory> ref2va`は`ref2va-full-run{1,2}.mp4`を比較する。T2VAは同じdirectoryに`t2va-full-run{1,2}.mp4`を置き、第三引数に前Phaseの`media-comparison.json`を渡す。MP4からdecodeしたAACのPCMと、Native Decoderのcodec投入前PCM hashを区別する。

strict実モデルは旧/current backendともrefinerで非zero終了する。command runnerでexit1を予期していても数値gateのPASSとはしない。最終判定と未実施項目は`verification.json`、性能区間は`performance.json`、監査は[audits.md](audits.md)を参照する。

## 証拠index

| 主張 | 保存資料 |
| --- | --- |
| source・binary・build設定 | `measurement-provenance.json`, `provenance.json`, `source-integrity.json`, `build-config.json` |
| CPU・host sanitizer | `cpu-final.log`, `host-sanitizer.log`, `strict-host-compile.json`, `modern-common.json` |
| L0・Compute Sanitizer・lifecycle | `l0-final.log`, `gpu-gates.json`, `gpu-final.json`と各command名のlog |
| 初期試験の失敗 | `memcheck-integration-before-test-sync.log`, `gpu-gates-before-test-sync.json` |
| regression testの失敗検出 | `mutation-build.log`, `mutation-carry.log`, `mutation-mapping.log` |
| 固定入力・短尺比較 | `fixture-manifest.json`, `fixture-pack.log`, `short-comparison.json` |
| 全尺Ref2VA・T2VA Latent | `full-tensor-comparison.json`, `t2va-tensor-comparison.json` |
| 最終testのbyte比較強化 | `final-byte-check.json`, `verifier-tensor-comparison.json` |
| 映像・音声・strip/crop | `ref2va-media-comparison.json`, `t2va-media-comparison.json`, `ref2va-visual-evidence.json`, `t2va-visual-evidence.json`, `short-visuals.json` |
| performance・memory・cache | `performance.json`, `ref2va-memory.json`, `t2va-memory.json`, 各`*-prewarm.json` |
| strict gate未達 | `refiner-*-strict.log`, `t2va-refiner-*-strict.log`, `short-final-strict.log`, `short-final-diagnostic.log` |
| static・spill | `static-checks.json`, `style-final.log`, `perf-final.log`, `spills.json` |

`evidence-index.json`は、このdirectoryの保存file名・size・SHA256を列挙する。raw logのANSIや準備中の失敗を消さずに保存する。媒体本体はsweetの作業rootとローカル`/home/mune/tela-phase3b3-3-artifacts/`にあり、Gitへ含めない。
