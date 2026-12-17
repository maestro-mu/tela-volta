# H3 分散実行 Phase 2A-0　課金前の検証

2026-12-18 JST。対象は `feature/distributed-phase2a`。分岐元は [PR #5](https://github.com/maestro-mu/tela-volta/pull/5) のマージコミット `6a61335b17f886c943a4616af0d1898b73b9a542`。fetch 後に両親 `99cb830` と `b4d3ea1`、後者との tree 一致を確認した。以降の A/B/C はこのソースに固定する。

[ビルド・費用試算の記録](phase2a-preflight.json) · [CLI 仕様](../../DISTRIBUTED.md) · [Phase 1 の基準](phase1.md)

A（準備）と C（復号）は sweet の SM70、B（DiT 単独実行）は CUDA 13.2 の SM120 機を想定する。実行先とは CLI とファイルだけを共有する。

## ビルドと判定範囲

**Modern の SM120 ビルドとリンクに成功した。** CPU CTest は `engine_request` 0.62秒、`split` 0.18秒で2件合格、失敗・スキップとも0件。初回ビルドは sweet の AMD EPYC 7402 で4並列で276.59秒、GNU time の最大 RSS は1,392,676 KiB（並列全体の同時合計ではない）、swap 0。CLI は 54,087,768 B、SHA-256 は `c40c1039ec6786c30b5482f1e0d6444f8aab4262fe35aaa125a7f4f01e56f262`。実行形式の埋め込み SHA と ABI v5 を確認した。ソースとテストに変更はない。

**追加の静的検査は1件不合格。** ptxas はローカルメモリ使用を6件警告した。`python3 scripts/check_spills.py /build --jobs 3 --strict-hot` で64オブジェクト、1,442件を検査したところ、許可済みの低頻度処理5件と、[既存の Dense Attention](../../../native/src/kernels/attn/dense.cu#L651) の `attend_dense<PvF16,12,3>` 1件を検出した。後者はスタック8 B、STL と LDL 各1命令。リンクした CLI 内でも確認した。該当経路は `mma_int8_f16`。FP8 対応機での [既定値](../../../native/src/gpu/profile.cpp#L114) は `mma_fp8` だが、実際の選択と影響は未測定。今回カーネルの変更や判定の緩和はしていない。

Blackwell 上の実行、32 GiB への収容、W8A8 の結果、速度、品質は未検証。費用承認前のため新規 A、Blackwell 上の B、返送後の C は未実施。新規のモデル取得と外部への Request 転送は行っていない。

sweet の CPU で、Ubuntu Base 24.04.5 amd64 の専用ルートを Bubblewrap で隔離した。ビルド中はネットワークを分離し、`/dev` は最小構成、`CUDA_VISIBLE_DEVICES` は空。ホストの GPU デバイス、ドライバ、CUDA 12.9、モデル、ホームをマウントしていない。CUDA 13 は [NVIDIA の 13.2.1 redistributable](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.1.json) から必要なコンポーネントを SHA-256 照合して展開した。システムへのインストールは行っていない。

- コンパイラは nvcc 13.2.78 と GCC/G++ 13.3.0。glibc 2.39、CMake 4.2.3、Ninja 1.11.1、ccache 4.9.1、C++20、Release。ビルド、キャッシュ、一時領域はそれぞれ専用のディスク上に置いた。
- リンク対象の Ninja コマンドで通常の `compute_120` と `sm_120` が60件、特殊化の `compute_120f` と `sm_120f` が4件。後者は既存の `_120a.cu` 4本。1Cat、SM70、Volta の linear/attention/conv 互換ソースの参照は0件。CUTLASS、cpp-httplib、nlohmann は同梱版を使用した。
- ソースは `git -c core.autocrlf=false archive` で作成し、転送前後の SHA-256 とアーカイブ内の commit ID を照合した。アーカイブの `native` を含むルートを `/src`、作業領域を `/work` とした。

```bash
set -euo pipefail
cd /work
export CUDA_VISIBLE_DEVICES='' TMPDIR=/work/tmp CCACHE_DIR=/work/cache CCACHE_MAXSIZE=4G
export PATH=/opt/cmake/bin:/usr/local/cuda/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
sha=6a61335b17f886c943a4616af0d1898b73b9a542
cmake -S /src/native -B build-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DTELA_SOURCE_REVISION="$sha" -DTELA_TESTS=ON
/usr/bin/time -v cmake --build build-sm120 --parallel 4 --target tela-cli test_split test_engine_request
ctest --test-dir build-sm120 -V --no-tests=error --output-on-failure -R '^(split|engine_request)$'
sha256sum build-sm120/{tela,test_split,test_engine_request,CMakeCache.txt,compile_commands.json}
ldd build-sm120/tela
```

### Blackwell 実行環境

`nvidia/cuda:13.2.1-runtime-ubuntu24.04` の linux/amd64 manifest を `sha256:285c50be684df76df5cd0e3162687e74b7b67add47134ff55075e3a9cfa94044` に固定した。圧縮レイヤーは合計 1,480,420,257 B。11レイヤーを個別に照合し、GPU なしで展開した。Ubuntu 24.04.4、glibc 2.39、libstdc++6 14.2.0、CUDA Runtime 13.2.75、cuBLAS 13.4.0.1。展開したファイルシステムを Bubblewrap で隔離し、ビルド環境を外して `ldd`、`tela --help`、`test_split`、`test_engine_request` がすべて通った。CUDA の直接依存は `libcudart.so.13` と `libcublasLt.so.13` で、各ライブラリの SHA-256 はビルド時と一致した。NVIDIA ドライバのロードとデバイス実行は含まない。

このイメージには `curl`、`sshd`、`python3`、`strace`、GNU time が入っていない。リモート実行時は認証済みの管理経路で必要なツールを用意し、鍵認証だけで SSH を使う。接続先の公開ホスト鍵を管理経路から取得し、sweet の専用 known_hosts に固定する。接続先と鍵を検証できない場合は送信しない。

[CUDA 13.2 Update 1 の Linux 対応ドライバ](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html)を踏まえ、今回の候補はホスト CUDA 13.2 以上、driver 595.58.03 以上を目安にする。実機で CC 12.0、GPU 1枚、VRAM 32 GB 級、ホスト RAM 48 GB 以上と driver を確認する。CPU 型番、空き容量、帯域も記録する。

## チェックポイントの同一性

[TenStrip のモデルカード](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/README.md)と[対象ファイル](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors)を固定 revision で照会した。公開 LFS 情報の 20,197,375,632 B と SHA-256 `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` が登録値と一致する。今回はメタデータだけを確認した。承認後は実行先に配布元から HTTPS で直接取得し、全量を照合する案が第一候補。入手できなければ停止する。sweet からのモデル転送は別途承認を要する。

## 承認後の手順（未実施）

1. sweet で同じ SHA のソースから [SM70 用ビルドと prepare](../../DISTRIBUTED.md) を別ディレクトリに作成する。CUDA 12.9、既存の `locked.py` と `/tmp/tela-volta-phase2a.lock` を使う。赤いマグ1枚、320×192、22フレーム、24 fps、seed 703033、LCM 8、CFG1、shift 12/3、生成音声、Dense、Graph・reuse・Spark・LoRA 無効。新しい job.json と Request は読取専用にする。
2. Phase 1 の画像・プロンプトと保存済み Request・AV・RGB・PCM のハッシュは今回の事前照合で一致した。**新規** Request が `7bbe7acb6e5b1585661d8d3ff53d8ac2e3195cb6b7171e712dd13340bc47a620` と一致した場合に限り、既存の比較値を再利用する。不一致なら新規 Request で SM70 の B/C を各1回だけ実行する。旧 job.json の再利用や書換えは禁止。
3. 承認された実行先と転送条件を確認する。リモート実行で sweet から送るのは CLI、新しい Request、job.json のみ。モデルは別途承認された経路で取得する。秘密鍵、TE、Tokenizer、VAE、元画像、プロンプト、テストバイナリは送らない。

以下は新規の非公開ディレクトリでの確認例。CLI とジョブのハッシュ一覧は sweet で作成して別経路でも照合する。実機情報の確認と管理経路からのハッシュ照合を終えてから B を1回実行する。

```bash
set -euo pipefail
umask 077
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nproc
grep MemTotal /proc/meminfo
df -h .
ldd ./tela
./tela --version
DIT=10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
test "$(stat -c %s "$DIT")" = 20197375632
printf '%s  %s\n' 267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2 "$DIT" | sha256sum -c -
sha256sum -c inputs.sha256
chmod 400 "$DIT" job/request.safetensors job/job.json
/usr/bin/time -v -o time.txt strace -f -ttt -e trace=%file -o files.trace \
  ./tela denoise --request job/request.safetensors --checkpoint "$DIT" \
  -o job/av.safetensors >denoise.log 2>&1
sha256sum -c inputs.sha256
sha256sum job/av.safetensors job/result.json
```

- `inputs.sha256` は `tela`、`job/request.safetensors`、`job/job.json` の3行。上記は `strace` が許可され、必要ツールを用意できた場合の例。不可なら B 実行前に計測方法を決め、モデル・入力の非配置を確認する。ログは非公開とし、生データや認証情報を残さない。GPU メモリは別途時系列で採取する。
- ファイル追跡で DiT の最初の全量照合と後続ロードを分け、実測可能な区間だけを報告する。CLI 内の全量照合も維持する。`read_split`、`adapt_modern_text`、`model::prepare`、`model::render` の経路、実行時の重み・Attention 精度、ブロック常駐数、8回の評価、ピーク VRAM とホスト RAM を確認する。ラベルだけで実カーネルを断定しない。
- 返送物は AV、result.json、安全な診断記録のみ。sweet の正本で job ID、job と Request の SHA、commit、モデル、media、sampler、NFE、CC 120、Modern、W8A8、F32→BF16 RNE を照合する。映像 `[24,7,12,20]` と音声 `[32,2,37]` の有限性を確認し、有料インスタンスは終了を確認する。
- sweet の C は同じ SHA と VAE、元の job.json、検証済み AV と result.json を使い、`--legacy` は使わない。音声の再スケールを避け、RGB 22枚と 32 kHz ステレオ各29,600サンプルを比較する。AV の相対 L2・cosine・最大絶対誤差、RGB の PSNR・SSIM、PCM の誤差・レベル、時間方向の連続性と同期、実測費用を記録する。数値比較と本人による視聴評価は未実施。

## 構成と費用の一例　RunPod Secure Cloud

実行先は未決定。以下は RunPod での試算で、上記の CLI はプロバイダーの SDK に依存しない。2026-12-18 JST の読み取り専用照会時に Pod と Network Volume は各0件。今回の支出は 0 USD。Secure Cloud、CUDA 13.2 以上、1枚、ホスト RAM 48 GB 以上で照会した。在庫は照会中にも変動し、下記は予約や確定料金を示さない。

| GPU（いずれも 32 GB） | カタログ USD/h | 照会結果 | 2時間の試算 |
| --- | ---: | --- | ---: |
| RTX PRO 4500 Blackwell | 0.72 | 02時33分 JST の個別照会では EU-RO-1 が LOW。提示下限 62 GB・28 vCPU | 1.45 USD |
| 同 Server Edition | 0.72 | US-KS-2 で一時 LOW、再照会時は在庫なし | 1.45 USD |
| RTX 5090 | 1.39 | 再照会時は在庫なし | 2.79 USD |

- 4500 を優先する場合も起動直前に実際の割当条件を確認する。5090 は従来の 1.20 USD/h を超えるため、機種と単価の明示承認が必要。別機種への自動切替は行わない。
- [RunPod の料金](https://docs.runpod.io/pods/pricing)でコンテナディスク 50 GB × 0.10 USD/GB/月を月720時間で換算し、2時間分を表に加えた。RunPod 側の入出力転送料は0。実際のストレージと GPU の料金は直前に再確認する。永続ディスク・Network Volume は作らない。ディスクは DiT 約20.20 GB、イメージ展開分約2.35 GB、CLI 約54 MB、Request 約5.44 MB、AV 約171 KB、ログ・SSH・一時領域の余裕を含む。モデルは同じファイルシステム上で一時ファイルから改名し二重に保存しない。
- 直接取得の所要時間は 100 Mbps なら約27分、500 Mbps なら約5.4分、1 Gbps なら約2.7分。過去の35 Mbps 仮定では約77分。実効速度は未計測。再ビルド時間を含めず、準備・起動10分、モデル取得30分、転送・照合・実行・返送30分、検証・削除20分を目安にする。見通しが悪ければ早期に中止する。
- 予算案は最大1台、開始から終了確認まで120分、合計4 USD 以内。承認前は費用を発生させない。[自動停止](https://docs.runpod.io/pods/pod-lifecycle)は作成時に `stopAt` を開始から105分後の RFC 3339 絶対時刻とし、ロックなし、再起動なし。停止には通常約90秒の遅れがあり、一時ディスクは消去される。90分で回収・終了に移る。結果受領後または中断時は対象 Pod だけを速やかに削除し、一覧と課金履歴を確認する。期限と料金を守れない場合は作成しない。
