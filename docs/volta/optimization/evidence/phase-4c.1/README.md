# Phase 4C.1 の追試

[報告書](../../phase-4c.1-report.md) ・ [開発計画](../../implementation-plan.md) ・ [4B の設計](../../spark-design.md) ・ [4B のソース対照](../phase-4b/source-blobs.csv)

## 入力と版

2026-12-14 JST、sweet、Ubuntu 26.04.1、Tesla V100 PCIe 32 GiB。依頼書の CPU 表記は 7402P、実機の lscpu 表示は AMD EPYC 7402 24-Core Processor。測定対象は seed 703033 を基にした合成行列のみ。ライセンスと notice は [fork](../../../../../LICENSE) と [第三者一覧](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。外部ソースの複製、モデル、メディア、CUDA バイナリ、raw trace は収録しない。

| 読み取った版 | 用途 |
|---|---|
| [fork 2b734b5e8b518a1eb011dbefc74727939133acc2](https://github.com/maestro-mu/tela-volta/tree/2b734b5e8b518a1eb011dbefc74727939133acc2) | 作業開始時の専用 worktree と origin/feature/volta-optimization が一致。既存回帰のビルド元。単体は [v0.1.0](https://github.com/maestro-mu/tela-volta/tree/3a664079bd522853fb722d61335f62cb15504358) 展開先を使用し、同一の kernel.cuh と check_spills.py を Git blob で固定 |
| [本家 2ec10aadba0d95899f587c38952504ca92bfe151](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src) | plan/spark.cpp、make.cpp、models/h3/layout.cpp、kernels/attn/spark。読取り専用の設計基準 |
| [1Cat d02a050666497ba88c9c048f656f46ae544fc170](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3) | forward_sparse.cu の契約を確認。default_fmha.h、fmha.h の template を直接使用 |
| [CUTLASS da5e086dab31d63815acafdac9a9c5893b1c69e2](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) | include と examples/41_fused_multi_head_attention。両依存とも実行前後に clean を確認 |

## 保存済み結果の検算

このディレクトリで Linux の LF checkout から実行する。[verify.py](verify.py) は標準ライブラリだけで [ソースの SHA-256](sources.sha256)、[ビルド](build.log)、[spill](spills.json)、マスク別のタイル数と有効行対、反復、全 head の数値判定と集計を照合する。CPU の数学試験は NumPy を使う。sweet は Python 3.12 系の既設環境と NumPy 2.5.5、別途 WSL の NumPy 2.3.5 でも単体試験を実行した。

```bash
python3 -B verify.py
OPENBLAS_NUM_THREADS=1 python3 -B test_oracle.py
```

## GPU を含む再生成

計時と合成データは新規の空ディレクトリで作る。ディスクに約 8 GiB 以上、ホスト RAM に余裕を持たせる。ここでの `repo` は上記 fork、`PY` は NumPy のある Python。スクリプトは依存をダウンロードしない。SM70 専用の [build.sh](build.sh) は1並列、[gpu.sh](gpu.sh) は各 GPU 操作の開始から終了まで `/tmp/tela-volta-phase2a.lock` を保持し、空き 30,000 MiB 未満または利用率 1% 超なら開始しない。GPU の他ジョブを止めない。

```bash
set -euo pipefail
umask 077
repo=/path/to/tela-volta
e="$repo/docs/volta/optimization/evidence/phase-4c.1"
PY=python3
export CAT_ROOT="$HOME/tela-phase2c-1cat" CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "$HOME/tela-4c1.XXXXXX")
cd "$work"
cp "$e"/*.py "$e"/*.sh "$e"/l0.cu "$e"/sources.sha256 .
sha256sum -c sources.sha256
"$PY" test_oracle.py 2>&1 | tee cpu.log
bash build.sh "$repo" > build.log 2>&1
"$PY" -u fixtures.py | tee fixtures.log
bash gpu.sh smoke > smoke.log 2>&1
bash gpu.sh bench > bench.log 2>&1
bash gpu.sh sanitize > sanitizer.log 2>&1
bash gpu.sh trace > trace.log 2>&1
"$PY" -u compare.py | tee compare.log
"$PY" performance.py
"$PY" verify.py
```

- [oracle.py](oracle.py) と [テスト](test_oracle.py) は独立 CPU 参照。[cpu.log](cpu.log) は境界・同点・尺度を含む8件。[fixtures.py](fixtures.py) は head 別の FP32 生成、engine 行と置換、FP16 丸め、マスクを担当。[fixtures.json](fixtures.json) は形状、並べ替え後の論理行表、QKV、マスクのハッシュと Cholesky 残差。[生成ログ](fixtures.log)。乱数は NumPy の default_rng([seed, rows, head])。数値ライブラリの差で境界の順位が変わり得るため、比較には同じ生成物を使う。
- [l0.cu](l0.cu) は data/各ケース/description の行数、head 数、mask 名を読み、header なし little-endian の qkv [3, padded, H, 128] と mask [H, tiles, tiles] の各バイトを検査する。CPU で int32 の昇順 ID と count を作る。padding の入力は 19、出力は事前ゼロ。raw は [H, 3, R, 128] の FP32、logical.npy は packed 行から論理行への写像。GPU 出力は Dense が FP32 [R,H,128] と LSE [H,R]、Mask-only が FP16 [padded,H,128]。小さい [起動と拒否の試験](smoke.log) と [sanitizer](sanitizer.log) は計時外。
- [compare.py](compare.py) が [個票](numeric.csv) と [集計](numeric.json)・[ログ](compare.log) を作る。相対 L2 と cosine は各 head・modality の抽出行を連結したベクトルで計算。abs は最大絶対差、peak は参照の最大絶対値、lse は自然対数の最大絶対差。空欄は未測定または未定義。observe は受入判定外で、集計の failed は不合格判定の件数のみを表す。zero_pass は全零専用。
- [performance.py](performance.py) は [Event 全個票](events.csv) から [CSV](performance.csv) と [JSON と試算](performance.json) を再計算する。説明変数は報告書を参照。[計測前後](bench.log)・[確保量](memory.log)・[200 ms 間隔の GPU 状態](telemetry.csv)・[SASS](sass.log) を併読する。
- [Nsight のパッケージ・ハッシュ](nsight.log) と [Systems の確認](trace.log) を収録。trace は任意。通常ユーザーで ncu が ERR_NVGPUCTRPERM を返す場合は欠測を記録する。[access.log](access.log) は順に非特権の照会、管理者の指標一覧からの抜粋、一時 CAP_PERFMON による単一 CTA カウンター要求のエラー。計測値を含まない。記録では進捗表示、行末空白、作業パスを整理した。

## 製品経路の既存回帰

独立実験とは別のディスク領域に 4B commit の git archive を展開した。下記は [CPU 全13件](cpu-tests.log) と [volta_component の抜粋](focused.log) の再現例。後者の policy は 0 normal、1 strict、2 diagnostic。GPU 試験前には他の重い build とジョブが動いていないことも確認する。

```bash
set -euo pipefail
cd "$(mktemp -d "$HOME/tela-4c1-tests.XXXXXX")"
mkdir source tmp
git -C "$repo" archive 2b734b5e8b518a1eb011dbefc74727939133acc2 | tar -x -C source
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
bash source/docs/volta/ref2va/evidence/phase-3b.3-8d/configure.sh build 70 Release ON \
  -DTELA_VOLTA_FMHA_ROOT="$CAT_ROOT" -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
mapfile -t targets < <(ctest --test-dir build -N -L cpu | awk '/^ +Test +#/ {print "test_"$3}')
cmake --build build --parallel 4 --target test_volta_component "${targets[@]}"
ctest --test-dir build --output-on-failure --no-tests=error -L cpu
(
  exec 9<>/tmp/tela-volta-phase2a.lock
  flock -n 9
  read -r free busy < <(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  (( free >= 30000 && busy <= 1 )) || exit 2
  CUDA_VISIBLE_DEVICES=0 ctest --test-dir build -V -R '^volta_component$' --no-tests=error
)
```

基準版で perf_lint --strict は違反0。style_scan --include-tests --strict は終了0だが、全カテゴリを clean として省略し、既存の類似コードも表示したため全面検査としては数えない。これは sweet での手動確認であり、GitHub Actions の実行結果は別途確認する。
