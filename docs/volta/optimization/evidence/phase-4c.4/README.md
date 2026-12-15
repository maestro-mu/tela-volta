# Phase 4C.4 の再現と検算

[評価報告](../../phase-4c.4-report.md) ・ [4A の台帳](../phase-4a/identity.json) ・ [4C.3 のビルド](../phase-4c.3/README.md) ・ [実装計画](../../implementation-plan.md)

## 公開データの読み方

このディレクトリで `python3 -B verify.py` を実行する。Python 3.10 以上の標準ライブラリで、隣の 4A の台帳・動画と latent のハッシュ、通常反復、step、block、経路、数値とファイルの整合性を検査し、集計を標準出力へ書く。検査に assert を使うため `-O` は使わない。[evidence.sha256](evidence.sha256) は LF 正規化した公開ファイルのハッシュ。検算成功は近似品質の承認を意味しない。仮の品質条件の成否は出力の `provisional_final` に区別して示す。

- [identity.json](identity.json) は実行環境・入力・バイナリを識別する。[boundary.log](boundary.log) は同じ build の [境界テスト](../../../../../native/tests/volta/spark.cpp) を含む `--quick`。
- [normal.json](normal.json) は通常版の実行順。親の wall は秒、stage は ms、容量は MiB。NVML の温度・クロック・電力・使用率は約 0.5 秒ごとの最小、平均、最大。ピーク VRAM は別に約 20 ms 間隔のポーリングで集計した。A/B/C は Dense、全再計算、直前 step の置換を再利用。数字は通常版の試行番号。
- [details.json](details.json) は観測版 5 本。末尾 alt は 703034、ほかは 703033。主 seed は各通常版との MP4 照合と nvprof の識別子を含む。登録履歴は各回の増減とその時点の生存量（B）。観測器の専用 pin は別欄。`inputs` は FP32 のバイト列の SHA-256。step noise は順に連結。旧 Native Request の同名 tensor と照合した。
- [steps.csv](steps.csv) は観測版の全 step の時間と通常 policy の累積 status。[blocks.csv](blocks.csv) は主 seed の 3 × 400 block、単位 ms。step と block は 0 始まり。`native_ms` は製品 Event、`event_ms` は同じ区間のトレース時刻。ほかは GPU 活動の実時間の和。kernel のみで比較するときは `dense_full_ms` から `apply_summary_ms` までを使う。`other_ms` は Linear や MLP など。H2D / D2H は置換 6,773,760 B のみ。D2H は重複可能。`observer_ms` は block 内の追加読出し。step 末の latent 読出しは block 外。API 待ち、転送、kernel を足して wall とはしない。
- [routes.csv](routes.csv) は 5 × 400 block。Q と K の 14 桁の 16 進数は下位 bit から head 0…55 の指数補正フラグ。OR の各 bit が 1 なら Dense の semantic または Spark の selected と別の Summary 適用。0 なら Dense の full（補正 head 混在時は mixed_full）または Spark の融合経路。V は全 head の OR。経路は製品の判定に使う値を読んで分類し、Spark では製品自身も head ごとの処理 CTA 数を検査する。
- `pure_min/max` と `sink_min/max` は全 head・全 query tile の選択個数。純映像 472 tile から 94、後ろの混合・sink 12 tile は必ず含む。sink query は 484 全部。score は tile 平均間の内積を √128 で割って FP32 にした選択直前の値。各 Spark block で 56 head × 11 query × 472 候補を抽出。query は `(j % 32) + 44*i`（j は 0 始まりの Spark 呼出し番号、i は 0～10）。p0～p100 は block 内の分位点、gap は降順 94 位と 95 位の差。CPU の降順安定ソートと実際の上位 94 ID を照合。全 query の score や Dense の全 logit は保存しない。
- [latents.csv](latents.csv) は各 step の scheduler 更新後。対の左を参照 x、右を y とし、相対 L2 は ‖y−x‖/‖x‖、RMS 比は ‖y‖/‖x‖。FP32 の全要素を FP64 で集計。`bit_differences` はビット列の異なる FP32 要素数。audio_raw は内部値、audio_div4 は同じ尺度へ換算した比較用の値。製品の補正は最終出力時だけ。最終 step は実際の返却値と memcmp した。
- [media.json](media.json) と [frames.csv](frames.csv) は [既存の復号・比較処理](../../../ref2va/evidence/phase-3b.3-7/compare.py) と [追加集計](media.py)。SSIM は 7×7、各色・各フレームの有効中心の平均。画素差は RGB 各 0～255。赤の代理領域は R ≥ 90、R−G と R−B がともに 50 超。重心は左上原点 px、IoU は先頭フレーム比。湯気の出る上側 460 行と残りで隣接差を分けた。色領域と帯域は検査の手掛かりで、被写体の自動認定や品質の合否には使わない。PCM ハッシュ・ピーク・finite は復号全体、比較と 25 ms 窓は表示尺の各 188,000 sample に限定。

## sweet での実行

既存の許可済み fixture、Phase 4A の保存ディレクトリ、クリーンな固定依存を使う。新しい非公開ディレクトリに `source`（基準の native と scripts）、`build`（Release・SM70 のみ、Unix Makefiles）、本ディレクトリのスクリプトと observe.cpp を用意する。今回は検証済み 4C.3 の source と build を読取り利用した。リポジトリで `git ls-tree -r 51faaf867929df69c71fdf8926e19e862d89d347 native scripts/profile_mem.py > 4c4-tree.txt` を作り、同じ作業ディレクトリに置く。ソース照合は Git blob SHA-1、実入力とバイナリは SHA-256。4C.3 の Windows 展開分に CRLF があるため、実行用 CLI は専用 bin に置き、実行ファイルからの探索先 `../assets` に 4A の LF 版を指定する。

```bash
set -euo pipefail
umask 077
mkdir bin run profiles tmp public logs
cp build/tela bin/tela
ln -s "$HOME/tela-phase4a/source/native/assets" assets
cp "$HOME/tela-phase4a/baseline.py" prior.py
cp "$HOME/tela-phase4a/identity.json" phase4a.json
export TMPDIR=$PWD/tmp PATH=/usr/local/cuda-12.9/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
python3 - <<'PY'
import identity
from pathlib import Path
print(identity.sources())
for p,h in identity.prior["inputs"].items():
    if not p.endswith(("request.safetensors", "volta_t2va.txt")):
        assert identity.sha(Path(p.removeprefix("source/native/"))) == h
PY
lock=$HOME/tela-phase4a/source/docs/volta/ref2va/evidence/phase-3b.3-5/locked.py
python3 "$lock" python3 -c 'import subprocess,run
c=run.command("A1")
c[c.index("640x1152")]="320x192"
c[c.index("141")]="22"
subprocess.run(["./bin/tela",*c,"run/warmup.mp4"],check=True)'
cmp run/warmup.mp4 "$HOME/tela-phase4a/run/warmup.mp4"
bash series.sh A1 B1 C1
flock -n /tmp/tela-volta-phase2a.lock python3 relink.py
bash series.sh boundary
cp logs/boundary.log public/
bash series.sh A2 C2 A3 C3
python3 normal.py
bash series.sh detail-C detail-B detail-A detail-Aalt detail-Calt
python3 identity.py
python3 timings.py
python3 numerics.py
"$HOME/venvs/comfy-v100/bin/python" media.py
```

[series.sh](series.sh) は [4A と同じ排他処理](../../../ref2va/evidence/phase-3b.3-5/locked.py) を毎回呼ぶ。起動前と解放前に既存クライアント、待ち件数、GPU 利用率を確認する。[run.py](run.py) は [4A の親プロセス](../phase-4a/baseline.py) と profile_mem.py を使い、各 CLI を新規に起動する。通常 CLI は step 別時間を印字しない。

[relink.py](relink.py) は製品の静的リンク順序を維持する。[observe.cpp](observe.cpp) はこの Linux build のシンボル、CUDA 引数の配置と全尺の形状に限った GNU ld ラッパー。既存の検査呼出し時点で同じ stream に非同期の読出しを追加する。step 末の判定は `dit_render_fp32.cpp` の prediction、x の順を前提とし、呼出し数、形状と最後の x を検証する。製品コード、policy、Q/K/V、置換内容は変えない。主 seed のみ [detail.py](detail.py) で nvprof を併用。[timings.py](timings.py) は [4A の trace 読取り](../phase-4a/trace.py) を使用する。融合 kernel の Exact 部分と Summary 部分は分離不能。

[normal.py](normal.py)、[numerics.py](numerics.py)、[media.py](media.py) の公開対象は集計とハッシュだけ。生成媒体、プロフィールの一時配列・生ログや raw trace は Git に含めない。検算用の公開ファイルを更新するときは `evidence.sha256` も更新する。
