# Phase 4D.3 の検算と再現

[報告](../../phase-4d.3-report.md) ・ [ソース](../../../../../scripts/volta/dense/layout/) ・ [4D.2 の基準](../phase-4d.2/README.md)

直下は独立コピー、[store/](store/) は FP16 変換時の直接格納。同じファイル名でもセッションが異なる。再現には新しい作業ディレクトリを使い、保存済み証跡には上書きしない。

## GPU 不要の検算

リポジトリ直下、Python 3.10 以降の標準ライブラリ。2 行目は Git も必要。

```bash
python3 -B scripts/volta/dense/layout/verify.py
python3 -B scripts/volta/dense/layout/stage.py check
python3 -B scripts/volta/dense/verify.py
```

1. [検算](../../../../../scripts/volta/dense/layout/verify.py) は過去のケース・status、全ビット比較の件数、コピー対象、反復順、区間和、メモリ、Oracle、HMMA、カーネル属性、カウンタと派生表、[LF 正規化 SHA-256](evidence.sha256) を確認する。生の配列は含まないため、GPU の全要素比較自体は再実行が必要。
2. [stage.py](../../../../../scripts/volta/dense/layout/stage.py) は 4D.2 のファイルを作業領域にコピーし、[harness.patch](../../../../../scripts/volta/dense/layout/harness.patch) を適用する。直接格納ではさらに [store.patch](../../../../../scripts/volta/dense/layout/store.patch) を適用。両方とも測定時のソース SHA-256 と照合する。パッチは独立ベンチだけを対象とし、リポジトリや依存には適用しない。
3. 4D.2 自身の検算とマニフェストも変更せずに再確認できる。

## 証跡の読み方

| ファイル | 内容 |
|---|---|
| [samples.csv](samples.csv) ・ [summary.csv](summary.csv) ・ [直接格納の集計](store/summary.csv) | prepare_ms は開始→prepared、pack_ms は prepared→pack 完了、ms は本体、finish_ms は attended→finished、total_ms は開始→finished。直接格納は prepare_ms に含み、別の pack_ms は 0。値の単位は ms。TFLOPS は 4R²HD を本体時間で割った換算 |
| [memory.csv](memory.csv) ・ [直接格納](store/memory.csv) | 独立の 2 反復。plan と入出力を確保後、追加領域の確保前・直後・実行完了・解放後の順に cudaMemGetInfo の total − free を記録。peak_used_B は確保直後と完了時の最大、max_abs_release_delta_B は解放前後の戻りを確保前に対して検算。全てバイト。GPU 全体で常駐クライアントを含む |
| [residency.csv](residency.csv) ・ [直接格納](store/residency.csv) | profile_mem.py の系列ごと・候補ごとの全尺通常 2 回。peak_vram_mb は対象 PID のピーク、peak_gpu_total_mb は GPU 全体のピーク、単位は MiB。20 ms 間隔。residency.log に lock 内での実行前後の値を記録。PID ピークの demand との差を要求量から 1 面当たり最大 2 MiB の確保単位の差まで許容し、追加領域 0 の候補は差 0 を確認 |
| [edges.csv](edges.csv) ・ [focus.csv](focus.csv) ・ [shapes.csv](shapes.csv) ・ [real.csv](real.csv) | current と各候補の比較。out、lse、status、scale、scratch は 32 bit 不一致語数、k_diff、v_diff は変換された論理 FP16 の不一致要素数。packed_mask は K が 1、V が 2。直接格納時は同じ領域を使うため、対応する half のバイト列を scratch の物理照合から外して別に全要素照合。拒否時は未定義の内部出力だけを除く |
| [before.csv](before.csv) ・ [直接格納](store/before.csv) ・ [before.log](before.log) | 別の非計時バイナリで dispatch 直後の内部 FP32 を退避し、V 復元の前でも一致を確認。拒否時の内部出力は 0 語と記録。edges、shapes、real の全行を再実行し、通常試験と全既存列も照合 |
| [oracle.csv](oracle.csv) ・ [直接格納](store/oracle.csv) ・ [observer.log](observer.log) | 既存 component の raw / prepared FP64、Graph。初回の観測位置・読出しの不整合と修正後のテスト側ハッシュを別記。出力全文は environment.json のハッシュで 4D.2 と照合 |
| [occupancy.csv](occupancy.csv) ・ [storage.csv](storage.csv) ・ [ptxas.csv](ptxas.csv) ・ [pilot.csv](pilot.csv) | 占有数 API、H3 内部型のバイト数、ptxas と最終バイナリの照合。初期 C のみの pilot はカーネル実行前のコンパイル比較。constant64 は 64 bit group 積、constant32 は 32 bit、iterator_only は iterator のみ行幅を引数化、runtime はアドレスと iterator の双方で引数を使用 |
| [counters.csv](counters.csv) ・ [counter-summary.csv](counter-summary.csv) ・ [直接格納](store/counter-summary.csv) | Nsight Compute の全起動と、実処理のある起動の指標別中央値。全尺通常は正・逆・正の 3 回、ほかは 1 回。空の起動も個票に残す。短い起動での比率の揺れを含む。DRAM は B、時間は ns、Tensor は elapsed、stall は warp active 基準 |
| [transactions.csv](transactions.csv) ・ [直接格納](store/transactions.csv) | 別の SASS 計測で各 1 回。ld_pct / st_pct は global load / store のセクター当たりデータ量。集計の n は通常の counter 反復数で、この 2 列の計測数は全条件 1。ld_sectors_per_request と st_sectors_per_request は通常測定の L1TEX 値 |
| [environment.json](environment.json) ・ [checks.log](checks.log) ・ [直接格納の環境](store/environment.json) ・ [検査](store/checks.log) | SM70、固定 revision、主要バイナリの SHA-256、500 ms 間隔の計時中 GPU 標本、各 lock 区間の前後、component、Sanitizer。CPU 13 件は両方式に共通の 1 回。ビルド場所や版によってバイナリの SHA は変わる |

summary の body_delta、total_delta は同じ round の候補 − demand の中央値。total_vs_current_ms は現行との差。wins は本体、total_wins は総時間で demand より短かった回数。body_p、total_p は同値を除いた二項分布の両側符号検定。0 差のみなら 1。すべて無補正。試験条件の置換や外れ値除外はしていない。

## sweet での実行

基準 Git commit は `b84422442124edd6375eca9899407040766f27d2`。今回のディスク上の専用領域は `~/tela-phase4d3.CK7ayQKv`。4C.4 の source と既存 Release SM70 ビルドを使用。基準から native 全体と scripts の check_spills.py、perf_lint.py、style_scan.py を git ls-tree -r で列挙し、1,072 blob の SHA-1 を原文または CRLF→LF で照合した。固定 1Cat と CUTLASS の版・clean 検査、ccache、3 並列、専用 TMPDIR、既存 lock と idle 検査は 4D.2 を継承する。競合時には開始しない。入力は [4C.2B](../phase-4c.2b/README.md) の保存済み 36 組の .fp32 / .i32 だけを使用。

```bash
set -euo pipefail
umask 077
repo=$PWD
stage=$repo/scripts/volta/dense/layout/stage.py
export SRC=$HOME/tela-phase4c4/source CORE=$HOME/tela-phase4c4/build/libtela_core.a
export CAT_ROOT=$HOME/tela-phase2c-1cat CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
export CAPTURES=$HOME/tela-phase4c2b.OlL673gl/private SERIES=layout
work=$(mktemp -d "$HOME/tela-phase4d3.XXXXXXXX")
cd "$work"
df -h .
free -h
mkdir cpu
cp "$HOME/tela-phase4c4/build/CTestTestfile.cmake" cpu/
ctest --test-dir cpu -L '^cpu$' --no-tests=error --output-on-failure >cpu.log
for mode in packed store; do
  python3 -B "$stage" "$mode" "$work/$mode"
  (
    cd "$mode"
    export STORE=0
    if [[ $mode == store ]]; then export STORE=1; fi
    cp ../cpu.log .
    bash build.sh >build.log 2>&1
    bash observer.sh >observer-build.log 2>&1
    for job in resources focus edges shapes timing real oracle sanitize memory; do
      bash gpu.sh "$job" >"$job.log" 2>&1
    done
    sha256sum l0 oracle
    ldd l0
  )
done
```

[observer.py](../../../../../scripts/volta/dense/layout/observer.py) は照合済みのテストのコピーだけに観測用の変更を加える。初回失敗した未対応の observer は再実行不要。最終版では full と mixed_full の終了後、semantic の前を観測するために追加コピーの数だけ Graph を先へたどる。直接格納時は prepared 参照の half 読出しだけを並べ替え、指数添字と許容値は固定する。

### プロファイルと数値再検査

各ディレクトリで build.log、依存、実体、権限、ldd、通常の全試験を確認してから、当該 l0 の SHA-256 を BENCH_SHA256 に指定する。既存の許可範囲内でのみ実行。一般権限で lock を保持し、専用 TMPDIR の固定 /usr/local/bin/ncu と検証済み l0 の合成入力だけを sudo -n に渡す。実モデル、集計、シェル、ビルドには使用しない。Profiler と通常計測、重いビルドは重ねない。clock-control none、cache-control all、kernel replay。毎回 734 行の 672 CTA × 3 起動で probe する。

```bash
# packed、store の各作業ディレクトリで実行する
# 照合したダイジェストを BENCH_SHA256 に設定してから実行
export BENCH_SHA256="${BENCH_SHA256:?set verified l0 digest for this directory}"
bash gpu.sh profile >profile.log 2>&1
python3 -B collect.py
python3 -B transactions.py
bash before_restore.sh
python3 -B residency.py
```

[transactions.py](../../../../../scripts/volta/dense/layout/transactions.py) は同じ安全検査と呼出しを再利用する。[before_restore.sh](../../../../../scripts/volta/dense/layout/before_restore.sh) は既存 GPU オブジェクトにホスト側の退避処理をリンクする。通常計測と別の実行ファイルで、昇格しない。

各 public/ の集計ファイルだけを新しい検算用 checkout の証跡直下と store/ に配置する。[residency.py](../../../../../scripts/volta/dense/layout/residency.py) の profile という引数は合成入力の単発実行を指定し、Nsight を使わない。初回の失敗と予備コンパイルの記録は今回の試行固有。再集計時は派生表とマニフェストがまだない状態で `python3 -B scripts/volta/dense/layout/verify.py --write` を 1 回だけ実行する。固定依存の派生コード、生ログ、配列、映像、モデルは登録しない。[ライセンス](../../../../../LICENSE) と [第三者表示](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。
