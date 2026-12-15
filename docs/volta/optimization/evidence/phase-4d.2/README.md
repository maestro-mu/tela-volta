# Phase 4D.2 の検算と再現

[報告](../../phase-4d.2-report.md) ・ [独立 L0](../../../../../scripts/volta/dense/) ・ [4D.1 の入力生成](../../../../../scripts/volta/cta/l0.cpp) ・ [4C.2B の取得条件](../phase-4c.2b/README.md)

## 保存した値を検算する

リポジトリ直下で `python3 -B scripts/volta/dense/verify.py` を実行する。Python 3.10 以上、標準ライブラリのみ。主試験はこのディレクトリ、追加の組合せ試験は [pairs/](pairs/) にある。別のセッションの中央値は混ぜない。

| 保存ファイル | 読み方 |
|---|---|
| [samples.csv](samples.csv) ・ [summary.csv](summary.csv) | 2 周の warm-up を除いた Event 時間。ms は prepared→attended、total_ms は attend 呼出し直前の Event→finished。scratch_B は plan が要求するバイト数。paired_ms は同じ round の候補 − current の中央値、wins は負の回数。total も同じ定義 |
| [environment.json](environment.json) ・ [checks.log](checks.log) | ビルド、依存、バイナリと component 出力の SHA-256。使用量は通常計測中約 500 ms ごとの GPU 全体の標本。lock 区間の前後、検査の要約。パスなどにより再ビルドのハッシュは変わり得る |
| [occupancy.csv](occupancy.csv) ・ [storage.csv](storage.csv) | カーネル属性、128 threads での Occupancy API、V100 の SM 上限。storage は `sizeof` のバイト数。qk は MM0 workspace、p と v は同時使用。warp/global は 1 fragment。params は起動引数構造体 |
| [ptxas.csv](ptxas.csv) ・ [live.csv](live.csv) | stack と spill はバイト、linked=0 はビルドだけで棄却。PC はカーネルごとの 16 進オフセット。ptx は静的命令数。live と peak は [live.py](../../../../../scripts/volta/dense/live.py) による分岐合流を含む GPR 生存数の推定。出力ループの補助関数、述語、命令スケジューラまでの厳密な割当解析は含めない |
| [counters.csv](counters.csv) ・ [counter-summary.csv](counter-summary.csv) | rep=1 は通常と 15 head 混在、2 と 3 は通常の逆順・正順。1 試行の 3 起動を全て保存。集計は HMMA を実行した起動だけの指標別中央値。config_B は実際の shared 構成。bank は load、store、atomic の conflict 件数。各 metric の原名は [collect.py](../../../../../scripts/volta/dense/collect.py) |
| [edges.csv](edges.csv) ・ [shapes.csv](shapes.csv) ・ [real.csv](real.csv) | policy 別の 32 bit 不一致語数。status は admission と warnings、scale は Trace、scratch はゼロ初期化した作業領域。拒否時は未定義の内部出力、K64 fast が演算するときは数値差を許す内部出力を除く。reuse 時は Q 用領域が内部出力と同じ。semantic_diff は K64 混在時の補正 head の出力または LSE の不一致検査。それ以外で全語比較する箇所は out_diff と lse_diff を参照 |
| [oracle.csv](oracle.csv) | 既存 component suite の raw / prepared / graph。各 variant 49 行。入力名が重なる policy 試験は既存の実行順 |
| [quality.csv](quality.csv) ・ [quality-summary.csv](quality-summary.csv) ・ [audit.csv](audit.csv) | 主試験のみ。Normal の 448 群 × 6 比較。operand は復元した half の FP64 参照、raw は FP32 入力の FP64 参照、conversion は raw→operand、delta は current→K64。class は [A～E](../../pv-numerical-contract.md)、定義できない比は nan。fp32_floor は RN32 だけで生じる最小相対 L2。conversion と delta は誤差の切り分けに使うため pass、failed は空欄。特に FP64 同士の conversion に FP32 全零の要件を適用しない。audit は抽出行の CPU 倍精度計算に対する出力と LSE の最大誤差を各値ごとに max(1, abs CPU) で除したもの |
| [semantic.csv](semantic.csv) ・ [projection.csv](projection.csv) | 4C.4 の実出現数と秒数。Aalt / Calt は時間の個票がないので空欄。projection は実測した通常合成の中央値差からの短縮秒数。正が短縮、負が増加。unweighted は全 Dense block、fast_weighted は補正 head 分を除外、total_weighted は前後処理込みの差を同じ比で換算 |

`verify.py` は各セッションの試行・順番、4D.1 のケースと status、数値許容、資源と命令、全尺 HMMA、起動、検査件数、集計式と [LF 正規化ハッシュ](evidence.sha256) を確認する。大配列からの再計算には実機と保存済み入力が要る。改変検出と GPU 数値試験は区別する。

## sweet で再実行する

基準 `ee45b096543a5d348638a56b7b8a3219aa0b36d2` と同じ native、Release SM70 専用ビルド、固定依存 2 件、CUDA 12.9.86、GCC 14.3、ccache、Python 3 を使う。今回は `~/tela-phase4d2.6H47J9uR` のディスク領域で実行。手元にある 4C.4 用の source を利用し、native と check_spills.py、style_scan.py、perf_lint.py の計 1,072 ファイルを CRLF→LF 正規化後に基準 Git blob と照合した。CPU テストと libtela_core.a は同じ native の既存ビルド。CPU suite は再ビルドしていない。

`repo` は本変更の LF checkout とする。保存値は 4C.2B の 36 組の `{step}-{block}-{head}.fp32` と `.i32` だけを使う。ファイルの有無、長さ、全行の指数一致を検査する。GPU 実行は専用領域で既存 lock と idle 検査に従い、ほかのジョブと競合したら開始しない。

```bash
set -euo pipefail
umask 077
export SRC=$HOME/tela-phase4c4/source CORE=$HOME/tela-phase4c4/build/libtela_core.a
export CAT_ROOT=$HOME/tela-phase2c-1cat CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
export CAPTURES=$HOME/tela-phase4c2b.OlL673gl/private
work=$(mktemp -d "$HOME/tela-phase4d2.XXXXXXXX")
cd "$work"
df -h .
free -h
cp "$repo"/scripts/volta/dense/*.{sh,py,cpp,cu,h} .
cp "$repo"/scripts/volta/cta/{l0.cpp,compare.cu} .
mkdir pairs cpu
cp *.{sh,py,cpp,cu,h} pairs/
cp "$HOME/tela-phase4c4/build/CTestTestfile.cmake" cpu/
ctest --test-dir cpu -L '^cpu$' --no-tests=error --output-on-failure >cpu.log
run_series() {
  bash build.sh >build.log 2>&1
  python3 -B live.py
  for stage in resources focus edges shapes timing real oracle sanitize; do
    bash gpu.sh "$stage" >"$stage.log" 2>&1
  done
  sha256sum l0
  ldd l0
}
run_series
bash quality.sh >quality-build.log 2>&1
bash gpu.sh quality >quality.log 2>&1
```

[generate.py](../../../../../scripts/volta/dense/generate.py) は固定依存を読取り、notice を保った別名のクラスを作業領域だけに出力する。4D.1 の fixture と試験列も固定 blob から取り込む。既存 leaf にホスト側の属性照会と semantic の呼出し口を追加し、リンク時に dispatch を選択する。最大 3 並列。`late.o` は比較用のビルドだけで、l0 にはリンクしない。`quality` は別バイナリ。追加試験では元のオブジェクトの一部を同一作業領域から再利用する。独立の再ビルド時は ORIGINAL を指定しない。

```bash
cd "$work/pairs"
SERIES=pairs ORIGINAL="$work" run_series
```

## Profiler と抽出

各セッションのディレクトリで一般権限でビルドログ・依存・`ldd`・ハッシュ・通常試験の成功を確認する。確認した当該 l0 の SHA-256 を BENCH_SHA256 に設定する。今回のハッシュはそれぞれ [主試験](environment.json) と [組合せ](pairs/environment.json) の build.sha256.l0 に記録。既存 4C.2D / 4D.1 と同じく [profile.sh](../../../../../scripts/volta/dense/profile.sh) の固定 ncu と合成入力専用の引数だけに sudo を限定し、ncu 本体と実行ファイルを照合する。シェル、実モデル、集計、ビルドは昇格しない。clock-control none、cache-control all、kernel replay。734 行で 672 CTA × 3 本の probe 後に全尺を計測する。

```bash
export BENCH_SHA256
bash gpu.sh profile >profile.log 2>&1
python3 -B collect.py
```

作業領域ごとの public/ で生成した CSV、environment.json、checks.log のみを別の検算用 checkout の空の証跡ディレクトリとその pairs/ に分けて置き、`python3 -B scripts/volta/dense/verify.py --write` を一度実行する。再検算はオプションなし。既存の証跡を上書きしない。ソース派生物、バイナリ、raw ログ、モデル、入出力配列は登録しない。[ライセンス](../../../../../LICENSE) と [第三者表示](../../../../../THIRD_PARTY_NOTICES.txt) を維持する。
