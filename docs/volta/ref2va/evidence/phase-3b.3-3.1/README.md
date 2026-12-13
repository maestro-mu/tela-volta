# Phase 3B.3-3.1　Refiner 単体の再現手順

[報告書](../../phase-3b.3-3.1-report.md)の実測起点は `12c579ffcb021507ab6011cbe0459727612b161f`。sweet の専用 disk 領域 `/home/mune/tela-phase3b3-3.1` で実施した。リポジトリの製品ソースと CMake target には手を加えていない。このディレクトリの [SHA256SUMS](SHA256SUMS) は自身を除く保存資料、[sources.sha256](sources.sha256) は再現用コードの SHA256 を記録する。

## 証拠の対応

| 内容 | 主なファイル |
| --- | --- |
| 実機・設定・依存・binary と生成した計測ソースの hash | [environment.log](environment.log)、[build.log](build.log)、[instrument.log](instrument.log)、[semantic-build.log](semantic-build.log) |
| 実ファイル、文章 payload、Vision 行、checkpoint metadata | [identity.json](identity.json)、[前回 manifest](../phase-3b.3-3/fixture-manifest.json) |
| 最初の拒否・累積値・ローカル値・実行終了・最終 hash | [capture.log](capture.log)、[propagation.json](propagation.json) |
| 全 K / 全列の独立 dot、警告 channel、誤差分布、全行 | [linear.json](linear.json)、[linear-rows.csv](linear-rows.csv)、[linear.log](linear.log) |
| 変換・上界・実出力・全 head | [attention.json](attention.json)、[heads.csv](heads.csv)、[attention.log](attention.log)、[行または LSE 違反一覧](failures.csv)（0 件のため header のみ） |
| semantic の追加観測・検査 | [observe.log](observe.log)、[sanitizer.log](sanitizer.log)、[初回失敗抜粋](initial-errors.log)、[object の spill](spills.log)、[binary の spill](binary-spills.log) |
| 置換位置、境界別の差、再丸めの試算 | [replay.log](replay.log)、[propagation.json](propagation.json) |
| 既存 C++ Oracle での再計算と突き合わせ | [crosscheck.log](crosscheck.log)、[verify.log](verify.log) |

### 記録の読み方

- `state <name> L A E W op warn` の L/A/E/W は順に Linear、Attention、Epilogue、warnings の累積値。op/warn は Linear または Attention の一時値。Norm・残差・SwiGLU の行では E を参照する。`bN.v` は V 変換直後、`bN.budget` は予算判定後、`bN.finished` は Attention 出力確定後であり、`bN.attention` で累積済みとなる。strict の `final_sha256` は棄却される NaN 配列の記録である。
- `l0` は condition、`l1..4` は Block 0 の QKV/out/FC1/FC2、`l5..8` は Block 1 の同じ順。`linear.json` の配列 index と対応する。`shape` は [M,N,K]、`scale_minmax` はコードに掛ける重み scale（入口では 1）。`pack_scale=2^-e`。flags は行 status、cell_ratio は行内の最大の要素別誤差とその許容値の比。
- `heads.csv` の行集合は 0 起点、区間は両端を含み、`-` は空。`v_abs_rows` はいずれかの channel が絶対判定を超えた key 行、`qk_rows` と `p_rows` は各予算を超えた query 行。`score_max / p_max / lse_conversion_max` は変換前後の FP64 同士の最大絶対差。`native` は元の FP32 入力に対する実出力、`kernel` は復元した実 half 入力に対する実出力。
- `attention.json` の `raw / prepared` は上記 native / kernel に対応する。座標の `hrc` は [head,row,channel]。`near_max` は |reference| < 0.001 の最大絶対誤差で、対象数 0 なら 0 と記録。`p50_p95_p99` は絶対誤差のパーセンタイル。relative L2 は差の L2 を reference の L2 で割った値。実出力・Oracle の非有限値は比較前に拒否する。
- `propagation.json` の `arms` は各置換結果を reference とした通常実行との差。`reference_sha256` は各位置の FP32 バイト列。`scaling` は入力を凍結した CPU 試算。Linear の extra_bits は既存 scale 適用後の追加指数、V は元 FP32 値に掛ける指数。absolute_before/after は絶対誤差 0.001 超の数で、Linear での status 条件には使わない。

## 再現

既存の固定 fixture とモデルがある sweet で、GPU 利用権限と他ジョブとの排他を確保する。既存の測定ディレクトリには上書きしない。まずこの証拠を含む checkout の root で保存物を検査し、起点のソースだけを空の作業領域へ展開する。次の例は sweet に checkout がある場合。実測時はローカルで作った同じ archive を SSH で転送した。

```bash
set -euo pipefail
base=12c579ffcb021507ab6011cbe0459727612b161f
old=docs/volta/ref2va/evidence/phase-3b.3-3
evidence=$old.1
(cd "$evidence" && sha256sum -c SHA256SUMS)
work=$(mktemp -d "$HOME/tela-refiner.XXXXXXXX")
mkdir "$work"/{source,tmp}
git archive "$base" native scripts/check_spills.py \
  "$old"/{refiner-probe.cpp,fixture-manifest.json,gpu-run.py,full-tensor-comparison.json} \
  | tar xf - -C "$work/source"
cp "$evidence"/*.{py,cpp,h,sh} "$evidence/sources.sha256" "$work/"
cd "$work"
export TMPDIR="$work/tmp" OPENBLAS_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
py=/home/mune/venvs/comfy-v100/bin/python
guard="source/$old/gpu-run.py"
sha256sum -c sources.sha256
python3 identity.py > identity.json
bash base.sh > build.log 2>&1
python3 instrument.py > instrument.log 2>&1
python3 "$guard" "$py" -u run.py strict diagnostic normal > capture.log 2>&1
python3 semantic.py > semantic-build.log 2>&1
python3 source/scripts/check_spills.py build overlay --strict-hot --jobs 4 \
  --cuobjdump /usr/local/cuda-12.9/bin/cuobjdump > spills.log
python3 source/scripts/check_spills.py probe semantic --strict-hot --jobs 2 \
  --cuobjdump /usr/local/cuda-12.9/bin/cuobjdump > binary-spills.log
python3 "$guard" "$py" -u check_semantic.py > observe.log 2>&1
python3 "$guard" "$py" -u run.py first linear attention both > replay.log 2>&1
python3 "$guard" "$py" -u check_semantic.py initcheck memcheck racecheck synccheck > sanitizer.log 2>&1
```

[旧 gpu-run.py](../phase-3b.3-3/gpu-run.py) が `/tmp/tela-volta-phase2a.lock` を取得し、child の終了と後処理まで保持する。[run.py](run.py) で各実行の前にも GPU 稼働情報、ComfyUI の queue 件数、llama の health を照会し、競合なら開始しない。単独で driver を起動しない。確認は非私的な稼働情報に限った。通常の Python モードで検証する（assert を無効にしない）。strict の子プロセスは終了値 1 を予期する。wrapper 成功と strict 合格を混同しない。

[base.sh](base.sh) は固定依存の revision と tracked clean を確認して 4 並列以下で必要な static library をビルドする。[instrument.py](instrument.py) が前回の probe と必要な translation unit のコピーを `overlay/` へ生成し、[capture.h](capture.h) の host 観測点を挿入する。既存の `Trace.values[3]` と `Trace.scales` を用い、再利用される scratch は上書き前に同期して回収する。通常の測定 binary `probe` の GPU kernel 本体には変更がない。1 chunk の両固定 shape 専用で、Graph は使用しない。

[semantic.py](semantic.py) は同じ probe を再リンクした後、別 binary `semantic` のために overlay の prepare と leaf を生成する。full + semantic 診断の組み合わせを検査し、既に読み終えた staged K/V と q_error を診断用 score・確率誤差分子・分母の保存に使う。元の output と LSE の書き手は full のまま。差分検証は [check_semantic.py](check_semantic.py) で各 Block の出力と最終値を元の probe にバイト照合した。初回の capture 後に `run.py` へ import 時の実行防止を加え、sanitizer 起動の対象指定を修正した。保存したコードは再現用の最終版。生成された計測ソース・実行 binary の hash は各 build log に分けて残した。

### CPU Oracle

次も同じ作業領域で実行する。[oracle.py](oracle.py) は NumPy FP64 でコードと重み scale を復号し、同じ関数を置換実験でも使用する。R/H はすべての head、query、key、channel が対象。実装間の絶対差 1e-12 は集計値の突き合わせ専用である。

```bash
"$py" linear.py > linear.log
"$py" attention.py > attention.log
ccache g++-14 -std=c++20 -Wall -Wextra -Werror -O3 \
  -Isource/native/src -Isource/native/tests -Isource/native/include \
  -isystem /usr/local/cuda-12.9/include crosscheck.cpp -o crosscheck
./crosscheck > crosscheck.log
"$py" verify.py > verify.log
```

[crosscheck.cpp](crosscheck.cpp) は既存の `component_test::Reference::compare` で raw と復元済み prepared の両方を全件検査する。FC2（Block 1）では警告行と対照行 0 を `oracle::rotate` で再計算し、[verify.py](verify.py) が独立実装と照合する。線形投影の全件は [linear.py](linear.py)、Attention の head 別条件・予算・誤差分離は [attention.py](attention.py) で判定する。実行終了だけで合格とせず各 JSON の `pass_local`、`passed`、`failures` を読む。

### 検査上の注意

初回の sanitizer 起動は filter の書式誤りで未実行。その修正後の semantic 限定 initcheck は、対象外の pack が書いた最初の 931,840 bytes の half 配列を host に戻す時点から未初期化と報告した。この調査用 child のみ終了し、未完了として抜粋を保存した。全 producer を含む無 filter の initcheck と memcheck で再実行し、両入力とも error 0 を確認した。racecheck と synccheck は診断用に書き込みを足した semantic に限定し、両入力で hazard/error 0。SM70 の object と binary の spill 検査は重複を含む別集計である。全モデルの sanitizer、性能、媒体、通常の全 CTest を今回の検証範囲に含めない。

Git には復元用コード、統計、最小限の数値抽出、ログのみ保存した。checkpoint、tensor、binary、生成媒体は含めない。
