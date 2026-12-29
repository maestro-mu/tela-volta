# Phase 0B I16E　検証記録と再現手順

[日本語報告](../../phase-0b-i16e-report.md) ／ [検算スクリプト](verify.py) ／ [実行コマンド](reproduce.sh)

## 生成せずに検算する

リポジトリ直下で Python 3.10 以上を使う。標準ライブラリのみで、GPU と非公開資産は不要。assert を有効にする。

```sh
python3 -B docs/volta/optimization/evidence/phase-0b-i16e/verify.py
```

Windows では `py -B docs/volta/optimization/evidence/phase-0b-i16e/verify.py`。実測値の検算と、モデル・動画そのものを再読込みする検査は範囲が異なる。`SHA256SUMS` はこのディレクトリ内の CSV、JSON、Python、シェル計20件の LF 正規化 SHA-256。基点の旧資料、実装と集計スクリプトのハッシュも突き合わせる。CSV は丸め前の値で比較する。主な検算内容を以下に示す。

| ファイル | 対象 |
|---|---|
| before.json、after.json、preflight_before.json、preflight_after.json | 4F.1c の ledger・split、校正10,416行、入力、原本、旧モデル・軌道の同一性、変換前後の一致 |
| model.json | 変換レシピ・版・再開順・時間・6成分の SHA、200射影の全要素数と容量、先行8射影、共有係数、製品 loader の出力 |
| pilots.json、block.json | 復号全2,032通り、旧数値192件、旧 strict 出力24件、実装と再量子化の誤差、実入力の block 0 |
| tests.json、analysis.json | 依存・ソース・バイナリ、CTest、sanitizer、spill、Ring とメモリ、集計修正前後の版 |
| bench.csv | 4実形状 × 5行数 × 3方式。CUDA event の区間別中央値（ms）、payload、整列後の重み、scratch、I/O、arena の実測差（B） |
| render.json、run.json | 実際の全引数、観測版のソース・オブジェクト、出力 SHA、経過時間、資源使用、4方式の Request と status |
| latent.csv、hidden.csv、segments.csv | 48、1,200、3,600行。各ノルムと内積の恒等式、区間和、ピーク位置、旧0Bの基準、逆転 step と判定 |
| column2320.csv、warnings.csv | 136行の列・全列比較、0A との照合、2,011地点のビット差と件数 |
| media.json | 4方式の映像・音声・復号後ハッシュ、比較ファイル、左右レベル、無音、フレーム差 |

`sum_sq` は比較方式、`ref_sq` は参照、`diff_sq` は差の二乗和。`peak` は平坦化した位置で、hidden と区間別は元の block 内を行優先で数える。`fraction` は同一観測単位の全体に対する誤差二乗和の割合。列の表の `col_peak_row` と `all_peak_row` は元の行番号。`added_X` と `removed_X` は I16E で X より増えたビットと消えたビットを十進表記したもの。再生品質の判断には元の媒体を使う。

sweet で実ファイルの SHA-256 を再確認したコマンドは次のとおり。`hidden.f32` は FIFO のため、ディレクトリ内を無差別に読み込まない。

```sh
cd /home/mune/tela-phase0b-i16e.gm4RnLjo/read
sha256sum work/eros-v1-orthfix-i16e-r32.safetensors work/short_boat_i16e/short.mp4 work/comparison/*
```

## 実測版を準備する

`maestro-mu/tela-volta` の `feature/w4-nvfp4-quality`、基点 `d762aa845ea3a4d51de441ca3e8a4ccaff961793` から専用 worktree と `feature/w4-i16e-phase0b` を作成した。変更は次のとおり。

| 場所 | 変更 |
|---|---|
| native/src/models/h3/ | checkpoint.h、checkpoint.cpp に形式と検査、dit_store.cpp に配置、dense.cpp と pipeline.cpp に整合性検査・形式の扱い |
| native/src/kernels/linear/compat/ | w4.h、w4.cu に領域計算・局所値の復号・指数と全体係数の復元 |
| native/tests/volta/ | contract.cpp と w4a16.cpp に破損入力、数値、Graph、回復試験 |
| scripts/volta/eros/ | i16e_inputs.py、i16e_convert.py、i16e_probe.py、i16e_linear.py、i16e_ring.cpp、i16e_observe.py、i16e_short.py、i16e_compare.py、i16e_media.py、i16e_evidence.py |
| docs/volta/optimization/ | 報告書と本ディレクトリの検証資料 |

**新実装には基点のアーカイブ、native 9ファイルの差分、追加の実験コード10ファイルが必要。** 実測時の `base.tgz` と `i16e-changes.diff` は sweet の `/home/mune/tela-phase0b-i16e.gm4RnLjo/` に残した。アーカイブの SHA-256 は `8a3b49b6a6c61fad6d79d8b56a21ebf592adcbb57db35580b7f103455b8dc1fd`、差分は `1830565e60f394868207980f048b2185c2630904b715900eba6c0d3e5ada1f20`。ローカルの差分を再作成して一致を確認し、sweet の実測ソースでも逆適用の検査を通した。差分の表記が Git の版や設定で変わる場合は、展開後の各ファイルを tests.json の sources と照合する。

次は LF の作業ツリー直下から、bash で実測版の材料を作る例。アーカイブのバイト列は圧縮実装にも依存する。現行の実験コードには後述の集計修正2件を含む。

```bash
set -euo pipefail
umask 077
base=d762aa845ea3a4d51de441ca3e8a4ccaff961793
ev=docs/volta/optimization/evidence/phase-0b-i16e
python3 -B "$ev/verify.py"
pkg=$(mktemp -d)
git -c core.autocrlf=false archive --format=tar.gz -o "$pkg/base.tgz" "$base"
git -c core.autocrlf=false diff --binary --output="$pkg/i16e-changes.diff" "$base" -- native
tar czf "$pkg/scripts.tgz" scripts/volta/eros/i16e_*.py scripts/volta/eros/i16e_ring.cpp
sha256sum "$pkg/base.tgz" "$pkg/i16e-changes.diff"
bash -n "$ev/reproduce.sh"
```

## 非公開の全工程を再現する場合

この節は新規変換・生成を含む。**完了済みの実験では再実行しない。** 既存結果の点検は冒頭の検算で行う。記録した各工程を [reproduce.sh](reproduce.sh) に順番にまとめ、構文検査を実施した。統合後のスクリプトを通した2本目の生成は行っていない。

- sweet、Tesla V100 PCIe 32 GB、driver 580.196.07、CUDA 12.9.86、GCC 14.3.0、CMake Makefiles、ccache、ffmpeg。`~/venvs/comfy-v100/bin/python`（PyTorch 2.10.0+cu126、NumPy 2.5.4）。システム Python と venv は実測時のものを用いる。`-O` や `PYTHONOPTIMIZE` を使わない。
- `~/tela-phase2c-1cat` は `d02a050666497ba88c9c048f656f46ae544fc170`、`~/tela-phase2c-cutlass` は `da5e086dab31d63815acafdac9a9c5893b1c69e2`。ともに変更なしを確認。
- W8 は `~/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`。同じ models の TE・VAE、`~/tela-phase3b3-3/fixture`、`~/tela-phase4f1c/source/native/assets`、同 native の `tests/fixtures/volta_t2va.txt` を参照。
- `~/tela-phase4f1c/private` の A、cal_t、cal_r、船・マグの保存入力、short_boat_w8、short_boat_w4 と、`~/tela-phase0b.Xp4EBwjs/work` の B、short_boat_new を読み取り専用で使用。read/private と read/prior はそこへのリンク。旧ビルドは流用しない。
- ディスク、RAM、swap、GPU、既存ジョブを事前確認。開始時の RAM 使用可能量は 127,955,968,000 B、swap 使用 0。新しいディスク上の空ディレクトリに umask 077 を適用。モデル確保前には 12,057,087,128 + 536,870,912 + 1,073,741,824 = 13,667,699,864 B 以上が必要。別にビルドと展開の領域が必要になる。確定前と生成前にも 1,610,612,736 B の空きを検査した。今回の実験後の空きでは同じディスク上にもう1本は作れない。
- GPU 処理は `docs/volta/ref2va/evidence/phase-3b.3-5/locked.py` 経由で `/tmp/tela-volta-phase2a.lock` を取り、前後で既存サービスと待ち行列、GPU の空きを確認。ビルドは1工程ずつ、並列度4で実施した。

```bash
ssh sweet 'df -B1 "$HOME"; free -b; nvidia-smi; ps -eo comm,pcpu,rss --sort=-rss | head'
new=$(ssh sweet 'umask 077; mktemp -d "$HOME/tela-phase0b-i16e.XXXXXXXX"')
scp -q "$pkg/base.tgz" "$pkg/scripts.tgz" "$pkg/i16e-changes.diff" "$ev/reproduce.sh" sweet:"$new/"
ssh sweet "cd '$new' && bash reproduce.sh"
```

## 実行順と出力

1. `phase-0a`、`phase-0a-nvfp4`、`phase-0a-i16e-i32`、`phase-0b` の verify.py と3系統の既存 Python 試験（7、8、7件）を通し、`i16e_inputs.py before` で資産を固定する。基点の Release ビルドで 4F.1b の probe.cpp をリンクして baseprobe.so を残す。
2. read/ から共通ロック下で `i16e_convert.py 2` と `i16e_convert.py 8` を別々に起動する。最初の終了後に progress.json と完了済み全成分を再検査する。`git -C repo apply --check ../i16e-changes.diff`、`git -C repo apply ../i16e-changes.diff` の順で実測差分を反映し、tela-cli、test_volta_contract、test_volta_w4a16 を再ビルドする。
3. `i16e_probe.py` は旧 4F.1b の計時区間を維持して、実験用 probe だけに I16E の識別値16と diagnostic を追加する。基点・変更後の旧形式比較には同じ strict probe.cpp を別々にリンクする。`i16e_linear.py pilots` が完全列挙、先行8射影、独立参照、旧形式を検査する。
4. `i16e_convert.py 200` で残る192射影を処理し、`i16e_inputs.py after` でハッシュを再確認する。`i16e_convert.py 200 --finish "$job/read/inspect"` は完了済み200件と対象外348テンソルを読み直し、schema と製品 loader の検証後に確定する。中断時は同じ変換設定で未確定の接頭部分を検査して続行できる。確定済みのファイルがある場合は拒否する。
5. `i16e_observe.py` は現在のソースから linear、dense、dit_render_fp32、dit_fp32、volta、codecs_fp32 の観測用コピー6個を生成してビルドし、同じ版のライブラリとリンクする。通常版のバイナリが不変であることを検査する。`compare_sass.py` で計測用 probe と最終試験の SM70 命令を照合する。
6. CPU と Volta の CTest、`check_spills.py --strict-hot`、`style_scan.py . --include-tests --strict`、`perf_lint.py --strict`、旧 hidden の検算、loader、Ring、profile_mem、focused sanitizer、`i16e_linear.py bench` を実施する。`i16e_evidence.py` が結果を検査して生成前の tests.json を書く。性能は詳細観測と独立に測る。
7. `i16e_short.py` は `inputs.args("boat", 4, False, True)` の checkpoint と prompt を明示し、出力ディレクトリを新規作成する。`render.started` を先に残し、終了・Request 21項目・400ブロックの受信を確認して `render.completed` を残す。実 CLI の引数列は [render.json](render.json) の command。観測版は FIFO の読取り側を必要とするため、コマンド配列単独で起動しない。
8. `i16e_compare.py compare`、`i16e_media.py`、`i16e_compare.py column`、`i16e_compare.py block` を実行する。列の比較に使う入力とゲートは保存8行分。block は 4F.1b の `eros.block(585, True)` に格納値からの独立計算をつなぎ、実測 step 0 の入力を使用する。これらの集計には追加の生成を要しない。

通常出力は job の out/、実入力・モデル・MP4・比較ファイル・再開台帳は read/work/、ビルドと検査ログは logs/。`read/work/short_boat_i16e/hidden.f32` はリトルエンディアン FP32 の [8,50,585,5376] を順に通した FIFO。C++ 側で1ブロック分の 12,579,840 B を再利用し、Python は現ブロックと W8 の2枚を保持、FP64 に変換する区間は最大420行 × 5,376列。詳細観測の入力コピーは最大 585 × 14,336 要素。保存した samples.f32 は 412,876,800 B。stream.json にストリーム全体の SHA と比較結果を残す。Git 側には数値の集計と識別情報のみを置く。

## 失敗、修正、再検証

- 初回の CPU 契約試験で `declared W4 family` が失敗した。基点ビルド後に転送したソースの時刻がオブジェクトより古く、変更が一部再コンパイルされなかった。差分を更新時刻付きで展開し直し、対象と通常 CLI を再リンクした。CPU 16件と V100 13件が合格した。再現用スクリプトは git apply で更新時刻を反映する。
- Python の計測用共有ライブラリが `cudaStreamGetDevice` を解決できなかった。PyTorch の cu126 が先に読み込まれていた。該当する計測プロセスでのみ CUDA 12.9 の libcudart を LD_PRELOAD し、全列挙、先行8射影、60条件の測定を通した。venv、常駐サービスの設定は変更していない。
- style_scan の comment_prose 1件に対応し、w4.cu の復元処理直前のコメントを削除した。先行測定の記録は tests.json の pilot、最終版は binaries。計測 probe と最終試験で W4 7個、A16 13個のカーネルの命令 SHA がすべて一致した。再リンク後の style、perf_lint、CTest、sanitizer は合格した。
- 生成前に、FIFO の書き手が起動しなかった場合の待ち続けを防ぐため、起動中は親が書込み端を保持し、終了処理で閉じるよう修正した。Request と受信件数の照合を完了記録より前に移動した。実測では開始と完了が各1回。短尺の再生成はしていない。
- 最初の生成後集計で `KeyError: audio_scale`。旧 W8 と A はこの欄を保存していない。両者は 4F.1c の統計全体と照合し、B と I16E では記録された 4 を検査するようにした。旧0Bの48行と4方式の21入力を再照合した。全て同じ shift 12/3 の座標で扱った。
- 後続の検算で、先行8射影の CUDA 出力ノルムだけを FP32 で集計したため実装差の cosine が最大 1.00001425 になっていた。`i16e_linear.py` で CUDA 出力を FP64 に変換してから集計し、範囲検査を追加した。完成モデルを読み取り専用で開き、同一 probe、同一入力で Linear の先行試験を再実行した。cosine は 0.9999999748～0.9999999911。元の JSON と比較して8個の implementation.cosine 以外は全て一致した。本ディレクトリの pilots.json は再検証版。sweet の `out/pilots.json` は元の記録、`pilotcheck/pilots.json` は再検証版。

生成後の上記2件の before/after SHA は [analysis.json](analysis.json) に記載。tests.json の sources は生成前の時点を保持した。生成前版の i16e_compare.py では、compare() 内の方式別の audio_scale 照合部分が `        assert doc["metrics"]["audio_scale"] == 4` の1行だった。i16e_linear.py では `implementation = q.metrics(gpu, ref)` としており、続く cosine 範囲検査がなかった。この2点を戻したときに元の SHA に一致することも検算した。実測済みの sweet で再検証に使ったコマンドは以下のとおり（実行時は reproduce.sh の環境変数を設定し read/ に移動、修正版を pilotcheck/ に置いた）。

```bash
python3 -B "$lock" env LD_PRELOAD=/usr/local/cuda-12.9/lib64/libcudart.so.12 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$job/pilotcheck:$PYTHONPATH" "$py" -B -c 'import i16e_linear as p; p.OUT=p.Path("../pilotcheck"); assert p.Path(p.__file__).resolve().parent == p.OUT.resolve(); p.TEMP=p.FINAL; p.pilots()'
```

短尺全体の Graph・Ring 併用、追加 seed、マグの新規生成、長尺、Phase 0C は未実施。映像は指定フレームと同位置 crop、I16E 全22枚の順次確認までで、実時間再生のちらつきは未確認。音声は同一ゲインで試聴済み。依頼者本人の視聴評価は未取得。
