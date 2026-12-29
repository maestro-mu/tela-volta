# Phase 0C の再現と保存記録

[判断と視聴案内](../../phase-0c-i16e-report.md) ／ [実験スクリプト](../../../../../scripts/volta/eros/) ／ [0B のモデルとビルド](../phase-0b-i16e/README.md)

## 手元での検算

リポジトリ直下で Python 3.10 以降の標準ライブラリを使う。`-O` は使わない。

```sh
python -B docs/volta/optimization/evidence/phase-0c-i16e/verify.py
```

`SHA256SUMS` はこのディレクトリの自身以外のテキストを LF に正規化した SHA-256。`verification.json` には sweet 上の数値資料と解析スクリプトの SHA-256、実行環境、各ロックの前後、各 CLI の終了時刻と確認記録の SHA-256 がある。原本と生の計測値は sweet に残す。公開値で確認できるのは同一性記録と集計の整合性まで。原本画素、音、実際の GPU 計算の正しさをこれだけで証明することはできない。

- `inputs.json` は基点、ファイル、モデル、既存対照、条件別の引数。マグの引数は prompt 本文だけを置換した。`i16e_full_inputs.arguments` は末尾の改行も含めて元の UTF-8 と照合する。船は旧 `@` パスそのものを指定。`started.argv_sha` はバイナリから出力パスまで置換前の argv を NUL 区切りにした SHA-256。`build.json` は Release と観測用のライブラリ、オブジェクトと smoke の記録。`old_decode.json` は旧7本の全デコード。
- 各実行の `*_observed.json` と `*_normal.json` は CLI 引数、標準ログ抜粋、wall、出力、デコード、私有ファイルの SHA-256。`data/<名前>/` に元の `cli.log`、`nvml.csv`、開始・終了・確認記録を保存。観測版だけに `stats.txt`、`ops.csv`、`stages.csv`、`post.f32` がある。`resources.json` はプロセス起動直前から終了を確認するまでの単調時計と、観測版の区間ごとの標本。`rss_kib` は VmHWM で、各時点までの最大値。
- 条件ごとの `latent.csv` に 8 step × 映像・音声 × A・I16E の W8 基準値。`i16e_short.norms` の倍精度の二乗和・内積・最大絶対差と区画内の位置を保持。`warnings.csv` は発生ゼロも含む step、block、演算、chunk ごとのマスク。`added_W8` 等は位置ごとのビット差。`metrics.json` に全 Request、各 step の累積値、演算別件数と最終判定。`verify.py` は既存の [4F.1c](../phase-4f.1c) とも照合する。
- `detector.json` は合成画像の検査。`regions.json` は旧素材で決めた区画と測定結果。各マグの下の同名ファイルは I16E。`stripes.csv` の `x0,x1` と `periods` は両端を含む。`y1_exclusive` は含まない。`strokes.csv` の座標は両端を含む。`peaks.json` の頻度は符号を合算したフレームの和集合。`media.json` の `silent,low` は先頭からの100 ms 窓番号。`review.json` に比較元、順序、切り抜きの [フレーム,x,y,幅,高さ]、全成果物のサイズと SHA-256 がある。

## sweet に保存した実ファイルの照合

```sh
cd /home/mune/tela-phase0c-i16e.9oYLgEdO
bash reproduce.sh audit
```

この操作で生成は走らない。モデルを含むため数十 GB を読む。`i16e_full_audit.py` は確定済みの記録と元 SHA、argv、post、演算ログ、NVML 区間、旧対照、比較用ファイルを再照合する。`i16e_full.py validate` は初回の記録確定用。確定済みデータの検証には `audit` を使う。

## 生成条件の再現方法

[reproduce.sh](reproduce.sh) は sweet 専用の手順。今回の上限5本は実施済み。再測定する場合にだけ、別の空の作業場所を `umask 077` で用意する。`$HOME` 以下の固定パスはスクリプト冒頭と `i16e_full_inputs.py` に記載。古いモデル、変換済み I16E、4F.1c、旧0Bマグ、0B Release ビルド、fixture、既存 Python 環境が必要。取得、変換、既存ファイルの削除、サービスの操作は含まない。

1. Windows 側で `git -c core.autocrlf=true archive --format=tar.gz -o source.tgz 7012c2d35ff22e6970fe23322f8fa42b7dcdcdf2` を実行。今回のアーカイブは `2a26b5a94d646460fa87c21e319d3c974f77cbd638b53aeb60074717114b478a`。sweet 側の作業場所にこのアーカイブと `reproduce.sh` を置き、`analysis/` には当ディレクトリの `verification.json` が列挙する9本の Python ファイルを Git の LF のまま置く。旧 native と 0B ビルド元の差は CRLF を除外して検査する。
2. 新しい作業場所で `bash reproduce.sh render`。GPU の空き、常駐2サービス、空き RAM とディスクを先に確認する。`locked.py` で各 GPU 実行の前後に ComfyUI の待ち数、llama の health、使用率、常駐プロセスを検査し、同じ `/tmp/tela-volta-phase2a.lock` を使う。各 CLI は出力先とデータディレクトリの重複を拒否する。先行記録がない場合や検証に失敗した場合は後続を止める。
3. `i16e_full_observe.py` は 4F.1c の `observe.h` と `relink.py` を使い、現在のビルドターゲット別コンパイルフラグと mux 直前の挿入位置だけを合わせる。実験用コピー6単位を再リンク。小さな GPU バッファで8回の順序、160 B、演算とステージを事前確認した。`CAPTURE` は観測版のみ、`DETAIL` と `CALIBRATION` は全実行で未設定。通常版は 0B のバイナリのまま。
4. 実測は `joba.sh` に同じ環境と実行ループを置き、`nohup bash joba.sh 0 1 2 3 4` で順次実行した。旧作の CPU 走査はマグ Dense 観測中、完了分の CPU 解析も後続の観測中に一部行った。再現手順では CPU 解析を計測区間外にまとめた。通常版2本は同じ方法で連続計測。絶対パス、時刻、ツールチェーンに依存するファイルのハッシュや所要時間の完全一致は前提にしない。

## 検算結果と通常版の補足

Windows の Python 3.15 で上記の `verify.py` を実行し、最終行は `OK: 5 captures, 96 latent comparisons, 22,833 operation keys, 10 original screens.`。sweet で実ファイルを照合した後、`bash reproduce.sh audit` を再実行して保存済み記録との一致も確認した。[原本・比較用ファイルの一覧](REVIEW.md)と sweet の `review/README.md` は同一。`verification.json` の `profiles` に、事前の窓枠3区画の外も含めた最大候補を高さ96行ずつ再集計して収めた。

通常版はステージ境界を注入していない。報告書の時刻別 VRAM の補足値は sweet の作業ディレクトリで以下の読み取りだけを行った。0〜5秒、60〜300秒、終了25秒前〜5秒前の区間で NVML のプロセス値を確認する。

```sh
source <(sed -n '/^set -euo pipefail$/,/^export REVIEW=/p' reproduce.sh)
"$py" -B - <<'PY'
from i16e_full_tables import *
for item in PLAN[-2:]:
    d = DATA/tag(item)
    w = read(d/"wall.json")
    a = np.loadtxt(d/"nvml.csv", delimiter=",")
    t = (a[:,0]-w["begin_ns"])*1e-9
    z = a[:,2]
    print(tag(item), "first peak", t[z.argmax()], "last peak", t[z==z.max()][-1])
    for l,r in ((0,5),(60,300),(w["wall_s"]-25,w["wall_s"]-5)):
        b = z[(t>=l)&(t<r)]
        print(round(l,3),round(r,3),len(b),min(b),max(b))
PY
```

W8 の最大は開始20.003秒後から323.983秒後、I16E は4.930〜5.300秒後に観測した。60〜300秒は W8 が11,437標本すべて27,514 MiB、I16E が11,418標本すべて19,750 MiB。終了25〜5秒前はどちらも951標本、6,098 MiB。各時刻は最初と最後に最大を観測した標本を示す。
