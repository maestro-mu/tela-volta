# Phase 4F.1C　Eros-Max 全50 block の W4 化と試験動画

2026年12月16日 JST。対象は `maestro-mu/tela-volta` の `feature/volta-optimization`、基点は承認済み [4F.1B](phase-4f.1b-report.md) の `f39b485e21f3b87d5bd78c9c5598e6245e9b3e30`。[再現手順と個票](evidence/phase-4f.1c/README.md) ・ [実装計画](implementation-plan.md) ・ [試験動画一覧](evidence/phase-4f.1c/movies.csv)

## 判断

**性能と VRAM の暫定3目標を両方式で満たした。品質の暫定基準は未達。技術レビューと依頼者の視聴判定を待つ。** W4 は明示指定のままにした。主条件の赤いマグは形状を認識できる一方、内側の色、背景の椅子、湯気、音量に差がある。同一 seed でも映像・音声が変わる。T2VA では船の回転や船内の部品も変わった。出力の再現性を優先する場合は元の W8 を使う。

| 主条件の方式 | W8 平均秒 | W4 平均秒 | 増加率 | W8 → W4 プロセスピーク MiB | 削減 GiB |
|---|---:|---:|---:|---:|---:|
| Dense | 435.805 | 447.029 | 2.58% | 27,494 → 24,184 | 3.232 |
| Spark＋Cache | 343.529 | 354.141 | 3.09% | 27,514 → 24,184 | 3.252 |

[通常 CLI 全12回の集計](evidence/phase-4f.1c/performance.json)。各方式内で W8、W4 の順に交互に3回。最初の視聴用原本を含む。DiT 常駐重みの差は両方 **8.5625 GiB**。W4 の全工程ピークは Text Encoder に移った。追加負荷試験は別枠である。

## 視聴方法

sweet の `/home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/` を起点にする。重み、入力素材、動画、静止画、生テンソルは sweet のみに保管した。全尺34ファイルには再計測分を含み、ハッシュで区別すると原本12本と左右版6本。短尺4本を加えた計38ファイルを台帳に記録した。

| 入力 | 起点からの場所 | 動画・復号検査と切出しのハッシュ |
|---|---|---|
| Ref2VA 赤いマグ 703033 | 直下、通常版 | [Dense](evidence/phase-4f.1c/mug_dense-media.json) ・ [Spark＋Cache](evidence/phase-4f.1c/mug_spark_cache-media.json) |
| 同じマグ 703034 | `alt/observed/` | [Dense](evidence/phase-4f.1c/alt_dense-media.json) ・ [Spark＋Cache](evidence/phase-4f.1c/alt_spark_cache-media.json) |
| T2VA 青い玩具の船 702026 | `boat/observed/` | [Dense](evidence/phase-4f.1c/boat_dense-media.json) ・ [Spark＋Cache](evidence/phase-4f.1c/boat_spark_cache-media.json) |

- `01_dense_w8.mp4` と `02_dense_w4.mp4`、または `03_spark_cache_w8.mp4` と `04_spark_cache_w4.mp4` を比較する。聴き比べには各原本を使う。別 seed と船では観測版の出力を原本とした。主条件は通常版と観測版の全4本の SHA-256 が各々一致した。
- `compare_dense.mp4` と `compare_spark_cache.mp4` は左 W8、右 W4。映像を並べて画面外の上48 pxにラベルを付けた。音声は左の W8 のみをストリームコピーし、PCM の一致も検査した。再エンコードした比較版は位置・時間の確認用。等倍比較は `dense_frames/`、`spark_cache_frames/` の PNG を使う。0、35、70、105、140 番の全体、5枚組、縁・取っ手・湯気・窓枠の固定領域を同じ時点で切り出した。船は中央領域。
- [4E](phase-4e-report.md) と同じ320×192参照、640×1152出力、141フレーム、24 fps、5.875秒、LCM 8、CFG 1、shift 12/3、[固定9 knots](evidence/phase-4f.1c/split.json)。Spark は warmup 0.2、topk 0.2、min_rows 12288、tau 1、Reblock reuse on。参照あり30,950行、船30,801行で Spark は各150 hit・150 miss。Graph、LoRA、他の reuse、encode cache は off。共通の INT8 Qwen、FP16 Video VAE、FP32 Audio VAE、同じエンコーダー設定を使用。マグは室内と遠い雨、船は水音、音楽なしの既存指示を維持した。
- [復号結果](evidence/phase-4f.1c/decoded.json) は H.264 と AAC 32 kHz ステレオ。全尺の原本・左右版は全141フレーム復号、映像 PTS と音声サンプルの連続性を確認した。両ストリームの開始は0、終端差0 ms、100 ms の完全無音区間とクリップは0。主条件の Dense の左右チャネル RMS は W8 が 0.00827 / 0.00815、W4 が 0.00335 / 0.00338。Spark＋Cache でも 0.00608 / 0.00603 → 0.00399 / 0.00404。音量は揃え直していない。
- 主条件の縁の隣接フレーム平均絶対差は8 bit RGB 単位で Dense 0.455 → 0.746、Spark＋Cache 0.601 → 0.697。取っ手は 0.363 → 0.432、0.362 → 0.422。上部の蒸気や背景の動き、圧縮も影響する。実時間のちらつき・雨音の自然さ・意図しない音の有無は依頼者の視聴に委ねる。こちらの確認範囲は同一フレーム比較とストリーム・波形検査である。

## 変換と独立性

sweet の既存の GPU lock で排他し、ディスク空き約82 GiB、既存の2サービスが待機中であることを確認した。[原本の使用前後の SHA-256](evidence/phase-4f.1c/integrity.log)、[各ファイルの検査](evidence/phase-4f.1c/verified.json) と [全200射影の台帳](evidence/phase-4f.1c/ledger.json) を残した。4F.1B の49 block がゼロの試作ファイルは使っていない。

| ファイル | SHA-256 |
|---|---|
| `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| `private/eros-v1-orthfix-w4-r32.safetensors` | `2d0b65215537d6fcc5d4b0a740b23e5641e3652345d93c5fea1208506a0605cd` |

[校正T2VA](evidence/phase-4f.1c/cal_t.csv) は船の既存テキストを近景に変更した seed 704100、[校正Ref2VA](evidence/phase-4f.1c/cal_r.csv) は既存の船の動画から参照を作った seed 704101。各320×192、22フレーム。マグは完全に評価用に留保した。船の評価と校正は seed・構図・条件を分けたが、同系統の場面である。独立性・一般化に限界がある。

[変換](../../../scripts/volta/eros/convert.py) では W8 の 587＋715 行 × 8 step を各射影で使った。ConvRot 256 を FP64 で一度だけ戻し、列ごとの入力 RMS と重み絶対最大値の比を中央値で正規化、平方根を [0.25,4] に制限して BF16 化した。seed 70410＋射影番号、余分な16列、べき反復2回の randomized SVD で rank 32 の BF16 因子を作る。その格納値の積を引いて直交 Walsh、256列ごとに FP16 scale、符号付き INT4 の順にした。バイトの下位が偶数列。4組の終了後に一度再開した。

[確定処理](../../../scripts/volta/eros/assemble.py) は新規一時ファイルを閉じ、再度開いてヘッダー・ファイル全体・成分別ハッシュ、有限性、正の scale、ゼロの仮重みや重複した code の混入、Refiner W8・Condition W16 を含む非対象348テンソルの完全一致を確認した。製品 loader の形式検査も通した。確定したファイルは11,003,369,336 B。切戻しは W4 のパスと `--quant dit=w4a16` を原本のパスと `--quant dit=int8` に戻す。

## 短尺での停止と修正

最初はマグの [step 0・block 26](evidence/phase-4f.1c/short_mug-failed.csv)、船の [step 0・block 27](evidence/phase-4f.1c/short_boat-failed.csv) の FC2 で最初の fatal 2 が立った。SwiGLU 出力に小さい非ゼロ値があり、従来の down の最大値を [1,2) に揃える指数では、非ゼロ最小値同士の積の下限がそれぞれ約 8.92×10⁻³⁹、7.87×10⁻⁴³ となった。これは FP32 正規数の下限 2⁻¹²⁶ 未満。保守的な下限検査による停止であり、最小値同士が同じ列で掛け合わされたことまでは意味しない。

[W4 カーネル](../../../native/src/kernels/linear/compat/w4.cu) で、正規化した down の最小絶対値が正規数かつ1未満で積の下限に触れたときだけ、入力と down の最小指数から必要な2冪を求めた。down を拡大し同じ分だけ up を縮小する。最大48 bit、K 項を加算する上限にも余裕がある場合に限る。入力ピークは使われる前の rank 中間領域に一時保存した。追加割当はない。実際に使う両因子と両積の下限検査、非有限値、overflow、主積の0.001判定、各 policy は変更していない。

[新規試験](../../../native/tests/volta/w4a16.cpp) は [修正前に失敗](evidence/phase-4f.1c/oldtest.log) し、修正後は3 policy で小さい項を復元した。救済範囲を超える積と従来の異常入力は引き続き拒否した。[FC2 の推定下限](evidence/phase-4f.1c/fc2-floors.csv) は短尺800件のうち270件で補正が必要で最大31 bit。修正前に最初の停止が生じる直前までの hidden は修正後と一致した。

[マグ](evidence/phase-4f.1c/short_mug-hidden.csv) と [船](evidence/phase-4f.1c/short_boat-hidden.csv) の step 0 で W8 / W4 の hidden 相対 L2 は block 24 で 0.028 / 0.025、block 30 で 0.101 / 0.113、block 49 で 0.277 / 0.213。再量子化差は最初の block からあり、中盤以降に拡大した。補正後は [短尺4本](evidence/phase-4f.1c/short.json) が最後まで有限、音声ありで復号できた。短尺 W8 の両方は4Eの SHA-256 と一致した。

## 局所誤差と軌道の差

W8 の同じ FP32 入力を使った [固定128行×71列の個票](evidence/phase-4f.1c/projections.csv)。表は両入力をまとめた各50射影の最大値、括弧内は block 番号。実装差は製品 W4 と同じ W4 の CPU FP64 の差。再量子化差は W4 FP64 と W8 FP64 の差。元座標での重みの相対 L2 も別に示す。

| 射影 | 実装差 相対 L2 | 再量子化差 相対 L2 | 再量子化差 最大絶対値 | 重み差 相対 L2 |
|---|---:|---:|---:|---:|
| QKV | 0.000204 (9) | 0.0913 (9) | 30.09 (48) | 0.1373 (30) |
| out | 0.000361 (36) | 0.1567 (38) | 367.96 (48) | 0.1353 (45) |
| FC1 | 0.000245 (33) | 0.1165 (33) | 6.66 (49) | 0.1497 (34) |
| FC2 | 0.000296 (47) | 0.1356 (47) | 2,213.00 (48) | 0.2115 (0) |

[外れ値など18射影の全列](evidence/phase-4f.1c/outliers.csv) では FC1 の再量子化差最大絶対値は13.44、FC2 は2,998.66。両方 block 48。入力別を含む全個票で実装差は相対 L2 最大0.000366、cos 最小0.99999993、既存の要素別上限に対する割合は最大0.0222。局所演算の実装差に比べて、重みの再量子化による差が大きい。

**Strict の受理は199/200**。[block 13 FC2 の同一 W8 入力](evidence/phase-4f.1c/strict.csv) で W4 は船の step 0・5 とマグの step 0・2、W8 はマグの step 0・5・6 の各0行目で range_loss 2。該当射影の W4 出力比較は Diagnostic で実行した。Strict 成功には数えない。上記の全 policy で fatal になる下限異常とは区別した。

### 最終 latent と警告

[各 step の比較手順](evidence/phase-4f.1c/README.md)。画像・文章状態、参照 latent、初期映像・音声ノイズ、各7組の step 間ノイズと schedule の hash は各ペアで一致。全尺6ペアとも最後まで有限。映像／音声それぞれの相対 L2 と cosine を示す。

| 入力・方式 | 映像 L2 / cos | 音声 L2 / cos | main 警告2 W8 → W4 | W4だけの箇所 |
|---|---|---|---:|---:|
| [マグ Dense](evidence/phase-4f.1c/mug_dense-latent.csv) | 0.4917 / 0.8829 | 0.4899 / 0.8749 | 43 → 59 | [57](evidence/phase-4f.1c/mug_dense-warnings.csv) |
| [マグ Spark＋Cache](evidence/phase-4f.1c/mug_spark_cache-latent.csv) | 0.4902 / 0.8840 | 0.4676 / 0.8868 | 33 → 47 | [44](evidence/phase-4f.1c/mug_spark_cache-warnings.csv) |
| [別 seed Dense](evidence/phase-4f.1c/alt_dense-latent.csv) | 0.5466 / 0.8511 | 0.5848 / 0.8201 | 54 → 68 | [63](evidence/phase-4f.1c/alt_dense-warnings.csv) |
| [別 seed Spark＋Cache](evidence/phase-4f.1c/alt_spark_cache-latent.csv) | 0.5347 / 0.8576 | 0.5713 / 0.8256 | 53 → 52 | [47](evidence/phase-4f.1c/alt_spark_cache-warnings.csv) |
| [船 Dense](evidence/phase-4f.1c/boat_dense-latent.csv) | 0.7988 / 0.6857 | 0.5567 / 0.8419 | 33 → 44 | [41](evidence/phase-4f.1c/boat_dense-warnings.csv) |
| [船 Spark＋Cache](evidence/phase-4f.1c/boat_spark_cache-latent.csv) | 0.7678 / 0.7090 | 0.4348 / 0.9024 | 45 → 48 | [47](evidence/phase-4f.1c/boat_spark_cache-warnings.csv) |

主 Dense の step 0 は映像0.00305・音声0.00438。暫定値0.05を初めて超すのは音声が step 3、映像が step 4。最終の相対 L2 ≤0.05、cos ≥0.998 は全入力・両方式で未達。最終 RMS 比の暫定範囲 0.98～1.02 には映像4件、音声0件が入った。主 Dense は映像1.0286、音声0.9481。W4 だけで発生した警告もあるため、新規警告0の条件を満たしていない。短尺の最終相対 L2 も [マグ](evidence/phase-4f.1c/short_mug-latent.csv) では映像0.0511・音声0.2635、[船](evidence/phase-4f.1c/short_boat-latent.csv) では映像0.3495・音声0.3885 だった。

Diagnostic の累積82は Linear の2（FP16化の範囲損失）と Attention の16（変換損失）・64（精度損失）の OR。全尺の各実行で Refiner 2回と main 400回の Attention に80があり、Refiner の FC2 にも2がある。船では Condition にも2が立った。main の警告は step、block、演算、MLP chunk の組を1件とした。主 Dense の W8 で1件が FC1、残りは FC2。W4 側の新規分は FC2。各軌道で既に入力が違うため、この表だけから同じ入力での実装差は判定できない。

## 時間、ピーク、解放

[各区間の観測版サンプル](evidence/phase-4f.1c/stages.csv) と [通常版の個票・平均・中央値](evidence/phase-4f.1c/performance.json) を分けた。以下の時間は通常版の平均、括弧内は全体の中央値。単位は秒。DiT ロードに upload を含む。各区間に含まれないプロセス起動、設定、pack、入出力、エンコード終了処理も全体には含む。

| 方式 | 文章 | DiT ロード | denoise | Video / Audio VAE decode | 全体（中央値） |
|---|---:|---:|---:|---:|---:|
| Dense W8 | 2.683 | 2.522 | 396.971 | 30.573 / 0.675 | 435.805 (435.925) |
| Dense W4 | 2.743 | 1.899 | 408.101 | 30.299 / 0.707 | 447.029 (447.096) |
| Spark＋Cache W8 | 2.678 | 2.626 | 304.696 | 30.488 / 0.708 | 343.529 (343.609) |
| Spark＋Cache W4 | 2.656 | 1.698 | 315.593 | 30.270 / 0.703 | 354.141 (354.344) |

- 通常版では各方式の3回とも同じ動画ハッシュ・プロセスピーク。GPU 全体ピークは Dense 28,531.75 → 25,221.75 MiB、Spark＋Cache 28,551.75 → 25,221.75 MiB。既存サービスとドライバー等を含む。
- 観測版では checkpoint を設定時に2回、実ロード時に1回検査。Dense W8 は 10.00 / 9.69 / 10.75 ms、W4 は 492.08 / 489.16 / 480.59 ms。短い検査の一部には NVML サンプルがない。Diagnostic の DiT ピークは Dense 27,548 → 18,780 MiB、Spark＋Cache 27,568 → 18,800 MiB。追加の診断用作業領域を含む。文章処理は4条件とも24,184 MiB、映像復号は6,096～6,098 MiB。短い境界では前後の生存領域も見える。
- [実配置](evidence/phase-4f.1c/layout.log) は 20,208,156,672 → 11,014,242,304 B。通常の30,950行で block workspace は双方 7,564,058,112 B。[保存 Request 単独](evidence/phase-4f.1c/request.json) のプロセスピークは20,092 → 11,328 MiB。各2回、swap と VRAM leak は0、warm write は0.16 MB。Text Encoder と最終 VAE を含む全工程の削減量には使っていない。

### 別プロセスでの VRAM 保持

主条件 Dense W4 の通常 CLI を使用した。[保持プロセス](../../../scripts/volta/eros/hold.cpp) は確保した全バイトを 0xa5 で埋め、同期後に先頭・中央・末尾を読み戻して待機する。[実行判定](../../../scripts/volta/eros/pressure.py) には CUDA と NVML の小さい方の空きと、通常3回の最大 PID 使用量 24,184 MiB を使った。見込み余裕が512 MiBを下回る場合は起動を止める。この余裕は試験用に設けたもの。

| 保持量 | 書込み B | 見込み余裕 MiB | 実測 GPU 全体ピーク MiB | 結果 |
|---|---:|---:|---:|---|
| [4 GiB](evidence/phase-4f.1c/reserve4.json) | 4,294,967,296 | 3,142.25 | 29,625.75 | [447.148 秒](evidence/phase-4f.1c/mug_reserve4_02_dense_w4.json) で完了 |
| [6 GiB](evidence/phase-4f.1c/reserve6.json) | 6,442,450,944 | 1,094.25 | 31,673.75 | [447.157 秒](evidence/phase-4f.1c/mug_reserve6_02_dense_w4.json) で完了 |
| [8 GiB](evidence/phase-4f.1c/reserve8.json) | 8,589,934,592 | −953.75 | 未測定 | CLI 起動前に安全停止。生成未試験 |

4、6 GiB の動画は負荷なしの初回と SHA-256 が一致した。3条件とも解放後に CUDA の空きが確保前の32,948,617,216 Bに戻り、保持プロセス終了後の NVML の空きも31,731 MiBに戻った。予算拒否・OOM の観測は0件。8 GiB での CLI 自体の挙動は不明。

解放後に通常版で [W4 再試行](evidence/phase-4f.1c/mug_retry_02_dense_w4.json) 447.689 秒、[元の INT8 への切戻し](evidence/phase-4f.1c/mug_rollback_01_dense_w8.json) 436.547 秒を確認した。両方とも同一方式・同一精度の初回と MP4 の SHA-256、PID ピークが一致した。W8 は4Eの Dense とも同一。各試行とも swap と終了後の PID の VRAM 残留は0。終了時には試験前の GPU 2プロセスのみが残り、使用量は計764 MiBに戻った。

## 回帰試験と判定範囲

製品とテストの変更は `2402332b1dc9bc755543bc123a53295c897e3fd1`、コメント修正は `bf4738d325cbd66e8c466655cd6b68409fa41aea`。計測・検算用スクリプトの最終版は `625b2476103b9c0d1e5096743c1b6d31069c83e9`。[修正前](evidence/phase-4f.1c/before.sha256) と [修正後](evidence/phase-4f.1c/after.sha256) の実行ファイルを区別した。

| sweet での試験 | 結果 |
|---|---|
| [CPU](evidence/phase-4f.1c/cpu.log) ・ [V100 L0/L1](evidence/phase-4f.1c/gpu.log) | 各13件、失敗・skip なし。[初回の CPU 試験](evidence/phase-4f.1c/cpu-crlf.log) は展開時の CRLF でマグの token が変化した。該当 fixture を Git の LF に戻して再試験した。評価用 T2VA は4Eのハッシュに固定 |
| Compute Sanitizer | W4 Linear の [memcheck](evidence/phase-4f.1c/memcheck.log)、[initcheck](evidence/phase-4f.1c/initcheck.log)、[racecheck](evidence/phase-4f.1c/racecheck.log)、[synccheck](evidence/phase-4f.1c/synccheck.log)、[block の memcheck](evidence/phase-4f.1c/block.log) すべて検出0 |
| [小規模](evidence/phase-4f.1c/small.json) ・ [実サイズ全要素](evidence/phase-4f.1c/exhaustive.json) | 合成入力の正常14件・拒否30件、W4 と W8 各388,355,072要素。4射影×2行数×2形式の Strict status は全て0。4F.1B と JSON 値が一致。実モデルの Strict 拒否とは区別した |
| [trajectory](evidence/phase-4f.1c/trajectory.log) | 全層 W4 の常駐、stream、Graph、cancel、retry、pin を検査。前後で空き32,912,965,632 B、pin 0。Graph はこの回帰試験等で使用し、比較動画では無効 |
| [style・perf](evidence/phase-4f.1c/style.log) ・ [spill](evidence/phase-4f.1c/spills.log) | [初回の指摘](evidence/phase-4f.1c/style-initial.log) 2件はコメントを短くして再検査。両 strict コマンド成功。既存の類似コードは走査ログに残る。SM70 の284件で hot spill 0、許可済み cold 2 |

実サイズの最初の [OpenBLAS 4スレッド](evidence/phase-4f.1c/exhaustive-4threads.json) では16件中6件の FP64 相対 L2 の末尾だけが前回と異なった。最大差は約5.42×10⁻²⁰。4F.1B と同じ12スレッドで照合した。許容値は変えていない。

[再開時の記録](evidence/phase-4f.1c/convert.log) ・ [確定検査](evidence/phase-4f.1c/assemble.log) ・ [短尺の停止前との照合](evidence/phase-4f.1c/short-analysis.log) ・ [計測スクリプトの SHA-256](evidence/phase-4f.1c/scripts.sha256) ・ [個票の検算](evidence/phase-4f.1c/verify.py)

本測定は sweet 1台と固定した少数の入力に限る。別機種、複数アプリとの同時演算、長時間連続運用は未試験。新規モデルの取得、4F.2 以降、既定経路の変更は行っていない。性能の合格と視聴による採用判断を切り分け、W8 への切戻しを維持する。
