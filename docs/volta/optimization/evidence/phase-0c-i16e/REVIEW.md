# Phase 0C　sweet の視聴案内

**最初はマグ Spark の音声付き I16E 通常版** を等速で再生し、次に無音の横並びで同時刻を比較する。

```text
/home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache_I16E_normal.mp4
/home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache/compare_silent.mp4
```

- マグ Spark の順序は左から W8 通常、A（4F.1c）、B（旧0Bの7候補）、I16E 通常。最初の約1.7秒、特に frame 17（0.71秒）と24（1.00秒）で湯気と口縁の間を確認。frame 120（5.00秒）で左窓、取っ手、マグの光沢、テーブルまで続く線の有無を見る。音は2〜4秒に注意。
- マグ Dense と船 Dense は左から W8、A、I16E 観測版。船は frame 50（2.08秒）付近の棒と、終盤の船首、3秒以降の声のような音に注意。Dense の通常版は生成していない。
- 各 `compare_silent.mp4` は映像領域を原寸に保ち、上にラベル用の48 px を加えて H.264 で再圧縮。線の有無の最終確認には音声付き MP4 原本と PNG を使う。全原本は 640×1152、24 fps、141フレーム、5.875秒。マグ Spark の W8 と I16E はそれぞれ新しい通常版と対応する観測版の MP4 が同一。
- `same_gain.wav` は各原本のデコード音声を上記の並びで連結したもの。左右ステレオ、32 kHz、float、音量補正なし、間に0.5秒無音。各音源は5.888秒。開始位置は 0 / 6.388 / 12.776 秒、Spark のみ4番目が19.164秒。同じ再生音量で比較する。
- 各ディレクトリに `frame_000.png`、`035`、`070`、`105`、`140` の横並び、方式別 `*_intro.png`（冒頭0〜35を左上から順に6枚ずつ）、`crop_*.png`（同位置の原寸）、`heat_frame.png`、`heat_local.png`、`heat_steam.png` がある。熱図は横が x、縦が時間、橙が正、青が負。輝度差や色差の候補を示す。船の `steam` は同じ座標を調べる比較用。

## 本人の記録欄

| 条件 | 時刻・位置・縞の有無 | 動き、形、ちらつき | 音の自然さ、声、同期 | 採用可否 |
|---|---|---|---|---|
| マグ Spark | | | | |
| マグ Dense | | | | |
| 船 Dense | | | | |

## 保存場所と SHA-256

先頭11件は今回の5原本と視聴用の3組。残り7件は旧原本をそのまま参照。個々の PNG の SHA-256 と切り抜き位置は sweet の `/home/mune/tela-phase0c-i16e.9oYLgEdO/evidence/<条件>/review.json` に保存した。

```text
611da21266c50c5dac8b338a629f34d75f98a8b1f55421b7b43d33e2e1b8c167  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache_I16E_normal.mp4
6a0e2a51bad09f1b2082f143306d332d7f8fdf31ff61caa5bc41b40fd84f2bcc  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache/compare_silent.mp4
c9be394c5edae669dfe6651d3077aeb2070473b027d3f9edb24270de1dd2023b  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache/same_gain.wav
b44d8834ee3b894da87bac62acbf2daa0247b5708173b4edb02b1ab4960cc84b  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache_W8_normal.mp4
611da21266c50c5dac8b338a629f34d75f98a8b1f55421b7b43d33e2e1b8c167  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_spark_cache_I16E_observed.mp4
da37396c3fab60c7a70a64840579b5a224da39ed4051a0ffbaf8c0daa5f963dc  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_dense_I16E_observed.mp4
ac6ec4798b1f71a65e5efef81be9b4bbc44a0d3f4ded6684f2fd4b9060e4b32b  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_dense/compare_silent.mp4
ee0e7d4f5c90d8a7f879a485e0bd6224e688fce09c7ebb6db5339cbb710177e0  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/mug_dense/same_gain.wav
1f9996f5c87feb857da0126b2c0bda9419e4be53ff111f6e22221ea39ffcbf12  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/boat_dense_I16E_observed.mp4
250347e1912648de986444d11da4dc2f3b6789ae606c067586cf6b71e343b976  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/boat_dense/compare_silent.mp4
01e230c8ad9dabddee11cfc11493fffb68bb0ef1791722d04cb999551c03b628  /home/mune/tela-phase0c-i16e.9oYLgEdO/review/boat_dense/same_gain.wav
b44d8834ee3b894da87bac62acbf2daa0247b5708173b4edb02b1ab4960cc84b  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/03_spark_cache_w8.mp4
495c6b0242757d8027e2d5491ee32b26be4134b8434295d13d5ca9c5a832a0a4  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/04_spark_cache_w4.mp4
769635988f1ce8839dfdc9e1e952191fa39726d62a579f190ef0de36596b5535  /home/mune/red-mug-20261218-145653.qF2l7JxN/05_spark_cache_w4_phase0b.mp4
bc26ec757260eb7af37b651c5598ad7ebc7782d156fd71160ca6d37c02af03af  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/01_dense_w8.mp4
fcdd26e5ccee14c09b15db511905b96fc9ce96754ef1d949a12311df3191fd05  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/02_dense_w4.mp4
616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/boat/observed/01_dense_w8.mp4
b3c61d4930621943566f7ff9b8138bfcfe45c40632786f8fc3dda5c813202e6c  /home/mune/tela-phase4f1c/review/20261216-175225.RGf2UQ/boat/observed/02_dense_w4.mp4
```
