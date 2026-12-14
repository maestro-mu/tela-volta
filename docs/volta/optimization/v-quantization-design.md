# V の head scale を保つ並列変換

**V100 の独立試験で、30,950行の V 変換は中央値20.56 ms から3.05 ms に短縮した。** 入力は合成 FP32、比較元は v0.1.0 `3a664079bd522853fb722d61335f62cb15504358` の `quantize_values`。同じハードウェアで旧実装と提案実装を交互に実行した。性能の単位は1 block の V 変換で、全尺動画1本の計測ではない。[生計測ログ](evidence/phase-4b/v-tiles.log)・[独立 CUDA 実験](evidence/phase-4b/v_tiles.cu)・[再現コマンド](evidence/phase-4b/v_tiles.sh)

| shape（B=1,H=56,D=128） | 既存1 CTA/head 中央値 | 128行 tile 方式中央値 | 倍率 | 比較元／新方式の範囲 |
|---|---:|---:|---:|---|
| 734 行 | 0.518 ms | 0.139 ms | 3.72× | 0.516–0.522 / 0.137–0.141 ms |
| 30,950 行 | 20.561 ms | 3.046 ms | 6.75× | 20.381–21.867 / 3.039–3.066 ms |

FP32 [row,head,channel] の連続 staging を対象とした。sweet、Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC14、SM70-only、O3。開始時アイドル・空き31,837 MiB、終了時も同じ空き。既存 lock を保持、クロック固定なし。各形状2回 warmup 後、開始順を交互にして11組、CUDA Event で旧は1 launch、新は3 launch の総時間を測った。確保・入力生成・検査は計測外。全体で GPU 数値 gate に合格したという意味は持たない。

## 実装と数値契約

[prepare.cu](../../../native/src/kernels/attn/compat/prepare.cu) の従来版は `batch×kv_heads` CTA、lane ごとに全行を走査、128 thread の block max から exponent を得た後に全行をもう一度走査する。FP32 V の staging、prefix、無効行の扱いは入口で確定する。変換だけを次の3発に置換する。

1. (tile, head, batch) ごとに128行×128 channel の絶対値最大を求める。thread 間は連続した channel、行をまたぐ stride は H×128。既存と同じ `fmaxf(0,fabsf(v))` と block_reduce_max を使う。partial scratch は全尺 242×56×4=54,208 B、短尺6×56×4=1,344 B。上位 plan の測定モードで alignment も加算する。
2. (batch,head) ごとに partial を max し、既存 `exponent` を1度だけ呼ぶ。finite かつ peak>32 または 0<peak<2⁻¹⁰ のとき frexp の指数−5。ve、diagnostic 時 v_peak、scale_summary の V bit を従来どおり更新する。全 CTA に対する終了障壁は同一 stream の kernel 境界で得る。
3. 同じ tile grid で `narrow<diagnostics>` を呼ぶ。ldexpf→half RN→復元と overflow/relative loss 判定を維持する。絶対損失は tile ごとの double 最大が .001 超なら OR する。有限値の max は順序に依存せず「全体の max が閾値超」と同値。NaN は元の fmax の扱いを再現し、入力の非有限検査と narrow の admission を省略しない。strict は admission、diagnostic は warnings、normal の overflow は admission。FP32 状態や Q/K の行指数を V の head 指数に合わせて変更する必要はない。[numeric.cuh](../../../native/src/kernels/attn/compat/numeric.cuh)

全要素の half **bit**、ve、v_peak、scale_summary（全領域）、admission、warnings を照合。両 shape で normal 有限、diagnostic 有限（warnings=64）、strict NaN/Inf 混在（admission=96）の6組が一致した。実験は B=1、H=kv_heads の単体で、tile の末尾あり。既存 primitive を共有するため、これは同値性の A/B であり独立 oracle 試験は別途必要。

製品化では B>1、GQA、prefix/length と mask、subnormal、±0、±∞、NaN、threshold の隣接 float、all-zero、head ごとの桁差、厳密 policy を追加する。vector 化は各 lane が連続4要素を処理する再配置や half2 store を別変更として試す。16 B alignment と奇数端を検査し、有効 channel の同じ丸めを要求する。実測済み scalar 版を初版に選ぶ。Q/K の `quantize_rows` と共有するのは load、exponent、narrow、status であり、Q/K の row×head と V の head の reduction 範囲を混ぜない。極短尺や1 head では3 launch の負担を1 CTA 版と比較して dispatch 閾値を決める。

共有 component では partial の個数は B×kv_heads×ceil(total_keys/128)。total_keys は prefix を含む。D/Dv=64、72、128 でも物理 staging は128幅。component の measure と実行に同じ carve_buffers を使い、prefix-only、keys=0 も試験する。total_keys=0 のときは旧1-CTA経路で ve=0（診断時 v_peak=0）を設定し、0 tile の launch を避ける。[component の shape 契約](../../../native/src/kernels/attn/compat/component.cpp)

Phase 4A の8.800秒に単体の時間比を掛けると約1.30秒、短縮約7.50秒、他を固定した wall は約445.8秒（約1.7%減）。実データのクロック、先行 kernel、cache、診断分布により変動する。既存4Aの平均と別走行の trace の差もある。Spark が V staging を置換すると効果が重なる。再利用できるのは head scale、有限検査、parallel narrow と scratch 寿命で、上流 Spark の per-channel INT8 V scale を互換として流用しない。[Phase 4A](phase-4a-report.md)・[開発計画](implementation-plan.md)

初回 build では製品の OOM reporter と OS helper が未リンクで実行前に失敗した。単体 executable の CUDA エラー報告のみをローカル実装し、製品側の変換処理を直接 include して再計測した。使用した prepare.cu の SHA-256 は再現スクリプトで照合する。
