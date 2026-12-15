# Phase 4D.2　V100 Dense Attention のレジスタと共有メモリ

2026年12月15日 JST ・ [個票と再現手順](evidence/phase-4d.2/README.md) ・ [独立 L0](../../../scripts/volta/dense/) ・ [実装計画](implementation-plan.md) ・ [4D.1](phase-4d.1-report.md)

## 判断

**次のレビューには K128 の demand を推す。** V の先読みをやめ、PV に入ってから既存の iterator で読む。全尺通常は同一セッションの 539.941 → 529.721 ms、50.867 → 51.848 TFLOP/s。16 回中 15 回速く、前後処理込みでも 582.700 → 573.524 ms。出力と自然対数 LSE は全ビット一致した。追加試験の最短は領域共用を加えた direct の 527.728 ms、52.044 TFLOP/s。3 CTA/SM への増加も 55 TFLOP/s も達成していない。K64 fast は 633.065 ms で、PV 相殺の新規未達もあり棄却する。

本件は 4D.1 の承認を受けた独立検証。基準は `maestro-mu/tela-volta`、`feature/volta-optimization` の `ee45b096543a5d348638a56b7b8a3219aa0b36d2`。製品既定、Spark、K/V 物理配置、変換、精度 policy、Graph 対応範囲は変更していない。製品で実現済みの短縮は 0 秒。新規の capture、動画生成、4D.3 の実装は行っていない。

## 4D.2A　同時に必要なレジスタ

[現行 kernel](../../../native/src/kernels/attn/compat/kernel.cuh) が使う [固定 H3 のループ](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L461-L831)、[タイル定義](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/default_fmha.h)、[PV パイプライン](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/prefetch_mma.h) を順に追った。SM70 の kPreloadV は false。それでも独立の early_v.load が最初の V fragment を先読みする。非同期コピーを使う世代の条件だけを見て無効と判断できない。

[実型のサイズ](evidence/phase-4d.2/storage.csv) ・ [ptxas](evidence/phase-4d.2/ptxas.csv) ・ [PTX と SASS](evidence/phase-4d.2/live.csv)。以下は full のスレッド当たり 32 bit 語数。PC は今回のバイナリでの 16 進数。固定ファイルを読み出した基準の解析後、同じ leaf にホスト用関数を追加して測定した。

| 区間 | 現行 K128 で確認した生存と再利用 |
|---|---|
| Q/K の読出しと QK | CTA の global→shared 用は Q 8、K 16 語。warp の shared→MMA 用は Q 4、K 8 語を 2 組。QK は 1d40–3390、score の HMMA 出力が R4–67。内側ループを抜けると次の Q/K operand は不要 |
| PV の部分和 | 全 128 channel、64×128/128 = 64 語を FP32 で保持。R68–131 は key tile 間、次の QK、softmax と rescale をまたぐ。QK の score と合計 128 語が重なる |
| 行最大・行和・係数 | mi、m_prime、s_prime、out_rescale 各 64 float。部分和は 2 warp 列 × 64 float。shared に総計 1,536 B。lane の max、指数化、shuffle 和、既存出力の行倍率は一時的。最初の max 更新後の barrier 49b0 で推定 217 語、demand は 4680 で 198 語 |
| V の先読み | 36b0–3700 の LDG.E.128 4 本、R132–147 が softmax と P 変換をまたいで b5c0–b5f0 の STS.128 まで残る。demand は b6d0–b700 で読み b720–b750 で格納。V のこの 16 語は QK のピーク後に生じる |
| P 変換 | score の領域を指数化後の P に再利用。32 float ずつ 2 部分を FP16 に丸める。PTX は cvt.rn.f16.f32 が 64 本、SASS は a580–b460 の F2F.F16.F32 が 64 本。変換と格納が交錯し 64 語の別コピー全体が常駐する形跡はない |
| PV 本体 | b860–d430。P 4、V 8 語の warp operand を 2 組と、次の V の global fragment 16 語。QK の score は既に shared の P に渡っており、元のレジスタ番号を PV operand に再利用する |
| epilogue | 最終 PV 後に workspace を再利用し、行和で正規化、e250–ed70 の STG.E.128 16 本で FP32 を格納。LSE は mi × ln 2 + ln(s_prime)。epilogue 推定ピーク 82 語で、外側の反復には持ち越さない |

### 255 語の内訳と推定精度

CUDA 12.9.86 の nvdisasm は `-lrm count` でこの 255 語の cubin に `Invalid register count : '255'` を返した。そこで [live.py](../../../scripts/volta/dense/live.py) は `nvdisasm -g` の実命令を逆向きに走査し、分岐先と落下先を合わせ、ループの入口が収束するまで繰り返す。条件付き定義で旧値を消さず、HMMA のレジスタ対、ベクトル転送、64 bit アドレスを展開する。補助関数呼出しを通過扱いにした近似で、特に epilogue は参考値。K64 ではツールの生存表示を取得でき、full の 1b90 で 206、同地点の自前の命令直前推定は 205 だった。

| full | ptxas 割当 | QK 推定ピーク | score + PV | LDS + LDG | その他 | softmax | P 変換～V 格納 | PV | 外側戻り分岐 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 255 | 248 | 64 + 64 | 24 + 24 | 72 | 223 | 198 | 179 | 110 |
| demand | 255 | 248 | 64 + 64 | 24 + 24 | 72 | 205 | 180 | 179 | 110 |
| k64 | 213 | 205 | 32 + 64 | 16 + 16 | 77 | 179 | 173 | 178 | 108 |

現行ピーク 2230 での直近の書込みを見ると、その他 72 語のうち IMAD 34、LEA 14、IADD3 7。残りに LOP3、SHF、SEL、S2R、FMUL がある。iterator やアドレス、マスク生成が大きいが、IMAD による値の移送も含み、全てをポインタと断定できない。物理割当 255 と推定 248 の差 7 を解放可能な語数とはみなさない。PTX の仮想番号の上限も物理使用数ではない。QK と PV の境界で削減できた生存数だけでは割当は下がらなかった。

## 4D.2B　K128 の同値候補

[生成箇所](../../../scripts/volta/dense/generate.py)。通常・混在の両方で同じ変更を適用した。現行と同じ grid=(⌈R/64⌉, B×H, 1)。x は query 優先、y は batch/head。各 CTA は key の昇順、1 回の PV で全出力幅を処理する。QK/PV の MMA、softmax・累積順序、丸め、出力 iterator は維持した。製品 [dispatch](../../../native/src/kernels/attn/compat/leaf.cu) と同じ条件で、非対応入力と補正 head は元の semantic を呼ぶ。

| 候補 | 変更と判定 |
|---|---|
| slim | DirectParams の未使用 sparse metadata を除き、K/V のタイル先頭を共有。80 → 48 B。full の静的 IMAD 335、動的命令数は現行と同数。時間に利点なし |
| late | 先読みを softmax 直後、P 格納前へ移動。full と mixed_full とも stack 48 B、spill store/load 各 40 B。強制制限なしでも spill が出たためビルド段階で棄却。時間・同値性の主張なし |
| demand | prefetched_v を渡さず、既存の H3PrefetchMma 内で最初の V を読む。残りのソフトウェアパイプラインを維持。長い生存と二重の iterator 構築を同時に避ける |
| reuse | 先読みと PV で同じ IteratorB を使用。残余タイルの predicate は既存の prologue で再設定。静的 IMAD 333。通常・混在で短縮したが demand に及ばない |
| compact | 行部分和 512 B と V staging の先頭を union で共用。動的 shared は 33,792 B。単独の速度差は小さい |
| sync | P 格納後と PV 終了時の重複同期を各 1 回省く。静的 BAR 21 → 19。待ち時間の一部は減っても全尺は悪化 |
| joint | reuse + compact + sync。3 変更を合わせた対照も悪化。追加セッションで sync を外して比較 |

QK 作業域 24,576 B、P 16,384 + V 16,384 B、出力 16,640 B は元から union。支配するのは P と V の同時使用で、どちらも格納する 128×128 個の half ちょうど。支配領域には削れる末尾 padding がない。compact は QK 完了 barrier の後だけ部分和を使い、全 lane が読み終えた後の P 格納 barrier を経て初めて V を shared に書く。先読みはその時点までレジスタにある。次の QK へは PV 完了 barrier を経る。mi と s_prime は LSE まで必要で、work area 全体には重ねていない。

## 4D.2C・D　K64 fast と常駐数

K64 fast は同じ 1Cat の非 causal な直接経路で動く。QK warp tile は 32×64 → 32×32、warp はどちらも 2×2。warp 番号 w は (w mod 2, ⌊w/2⌋)。P の 32×32 部分の格納数は 2 → 1。PV は両方 32×64、CTA の出力幅 128 で、FP32 部分和は 64 語のまま。これらのうち warp 数、内積 32、出力幅・fragment サイズはコンパイル時検査も行う。通常 head に指数復元の semantic 演算は入らない。

全尺では query が 484 tile で最終 38 行、key は K128 の 242 tile・最終 102 行から K64 の 484 tile・最終 38 行へ変わる。QK の K 次元は常に 128、末尾の無効列は softmax で除外。V は有効 key 数で residual predicate と 32 行単位の反復数を決め、最後は 4 → 2 反復。出力は [B,R,H,128]、LSE は [B,H,R]。境界の初期バイトを変えた全語照合と独立 FP64 の全行試験で確認した。

[Occupancy API](evidence/phase-4d.2/occupancy.csv) と CUDA 12.9 の `include/cuda_occupancy.h` で確認。V100 は 80 SM、1 SM 当たり 4 partition × 16,384 registers、最大 32 CTA、2,048 thread。warp 当たりの 32×register 数を 256 語に切り上げる。128 threads では 4 warp が各 partition に 1 つずつ割り当たる計算で、3 CTA に必要なのは **168 registers/thread 以下**。shared は静的＋動的を 256 B 単位に切り上げ、3 CTA では 32,768 B 以下。要求 carveout は全て 100%、Normal の実測構成は 98,304 B。

| kernel | registers/thread | registers/CTA 割当 | shared 動的 + 静的 B | register 上限 / shared 上限 CTA | API |
|---|---:|---:|---:|---:|---:|
| K128 current、slim、demand、reuse、sync | 255 | 32,768 | 34,304 + 0 | 2 / 2 | 2 |
| K128 compact、joint、direct、shared | 255 | 32,768 | 33,792 + 0 | 2 / 2 | 2 |
| K64 fast | 213 | 27,648 | 26,112 + 0 | 2 / 3 | 2 |
| semantic 通常 / 診断 | 247 / 250 | 31,744 / 32,768 | 26,112 + 0 / 256 | 2 / 3 | 2 |

K64 の割当は 42 語減ったが実効 occupancy は 12.50% のまま。3 CTA の 18.75%、4 CTA の 25% を狙って上限を強制していない。

## 通常 Event 計測

sweet、Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9.86、GCC 14.3、Release、SM70 のみ。B=1、H=56、D=128、Normal。入力は [4D.1](phase-4d.1-report.md) と同じ固定合成値。混在は 4C.4 A の step 0、block 49 のマスクで fast 41、semantic 15 head。各条件 2 周 warm-up、先頭を 3 つずつ回して各 16 回交互に測定。表は ms の中央値。勝数は通常全尺で同じ round の current より速かった回数。前後込みは変換、指数計算、検査と V 復元、最終出力まで。plan 作成、入出力転送、Profiler 再生は含めない。

[主試験 512 個票](evidence/phase-4d.2/samples.csv) ・ [集計と対応差](evidence/phase-4d.2/summary.csv)。本体は prepared→attended の 3 起動で、早期 return の費用も含めた。4D.1 の 539.749 / 935.487 ms に対して再計測は 539.941 / 935.710 ms。

| 候補 | 734 通常 | 734 混在 | 全尺通常 | TFLOP/s | 勝数 | 通常前後込み | 全尺混在 | 混在前後込み |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 0.476 | 1.026 | 539.941 | 50.867 | — | 582.700 | 935.710 | 980.281 |
| slim | 0.478 | 1.024 | 541.031 | 50.764 | 7 | 584.777 | 935.102 | 979.835 |
| demand | 0.474 | 1.035 | **529.721** | **51.848** | 15 | **573.524** | **926.293** | **970.874** |
| reuse | 0.464 | 1.020 | 532.762 | 51.552 | 15 | 576.029 | 930.762 | 975.746 |
| compact | 0.466 | 1.025 | 540.884 | 50.778 | 9 | 584.696 | 935.627 | 980.352 |
| sync | 0.478 | 1.025 | 550.756 | 49.868 | 2 | 594.738 | 938.132 | 982.729 |
| joint | 0.476 | 1.025 | 549.561 | 49.976 | 0 | 593.667 | 943.025 | 987.559 |
| k64 | 0.558 | 1.079 | 633.065 | 43.384 | 0 | 677.092 | 997.082 | 1,041.753 |

短尺の demand は通常で対応差 +0.009 ms、混在で +0.011 ms。通常は中央値同士の大小と同一 round の差の符号が異なる。短尺にも一様な改善があるとは判断しない。

### 4D.2B3　先読みと領域共用の組合せ

demand と reuse は V の最初の読出し方が互いに排他的。共有メモリを節約できた compact とそれぞれ組み合わせ、悪化した sync は使わず [新しい 256 個票](evidence/phase-4d.2/pairs/samples.csv) を採った。[追加セッションの集計](evidence/phase-4d.2/pairs/summary.csv)。current と demand は主試験と同じ GPU オブジェクトを再リンクした。

| 候補 | 全尺通常 ms | TFLOP/s | 勝数 | 通常前後込み ms | 全尺混在 ms | 混在前後込み ms |
|---|---:|---:|---:|---:|---:|---:|
| current | 539.449 | 50.913 | — | 583.228 | 933.219 | 978.064 |
| demand | 529.107 | 51.908 | 16 | 572.913 | **926.377** | **971.044** |
| direct = demand + compact | **527.728** | **52.044** | 16 | **570.929** | 926.712 | 971.437 |
| shared = reuse + compact | 534.322 | 51.402 | 11 | 577.563 | 932.577 | 977.104 |

**速度首位は direct**。現行比 2.17% 短縮。ただし demand との通常の中央値差は 1.38 ms、対応差の中央値は −2.07 ms、12/16 回の勝ち。混在では 7/16 回にとどまった。demand は両セッションで安定し、既存の PV API をそのまま使え、shared の寿命に新しい前提を足さずに済む。推奨順位は demand、次点 direct。reuse と shared は選外。K64 は全尺通常で 17.25% 遅く、短尺でも逆転せず、追加最適化には進まなかった。

[主試験](evidence/phase-4d.2/environment.json) と [追加試験](evidence/phase-4d.2/pairs/environment.json) の計 700 標本で SM 1,230～1,380 MHz、メモリ 877 MHz、54～73 ℃。通常計測の GPU 全体のピーク標本は 8,318 / 8,254 MiB。常駐クライアントを含むセッション単位の標本で、個々の kernel が確保した量には分解していない。全候補が同じ plan と GPU バッファを使い回し、要求 scratch は 734 行 95,042,816 B、全尺 4,007,531,264 B、追加 0 B。比較用二重出力や FP64 参照は計測区間に置かない。

## Nsight Compute での内訳

[主試験 96 起動](evidence/phase-4d.2/counters.csv) ・ [集計](evidence/phase-4d.2/counter-summary.csv)。通常 full の 3 回の指標別中央値。DRAM は十進 GB、時間は profiler 内の ms、Tensor は elapsed、occupancy は active 基準のピーク比。Long、Short、BAR は long/short scoreboard と barrier の stall %、eligible は scheduler の active cycle 当たり。混在は 1 回。各試行の replay 回数は Event の反復数に含めない。

| 候補 | ms | Tensor % | occupancy % | L2 % | DRAM 読 / 書 GB | Long | Short | BAR | eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 543.11 | 47.29 | 12.50 | 82.65 | 72.65 / 0.896 | 7.96 | 12.05 | 4.43 | 0.68 |
| slim | 542.08 | 47.39 | 12.50 | 83.91 | 69.83 / 0.897 | 7.91 | 12.08 | 4.44 | 0.68 |
| demand | 526.27 | 48.04 | 12.50 | 96.42 | 11.54 / 0.898 | 8.45 | 12.00 | 4.71 | 0.70 |
| reuse | 542.86 | 47.40 | 12.50 | 85.78 | 71.27 / 0.897 | 7.94 | 12.45 | 4.49 | 0.68 |
| compact | 543.71 | 46.85 | 12.50 | 79.58 | 75.73 / 0.896 | 8.13 | 11.71 | 4.42 | 0.68 |
| sync | 559.95 | 46.46 | 12.49 | 76.27 | 111.44 / 0.896 | 10.23 | 11.22 | 3.88 | 0.66 |
| joint | 547.51 | 46.88 | 12.50 | 78.92 | 87.37 / 0.897 | 8.73 | 11.77 | 4.11 | 0.68 |
| k64 | 628.98 | 39.44 | 12.50 | 97.64 | 10.26 / 0.898 | 12.19 | 15.11 | 6.55 | 0.65 |

demand では DRAM 読出しが大きく減ったが、long と barrier は少し増えた。CTA 間で K/V の同じ範囲を再利用しやすくなった可能性がある。発行順や個別 CTA の時系列は未取得で、V の寿命だけで L2 の変化を説明できるとは限らない。sync は同期待ちを減らしても長い依存待ちと読出しが増える。K64 はさらに L2 が高くても Tensor 稼働率が落ちた。

shared の conflict 中央値（load / store / atomic、百万件）は current 8.72 / 1,171.72 / 346.42、compact 8.92 / 1,183.68 / 347.40、demand 8.62 / 1,169.25 / 315.48、k64 8.46 / 1,185.90 / 735.28。領域の共用だけで衝突は解消しない。K64 の atomic は最大値更新が倍になることと整合する。全カーネルのカウンタから個々の命令の責任割合は推定しない。

全尺の論理仕事量は 4R²HD = 27.46498048 TFLOP。実命令は K128 の 242 tile × (QK 256 × 4 + PV 256 × 4)、K64 の 484 tile × (QK 128 × 4 + PV 256 × 2) が 1 warp 当たりで等しい。4 warp × 484 query tile × 56 head で **53,732,704,256 HMMA** を両者で確認。今回の長さでは両方とも実質 30,976 × 30,976 行相当で、論理量を約 0.168% 上回る。動的 warp 命令は current 115,898,847,324、demand 115,822,197,212、k64 134,219,892,536。K64 は softmax、rescale、同期の回数が増え、総命令が 15.8% 多い。非担当分も含め、計測した local 命令数は 0。

[追加セッションの 48 起動](evidence/phase-4d.2/pairs/counters.csv) と [集計](evidence/phase-4d.2/pairs/counter-summary.csv) でも、全尺通常の L2 は current 84.01%、demand 95.59%、direct 97.68%。DRAM 読出しは 64.74 / 10.97 / 10.64 GB。demand と direct は動的命令数が同じで、Tensor は 48.03 / 47.83%、long は 8.66 / 8.47%、eligible はともに 0.70。共用による 1～2 ms の差を単独の指標には帰属できない。

## 4D.2E　指数補正と全体への寄与

[leaf.cu](../../../native/src/kernels/attn/compat/leaf.cu) の semantic は head の Q/K フラグと policy を読み、admission、通常 head と診断要否で CTA 全体が早期 return する。担当時は GQA の対応、active、prefix、causal、重みを検査する。各 score で scale の仮数に Q/K 行指数と scale 指数を組み合わせて ldexpf で復元し、bias を加えて有限性を検査する。V の head 指数は正規化後に使う。診断時は確率の丸め誤差と V peak から precision_loss を判定するため、通常 head の診断用計算も起き得る。出力の二重書込みはしない。

主試験の全尺混在 current の replay で full 0.045 ms、mixed_full 396.69 ms、semantic 533.74 ms。semantic の Tensor は 12.24%、long 35.10%、eligible 0.36、L2 98.35%。demand では後 2 本が 383.79 / 533.39 ms。全て通常の current で空の semantic は 0.115 ms、HMMA 0。15 head 混在の時間を全 block に当てはめない。

[4C.4 の経路](evidence/phase-4c.4/routes.csv) と [block 時間](evidence/phase-4c.4/blocks.csv) を [再集計](evidence/phase-4d.2/semantic.csv) した。主 seed A では 22,400 head 中 168（0.75%）、400 block 中 24 回。45 / 48 / 49 に 28 / 16 / 124 head が集中し、semantic 時間は順に 1.121 / 0.697 / 4.513 秒。残り 376 回は計 0.055 秒。合計 6.385 秒は通常版 wall 452.705 秒に対し約 1.41% に相当する。B / C の Dense 100 回はどちらも 41/5,600 head、6 block、semantic は 1.559 / 1.564 秒。別 seed の A / C は 165 / 39 head。観測版と通常版の違いがある。仮に semantic の時間だけを半減しても A 約 3.19 秒、B / C 約 0.78 秒。今回は複雑な全面改修を見送る。

## 数値品質

### 同値性・構造

[主試験の境界](evidence/phase-4d.2/edges.csv) ・ [短尺と全尺](evidence/phase-4d.2/shapes.csv) ・ [実モデル](evidence/phase-4d.2/real.csv) ・ [追加試験](evidence/phase-4d.2/pairs/)。4D.1 の 35 ケース × Normal / Strict / Diagnostic × 7 候補 = 735 比較を踏襲した。主試験は K128 の 630 と K64 の 105 に分かれる。さらに V 単独の補正と PV 用 7 条件を足し、主試験 903、追加試験 387 比較。K128 は demand の再測定を含む **1,161 比較、全てビット不一致 0 語**。K64 の 129 比較でも status、scale、比較対象の scratch、補正 head、fast 非対応時の出力に構造的不一致はない。

- R=0/1/63/64/65/127/128/129、B=2、Q 領域再利用、GQA 6:2、2 segment、prefix 5 行と空、causal、長さ、重み、全 mask、負の重み、NaN/Inf、微小値と変換損失。NaN と −∞ もビット比較。FP16 Q/K/V と指数、内部出力、V 復元後の FP32、自然対数 LSE、admission と warnings を検査した。
- 合成通常は全 policy で成功。混在と v_only は Strict admission=64、Diagnostic warnings=64、Normal は両方 0。保存済み step 2 / 7 × block 0/24/40/45/48/49 × head 0/27/55 の全 30,950 行は 3 head ずつ 12 ケース。全保存指数と一致。12 ケースとも既存の Strict 80、Diagnostic 80（16 conversion_loss + 64 precision_loss）、Normal 0 を維持した。実モデルの 56 head 一括再生ではない。
- K64 では全尺通常 Normal の 221,849,600 出力語中 220,757,007 語、LSE 1,733,200 語中 804,307 語が現行と異なる。K64 は同値候補に含めない。

### 元入力と実 operand の区別

[独立参照](../../../scripts/volta/dense/reference.cu) ・ [判定](../../../scripts/volta/dense/quality.h) ・ [2,688 個票](evidence/phase-4d.2/quality.csv) ・ [要約](evidence/phase-4d.2/quality-summary.csv)。Normal、全 query × 全 key。1 head ずつ 1,024 query に分け、FP64 DGEMM の QKᵀ / √128、全列の最大値を一度引いた exp、FP64 加算と自然対数、正規化後の FP64 PV を計算した。raw は元の FP32（保存データは変換済み FP32）、operand は実バッファの half を Q/K 行・V head 指数で復元。変換だけの差と現行対 K64 も記録した。[CPU 再計算](evidence/phase-4d.2/audit.csv) は復元後または raw の行列から、実モデル全 head と各合成の先頭 head の端・境界を含む延べ 930 行を全 key と照合。分母 max(1, |CPU|) での最大差は 4.62×10⁻¹³ 未満。

全 448 群、延べ 4,672,056 query 行。実モデルは各 head の engine 順 text 180、audio 470、video 30,240、sheet 60 の別群とした。通常域の条件は相対 L2 ≤0.002、cosine ≥0.99999、最大絶対差 ≤0.01×max(1, 参照ピーク)、自然対数 LSE 最大差 ≤0.01 の全て。[FP32 表現限界の分類](pv-numerical-contract.md) を維持。以下の絶対差は各群で max(1, 参照ピーク) で割った後の最大。非有限は全比較 0。

| 実モデル 144 群 | 未達 | 相対 L2 最大 | cosine 最小 | 絶対差の比 最大 | LSE 最大差 |
|---|---:|---:|---:|---:|---:|
| operand → K128 | 0 | 0.00112779 | 0.999999566 | 0.001756 | 0.004204 |
| operand → K64 | 0 | 0.00112783 | 0.999999566 | 0.001755 | 0.004204 |
| raw → K128 | 11 | 0.00490067 | 0.999987992 | 0.023817 | 0.573854 |
| raw → K64 | 11 | 0.00490067 | 0.999987992 | 0.023817 | 0.573854 |

raw で未達の群は双方同じ。block 45 の 10 群、step 7 block 48 の 1 群。raw → operand だけでも最大相対 L2 0.004903、LSE 0.576797。現行 → K64 の実モデル最大相対 L2 は 0.00002625、LSE 差は 0.00001144。この区分の結果から、以前の別判定単位での block 49 raw / row / LSE や Refiner Strict の未達が解消したとは判定しない。全尺通常合成 56 群の operand 最大相対 L2 は K128 / K64 で 0.00015031 / 0.00015030、LSE は 2.38×10⁻⁶ / 3.11×10⁻⁶ 以下だった。

### tile 境界と PV 丸めの反例

[試験入力](../../../scripts/volta/dense/bench.cpp) は 129 行、Q の先頭成分は 8、未指定 K の先頭成分は −32。他の成分は 0。0 始まりの key 64 に新しい最大がある。差のない行を複製した制御入力で出現確率は推定しない。

| 入力 | K128 相対 L2 | K64 相対 L2 | 判定 |
|---|---:|---:|---|
| round | 0.000404 | 3.05×10⁻⁷ | 両方合格 |
| vanish | 1（D） | 2.26×10⁻⁷ | 現行で消える微小寄与を K64 が保持 |
| cancel | 0.001802 | **0.292649** | K64 の新規未達 |
| split | 0.434589 | 0.292649 | 双方で既存と同種の未達 |

vanish は K₀=−25.5、K₆₄=0、V₀=1。現行では最大に対する相対重み約 1.48×10⁻⁸ が half 変換で 0 になる。K64 は最初の tile で重み 1 を使ってから FP32 で rescale する。逆に cancel は K₀=0、K₁=−2⁻¹⁰、K₆₄=0.4921875、V₀=1、V₁=−1。K64 は 1 と約 0.999310 を先に half に丸めて引く。K128 は両方に約 0.706078 を掛けた縮尺で丸めて引く。近接した重みの差に丸めが効き、LSE が合っても出力の相対誤差が増える。split は K₆₄=1。この挙動は入力依存で、更新回数だけでは優劣を決められない。

zero は全零の B、rnzero は RN32 が全零の C。subnormal は非零の最小 FP32 で A として評価。全て両方合格。D の全消失を C に拡張せず、k15、閾値、strict 条件も変更していない。

### 実機回帰

[主検査](evidence/phase-4d.2/checks.log) ・ [追加検査](evidence/phase-4d.2/pairs/checks.log) ・ [component](evidence/phase-4d.2/oracle.csv)。CPU 13/13。両シリーズの全 12 回の実行で既存 component 各 49 行、対応済み eager / Graph 一致、再計画、policy 切替を検査。K128 は suite 出力ログも同一。各バイナリで 65 行通常・混在 × 全 policy の focused memcheck / initcheck / racecheck / synccheck はエラー・hazard 0。全尺には Sanitizer を適用していない。`check_spills.py --strict-hot --all` は SM70 の主 39、追加 31 エントリで spill 0。固定 checkout はビルド前後とも clean。

## 短縮見込みと停止点

[主試験](evidence/phase-4d.2/projection.csv) ・ [追加試験](evidence/phase-4d.2/pairs/projection.csv)。同一セッションでの通常全尺の中央値差 Δ ms に、Dense の回数 N から補正 head 数 S / 56 を引いた値を掛け、1,000 で割る。主 seed の Dense は 400 − 168/56 = 397 回相当、Spark 併用 B/C の warm-up は 100 − 41/56 ≈ 99.27 回相当。速度差が fast head 数に比例する近似で、混在の固定費、後半の Spark 300 回、Refiner、ほかの工程は固定した。

| 主 seed での試算 | 400 / 100 回一律 秒 | Dense 単独 本体 / 前後込み 秒 | Spark 併用 本体 / 前後込み 秒 |
|---|---:|---:|---:|
| demand 主試験 | 4.09 / 1.02 | 4.06 / 3.64 | 1.01 / 0.91 |
| demand 追加試験 | 4.14 / 1.03 | 4.11 / 4.10 | 1.03 / 1.02 |
| direct 追加試験 | 4.69 / 1.17 | 4.65 / 4.88 | 1.16 / 1.22 |

前後込みの揺れがあるため、両列を足し合わせない。実生成での短縮は未測定。独立 L0 の改善から Spark 後半や動画品質への影響は判断できない。

1. 技術レビューでは、変更箇所が少ない demand を第一候補、共有領域の制約を許容できる場合は direct を第二候補とする。固定 1Cat へ直接変更を入れずに維持する費用も考慮する。K64 の演算順変更を製品に持ち込まない。
2. 4D.3 が承認された場合には、現行と demand の両方を対照に置き、K/V pack、逆変換、追加 scratch、ピーク VRAM 込みで評価する。demand では DRAM 読出しが既に小さい。全尺通常で 1 ms 短縮しても Spark 併用で約 0.10 秒にとどまるため、利益が準備時間や変動を超えなければ見送る。
3. **4D.2 の独立検証で停止する。** 製品採用、4D.3 の開始は ChatGPT の技術レビューと依頼者の承認を待つ。
