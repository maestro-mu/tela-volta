# Phase 4F.1B　H3 DiT の W4A16 製品統合

2026年12月16日。対象は `maestro-mu/tela-volta` の `feature/volta-optimization`。技術レビューと依頼者承認を終えた [4F.1A](phase-4f.1a-report.md) の `a6666401da57799fdaba54009a2f1dbb50149219` から実装した。**4F.1B は技術レビュー・依頼者承認待ち**。[手順・実行版・入力 hash](evidence/phase-4f.1b/README.md) と [実測表](evidence/phase-4f.1b/summary.csv) を添付する。

## 結論と適用範囲

V100 で、main 50 block を W4A16、Refiner を W8A16、Condition projection を W16A16 とする組合せを既存 H3 Pipeline に接続した。全常駐時の重み領域は **8.5625 GiB 減**。主積は **77.71～82.91 TFLOP/s**、W8 比の最大追加 scratch は **4.328 MiB**。全尺相当の射影時間差は **+10.12 秒**と見積もる。別途、checkpoint 検査が1回につき約0.48秒増えた。

既存 Eros-Max INT8 から試作したのは **block 0 の4射影だけ**。同じ W4 重みで FP64 と比較した block 出力の相対 L2 は 0.0095～0.0099%。W8 と W4 をそれぞれ FP64 で計算した差は 2.80～2.98% に達した。次の評価で特に確認すべき点は、再量子化の差が層と step を通じてどう積み重なるかである。

残る49 block の4射影には同じ形状のゼロ code とゼロ残差、正の scale を用いた。非量子化パラメータ、Refiner、Condition は原本からコピーした。全50 block を通る試験は配置・制御・解放の検証に限る。原本と固定入力2点は [使用前](evidence/phase-4f.1b/inputs.sha256) と [使用後](evidence/phase-4f.1b/verified.log) で SHA-256 が一致した。新規モデルの取得、全層再量子化、全尺生成、映像・音声の品質判定、他アプリとの共存試験は実施していない。

## 実装と切戻し

- [CLI](../../../native/apps/tela/cli.h) では対応する単一ファイルに `--checkpoint <packed.safetensors> --quant dit=w4a16` を指定する。[C API](../../../native/include/tela/engine.h) では `tela_open` または `tela_set` の文字列配列に `checkpoint=<path>` と `quant=dit=w4a16` を渡す。ABI は変更していない。実行表示は `W4A16`。ファイル名からの自動選択は行わない。
- [能力検査](../../../native/src/gpu/capability.cpp) と [H3 側](../../../native/src/models/h3/pipeline/volta.cpp) で SM70、統合済み backend、INT4 格納、W4A16 指定を照合し、実際のロード時にも再確認する。W4A4/W4A8 の option は代用できない。Ref2VA は従来の INT8 text、Graph off、CFG1 の制約を維持。Spark も eager 限定。
- 従来形式の選択と既定値を維持した。切戻しは元の Eros-Max INT8 と `--quant dit=int8` を対で指定する。W16A16 は対応する元の浮動小数点 checkpoint と `--quant dit=bf16` を使う。C API では両方を一度の `tela_set` で更新できる。片方だけの不一致は拒否し、以前の有効な設定を保持する。
- [設計](w4a16-design.md) に沿い、既存 Request、Block、WeightStorage、Arena、Workspace、cuBLASLt を再利用した。`ProjectionFormats` が main、各 Refiner、Condition を別々に保持する。W4 専用の Pipeline、常駐展開 cache、fusion は追加していない。

### 1. Checkpoint と配置

[loader](../../../native/src/models/h3/checkpoint.cpp) は prefix のない self-contained 1ファイルに限定する。必須 metadata は文字列で `format=tela_w4a4_v1`、`self_contained=true`、`hadamard=walsh`、`symmetric_7=False`、`group_size=256`、`rank=32`。`N` は出力幅、`K` は入力幅。

| main の200射影それぞれに必要な項 | 格納型 | 形状 |
|---|---|---|
| `q_weight` | U8 | [N, K/2]、偶数列が下位 nibble、符号付き −8～7 |
| `w_scale` | F16 | [N, K/256] |
| `smooth_scale` | BF16 | [K] |
| `lora_down` | BF16 | [32, K] |
| `lora_up` | BF16 | [N, 32] |

最後の2項は量子化残差であり、常に必須。ユーザー指定 LoRA は受け付けない。main の任意 bias、norm、入出力、AdaLN、Condition は既存の浮動小数点検査を通す。Refiner には既存の ConvRot 256 INT8 と行別 F32 scale、規定の `comfy_quant` を要求する。全体のテンソル集合、形状、データ範囲の連続性、有限性、scale の正値を確認する。共有 Safetensors parser では重複 JSON キーを拒否し、metadata の型情報を保存する。main の ConvRot 指定や旧 weight の混在は拒否する。ヘッダーに宣言されず数値に焼き込まれた回転は判別できないので、変換元の hash と変換履歴の管理が必要になる。

[不正入力試験](evidence/phase-4f.1b/schema.log) は正常3回と不正44件で期待どおり。5成分の個別欠損・型・形状、非有限値、scale、Refiner/Condition、metadata、重複、重なり、末尾余剰、外部 LoRA、二重変換を含む。モデル不要の [CPU 契約試験](../../../native/tests/volta/contract.cpp) にも各成分と capability の組合せを追加した。

[配置計画](../../../native/src/models/h3/dit_fp32.cpp) と [実配置](../../../native/src/models/h3/dit_store.cpp) は同じ `projection` を用いる。全 block の計画値と実配置を照合し、Ring は既存のスライス転送・ポインタ再配置を使う。[実機の内訳](evidence/phase-4f.1b/layout.log) は次の通り。Ring 欄は mapped と別枠。

| 配置 | main 射影の payload (B) | mapped (B) | Ring (B) | 転送対象 (B) |
|---|---:|---:|---:|---:|
| W8 全常駐 | 19,279,769,600 | 20,208,156,672 | 0 | 20,206,999,648 |
| W4 全常駐 | 10,085,734,400 | 11,014,242,304 | 0 | 11,012,964,448 |
| W4 常駐47、転送3、2 slot | 10,085,734,400 | 10,408,165,376 | 403,473,408 | 11,012,964,448 |

payload 差は 8.56261 GiB。Dense block workspace は 102行で 365,326,592 → 369,353,984 B、734行で 508,032,256 → 512,140,544 B。30,950行は計画値が双方 7,564,058,112 B で他の区間がピークになる。全尺の実測は保留。

### 2. 製品 Linear と数値契約

[FP32 Linear](../../../native/src/nn/f32/linear.cpp) と [CUDA 実装](../../../native/src/kernels/linear/compat/w4.cu) で、`Z = X / smooth`、正規直交 Walsh 変換 `H`（256列ごとに 1/16）、復号後の重み `Q`、down/up を `D,U` として `(Z H) Qᵀ + (Z Dᵀ) Uᵀ + bias` を評価する。主積は row ごとの2冪で正規化し、FP16 Tensor Core 入力、FP32 積和、FP32 出力で指数を戻す。FP32 state を維持する。

packed 重みは射影ごとに同じ一時領域で展開する。QKV と out は Linear 呼出し内の全 chunk で共有し、MLP は既存の chunk ごとの呼出しに従う。残差用には `D / smooth` を rank ごとに正規化し逆の指数を `U` に移す。2回の FP32 GEMM のうち後段で `beta=1` として主積へ直接加算する。中間値は最大 `chunk_rows × 32`。出力全体の複製は不要。

| 数値事象 | Normal | Strict | Diagnostic |
|---|---|---|---|
| 主積の FP16 丸めで相対損失が 0.001 を超える | 継続 | fatal | warning |
| 非有限値、不正 scale、overflow、除算・指数補正で非ゼロが消失 | fatal | fatal | fatal |
| 低 rank 成分や積の下限が FP32 正規数の範囲を下回る | fatal | fatal | fatal |

低 rank の検査は最小非ゼロ絶対値の組合せを使う保守的な判定。ゼロ成分は除く。bias と最終値も有限性を検査する。operation の status は projection 単位で初期化し、全 chunk の情報を残す。集約先とは分離し、前段の失敗を後続の成功で消さない。エラー時は出力を公開しない。

[小規模試験](evidence/phase-4f.1b/small.json) は正常14件、不正30件。4F.1A の入力、独立 oracle、判定基準を維持し、低 rank の途中 underflow、指数境界、NaN/Inf、bias を再試験した。[実サイズ全要素](evidence/phase-4f.1b/exhaustive.json) も含め、4F.1A の数値結果と JSON 値が一致した。W4 の全 388,355,072 要素で形状別相対 L2 は最大 0.00027411。全16条件の Strict status は 0 で、eager と graph replay がビット一致した。

### 3. H3 主要4射影の実サイズ試験

[製品 Linear の全測定](evidence/phase-4f.1b/bench.json) は各形状30サンプルの中央値。全体は準備、主積、指数復元、残差、bias、検査、status 集約を含む。右端は同じ形状の 4F.1A 初回 W4 全体との差。

| 射影 (N×K) | M | 主積 ms | 全体 ms | 主積 TFLOP/s | 全体差 ms |
|---|---:|---:|---:|---:|---:|
| QKV 21504×5376 | 4096 | 11.516 | 15.638 | 82.23 | +0.024 |
| QKV | 2278 | 6.360 | 8.899 | 82.81 | −0.026 |
| out 5376×7168 | 4096 | 3.854 | 5.704 | 81.91 | +0.015 |
| out | 2278 | 2.240 | 3.379 | 78.38 | +0.067 |
| fc1 28672×5376 | 4096 | 15.229 | 20.421 | 82.91 | −0.064 |
| fc1 | 2278 | 8.698 | 11.914 | 80.74 | +0.017 |
| fc2 5376×14336 | 4096 | 8.124 | 10.954 | 77.71 | +0.040 |
| fc2 | 2278 | 4.409 | 6.158 | 79.64 | −0.014 |

[外挿の内訳](evidence/phase-4f.1b/estimate.json) は W4 158.044 秒、同日 W8 147.926 秒。差は +10.118 秒で [4E の Dense 435.748 秒](phase-4e-report.md) に対して約 +2.32%。W4 単独で旧試験の初回と比べると +0.023 秒、旧再測定と比べると +1.410 秒。計測間の揺れを含む。4F.1A の主積 77.70～82.44 TFLOP/s、追加 scratch 最大約4.33 MiB と同程度で、fusion に進む根拠となる大きな低下は見られなかった。

外挿は射影処理だけを対象とする。[ページキャッシュが温まった状態のファイル open と形式検査](evidence/phase-4f.1b/admission.log) は1回 warmup 後、交互に5回測った中央値で W8 9.653 ms、W4 487.322 ms。W4 は浮動小数点成分全体の有限性まで検査する。設定確定時と実ロード時に各1回検査する場合、差の合計は約0.96秒。この費用や転送、Attention、Text Encoder、VAE の差は +10.118 秒に含まない。

### 4. Eros-Max の代表射影

既存の `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` を読取専用で使用。原本が持つ ConvRot 256 を確認し、INT8×行 scale を FP64 に戻して一度だけ逆回転した。102行の T2VA 入力から列別 RMS と重み列の絶対最大値の比を求め、中央値で正規化した平方根を [0.25, 4] に制限して BF16 の smooth にした。smooth 適用後に seed 70410～70413、余分な16列、べき反復2回の randomized SVD で rank 32 を取り、BF16 化した因子の積を引く。残りを Walsh 変換し、各256列で `max(max/7, −min/8)` を half の正値範囲に収め、保存する scale で丸めて pack した。これは1 block の実験条件である。

[射影ごとの結果](evidence/phase-4f.1b/projections.json) は W8 の FP64 block で得た各射影入力を一度 FP32 に丸め、同じ入力を全方式に与えた。実装差の参照は同じ packed W4 の FP64、再量子化差の参照は元の W8 の FP64。いずれも相対 L2。時間は製品 W4 Linear の中央値。

| 射影 | W4 実装差 | 再量子化による出力差 | 逆変換後の重み差 | ms |
|---|---:|---:|---:|---:|
| QKV | 0.00013105 | 0.05830 | 0.12967 | 1.577 |
| out | 0.00015445 | 0.06626 | 0.13908 | 0.601 |
| fc1 | 0.00016562 | 0.07430 | 0.13435 | 1.947 |
| fc2 | 0.00011723 | 0.05106 | 0.26983 | 1.012 |

4本とも Strict status は 0、graph replay はビット一致した。重み差が最大の fc2 と、出力差が最大の fc1 は異なる。重みだけを基準に calibration を決めると、実際に通る activation の影響を見落とす。

### 5. 代表 block の統合試験

[独立 FP64 参照](evidence/phase-4f.1b/eros.py) は同じ block 入力、AdaLN、map、RoPE を使い、norm、Q/K 正規化、回転、softmax、Attention、gate、SwiGLU、残差加算を含む全出力を検算した。[数値](evidence/phase-4f.1b/blocks.json) と [W8](evidence/phase-4f.1b/w8.log)・[W4](evidence/phase-4f.1b/w4.log) の実行時間を示す。実装差は各自の FP64 参照に対する相対 L2、再量子化差は FP64 同士、合計差は GPU 同士。各列を足し合わせることはできない。

| 保存入力 | 出力要素数 | W8 実装差 | W4 実装差 | 再量子化差 | 合計差 | W8 → W4 ms |
|---|---:|---:|---:|---:|---:|---:|
| T2VA 102行 | 548,352 | 0.00008114 | 0.00009479 | 0.027994 | 0.027986 | 5.775 → 5.514 |
| Ref2VA 734行 | 3,945,984 | 0.00008067 | 0.00009915 | 0.029750 | 0.029752 | 14.564 → 14.849 |

T2VA は calibration と同じ入力、Ref2VA は別入力。W4 実装の最大絶対差は順に 10.53、5.84、再量子化の最大絶対差は 970.97、1,642.45。平均的な相対差だけでは局所の差を判定できない。

Diagnostic の fatal は Linear、Attention、epilogue のすべてが 0。警告の OR は両方式・両入力とも 82（2、16、64 の合成）。Refiner を含む集計であり、各発生箇所や Strict での block 全体の成功は確定できない。低 rank の下限検査は全 policy で fatal に残したまま、試した実射影・block に過剰拒否はなかった。未試験の49層と全 step での発生率は未確定。

### 6. 回帰とライフサイクル

| 試験 | 観測結果 |
|---|---|
| [CPU](evidence/phase-4f.1b/cpu.log)・[GPU L0/L1](evidence/phase-4f.1b/gpu.log) | 各13/13、skip なし。既存 W8A16/W16A16、Ref2VA、Graph、Spark、統合試験を含む。W16 は既存の合成重みで検査。初回は Windows 由来の CRLF で tokenizer fixture が不一致となり、実験用コピーをリポジトリの LF に戻して再実行した。 |
| [同じ binding での復旧](../../../native/tests/volta/w4a16.cpp) | 総 VRAM を超える Arena の確保失敗、先頭 chunk の非有限値、scale 破損後の sticky status、明示リセット、同じ binding・同じ graph での再実行を検証。正常時と出力一致。workspace 不足、別世代・別 version、領域重複も拒否。 |
| [W4](evidence/phase-4f.1b/life-w4.log)・[W8](evidence/phase-4f.1b/life-w8.log) trajectory | 102行、2 step。Resident/Ring、Graph、cancel、retry、低予算、pin 失敗、再計画。終了後は空き VRAM が基準値に戻り、pin 残留 0。 |
| [Dense/Spark/Reblock](evidence/phase-4f.1b/routes.log) | 734行の Ref2VA 8 step で全常駐と全層 Ring の latent 一致。保存入力を1,394行に拡張した制御用3 step では Dense eager/Graph が一致。Spark は初回と cancel 後の再試行が各50 hit・50 miss、再利用 off は 0 hit・100 miss。Dense に戻して出力が一致。 |
| [C API](evidence/phase-4f.1b/api.log)・[T2VA W4](evidence/phase-4f.1b/c4.log)・[T2VA W8](evidence/phase-4f.1b/c8.log) | 保存 Request で BF16/FP32 text 境界、予算超過、未対応設定、途中 cancel、同じ engine で再試行。Ref2VA で3 block 後の cancel は出力なし。失敗した set 後も400 block 完走し、W4 → W8 → W4 で最初の W4 と一致。参照付き Graph は拒否。 |
| Compute Sanitizer | Linear の [memcheck](evidence/phase-4f.1b/memcheck.log)、[initcheck](evidence/phase-4f.1b/initcheck.log)、[synccheck](evidence/phase-4f.1b/synccheck.log)、[racecheck](evidence/phase-4f.1b/racecheck.log) は error・hazard 0。[block](evidence/phase-4f.1b/block-memcheck.log) と [Ring 配置](evidence/phase-4f.1b/ring-memcheck.log) の memcheck も 0。意図的な OOM は通常 CTest だけで実行。 |
| [SM70 spill](evidence/phase-4f.1b/spills.log)・[W4 内訳](evidence/phase-4f.1b/w4-spills.log) | 284件で hot 0、既存許容 cold 2。W4 は7件とも stack、local、STL、LDL が 0。[style](evidence/phase-4f.1b/style.log) と [perf lint](evidence/phase-4f.1b/lint.log) は strict を通過。 |
| GitHub CI | [feature branch の CI](https://github.com/maestro-mu/tela-volta/actions/workflows/ci.yml?query=branch%3Afeature%2Fvolta-optimization) で push 対象の lint、Linux SM70 build、CPU 試験を確認する。実機試験は sweet の共通 lock 下で実施。 |

通常 CLI で同じ短尺 Ref2VA 保存 Request を2回実行した。`profile_mem.py` の PID 単位の値で、両方式とも swap、VRAM leak、孤児 process は 0、warm write は 0.16 MB。

| 方式 | wall 秒（初回 / 2回目） | 2回目の peak RSS (MB) | peak VRAM (MiB) |
|---|---:|---:|---:|
| [W8 原本](evidence/phase-4f.1b/memory-w8.json) | 8.429 / 8.472 | 19,730.87 | 20,092 |
| [W4 試作](evidence/phase-4f.1b/memory.json) | 9.008 / 8.993 | 10,965.86 | 11,328 |

差は 8,764 MiB。保存 Request のため Text Encoder、VAE、最終メディアの生成を含まない。2回の測定だけでは全尺時のピーク削減量や生成時間を決められない。modern GPU、Windows 実機、新規の W16 実モデル、raw 入力からの全経路は未評価。

## 4F.1C 向けの手順案（未着手）

1. 承認後に原本の SHA-256、変換コードの版、乱数 seed、calibration と検証用の別入力、比較する設定と許容基準を固定する。原本は読取専用で保持し、出力先は別の新規ファイルとする。
2. W8 の同じ trajectory で層・射影・step 別に入力統計を収集する。今回の平滑化と rank 32 の手順を出発点に、特に fc1 の出力差、fc2 の重み差、最大絶対差と外れ値、低 rank の最小非ゼロ積を確認する。
3. 射影単位で元の ConvRot を一度だけ解き、smooth、BF16 残差、Walsh、group 256 の F16 scale、signed INT4 の順で保存する。丸め後の因子と scale で復号を照合し、全200射影の由来を変換台帳に残す。Refiner、Condition、その他の非対象テンソルは原本と照合する。
4. 仮ファイルを閉じて再読込し、全 schema と hash、配置、各層の FP64 対照、同じ入力での W8 との差、途中状態、警告と拒否数を検査する。途中失敗したファイルは採用しない。元の checkpoint と設定での復旧も確認する。
5. 全層での短尺比較を経て、固定した T2VA・Ref2VA の同条件全尺で Dense、Spark＋Cache、stage ごとの時間・ピーク・最終 latent・動画と音声の品質を評価する。数値結果と依頼者の視聴判定を別々に記録する。4F.1B の結果だけで採否は決めない。
