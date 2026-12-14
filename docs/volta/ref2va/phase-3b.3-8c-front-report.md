# Phase 3B.3-8C 前半　H3 の重みと実行領域の共通化

**2026年12月14日追記**　依頼者は C1〜C3 を承認した。全尺約 450 秒に対する約 2 秒の増加を許容し、[性能判定](#性能判定)は合格とする。後続は [C4〜C6 の報告](phase-3b.3-8c-back-report.md)を参照。以下の判定と引き継ぎは前半の提出時点の記録である。

2026年12月14日。通常の CLI と C API から使う H3Pipeline の内側で、重みの検査、配置、所有と状態バッファを共通化した。固定モデルの Refiner は INT8 のまま使い、文章・DiT の状態は FP32 を維持する。短尺と全尺の出力は一致した。

- 対象は `maestro-mu/tela-volta` の `feature/volta-ref2va`。開始は `b97dea8671e284a3518f3592e634aba8ba48c8f1`、[製品コード終端](https://github.com/maestro-mu/tela-volta/commit/1fc1f08c811e39e767659bb26290aa44a08429c3)は `1fc1f08c811e39e767659bb26290aa44a08429c3`。[差分](https://github.com/maestro-mu/tela-volta/compare/b97dea8...1fc1f08)と[再現手順・証拠](evidence/phase-3b.3-8c-front/README.md)を参照。
- [検証記録の終端](https://github.com/maestro-mu/tela-volta/commit/25f9f2664243888fe0318d0893cde305fc8f3281)は `25f9f2664243888fe0318d0893cde305fc8f3281`。続く報告書と計画4件の更新が今回の提出終端で、製品の再変更はない。
- 8B 製品終端は `fd4922ed6d7e7f0dcbd0f38db5aed716b782b84d`。本家 API の比較基準は `f4f5c6826248d4812e9b5c1dc8a3da10e865e13b`。入力・過去の実測は [8A](phase-3b.3-8a-report.md) と [8B](phase-3b.3-8b-report.md) に帰属する。

## 何を変えたか

8B では Pipeline は一つになったが、SM70 は投影の寸法を手書きし、trajectory が別に変換配列と転送先を管理していた。標準の Refiner は既定で BF16 に展開する。これを固定モデルにそのまま適用すると Refiner の codes だけで 735 MiB が 1,470 MiB になる。保存形式、実行形式、活性の型を別に決め、共通の配置処理に渡すようにした。

| 変更 | 実装と確認点 |
| --- | --- |
| C1 `c41fa90` | [linears_for](../../../native/src/models/h3/dit_linears.cpp) が key と寸法を供給。[stored_formats](../../../native/src/models/h3/checkpoint.cpp) を設定時と実ロード時に呼び、保存済み Request や診断経路でも再検査する |
| C2 `a917b69`、`da0a41c` | [ProjectionFormats、Weights、WeightStorage](../../../native/src/models/h3/dit.h) と [detail::Load](../../../native/src/models/h3/dit_weights_internal.h) に形式、重みの view と所有を集約。[dit_store.cpp](../../../native/src/models/h3/dit_store.cpp) に既存の保存形式での転送、再配置と Ring 供給を抽出 |
| 配置 `da68979`、`e140437` | 共通の `plan_blocks` と `place_dit_blocks` に常駐数決定の前後を分離。[dit_fp32.cpp](../../../native/src/models/h3/dit_fp32.cpp) から固定常駐数、厳密な変換、診断用の供給元を指定 |
| 接続 `050b9b9`、C3 `17fca95` | [trajectory](../../../native/src/models/h3/trajectory.cpp) の重みを切り替え、[状態と Slots](../../../native/src/models/h3/dit_sampler_internal.h) の型、形状、寿命を共有。演算の順、更新式、progress の通知位置を保持 |
| 寿命と検査 `302234a`、`c344f82`、`232ad6c`、`4d909fb` | 退避時の連続した転送元にも指定の staging を適用。転送失敗の試験、Modern の AdaLN 変換のリンクを追加。診断用 Refiner の転送完了時に pin を解放 |
| 削除 `c8f66d2` | 旧版との重み実体、短尺4条件の中間値、常駐数変更、予算、失敗・再試行と解放の照合後、未使用の `TensorData`、`Upload`、`WeightOffset`、`BlockData` と関連 include を削除。製品・診断・テストの参照なし。削除後に再ビルドして全尺を計測 |
| 配置時期の調整 `712283b`、`1fc1f08` | 全尺でロード時間の増加が見つかったため、`Heap::reserve_slice` で view を確定してから `grow` する順に変更。末尾退避時の境界を維持。最後はコメントのみ整理。再度短尺・全尺を検証 |

### C1　保存形式と実行形式

固定 Eros-Max v1.0 orthfix INT8 の実測。主ブロックは全200本で同じ形式、Refiner は各ブロックの4本ごとに形式を決める。condition は独立して検査する。

| 群 | ファイル | SM70 の実体と使用箇所 |
| --- | --- | --- |
| 主50層 × 4、Refiner 2層 × 4 | I8、各行 F32 scale、ConvRot 256 | codes と scale を直接利用。W8A16。Refiner 退避でも codes 合計 770,703,360 B |
| condition_proj | BF16、5376 × 5120、BF16 bias | BF16 の行列と bias を保持。W16A16、入力と出力は FP32 |
| block と head の AdaLN | BF16 | 行列は BF16、bias は `checkpoint::adaln_bias` で BF16 に最近接偶数丸め後 FP32。テーブル、逆周波数は FP32 |
| Norm、patch、映像・音声 head | BF16 | Norm と投影行列は BF16。patch と出力の bias は FP32 |

[共通の形式検査](../../../native/src/models/common/checkpoint.cpp)は shape、dtype、ConvRot の JSON と group を確認する。Volta は従来の量子化メタデータのバイト列と F32 [rows,1] の正値・有限性を要求し、裸の root のみ受理する。Modern の `check_linear` には従来の JSON 解釈と別の root・overlay 解決を残した。既存の形式選択以外は追加していない。W4A16、LoRA 等の対応範囲は変わらない。

[異常系](evidence/phase-3b.3-8c-front/invalid.py)は固定入力のヘッダーから作った疎ファイルで実際の loader を呼ぶ。欠落、shape、bias、負・ゼロ・NaN・Inf scale、group、再直列化した JSON、condition の余分な量子化情報、主・Refiner の混在、余分な層や不正な番号、prefix、overlay を予算判定より先に拒否した。最後の例は block 49 の Norm に Inf を入れ、主ブロックの配置中に失敗させた。最初の検証では Heap の物理確保後、最終版ではアドレス予約後・物理確保前に当たる。20例とも理由、前後の VRAM と pin を確認し、同じプロセスで正常モデルの全 view を再照合した。

### C2　所有と重み実体

| 旧 trajectory の責務 | 現在の担当 |
| --- | --- |
| `Upload::add/raw/linear`、変換値と copies | `detail::Load`、`Conversions`、`upload<T>`、`load_stored_linear → upload_linear_stored`。無変換の Modern `load_linear` と共有 |
| `WeightOffset::bind`、`BlockData::bind` | `Weights` 内の `linear::Weight` と Block。共通の `load_non_block_weights`、`load_refiner`、`place_dit_blocks` で配置。退避先では `rebase_block/linear` を使用 |
| 固定領域、50層分の配列、tail の供給元 | Model の共通部分 `WeightStorage` が Heap、Arena、Weights、Pieces、pin を所有。標準 Model は `DitModel<__nv_bfloat16>` を継承し、SM70 は render 内に `DitModel<float>` を持つ |

`linear::Weight` は借用 view。完了した Model だけを呼出元へ返す。転送元の Safetensors と変換配列は最終イベントまで生存し、転送中の例外では `StreamSyncGuard` が破棄前に待つ。tail の借用は Heap にファイルの共有所有権を渡す。同期的にホスト領域へ複写した変換値は直ちに破棄する。Refiner の診断用 pin は転送完了後に解放し、最大値を別に記録する。Modern は既存の `load_refiner_pinned` と `materialize_bf16_linear` を使い、常駐・退避・見積りのいずれにも同じ BF16 計画を渡す。

旧版と共有版を別プロセスで読み、bind 後のポインタから論理 tensor ごとに D2H して SHA-256 を取った。**740件、20,206,999,648 B** の名前、型、行列寸法、長さ、全バイトのハッシュが一致した。対象は全208本の codes と scale、condition、bias、Norm、AdaLN、patch、head、テーブル、逆周波数。アドレスと padding は比較に含めない。[全件](evidence/phase-3b.3-8c-front/views.tsv)と[実行別の照合](evidence/phase-3b.3-8c-front/views.log)を参照。

### C3　配置、状態、再計画

| 内訳 | バイト | 範囲 |
| --- | ---: | --- |
| 固定分 | 99,834,112 | 全層の AdaLN を含み、最終 Refiner Norm も固定 |
| Refiner と condition | 826,295,808 | 診断時に一括退避できる領域。通常は固定分と合わせて 926,129,920 B |
| 主ブロック1層 | 385,617,408 | codes 385,351,680、scale 243,712、Norm 22,016 |
| 50常駐、256 B 整列後 | 20,207,000,320 | 旧版と同量。テーブル 224 B、逆周波数 192 B、映像・音声 bias 各128 B の計672 B を加算 |
| VMM マッピング | 20,208,156,672 | Heap 末尾を実機の割当単位に切り上げ。上段との差 1,156,352 B は転送しない |

通常は全50ブロック常駐、Ring なし。SM70 の `plan_dit_residency` は `vram::pick` に固定した候補を渡す。外部利用を引いた cap と空き容量の小さい方から既定 1 GiB を残し、Heap、Arena の Slots peak、scratch、Ring が収まらなければ拒否する。自動退避や入力縮小は行わない。標準の自動選択、分岐重み、graph cache は Modern のまま。診断用の 49/47 常駐では Heap の未マップ側を供給元とし、Ring は1枠 385,617,408 B、2枠 771,234,816 B。常駐 AdaLN を再転送しない。

`layout_state/hidden/head` に `DitShape` と型別の `DitBuffers` を渡す。Volta では FP32 の文章入力領域を投影後の Refiner 出力に再利用し、hidden を BF16 と二重に置かない。RoPE は従来の BF16。FP32 の `prepare_dit_plan` は condition の `nn::Ctx::measure` と Refiner・主ブロックの必要量を照合し、Attention、MLP、A16 用の共通 Workspace の実確保量を検査する。実行ループに追加の確保、コピー、同期はない。

Graph は同じ render 内で束縛済みの常駐 Block が所有する。FP32、形式、shape、device、stream、chunk、実アドレス、重みと配置の世代、行対応はその寿命内で固定する。世代番号の同じ別 render や別 Model へ cache を持ち越さない。対応済みの診断 fixture で eager と graph、常駐数変更後の再作成、chunk 半減後の再計画を検査した。Ref2VA と res_multistep の Graph は既存どおり拒否する。

`StepHistory` と `step_sampler()` を維持した。全尺の生成部は映像と音声で1組 11,672,320 B、NFE は各8。LCM は途中 noise が host 7組、GPU 1組、履歴0。res_multistep は途中 noise が両方0、履歴1組。参照は生成部と別に保持する。最終 X0 の通知位置、音声を trajectory で4で割って補正済みのまま復号する契約も維持した。

## 回帰結果

sweet、Tesla V100 PCIe 32 GiB、driver 580.196.07、CUDA 12.9、GCC 14、SM70-only Release。固定入力は [7 の SHA-256](evidence/phase-3b.3-7/inputs.log) で再確認した。Ref2VA は赤いマグの画像と prompt、seed 703033、T2VA は [青い船](../../../native/tests/fixtures/volta_t2va.txt)、seed 702026。[既存の knots](evidence/phase-3b.3-7/env.sh)、8 steps、CFG 1、shift 12/3、24 fps、Graph・再利用・encode cache は off。異常系や cache 有効試験は通常の速度測定とは別実行。

[短尺](evidence/phase-3b.3-8c-front/short.json) は 320×192、22 frames。旧版とディレクトリ全体を比較した。FP32 文章、参照 latent、packed Request、Refiner 出力、embedding・block 0/24/49・head の既存サンプル、8回分の prediction と映像・音声 latent、該当する履歴、noise と参照、最終 latent を照合した。サンプル検査と全行の外部 oracle は区別する。圧縮前 RGB24、raw PCM と MP4 も一致。表はハッシュの先頭12桁で、判定には全桁を使った。

| 条件 | 一致した診断ファイル | MP4 |
| --- | ---: | --- |
| Ref2VA LCM | 26 | `e60092db71d5` |
| Ref2VA res_multistep | 42 | `bd8ef05e1b95` |
| T2VA LCM | 25 | `f97b7f3ced4a` |
| T2VA res_multistep | 33 | `f619ee02c570` |

全尺は 640×1152、141 frames。[Ref2VA LCM](evidence/phase-3b.3-8c-front/lcm-full-decoded.json) 2回、[Ref2VA res_multistep](evidence/phase-3b.3-8c-front/res-decoded.json) 2回、[T2VA LCM](evidence/phase-3b.3-8c-front/toy-decoded.json) 1回すべてで保存済み MP4、全141フレームの各 RGB24 ハッシュ、復号 PCM 全376,832 float が一致し、PCM は有限。最大 PTS 誤差は映像約 0.33 µs、音声0。全件をデコードした。5フレームの strip と等倍 crop でも、マグと湯気、船と水面の変化を確認した。媒体は非公開。依頼者による再生・最終聴感評価は別途必要。

観測専用の再リンクを各条件でも実行した。[7条件の境界記録](evidence/phase-3b.3-8c-front/boundary.json) は [8B](evidence/phase-3b.3-8b/boundary.json) とファイル全体が一致。最終の映像・音声 latent、補正済み音声と decoder 入力、圧縮前 RGB24 と PCM、タグ、NFE、段階境界の device 使用量、H2D・D2H、pin を含む。全尺の全 step 中間テンソルは保存していない。T2VA / res_multistep は短尺のみ。

## 性能とメモリ

[計測結果](evidence/phase-3b.3-8c-front/performance.json) の通常 CLI は profile_mem の子プロセス開始から終了まで。cold / warm は別プロセスで OS キャッシュを消去していない。8B 比は [8B の個別記録](evidence/phase-3b.3-8b/performance.json) と同じ条件の平均同士。観測専用の3本は平均に入れていない。

| 条件 | 各回の wall 秒 | 平均秒 | 8B 平均秒 | 差 | プロセス VRAM MiB（8B） | GPU 全体 MiB | 最大 RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref2VA LCM | 452.916、453.154 | 453.035 | 451.646 | +0.307% | 27,494（27,496） | 28,425.8 | 19,922.03 |
| Ref2VA res_multistep | 453.171、453.504 | 453.338 | 451.960 | +0.305% | 27,494（27,496） | 28,425.8 | 19,844.29 |
| T2VA LCM | 450.152 | 450.152 | 448.973 | +0.263% | 27,454（27,454） | 28,385.8 | 19,890.94 |

通常 CLI の段階別時間を秒で示す。sample は準備と反復を含む。DiT load の内数が upload で、denoise は既存の反復区間。列を重ねて加算しない。

| 条件 | encode | sample | decode | DiT load | upload | denoise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LCM 1 | 3.107 | 415.340 | 32.387 | 2.432 | 1.700 | 412.829 |
| LCM 2 | 3.104 | 415.639 | 32.373 | 2.332 | 1.696 | 413.228 |
| res 1 | 3.182 | 415.764 | 32.389 | 2.443 | 1.691 | 413.252 |
| res 2 | 3.095 | 416.150 | 32.325 | 2.528 | 1.689 | 413.560 |
| T2VA | 2.656 | 412.965 | 32.394 | 2.428 | 1.706 | 410.462 |

以下は観測専用、各1回。open は Safetensors の構築、準備は形式検査・変換・配置を含むホスト時間。upload は CUDA event。H2D と D2H は DiT 呼出し前後の差分、単位は B。H2D は重み以外の入力も含む。

| 条件 | open ms | 準備 ms | upload ms | H2D | D2H | Arena | scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref2VA LCM | 4.29 | 238.55 | 1,690.25 | 20,305,949,964 | 11,672,848 | 728,952,588 | 7,564,058,112 |
| Ref2VA res_multistep | 4.09 | 439.23 | 1,698.40 | 20,224,243,724 | 11,672,848 | 728,952,588 | 7,564,058,112 |
| T2VA LCM | 4.19 | 360.32 | 1,701.50 | 20,304,095,828 | 11,672,848 | 723,707,400 | 7,527,642,880 |

Ref2VA の H2D の差は 81,706,240 B で、生成部の途中 noise 7組に一致する。各条件とも Heap 20,208,156,672 B、Ring 0、DiT の pin 0。観測した全段階境界の最大 pin は Ref2VA 427,843,584 B、T2VA 67,125,248 B、return で0。段階間の一時的な pin の上限はこの観測だけでは分からない。5回とも swap、プロセス終了後の VRAM 残留、OOM、孤児プロセスは0。GPU 全体ピークで 32,768 MiB まで約 4,342 MiB を残した。

### 書き込み量の読み方

[LCM](evidence/phase-3b.3-8c-front/lcm-full-memory.json) は profile_mem の write が 2.85 / 4.25 MiB、wait4 が 2.85 / 2.85 MiB。[res](evidence/phase-3b.3-8c-front/res-memory.json) は両方とも 2.88 / 2.88 MiB。[T2VA](evidence/phase-3b.3-8c-front/toy-memory.json) は 7.47 MiB と 4.72 MiB。warm はいずれも既存の上限 10 MiB 以内。

LCM の2回目はツリーのピークで PID 351966 に 2,985,984 B、352081 に 1,470,464 B、親 351965 に 0 B を観測した。終了時の wait4 は 2,990,080 B。PID ごとの最大は同時刻とは限らず、子を回収した親の計数と重なる場合もある。今回もツリーのピークが終了時の値を上回る例を確認した。cgroup の書込量は取得できず、8B の個別 PID の記録もない。過去の LCM の約2倍の値の原因は断定しない。判定は従来どおり集計側の大きい値を使った。

### ロード時間の調査と修正

削除直後の [初回の全尺計測](evidence/phase-3b.3-8c-front/before-map/performance.json) では、通常 CLI の DiT load が 8B より約0.4〜0.8秒長くなった。[短尺の交互比較](evidence/phase-3b.3-8c-front/before-map/logs/timing.log) でも起点の平均 2.218 秒に対して削除直後は 2.567 秒。追加観測では Heap の物理割当が 517 ms 前後、固定重みと主層の準備が合計約 220 ms、形式検査が約 5 ms だった。[分割サイズ](evidence/phase-3b.3-8c-front/before-map/logs/allocation.log)や[小分割](evidence/phase-3b.3-8c-front/before-map/logs/small.log)の単独試験では、同じサイズでも確保時間が変動し、小分割では解放の負担も増えた。分割サイズに固定値を追加しなかった。

全常駐では `Heap::reserve_slice` の仮想アドレスで転送先を先に束縛し、ファイル検査と変換が終わった時点で `grow` を一度行う。変換中に未マップ領域を読書きしない。tail 付きの診断は境界を配置時に使うため、固定分準備後、主層配置前にマップする。Modern の即時転送は従来の `Heap::alloc` を使う。通常 CLI の平均 DiT load は LCM 2.543 → 2.382 秒、res 2.744 → 2.485 秒、T2VA 2.853 → 2.428 秒に短縮した。全体の wall には反復・復号の変動も含まれるため、ロード短縮をそのまま全体の速度向上とはしない。

[最終版の短尺交互比較](evidence/phase-3b.3-8c-front/logs/timing.log)では、起点の DiT load 平均が 2.220 秒、最終版は 2.341 秒で、差は約 121 ms に縮まった。追加観測での物理割当は 288 / 301 ms だった。起点比で一回限りの準備コストは残る。重み転送量と8回の反復数は増えていない。

### 性能判定

[全尺 LCM の追加比較](evidence/phase-3b.3-8c-front/logs/pair.log)では開始版と最終版を各1回、同日・同一実機で連続して実行した。上記5回の平均には含めていない。開始版も 8B の過去平均より 1.084 秒長かった。

| 同日比較 | wall 秒 | encode 秒 | sample 秒 | decode 秒 | DiT load 秒 | プロセス VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [開始版](evidence/phase-3b.3-8c-front/pair-base.json) | 452.730 | 3.099 | 415.688 | 31.879 | 2.120 | 27,496 |
| [最終版](evidence/phase-3b.3-8c-front/pair-build-sm70.json) | 453.352 | 3.101 | 415.796 | 32.421 | 2.266 | 27,494 |

両方の MP4 は基準と一致し、差は **+0.622 秒（+0.137%）**。sample 内の denoise は +0.729 秒、load は +0.146 秒だが、前後の準備と解放を含む sample 全体は +0.108 秒。decode は +0.542 秒。[追加の短尺観測](evidence/phase-3b.3-8c-front/logs/alloc-trace.log) で映像復号時の 4,847,787,008 B の cudaMalloc は開始版 0.916 ms、最終版 0.911 ms で、短尺の復号時間差はこの確保では説明できなかった。これは全尺の割当時間の測定ではない。

[全尺の割当観測](evidence/phase-3b.3-8c-front/logs/alloc-trace-full.log)は最終版を先にして同じ LCM を1回ずつ比較した。4,847,787,008 B の cudaMalloc は最終版 210.638 ms、開始版 104.948 ms。次の 1,215,560,192 B は 9.046 / 9.407 ms。復号の差 +204.501 ms のうち、最初の確保で +105.690 ms を観測した。一方で sample は −223.862 ms、CLI が報告した全体は最終版 452.004 秒、開始版 452.029 秒だった。どちらも MP4 は一致。これは Runtime の確保・解放を記録した診断実行で、profile_mem のプロセス全体 wall と混ぜて集計しない。

**32 GiB 適合と転送量の維持は確認。性能の非退行判定は保留。** 割当順序で準備時間を短縮したが、通常 CLI は過去比と同日比較の両方で wall がわずかに長く、復号を含む差の原因すべてを確定できていない。実行回数が少なく、速度差の有意性も断定できない。許容差を新設せず、今回の完了条件のうち性能を未達として残す。

## 異常時と解放

- [実モデルの診断](evidence/phase-3b.3-8c-front/logs/final-trajectory.log) で2 step の映像・音声を旧版と比較した。50常駐、47常駐の staged、49常駐の pageable 1枠・pinned 2枠、Refiner 一括退避で一致した。47常駐の2 step の重み転送は 21,363,851,872 B。3層の再送分を含む。Refiner 退避時の Heap は 19,381,878,784 B。安全試験の Arena は 4,972,296 → 830,622,984 B。処理中断、予算上限 1 B、pin 上限 0、Ring 解放後の retry を経ても、warm 後の空き VRAM は前後とも 33,036,697,600 B、pin は前後とも0。
- [転送失敗](evidence/phase-3b.3-8c-front/logs/transfer.log) では専用 DSO が DiT の39回の H2D 成功後、40回目で `cudaErrorInvalidValue` を返す。キュー済みの転送を完了させ、失敗した候補を公開せず、`tela_free_vram` 後、同じ engine で miss → hit を確認した。再生成時の RGB・PCM は短尺 LCM の基準と一致。実際のデバイス喪失や複数 GPU 間移動は試していない。
- [C API](evidence/phase-3b.3-8c-front/logs/api-suite.log) は LCM → res_multistep → LCM、block 53、最終 X0、[画素と参照形状の変更、checkpoint 別名、tokenizer 再設定、設定失敗時の cache](evidence/phase-3b.3-8c-front/logs/lifecycle.log)を検査した。[6段階の中断](evidence/phase-3b.3-8c-front/logs/cancel-suite.log) は Vision、upload、LM、VAE、映像・音声復号で実施。すべて同じ engine で再試行した。
- [保存入力](evidence/phase-3b.3-8c-front/logs/saved-suite.log) では保存済み Request と直接生成の映像、再試行時の音声・映像の両ファイルが一致した。[拒否試験](evidence/phase-3b.3-8c-front/logs/reject.log) では sampler の衝突、未対応 sampler と Graph 設定を確認した。checkpoint の異なるモデル本体への交換と、同じファイルへの別のパスでの再構成は区別する。

## ビルドと安全性

| 検査 | 結果・範囲 |
| --- | --- |
| [SM70-only Release](evidence/phase-3b.3-8c-front/logs/flags.log) | [CPU 13件](evidence/phase-3b.3-8c-front/logs/cpu.log)、[GPU L0 10件](evidence/phase-3b.3-8c-front/logs/l0.log)、[Encoder shapes](evidence/phase-3b.3-8c-front/logs/shapes.log)、[Encoder lifecycle](evidence/phase-3b.3-8c-front/logs/vae.log)、[Pipeline](evidence/phase-3b.3-8c-front/logs/pipeline.log) が成功。skip なし |
| [配布と ABI](evidence/phase-3b.3-8c-front/logs/install-check.log) | 起点、最終ビルド、install で v5、21 exports、C11 サイズ検査が一致。clean 前後で [CLI とライブラリ](evidence/phase-3b.3-8c-front/logs/b4.sha256) の SHA-256 を照合。ライセンス、notice、headers、assets、presets と [install 後の C API](evidence/phase-3b.3-8c-front/logs/after.log) を確認 |
| [compute-sanitizer](evidence/phase-3b.3-8c-front/logs/memcheck-suite.log) | memcheck の Encoder lifecycle、VAE 中断・再試行の先頭256 launch、保存 Request の step_linear_kernel に限定。各0 errors、leak-check full で各0 B。CUDA 数値 kernel の変更なし。racecheck、synccheck、initcheck の再実施なし |
| [spill](evidence/phase-3b.3-8c-front/logs/spills.log) | SM70 の223件、strict-hot で hot 0。既存許容の cold 2件は Qwen Vision と映像 VAE の build_rope |
| ホスト | [style_scan](evidence/phase-3b.3-8c-front/logs/style.log) はテスト込み、diff 絞り込みなしで strict 対象0。[perf_lint](evidence/phase-3b.3-8c-front/logs/perf.log) 0、git diff --check 成功 |
| Modern SM86 Debug | 別ホスト mandarin で CLI、共有・静的ライブラリの [build と link](evidence/phase-3b.3-8c-front/logs/modern-debug.log)、ldd -r で未解決 symbol なし。[従来8件](evidence/phase-3b.3-8c-front/logs/modern-cpu.log)、[ConvRot、PDD、W4A4 3件](evidence/phase-3b.3-8c-front/logs/modern-extra.log)、[配置・常駐・形式ほか10件](evidence/phase-3b.3-8c-front/logs/modern-plan.log) の CPU 計21件に合格。全テスト target の網羅はしていない |
| [Modern SM86 Release](evidence/phase-3b.3-8c-front/logs/modern-final.log) | GCC 14.3、-O3、-Werror で loader、配置、関連 caller、試験の19翻訳単位が成功。変更対象の `dit_sampler.cpp` は `build_h3_modes` の `-Werror=stringop-overflow` 2件で失敗。[起点での再現](evidence/phase-3b.3-8c-front/logs/modern-base.log)と 8B と最終版でエラー行が一致。警告抑制は行わず、Release 全体は未達 |

## 保留と次の変更境界

今回の比較基準は既存の SM70 版。Refiner strict、block 49 の raw / row / LSE、Video VAE Encoder 対 ComfyUI の相対 L2 は未達のまま。Qwen Vision / LM の外部互換性基準は未設定。Official golden 未取得。全 Pipeline の完全な sanitizer 検査、Modern Release 全体、Modern GPU と Windows 実機、複数 GPU の移動、依頼者の最終視聴・聴感評価も未完了。既存の閾値は変更していない。

**C4〜C6 は依頼者の今回の成果物レビューと承認を受けてから着手する。** C4 は確定済みの重みと FP32 Buffers を使い、Refiner、embedding、modulation、50層、head の制御を順に共通化する。C5 は X0 通知位置と sampler 更新式を維持して denoising loop を統合する。共有 `model::Result` へ移る時に trajectory 内の補正を外し、未補正音声を返して、復号入力で `Request::audio_scale` を一度だけ適用する。補正済み専用 Codecs overload も同時に撤去する。C6 は Qwen の `carve_weights` と `MappedEmbeds`。CMake の早期 return と重複 target の解消は 8D に残る。
