# 8B〜8D　移行順と削除条件

8A で [対象と所有者](refactor-inventory.md) と [採用設計](refactor-design.md) を固定した。8A・[8B](phase-3b.3-8b-report.md) は承認済み。**2026-12-14 に依頼者が [8C 前半](phase-3b.3-8c-front-report.md)、[8C 後半](phase-3b.3-8c-back-report.md)、[8D](phase-3b.3-8d-report.md) を順に承認し、[移行が完了した](completion-report.md)。** 実施順は B → C → D。先に CMake の早期 return を消すと、両方の family 定義、標準 kernel と未対応モデルが同じ構成へ入る。一方、Registry と H3 のソース選択だけは B で切替と同時に行う。C では標準 loader に BF16 固定箇所があるため、loader の形式を確定してから実行側を切り替える。

## 8B　Pipeline、Codecs、Registry の実施記録

| 順 | 変更単位と依存 | 次へ進む条件 |
| --- | --- | --- |
| B1 | 8A の3出力契約に、probe → set → render の受付表を対応させる。現行の `checked/check_input/check_sampler` を H3 内の検査に分離 | 既定 LCM、保存 sampler の優先と明示衝突、直接の参照 LCM8、Graph、非対応 option、未知フィールドの拒否を確認。read 後の検査を落とさない |
| B2 | B1 後に `registry.cpp` の builtin_families と export のリンク対象を構成別に選択。既存の family インターフェースを使用 | SM70 は H3 のみ。SeedVR2、RelayVSR、quantize、RefMod 構築、Codec gazer を誤公開しない。標準側の登録・probe も維持。両構成の確認後、ファイル削除は B5 に集約 |
| B3 | `Codecs::Impl` の型別所有、`Encoders` への bind、prepare と finish を移す。FP32 prompt、単一画像、既存 VAE、キャンセル処理を順次切替 | LM と Vision の切替、文章単独解放、VAE 失敗、予算超過、復号終了の各点で pin・GPU が戻る。余分な preload、overlap、TF32 化なし。DenseCodecs の参照を全て除去 |
| B4 | B2・B3 後に `ConfigurePlan`、`RenderState`、`ProgressRelay` に統合。標準の run_dit と SM70 の denoise(Request) を build ごとに結線 | A を cache → B を中断 → free → A hit / B miss、設定失敗後の hit、sampler 切替 miss、旧 BF16 と FP32、最終 X0 中断、audio latent 非公開を確認。両 CLI / API が H3Pipeline に到達 |
| B5 | 全尺と後述の共通条件を満たしてから registry_dense.cpp と pipeline_dense.cpp を削除し再リンク | 既存の観測用 relink、CLI、C API、テストが新 owner を使う。古い証拠は更新せず新しい観測方法を記録 |

**B の終了**　通常入力と保存入力が一つの H3Pipeline を使う。二重の登録と codec 制御を廃止する。trajectory の内部は C で置換する。旧 owner を参照する製品・テスト・build の確認には `git grep` と両構成のリンクを併用する。移行失敗時は呼出先の切替と削除を逆順で戻し、旧モデルと fixture を保持する。

## 8C　DiT、Model、Loader、Residency

C1〜C3 では検査、形式計画、所有、配置、実行への接続、状態と scratch、旧実装の削除を分けた。旧版と別プロセスで GPU 上の全740 view を比較し、診断用の退避も検査した。通常の50ブロック常駐を維持するために、自動退避の選択は Modern に限定した。短尺・全尺の出力とメモリ条件は確認済み。前半の全尺 wall の差は改訂基準で合格。後半の C4〜C6 も実装し、各切替時に短尺4条件を照合した。

| 順 | 変更単位と依存 | 次へ進む条件 |
| --- | --- | --- |
| C1 | B の Request 境界の内側で `linears_for`、root、shape、保存形式を照合。pipeline/volta.cpp の check_weights 内の4投影の再定義を解消する | 全50×4＋2×4＋condition の形式、I8 codes、正かつ有限な F32 scale、各 bias の丸めを照合。余分な block、別 schema、混在、不正値を拒否 |
| C2 | C1 の記述から `plan_dit_residency` と `load_linear`、退避 Refiner の見積り・bind を揃え、Model の weight owner を一本化 | condition は対象モデルで BF16、Refiner は I8 を維持。配置と転送量、元ファイルの寿命、予算不足と再試行を実測。旧 Upload と新 Heap は別試行で比較 |
| C3 | C2 後に `Slots`、`Buffers`、scratch、`prepare_dit_plan` を型別に接続。Ring、PinnedUploader、graph key と invalidation を揃える | 50常駐と既存診断の tail、低予算、再計画、pin 失敗、device/stream 所有を検査。対応済み graph のみ eager と一致。他は明示拒否。payload 同一かつ旧参照ゼロで Upload / BlockData を廃止 |
| C4 | C3 の実バッファを使い `run_refiner`、embed、block 進行、head の順で標準制御へ。FP32 専用の演算と status を明示的に呼ぶ | 投影、全時刻と行配置、参照の不変性、block、head、生成部を照合。既存 strict 未達を別管理。演算差は別案件に分離 |
| C5 | C4 後に `run_denoise_loop` へ LCM / res の進行を集約。既存 step 更新と履歴を使う。X0 通知は既存の更新前を維持。音声の受け渡しを下記の契約へ統一 | 初回・途中・終端、NFE、履歴と noise の組数、全段データ、返却 latent と復号を確認。診断 overload も既存 Request から同じ進行へ接続し、独立した trajectory 制御を削除 |
| C6 | B3 と C1〜C3 の配置規則を使い、Qwen の `carve_weights` と埋込行取得を共通 loader へ接続 | 埋込行と RoPE、Vision 特徴、DeepStack 注入、全 LM 層、出力 TextStates、同時常駐量を照合。prefix、saliency、異なる embedding を無断で有効化しない |

**C5 で移行した音声契約**　8B と C1〜C3 では `dense::TrajectoryResult::audio` が補正済みで、SM70 の `Codecs::decode` は直接その値を渡す。C5 では共有 `model::Result` が未補正の音声を返し、復号入力を作る共有処理で `Request::audio_scale` に従って一度だけ補正する。trajectory 内の補正と補正済み専用の overload を同時に撤去した。倍率は Request から取得する。旧・新の比較点は補正後のデコーダー入力、圧縮前 PCM、復号 PCM、MP4。未補正の返却値は補正位置の移動を考慮して検査する。SM70 の `tela_get_audio_latent` 非公開契約と標準の公開契約はそれぞれ保持する。

**C の終了**　既存 Model / Weights を中心に同じ計画でロードと実行を行い、専用の step loop、重み管理、層順序を残さない。診断 CLI に必要な fixture 変換は製品の進行と分ける。各単位を直前の固定入力で照合し、違いが出た単位で切替を戻す。ゼロから別の sampler や GPU kernel を作らない。

C4 で Refiner と評価を分けて切り替え、C5 で sampler 進行、Result と音声、旧制御の削除を分離した。C6 は Qwen の配置と埋込管理を統合。変更単位、検証と切り戻しの境界は[後半の報告](phase-3b.3-8c-back-report.md)を参照。

## 8D　ビルド、配布、最終回帰の実施順

| 手順 | 変更と判定 |
| --- | --- |
| D1 | 変更前の両構成と配布先を分離し、[File API の記録](evidence/phase-3b.3-8d/dependencies.md)で 8A、8B からの差を確認 |
| D2 | 標準ターゲットへ統合。ISA・精度別のソースを選択し、両構成の製品パスと test 実行ファイルの集合を照合 |
| D3 | Engine の object、依存、static / shared、CLI を共有。未解決 symbol と 21 exports を確認 |
| D4・D5 | テストの登録関数と install を共有。SM70 で CPU 13件、GPU ラベル11件の登録と導入済み CLI の短尺出力を確認 |
| D6 | 早期 return と VoltaPipeline.cmake を廃止。固定 checkout、CUDA 版と混在の検査を補強。別ディレクトリで再構成・ビルドし、install、ABI、回帰と資源を再検査 |

問題が出た場合は [8D の報告](phase-3b.3-8d-report.md) の変更単位を新しい順に切り戻し、起点の配布物・固定入力と比較する。8D は 8C 後半の実測に直接比較し、8B からの累積差も残す。

**D の終了**　共有経路だけで下記を満たし、専用 Pipeline、Registry、DiT 制御、重み管理、CMake の早期分岐への依存がない。演算用の backend は保持する。失敗時は構成単位で戻し、実行可能な直前構成で原因を確認する。最終報告で 7 / 7.1 の機能承認、8 の構造、未達、聴感判断を別々に示す。

## 各期共通の判定

- **固定条件**　[基準](evidence/phase-3b.3-8a/baseline.json)と [7.1 の測定](phase-3b.3-7.1-report.md)を使用する。先に 320×192、22 frames の4条件、次に影響する全尺を実行する。最終回帰では 640×1152、141 frames、24 fps のマグ両 sampler と toy boat LCM を照合する。toy boat res は既存短尺を守り、全尺基準が必要な場合は切替前の版で先に固定する。
- **一致条件**　同じ V100・モデル・prompt・画像・seed・明示列・CFG・shift・Graph・cache で FP32 文章、参照、packed Request、履歴、noise、映像・音声 latent、RGB24、PCM、MP4 を bit-exact 比較する。差分があれば数値変更として分離する。全尺は全 frame と復号 PCM、5枚の strip、等倍 crop、再生と試聴を記録し、本人承認と分ける。
- **資源と速度**　既存 lock 下で build と重ねず `profile_mem.py --repeat 2`。stage wall、load/転送バイト、評価回数、process/device VRAM、RSS、swap、warm write、残留 pin・GPU、孤児 process を記録する。通常 CLI と trace を分ける。32 GiB に収め、追加同期・再読込み・同時常駐・loop 内確保を導入しない。2026-12-14 の依頼者判断により全尺約 450 秒で約 2 秒（約 0.44%）までの増加を許容する。後半は前半を直接の基準とし、8B との差も残す。stage 単位の明らかな劣化や余分な処理はこの範囲でも調査する。数値・品質・メモリの許容値に変更はない。
- **安全性**　CPU 13 と L0 10 の既存被覆、Encoder、Pipeline、保存・破損・並列 writer、reload、cache、cancel、retry、ABI v5 と21 exports、strict style / perf と差分検査を維持。lifecycle は memcheck、kernel 変更時は独立 Oracle、SM70 strict-hot、focused racecheck / synccheck と対象の memcheck / initcheck を追加する。未実施と従来の FAIL は残す。
