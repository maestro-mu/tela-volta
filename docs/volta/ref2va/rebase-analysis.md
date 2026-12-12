# Phase 3B.3-0 Rebase分析

現状の独立forkは本家Bを取り込み済みで、文章から映像・音声を生成できる。本家の進展を取り込む際の問題は、Gitの競合だけでなく、独立Pipelineが新しいRequestの意味を処理しないことである。実開発履歴を変更せず比較・一時試行を行った。結論は、直ちに全履歴をrebaseするより、数値経路を固定して共有境界を整え、取り込み用ブランチで意味単位に統合する方が検証範囲を管理しやすい、である。rebase自体の完走・ビルド成功は確認していない。

## 1. 固定revisionと履歴

| 対象 | 完全SHA |
| --- | --- |
| 開発起点 V | `9adff022b3fd896e2192d85ec11274dd936baa5a` |
| T2VA検証済み T | `6b3d9166bce353e1746ba210826c9a701accc5b6` |
| 旧base B | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| 最新本家 U | `29465e3a71c4289c638d3b1a812a8c62c9c70913` |

2026-12-13 JSTに両remoteの対象refを照会・fetchした。`merge-base(V,U)=B`。BからVへ到達する独自コミットは9個で、うち2個が本家取り込みのmerge。通常のrebaseがreplayする非mergeコミットは7個である。過去のmergeで行ったroot namespace/APIの追従を、単純なreplayが同じ形で保存するとは限らない。

詳細は[revisions.json](evidence/revisions.json)、[本家18コミットの完全SHA一覧](evidence/upstream-commits.txt)、[変更一覧](evidence/changed-files.tsv)を参照。

## 2. 本家B→Uの関連変更

| commit prefix | 変更 | Ref2VA/Voltaへの影響 |
| --- | --- | --- |
| `231bf73` / #286 | Sparkの並び替え再利用を切り替え | 抽出した`plan/options.cpp`へ設定追従が必要 |
| `8054704` / #235 | Turing SM75の演算経路 | source選別方式は参考。SM70には別命令実装が必要 |
| `bcc8bf8` / #287 | dialsによる出力方向調整 | Request/Buffers/refiner/load optionsが増加。未対応なら集中判定で拒否 |
| `a67e579` / #257 | Sparkの並び替え基準を変更 | 関連plan/kernel/テストを一体で評価。leafだけを部分採用しない |
| `5cc1552` / #288 | prompt-only reference | geometry/pack/codecs/CLIが連動。参照から圧縮latentを作らないモードを通常Ref2VAと混同しない |
| `f8aa354` / #285 | Conv統計処理を単純化 | `finalize_moments`とconvolveの統計出力引数が消える。新Conv実装のAPI基準を先に決める |
| `d434458` / #258 | spill検査の失敗を厳密化 | 検査対象が読めなかったとき成功扱いしない。SM70のproofにも採用候補 |
| `4a954df` / #294 | 空のstyle走査を失敗扱い | 検査成功の読み方を更新 |
| `29465e3` / #308 | GPU実行・cache等の観測項目 | `Facts::persisting_l2_max`、perf記録等を共有構造へ追従 |
| その他 | release、他モデル、保守workflow・文書 | Ref2VA実装と分けて取り込む |

本家ファイルの役割は[codebase-survey.md](codebase-survey.md)のV/U区別に従う。特に依頼書の`finalize_moments()`はBには存在するがUには存在しない。

## 3. 双方で変更した16ファイル

同じファイルの変更と同じ意味の変更を区別する。以下はBを共通baseとしたendpoint差分である。

| ファイル | Vの変更 / Uの変更 | 同一関数・interfaceへの影響 / 解消方針 |
| --- | --- | --- |
| `.github/workflows/ci.yml` | SM70専用化 / 本家CIの更新 | 役割が異なる。fork CIを独立commitで保持し、本家の対象matrixを無条件に戻さない |
| `README.md` | fork説明へ置換 / 本家機能追記 | fork説明を維持、本家文書更新は`README.upstream.md`へ明示適用 |
| `native/CMakeLists.txt` | 早期return・Volta targets・共有helper source / SM75 source・helper追加 | テキストは自動mergeしてもsource選別の意味は要確認。標準targetを一度だけ定義する |
| `native/include/tela/engine.h` | quant文字列の説明 / 製品version文字列0.5.19→0.5.20 | Uはversion更新のみでABI struct変更なし。ABI v5を保ち、共有文章構造の拡張をC ABI変更へ波及させない |
| `engine/engine.cpp` | quantize入口のcapability検査 / 新optionsの統合 | facadeの共通検査を維持。capabilityを1箇所へ集約 |
| `gpu/profile.cpp` | `pick()/supported()`のSM70分岐 / `read()`のL2情報追加 | 現時点の関数変更はほぼ別。共有Factsを維持してbackend情報を直交させる |
| `gpu/profile.h` | `Profile.fp32_state` / `Facts.persisting_l2_max` | 別struct。今後precisionを拡張する際もFactsを複製しない |
| `models/h3/codecs.cpp` | tokenizer抽出・FP16 decode等 / prompt-only参照skip | 同一ownerの入力・encode/decode処理。型dispatchをCodecs内に局所化し、skipとscratch計算を揃える |
| `models/h3/dit_sampler.cpp` | `Slots`をcoreへ抽出 / bufferのdial追加・初期化・telemetry | 同じbuffer planning領域。抽出Slotsへ新fieldを登録し、状態型ごとのバイト数を測る |
| `models/h3/options.cpp` | precision helperの抽出・schedule共有・FP16 option / 新optionsとprompt参照 | 同じparse/default責務。既定値の共有を維持し、片方のfile全体採用を避ける |
| `models/h3/options.h` | decode明示指定・schedule宣言 / dials設定 | 加算的な別fieldが中心。実行非対応のoptionは事前拒否 |
| `models/h3/pipeline.cpp` | schedule抽出・FP16 guard / dials・prompt-only統合 | `resolve_options()/render()`周辺は高接触。別Pipeline増築を続けるほど機能追従漏れが増える |
| `models/h3/stages.h` | tokenizer宣言 / PromptRefs・geometry/input helper変更 | 共有Encoded/Geometry/CodecPathsは維持。FP32文章拡張を単独commit化 |
| `plan/make.cpp` | option parserを`options.cpp`へ移動 / `set()`へ新option、open/begin変更 | **同じ`set()`の移動対追記**。新optionを移動先へ運び、runtimeの変更も保持 |
| `tests/cpu/engine_options.cpp` | FP16 parse test / 新参照option test | 両テストを残す。共有parserの意味を確認 |
| `tests/cpu/gpu_pick.cpp` | SM70 capability test / SM75 row | 両方保持し、SM75対応をSM70一般許可にしない |

パス先頭の`native/src/`は表内で省略した。[overlap-files.txt](evidence/overlap-files.txt)が完全一覧。endpointで重なりがなくても、追加のVoltaファイルが共有interfaceに依存していれば手動検証が必要である。

## 4. 一時的な検証結果

### Endpointの3-way統合予測

```bash
git merge-tree --write-tree --messages \
  9adff022b3fd896e2192d85ec11274dd936baa5a \
  29465e3a71c4289c638d3b1a812a8c62c9c70913
```

終了1。テキスト競合は3ファイル: `.github/workflows/ci.yml`、`README.md`、`native/src/plan/make.cpp`。[生出力](evidence/merge-tree.txt)を保存した。Git objectを生成する解析で、branch/worktreeの内容は変更しない。これは履歴replayの成功でも、合成後ソースの意味的な正しさでもない。

### 通常rebaseの初回停止

専用detached worktree `/home/mune/tela.worktrees/ref2va-survey-rebase`をVから作成し、hooksを無効にして次を実行した。

```bash
git -c core.hooksPath=/dev/null rebase --onto \
  29465e3a71c4289c638d3b1a812a8c62c9c70913 \
  857a995cb65c48ee4844c1ce7ee79fb9facc63ad
```

終了1。`f98ca4b`（7個中の1個目）で停止し、`native/CMakeLists.txt`、`native/src/plan/make.cpp`、`native/tests/cpu/core_arena.cpp`に競合した。前二者はsource追加・parser移動に本家変更が交差する。Arena testとCMakeには、過去mergeで解決した`h3`→`tela`の名称追従を再度要求する競合もある。

そこで停止状態とcombined diffを[rebase-first-stop.txt](evidence/rebase-first-stop.txt)へ保存し、**abort後にこの専用worktreeだけを削除した**。後続6コミット、`--rebase-merges`、競合解消後のコンパイルは試していない。実開発branch/main/既存worktreeの履歴は変更していない。

### 解消規模の評価

| 領域 | 相対規模 | 不確実性 |
| --- | --- | --- |
| README/CIの目的別整理 | S | fork方針は明確。独立commitで再適用可能 |
| parser移動と新option追記 | S〜M | destinationへの追記、重複symbol/既定値のCPU検証が必要 |
| 過去mergeの名称/API解決のreplay | M | 初回停止しか調べておらず、総競合数は不明 |
| CMake・precision・Codecsの意味整合 | M〜L | 自動merge成功でも実行成立は示せない |
| 数値/VRAM/T2VA/Ref2VAのhardware検証 | L | 今回未実施。履歴整理よりこちらが支配的になり得る |

## 5. 3つの取り込み方針

| 方針 | 利点 | 費用・危険 | 推奨 |
| --- | --- | --- | --- |
| 1. V上で設計改善 | T2VAの比較相手と数値経路を固定できる | 旧Conv APIで新leafを完成させると二度手間。後で本家変更を統合する | **初期の型・意味処理・proof作成に採用** |
| 2. Ref2VA前にUへrebase | 新API基準に統一できる | 過去merge解決のreplayと数値経路変更が同時になり、回帰原因の切り分けが難しい | 現時点で即実施しない。独立ブランチで完走・T2VA証明を得て再評価 |
| 3. 必要機能を選択統合し後でrebase | Conv等のAPI基準を先に固定し、小さい変更単位で証明できる | 部分採用の依存漏れ・二重適用に注意。取り込み元SHA台帳が必要 | **1と組み合わせて推奨** |

まずVのRequest/FP32境界とT2VA regression fixtureを確立する。その後、取り込み用ブランチでUの関連変更を依存単位で統合し、Conv leafの本実装前にConv APIをU基準へ揃える。Conv API変更がSM75追加へ依存する場合は、その関連sourceも含め、SM70のビルド選択では未対応ISAを除外する。コミットの一部だけを黙って取り込まない。

## 6. 将来の競合を減らす具体策

1. Pipeline/registryを恒久forkとして拡張しない。共有Request・Conditioning・Codecs・sampling制御へ戻し、FP32演算を型とbackendに閉じ込める。
2. `model::Request`の意味を唯一の基準にする。新fieldが増えたらcapability検査と保存形式のtestを同じcommitで更新し、未対応fieldを黙って無視しない。
3. 純粋host処理の`assign_modulation`・segment traversalはcanonical ownerへ一度だけ抽出する。ファイル移動・namespace変更・整形を抱き合わせない。
4. 標準CMake targetのsource選別とSM70 leafを分離する。CLI/engine targetのコピーを削除し、build可能性とruntime精度選択を区別する。
5. 精度/packing/重み配置に関する変更と、fork README/CI/ライセンス配布の変更を分ける。小さくても論理的に完結したcommitを作る。
6. 取り込んだSHA、必要な依存、採用/非採用理由、通過testを記録する。後の統合で二重適用・設定意味の欠落を検出する。

rebaseの完走を目的に型変換や検査を削除しない。本家とのテキスト差分より、頻繁に変わる上位処理を共有できることと、独立した数値backendの検証可能性を優先する。
