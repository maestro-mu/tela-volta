# Phase 3B.3-1 報告 — 開発規約と検証基準の固定

2026-12-13 JST。依頼者が承認したPhase 3B.3-0（`d240ed5`）の案C、段階的な共有化を採用した。既存T2VAは動作済みだが、前回は保存branchの証拠を追っておらず、性能と精度の基準が不十分だった。今回、開発運用をTela Volta向けに整理し、過去のsource/binary/入力/測定範囲を再確認してbaselineを固定した。モデルの追加LoRAも調べ、対象Erosでは初期必須にしない方針を定めた。

今回は推論コード変更、rebase、build、GPU実行、新規モデル取得、有料GPU、サービス・環境変更、媒体公開を行っていない。文書のcommit/pushのみが今回の公開指示範囲である。Phase 3B.3-2は本成果物に対する依頼者のレビュー・承認後に開始する。

## 1. 成果物

| 文書 | 内容 |
| --- | --- |
| [AGENTS.md](../../../AGENTS.md) | fork運用の正本、V100必須、sweet排他、精度/メモリ/回帰、承認・公開境界 |
| [baseline-manifest.md](baseline-manifest.md) | T2VA再現条件、測定範囲、source/binary/model/hash、過去gateと不足 |
| [baseline-manifest.json](baseline-manifest.json) | 原値、固定SHAの21出典、141枚のframe hash、bit-exact記録、機械可読受入条件 |
| [model-requirements.md](model-requirements.md) | checkpoint header、配布元・preset・追跡済み設定の照合、追加LoRA判断と未実証範囲 |
| [architecture-design.md](architecture-design.md) | 案C承認、モデル要件、機能的/アーキテクチャ的完了の両条件 |
| [implementation-plan.md](implementation-plan.md) | Phase状態、復元baseline、V100 gate、後続の開始条件・rollback |
| 本報告 | 作業範囲、確認結果、規約/CI監査、残存課題 |

関連する`CODING_STYLE.md`、`PERF_ENGINEERING.md`、HOUSEの10文書も運用上の優先規則を明示した。旧コードベース調査には、未確認記述がPhase 3B.3-0当時の範囲であり、今回のmanifestへ追補したことを記した。

## 2. 規約の変更と維持

| 対象 | 確定した運用 |
| --- | --- |
| 必須hardware | Tesla V100 SM70。modern全arch、3090/4090実機は一律必須にしない。modern/Windows source互換は可能な限り維持 |
| 技術品質 | C++20/CUDA構造、共通helper、RAII、計画後commit、型境界、FP32状態、独立FP64/FP32 Oracle、spill/sanitizer/memory/回帰を維持 |
| fixture | 本家canonical推奨。対象に適する公開・許可済み固定fixtureを認め、全4本を一律必須にしない |
| 承認・公開 | 各Phaseは依頼者承認。本家メンテナー・`/gh-check`への投稿要求を廃止。課金GPU、新規モデル、外部公開は別承認。依頼済み文書pushはその範囲で実施 |
| host/tool | 本家固有host/path/`sfumato-guard`依存を廃止。既存sweet環境と共通GPU lockを利用 |
| 変更管理 | 小規模で論理的に独立したcommit。main/保存branch/tagを保護、無関係な利用者変更を保持 |
| license/privacy | BUSL/著作権/第三者noticeを維持。私的生成物・履歴・認証情報へアクセスしない |

CODING_STYLEの構造・数値・所有の技術本文は維持し、hardware必須範囲をAGENTSへ委ねる箇所だけを調整した。HOUSEの本家固有host・全GPU・cron・自動GitHub操作・本家公開例は参考扱いとし、forkでの実行指示ではないことを全10文書の冒頭に明記した。PERF文書は削除済みworkflow参照を現行CIへ修正し、OSインストール・任意prompt・大きい`/tmp`出力の例を取り除いた。

## 3. sweetとCIの確認

保存資料の`native-pipeline.md`、`commands.json`等で使われてきた`/tmp/tela-volta-phase2a.lock`を採用した。sweetへの読み取り専用SSHでこのfile、CUDA 12.9 nvcc、GCC 14 pathの存在を確認した。lockを取得したり、GPU照会/実行、サービス停止・解放操作を行ったわけではない。

lockfileの存在は排他取得の証明ではない。Native test/render/sanitizerが同じlockを実行全体で保持する必要があり、独立したComfyUI/llama利用はこれだけでは排除できない。`sweet/scripts/gpu_unload.sh`はモデル解放の操作で、GPU lockの代替ではなく、今回呼び出していない。

| CI | 確認結果 |
| --- | --- |
| `.github/workflows/ci.yml` | 通常lintとLinux CUDA12.9/GCC14/SM70 build・CPU tests。modern実機matrixなし。Markdown/docs変更はpath-ignore対象 |
| `.github/actions/volta-build/action.yml` | SM70-only、固定1Cat/CUTLASS、Release、CPU環境でbuild |
| `.github/workflows/volta-test.yml` | `workflow_dispatch`のみ。fork repository、main、owner、`SWEET_V100_ENABLED=true`で制限。feature branchのdispatchは現在skipされる |
| `concurrency: sweet-v100` | GitHub内の制御で、host lockや他repository/local jobの排他にはならない |

CIの矛盾と適用限界は確認したが、今回はworkflowを変更・dispatchしていない。feature branchの実機gateをこの既存workflowだけで通過したことにはできず、後続Phaseで許可された手動検証または別途CI対応が必要である。

## 4. 保存証拠の復元

remote refを照合してfetchし、次を固定した。実branchのcheckout/rebase/resetは不要だった。

- `archive/volta-t2va-pr`: `e17d5b3a811f12083a70fa0b858fef33de36a622`
- `archive/volta-sm70`: `38a2566ca4577f383fe3019eaaa85592d1e5df2f`
- 検証済みNative T2VA/tag: `6b3d9166bce353e1746ba210826c9a701accc5b6`

| 依頼された基準 | 原資料で確認した値・範囲 |
| --- | --- |
| Phase 3B.2 450.66秒 | 原値450.6637秒。測定時未commit実装を含むためsource file hashが正本 |
| 最新T2VA 451.267秒 | matched pairのnew原値451.2675秒。過去の省略表記を保持し、通常3桁丸めと区別 |
| 最新DiT 414.307秒 | 原値414.307326043秒 |
| ピークVRAM 27,454 MiB | 生成process/差分の値。背景込みdevice全体28,385.8 MiBとは別 |
| TE relative L2 / cosine | 0.0001254834359408357 / 0.9999999925699741 |
| Video VAE PSNR / SSIM | 74.13001647395365 dB / 平均0.9999875117563148 |
| Audio VAE relative L2 | 1.1310014948082037e-6 |

API移行前後のMP4/RGB24全141枚/decoded PCMはbit-exactという記録とhashを復元した。TE/VAE品質は同一入力/latentからのコンポーネント比較であり、DiTを含む全pipelineのpaired品質ではない。carryforwardを辿り、元の精度測定を`6b3d916`や今回の文書commitで新規測定した結果へ付け替えない。

## 5. 初期Ref2VAのモデル要件

対象Eros-Max本体は過去台帳と配布元のfull-file hashが一致し、sweetで確認したサイズも一致した。headerだけ97,504 bytesを読み、8stepTurbo由来とRef2VA補正適用のmetadataを確認した。追跡済みEros設定も追加LoRAなしで、配布元はraw版とTurbo内蔵版を区別している。

したがって対象モデルでは`--checkpoint`を明示し、`--lora none`を初期方針とする。標準H3の追加Turboやdefault presetのPikaを重ねない。Native LCM8/Dense/INT8文章Encoderは、既存sweetのEuler/NVFP4文章Encoder設定とは別の実装検証が必要である。

## 6. 二つの完了条件

**3B.3-7の機能的完了:** 通常CLI/C APIからNative Ref2VAがV10032GiBで動作し、数値・生成品質・性能・memoryを確認し、T2VA回帰を通す。

**3B.3-8のアーキテクチャ的完了:** T2VA/Ref2VAが共有Pipelineを使い、不要なpipeline_dense/registry_dense、trajectoryの重複制御/sampler/weight管理、Volta CMake早期分岐・重複targetを解消する。固有FP32/A16/Attentionは明示backendに残し、将来rebaseを考慮した変更構造にする。

**両方でプロジェクト全体の完了とする。** 検証済みkernelを廃止する要求ではない。

## 7. 検査と残存課題

最終検査結果は次のとおり。実GPUの結果とは区別する。

| 検査 | 今回の結果 |
| --- | --- |
| 文書/JSON | 変更・新規20ファイルのUTF-8/JSON、相対リンク、code fence、行末空白を確認 |
| 保存証拠 | 21出典の固定commit/Git blob/SHA256/byte数が一致。原値・quality・media・141枚hashを照合 |
| 保存branch間の一致 | Phase3B2のidentity/quality/performance/media/verificationの5fileは両archiveでbyte一致 |
| fixture | 現在の追跡済みtoy-boat promptが424 bytes・保存SHAと一致 |
| `style_scan.py . --include-tests --strict` | 終了0。増分走査のnative dirtyは0で省略。既存clone1/同名helper40/7行pair10を情報報告、全重複解消とは主張しない |
| `perf_lint.py --strict` | 終了0、違反0 |
| 差分検査 | `git diff --check`合格。native/scripts/CIの変更なし、main/保存branch/tagを保持 |
| 3監査役 | Simplicity/Maintainability/Extensibilityすべて文書・設計範囲でPASS。残ったmodern build必須表現もbest effortへ修正 |
| build/GPU/実メディア | 未実施・未アクセス。今回のscopeに従う |

補助的に変更したfileは`docs/CODING_STYLE.md`、`docs/PERF_ENGINEERING.md`、`docs/volta/ref2va/codebase-survey.md`、およびHOUSEの`AUDITOR_CODE_SIMPLICITY.md`、`AUDITOR_CODE_MAINTAINABILITY.md`、`AUDITOR_CODE_EXTENSIBILITY.md`、`BIG_CHIEF_UNSLOP.md`、`FUCKING_BIG_DICK_BUILDER.md`、`GENERAL_OF_PRS.md`、`PROFESSOR_LOOP_PROMPT.md`、`ROOFLINE_WARLORD.md`、`THE_ISSUE_SURGEON.md`、`THE_SEGFAULT_BUTCHER.md`。§1の7成果物と合わせ20fileである。

保存証拠・モデル要件と、fork運用・設計計画を論理的に分けて通常commitし、`feature/volta-ref2va`だけへpushする。文書自身を含む最終commit SHAは自己参照できないため、完了返信で正確なSHAとremote照合結果を報告する。

未完了事項は維持する。

- Block49独自raw/row/LSE barのFail・承認済み保留と、公式Oracle未完了。
- 旧full-request racecheck中断exit9、full-model graph、公式VAE fixture、Windows/Nsight等の未実施。歴史的modern spill Failも消さない。
- Native全編の本人視聴承認はPending。今回の案C設計承認では代用しない。
- 原quality metricごとの個別binary hash対応、tokenizer/FFmpeg artifact同定の不足は未確認。
- 現在のモデルpayload全体hashは再計算していない。Native画像1枚Ref2VAの品質・速度・32GiB適合は未検証。

今回の成果物のレビュー・承認が次のPhaseへの開始条件である。実装着手やGPU再生成を今回の完了条件には追加しない。
