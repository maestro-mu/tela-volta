# Tela Volta 開発規約

## 適用範囲と優先順位

本規約は独立fork `maestro-mu/tela-volta` の開発運用上の正本である。依頼者の現在の指示を最優先し、その範囲内で本規約を適用する。`docs/HOUSE/`、本家由来の文書・prompt・skill・canonical scene資料に残るホスト、必須GPU、承認者、公開先、自動運用の指定より本規約を優先する。

- C++20/CUDAの技術的な品質基準は [docs/CODING_STYLE.md](docs/CODING_STYLE.md) を正本とする。技術規約を運用差のためだけに複製・全面改変しない。
- 観測・性能検査は [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md) を参照する。`native/src/` / `native/apps/` の変更前は両文書と実際のcallerを読む。
- Phaseの承認者は依頼者。本家メンテナーへの承認要求や `/gh-check` 投稿は行わない。依頼されていないGitHub巡回・daemon・issue返信・PR操作を開始しない。
- 有料GPU、新規モデル取得、外部公開・媒体uploadは別途承認が必要。既に指示された成果物のcommit/pushはその範囲で実施し、同じ承認を再要求しない。
- 私的な生成物、ComfyUIの履歴・個人workflow・入出力、chat、認証情報にはアクセスしない。モデル調査は許可されたcheckpoint metadata、公開資料、追跡済み再利用設定・台帳に限る。
- main、保存branch/tagは依頼なく変更しない。実開発branchのrebase/reset/force pushも別途指示なしに行わない。無関係な利用者の変更を保持する。

## 共有化と実装の方針

Phase 3B.3-0（`d240ed5`）の案C、段階的な共有化を採用する。本家のCLI/C API、Pipeline、Request/Layout/Geometry、packing、conditioning、sampler/noise/schedule、loader、LoRA管理、residency、Arena/Scratchを積極的に再利用する。モデルの層構造や制御をVolta用ファイルへコピーしない。

Volta固有処理はcapability、precision policy、dispatch、Linear/GEMM、Attention、Convolution、Normと必要最小限の型境界へ局所化する。leaf置換だけで成立すると決め付けず、実際の型と所有関係を調べる。将来のupstream rebaseで頻繁に変わる上位処理との競合を減らす。不要な移動・整形・namespace変更を混ぜない。

FP32の文章・DiT状態、FP16 Tensor Core operand、FP32 accumulation、W8A16/W16A16、dynamic-range scaling、NaN/Inf検出を保護する。既存Video VAEのhalf状態やAudio VAEのfloat状態はコンポーネント別契約として維持する。共有化の都合だけでFP32をBF16/FP16へ狭めない。

構造的な単純化、canonical helperの再利用、明示的な型、RAII、計画後commit、正しいcache key、hot loopの無同期・無確保、C ABI境界の例外処理、Windows向けソースの可搬性は継続して守る。未対応機能は集中した能力検査で拒否し、暗黙fallbackや入力の無視をしない。新しいパターンが必要なら本家と関連する先行実装を先に確認する。

## 必須検証対象と開発環境

- 必須実機は **sweetのTesla V100 PCIe 32 GB、SM70**。CUDA 12.9/GCC 14の既存環境と、SM70-only buildを基準にする。CUDA 13でのSM70やmixed fatbinを要求しない。
- SM86/89/120/120f全arch、RTX 3090/4090実機、Windows実機は一律の必須gateではない。modern GPU/Windowsとのソース互換性は可能な限り維持し、実際に変更した共通境界は適切に検査する。未実施を合格としない。
- OS、driver、CUDA、venv、既存モデル、サービス、GPU clock/power設定を依頼なく変更しない。GPUを空けるために既存ジョブをkillしたり、ComfyUI `/free` を送ったりしない。
- 本家開発者のホスト名・絶対パス・`sfumato-guard`に依存しない。既存toolを使い、依存の導入は作業範囲に従う。
- 1Cat/CUTLASSは [docs/SM70.md](docs/SM70.md) の固定revisionとclean-tree検査を維持する。BUSL-1.1、原著作権、第三者license/noticeとinstallを保持する。

## sweetの排他制御と資源管理

既存GPU lock **`/tmp/tela-volta-phase2a.lock`** を再利用する。保存branchのnative-pipeline/commandsに利用実績があり、Phase 3B.3-1でsweet上のファイル存在を読み取り確認した。別名lockで排他を分断しない。

- Native GPU test、CTestのGPU対象、sanitizer、render、profileは、許可されたGPU作業に限り同じlockを開始前から終了・cleanupまで保持する。例: `flock /tmp/tela-volta-phase2a.lock <command>`。GPU実行禁止のPhaseに実行権限を追加する規則ではない。
- lockは協調的な排他。ファイルの存在はlock取得の証明ではなく、独立したComfyUI/llamaジョブや他repositoryのActionsまで排除しない。許可された非私的な稼働情報で競合を確認し、排他を確立できなければGPU作業を開始しない。
- GitHub Actionsの`concurrency: sweet-v100`はhost lockの代わりにならない。CIの自動GPU起動を追加しない。既存手動dispatch条件も実行前に確認する。
- 重いbuildとGPU計測を並行実行しない。buildはまず`--parallel 4`以下とし、実hostの空きRAM/commit上限に合わせてさらに制限する。swap/OOMを避け、必要なtargetだけbuildする。
- CLIは`--target tela-cli`（出力名`tela`）、`--target tela`は共有library。変更した1〜2 testを加えて反復し、無関係な全targetを毎回buildしない。
- 利用可能なccacheはCXX/CUDA launcherへ指定する。worktree/build/cache/spill/大きい出力はRAM-backed `/tmp`に置かず、容量を確認したdisk上に置く。上記の小さいlockfileは例外。
- VRAM/RAMはstage別の生存期間を計画し、解放前に未完了upload/computeを完了する。cancel/error/retryの解放、pinned memory、stream/device所有、cache/graph無効化を検証する。

## 数値・品質・回帰のgate

既存 [T2VA baseline](docs/volta/ref2va/baseline-manifest.md) と [機械可読manifest](docs/volta/ref2va/baseline-manifest.json) を比較基準にする。過去の実測は元commit/binary/入力/条件に紐付け、現在の文書commitで再測定した結果と混同しない。

| 変更の種類 | 必要な確認 |
| --- | --- |
| 文書・規約のみ | 相互参照、JSON、差分、実証と未検証の区別。GPU再生成を要求しない |
| host型・配置・保存・cache | 該当CPU実装test、旧形式互換、corrupt/並列writer、RAII、失敗/reload/retry、同入力回帰 |
| 演算・precision・kernel | 独立FP64/FP32 Oracle、production shape、wide range/near-zero/部分warp、NaN/Inf、strict数値status、SM70実機 |
| CUDA kernel | `check_spills.py --strict-hot`でSM70 hot spill 0。読取不能を成功扱いしない。focused L0のracecheck/synccheckでhazard 0、memcheck/initcheckも該当範囲へ適用 |
| lifecycle・memory | lifecycleはmemcheck中心。full pipelineへの高負荷racecheckを既定にしない。`profile_mem.py --repeat 2`でRAM/VRAM、swap、warm write、leak、孤児processを記録 |
| GEMM/attention/reduction/graph | 対応済み構成でeager/graphの同一性と再計画を検証。非対応構成は明示拒否。full-model gateを小synthetic成功で置き換えない |
| 最終映像・音声 | 同入力/モデル/量子化/解像度/フレーム/seed/schedule/cache/hardwareで数値比較、5-frame strip、native crop、再生・視聴確認。本人承認の有無を別記 |

既存Oracleの閾値を通すために緩和しない。新Conv/Visionの許容誤差は独立referenceから最適化前に定める。bug修正には失敗クラスを覆う一般回帰testを付け、実production codeが変更前に失敗・変更後に成功することを確認する。pure refactorはbit-exactを基本とし、差が出たら数値変更として分離する。

通常のソース変更ではrepo-localの次の検査を必要範囲で実施する。

```bash
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 scripts/check_spills.py <build-dir> --strict-hot
ctest --test-dir <build-dir> --output-on-failure -L cpu --no-tests=error
```

GPU対象は必ず既存lock下で行う。CPU testが未登録/skipなら合格にしない。build不能、未実施、保留、既存failは記録する。style走査の増分省略や「追加spillなし」を全面合格と取り違えない。

## 固定fixtureと報告

本家 [canonical scenes](docs/calibration/canonical_scenes.md) の再利用を推奨するが、**4本すべてを一律必須にしない**。対象機能に適する公開・利用許可済み固定fixtureを用い、prompt/ref/hash/seed/サイズ/設定をmanifestへ固定する。検証途中の入力差替えや都合のよい結果だけの採用はしない。

短いfail-fast試験から始め、必要な全尺と複数場面の範囲をPhase計画で決める。既存の同条件baselineがあれば資料作成だけのために再生成しない。音声/歌唱のH3入力は6-section構成と`(S1)`、`<d>[Language] ... </d>`を保持する。品質・数値・性能と、未実施・本人視聴待ちを分けて報告する。

報告は現状、問題、変更する挙動、利益と制約の順で、一般のsoftware engineerが読める言葉で書く。内部用語や数値だけを並べず、計測範囲・単位・出典を示す。技術資料には再現に必要な関数名・型・CLIを記載する。

## 監査、commit、Phase承認

HOUSEの技術personaは引き続き利用できる。実装はBuilder、外部PRはGeneral、issueはSurgeon、kernel性能はRooflineを参照する。新しい仕様・複数moduleの境界を固定するときはSimplicity/Maintainability/Extensibilityの3監査役を並列に使う。大規模な実装のpre-merge hygieneにはUnslopを使う。HOUSEの公開・cron・本家承認・本家host指定は有効な運用指示ではない。

commitは小さく論理的に独立させ、型/意味処理/数値kernel/build/fork運用を分ける。無関係なfileはstageしない。依頼済pushでは対象repository/branch、通常push成功、remote SHAを確認する。

- **Phase 3B.3-7: 機能的完了** — 通常CLI/C API、V100 32 GiB、Native Ref2VA、数値・生成品質・性能・memory検証、T2VA回帰合格。
- **Phase 3B.3-8: アーキテクチャ的完了** — T2VA/Ref2VAが共有Pipelineを使い、不要なpipeline_dense/registry_dense、trajectoryの重複制御/sampler/weight管理、Volta CMake早期分岐/重複targetを解消し、検証済みFP32/A16/Attentionを明示backendに配置する。kernel自体の廃止は要求しない。
- Ref2VAプロジェクト全体の完了には両方を要する。Phase 3B.3-7だけで全体完了としない。
- Phase 3B.3-2は共有文章状態型・Request保存/cache・共有host意味処理・現行Volta T2VAへの接続まで。**Phase 3B.3-3は、Phase 3B.3-2の成果物に対する依頼者のレビュー・承認後に開始する。**
