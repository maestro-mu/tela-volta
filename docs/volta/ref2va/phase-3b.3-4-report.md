# Phase 3B.3-4　Conv API 整合と Video VAE Encoder の開発基盤

2026-12-13 JST。`maestro-mu/tela-volta`、`feature/volta-ref2va`。**レビュー対象**。

本家の新しい Conv API に揃え、共有 Video VAE Encoder を SM70 向けにコンパイルした。V100 で GroupNorm の統計と前処理を検証し、通常の CLI・共有ライブラリ・固定 Request 試験は変更前後でバイト一致した。今回の範囲はここまでである。画像からの Native Encoder 実行には、次 Phase の重み処理の分離と SM70 畳み込みが必要になる。

[本家取り込み台帳](upstream-integration.md) · [Encoder 設計と受入条件](video-vae-encoder-design.md) · [証拠と再現手順](evidence/phase-3b.3-4/README.md) · [実装計画](implementation-plan.md)

## 1. 実装範囲

| 固定点 | commit |
| --- | --- |
| 開始、承認済みの -3.1 | `51c7ede7b7ef3ee358580bf748cc99a063b4b7bb` |
| 固定 Request の検証済み資料 | `12c579ffcb021507ab6011cbe0459727612b161f` |
| 調査した本家 main | `86971e180abe7de497b12c3e2086f2e1e2c603c0` |
| #235 の Conv 部分 / #285 全体 | `c57767b` / `2a0d09a` |
| 実装・テストの終了 commit | `e9ae94e94eb4313dc6b3e5c1a34ab2fa9ac01f50` |

終了点は実機で検査したソースの終端。後続の報告・証拠 commit は測定対象と分けた。専用 worktree で統合し、実開発 branch への反映は検証後の fast-forward とする。main、保存 branch/tag、実開発履歴に対する rebase/reset は行わない。

旧 API では一部の層でブロックの完了順が正規化の丸めに影響していた。#235 から Turing の Conv 分岐と対応テストを移植し、#285 で epilogue の統計出力と旧 moments 処理を廃止した。`run_conv` は正規化のたびに `conv::stats` を呼び、固定スロットと FP64 併合で得た平均・逆標準偏差を `prepare` に渡す。`convolve` は9引数。7か所の呼出しを照合し、最後の2投影は base のままとした。旧8識別子は `native/` に残っていない。

[本家との差分](evidence/phase-3b.3-4/integration.json)では #285 の4ファイルすべてが本家と一致する。直近14 commit は全件調査した。Qwen の埋め込み・重み管理、online softmax、Linear、Audio VAE、codec 保持は今回の Conv に必要ないため保留した。新規モデル、CLI/serve 拡張、本家 CI・運用規則は対象外。固定 main との [merge-tree](evidence/phase-3b.3-4/merge-tree.txt) は変更前後とも同じ10ファイルで競合した。当該7ファイルにテキスト競合はない。実際の rebase や統合後の実行互換性は未検証。

## 2. ビルドと検証

sweet の Tesla V100-PCIE-32GB、CUDA 12.9.86、GCC 14.3.0、SM70-only Release。disk 上の専用領域で ccache と最大4並列を用い、1Cat と CUTLASS の固定 revision と clean tree を確認した。GPU 実行は `/tmp/tela-volta-phase2a.lock` 下で既存サービスの queue 数・health・稼働情報を確認した。開始前と終了時の GPU 使用量はともに658 MiB。これは短い稼働確認で、全尺の leak 計測とは別である。

| 検査 | 今回の結果 |
| --- | --- |
| [SM70 Release](evidence/phase-3b.3-4/build.log) | CLI、共有ライブラリ、固定 Request、対象 CPU/L0 をビルド。前回と同じ `TELA_WARNINGS_AS_ERRORS=OFF`。既存 build_rope の local memory 警告あり |
| [CPU CTest](evidence/phase-3b.3-4/cpu.log) | 11/11、skip なし。既存 video_plan に実際の前処理のサイズ・端数・拒否試験を追加 |
| [GPU CTest](evidence/phase-3b.3-4/l0-all.log) | 既存7件と共有 `kernels_conv_prepare`、合計8/8、skip なし |
| [共有前処理](evidence/phase-3b.3-4/conv-full.log) | 13ケース。統計あり9件すべてで2起動の結果がバイト一致。平均誤差最大 9.53e-7 標準偏差、逆標準偏差相対誤差最大 1.52e-6。上限各 1e-5。固定 hash `9f223f4d2e3ee599` 一致 |
| [Sanitizer](evidence/phase-3b.3-4/gpu.log) | 前処理 small で memcheck / initcheck / synccheck 各0 errors、racecheck 0 hazards。全 Pipeline は対象外 |
| [SM70 spill](evidence/phase-3b.3-4/spills.json) | 209項目、hot 0、既存 cold 許可1。前処理9項目は全て0。resource と SASS の [読取結果](evidence/phase-3b.3-4/coverage.log)も照合 |
| [modern Release](evidence/phase-3b.3-4/commands.json) | SM75-real / SM86-real、Conv 2 CUDA、Encoder と試験2件の計5オブジェクト成功。CXX は `-Werror`。120 kernel-arch 項目で hot/cold 0 |
| 静的検査 | [style](evidence/phase-3b.3-4/style.log) strict 規則違反0、既存 clone/duplicate 表示は保持。[perf](evidence/phase-3b.3-4/perf.log) strict 0、`git diff --check` も問題なし |

[初回の CPU 試験](evidence/phase-3b.3-4/cpu-initial.log)では、追加した RGB 領域の期待値に256バイト整列を含めず1件失敗した。実データ1,601,664 bytes に対する正しい確保量は1,601,792 bytes。期待値だけを修正した。別途、端数の統計スロットを切り捨てる変異を隔離した実装コピーに加え、[新しい検査が失敗すること](evidence/phase-3b.3-4/probe.log)を確認した。前処理ログの非正規化4件の `ratio -nan` は誤差と丸め床がともに0の表示上の 0/0。比較値と上限は0、固定 hash も一致した。閾値・本家テストは変更していない。

SM70 の製品リンクには Turing/Ampere 用 `convolve.cu` を入れていない。`TELA_TESTS` 下で共有 Encoder と前処理をコンパイルし、テストには前処理のみをリンクする。共有前処理試験の CXX オプションと skip 判定を本家に揃えた後も、[試験バイナリの hash](evidence/phase-3b.3-4/oracle-build.log)は一致した。[強制リンク結果](evidence/phase-3b.3-4/identity.json)から、残る関数は `weight_bytes`、`weight_at`、`prepare_weight`、`convolve` に絞れた。[テスト無効の構成](evidence/phase-3b.3-4/no-tests.log)でも製品側94コンパイルコマンドはテスト有効時と同じ。通常の raw 参照入力は引き続き明示拒否する。

## 3. 回帰の根拠

**今回ビルドした前後の比較。** 起点のビルドを保存後、同じ source/build 絶対パスに空のビルドディレクトリを作り、統合版を構成した。CLI・共有ライブラリ・固定 Request に必要な92オブジェクト、8アーカイブと最終バイナリ3本の SHA-256 が一致した。[検査結果](evidence/phase-3b.3-4/identity.json)に比較した件数、アーカイブ名と最終バイナリ3本の hash を収録した。既存の Native 復号用プログラムも両アーカイブ群に対してビルドし一致した。

**前 Phase との接続。** 別ディレクトリで以前ビルドしたバイナリとは新規ビルドの hash が異なる。保存版の実入力と比較し、両ビルドの依存ファイルのうちリポジトリ内209件が一致し、root を揃えた compile/link 指示も一致した。統合後のリンク指示を保存済みのオブジェクトとアーカイブに適用すると、前回の CLI、共有ライブラリ、最終 Request 試験の各 hash を再現できた。全尺計測用の `007e7ed` と確認強化後の `3fc3ed9` では試験側の byte 比較だけが異なる。全尺試験バイナリの保存 hash も別に検証した。

**新規に実行した短尺。** 赤い mug、320×192、22 frames、seed 703033、LCM8、CFG1、LoRA/graph なし。FP32 文章180行（Vision tag 62）、参照60行、映像420行、音声74行、合計734行、最大3時刻。[1-step](evidence/phase-3b.3-4/one.log) の11ファイルと [8-step](evidence/phase-3b.3-4/eight.log) の25ファイルが前回の最終試験と全て一致した。元の参照と実行後の device 参照が不変で、packed SHA-256 は `7cd4fcb5b3d2adeaf041d0d48dd06c00f344acb2f0d6af294e99ae3ab7598ba7`。normal の全 step で fatal status は0。8-step の Native 復号は [全22フレーム・decoded PCM・MP4 が bit-exact](evidence/phase-3b.3-4/short.json)。0/5/10/16/21 の strip と frame 10 の等倍160×160 crop で赤い mug、背景、湯気を確認した。

**保存済み全尺の再照合。** 上記の実行経路とバイナリの同一性に基づき全尺再生成を省略した。[保存ファイルの再検査](evidence/phase-3b.3-4/history.json)で T2VA と固定 Request Ref2VA の最終 Video/Audio latent、各2回の MP4、各141枚の RGB24、decoded PCM を前回の hash に照合し一致した。Ref2VA は全25ファイルの反復一致、1/8-step の step 0 prediction・latent、実行後の参照領域、固定8ファイルも再確認した。

| Phase 3B.3-3 の過去実測、全尺640×1152・141 frames | process wall 2回、秒 | peak process VRAM | swap / VRAM leak |
| --- | ---: | ---: | ---: |
| T2VA 通常 CLI、文章 Encoder 込み | 448.9132 / 449.1740 | 27,454 MiB | 0 / 0 |
| 固定 Request Ref2VA、DiT と Native 復号、Encoder 生成を除く | 449.8042 / 449.9380 | 27,508 MiB | 0 / 0 |

出典は [前回報告](phase-3b.3-3-report.md) と [performance.json](evidence/phase-3b.3-3/performance.json)。今回の製品バイナリに演算・常駐・scratch の変更はなく、性能・メモリの再測定や高速化の主張は行わない。新しい統計方式が実際の Encoder 時間に与える影響は未測定。

## 4. 数値保留と次の判断

[-3.1 の Refiner strict](phase-3b.3-3.1-report.md) は入力 A が 11/124/2、B が 9/124/2（Linear / Attention / Epilogue）で **FAIL、承認済み保留**。両入力に限った独立 FP64 局所比較は合格した。normal、diagnostic、strict の意味、A16、Attention、FP32 Norm、全閾値を維持した。今回 strict は再実行していない。W4A16、Spark-H3 はこの観測・Oracle を再利用し、別の分布を再検証する。

Block 49 の旧 raw/row/LSE FAIL、official golden 未取得、full-model CFG graph 未検証、本人による映像・音声視聴承認待ちは継続。modern 全体のリンク・実機、Windows も未実施。[以前の GCC14 の build_h3_modes 警告](phase-3b.3-2-report.md)は今回の5ファイル外で、解決済みには数えない。未実装の SM70 Conv 実機試験、全層の精度・決定性、Native Vision・画像からの通常 CLI/C API は後続に残る。

次は [設計書](video-vae-encoder-design.md) の順に、独立基準と許容値を固定し、共通重み処理を分離、単一画像の行分割 GEMM と FP32 epilogue を実装する。34畳み込み、両 tile、正規化済みの最終 latent と資源解放までを検証対象とする。**Phase 3B.3-5 は本報告の依頼者レビュー・承認待ち。** プロジェクト全体の完了には -7 の機能面と -8 の共有構造の両方を要する。
