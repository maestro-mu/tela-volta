# 調査証拠と検査記録

2026-12-13（Asia/Tokyo）。本ディレクトリはPhase 3B.3-0のソース/Git調査の証拠であり、GPU実行結果ではない。

| ファイル | 内容 |
| --- | --- |
| [revisions.json](revisions.json) | 開発起点、T2VA検証済み、旧base、作業開始時mainの完全SHA |
| [changed-files.tsv](changed-files.tsv) | B→V/B→Uの和集合218ファイル、両側numstat、設計上の分類・理由・出自・後続役割 |
| [shared-blobs.tsv](shared-blobs.tsv) | 主要共有ファイルの3 revisionにおけるblob SHA |
| [overlap-files.txt](overlap-files.txt) | 両側で変更した16ファイル |
| [upstream-commits.txt](upstream-commits.txt) | B→Uの18コミットの完全SHAと題名 |
| [merge-tree.txt](merge-tree.txt) | endpointの3-way統合予測。3ファイル競合、終了1 |
| [rebase-first-stop.txt](rebase-first-stop.txt) | detached worktreeで通常rebaseが最初のreplayで停止した状態とcombined diff |

`origin`は差分の出自で、`classification`とは独立している。分類理由は[調査本文](../codebase-survey.md)§6に定義した。future_roleは初期Ref2VAとは別の後続検討。numstatは機械集計、分類は実際の所有箇所と設計判断に基づく。新しく追加するSM70 Conv leaf等、まだ存在しないファイルはendpoint差分には現れず、実装計画に記載する。

公開準備時にTSVの改行をLFへ統一し、未指定のfuture_roleは`-`で表した。rebase停止記録は行末空白のみ除去している。

## 再確認用コマンド

以下は履歴を書き換えない。rebase試行を再現する場合は実開発branchではなく、本文に記した専用detached worktreeが必要である。

```bash
git ls-remote upstream refs/heads/main
git ls-remote origin refs/heads/feature/volta-ref2va
git merge-base 9adff022b3fd896e2192d85ec11274dd936baa5a 29465e3a71c4289c638d3b1a812a8c62c9c70913
git diff --numstat 857a995cb65c48ee4844c1ce7ee79fb9facc63ad 9adff022b3fd896e2192d85ec11274dd936baa5a
git diff --numstat 857a995cb65c48ee4844c1ce7ee79fb9facc63ad 29465e3a71c4289c638d3b1a812a8c62c9c70913
git log --reverse --format='%H %s' 857a995cb65c48ee4844c1ce7ee79fb9facc63ad..29465e3a71c4289c638d3b1a812a8c62c9c70913
git merge-tree --write-tree --messages 9adff022b3fd896e2192d85ec11274dd936baa5a 29465e3a71c4289c638d3b1a812a8c62c9c70913
```

## 調査完了時点の検査（commit/push前）

| 検査 | 結果・限界 |
| --- | --- |
| inventory完全性 | Git差分の和集合218と一致、重複/欠落なし。両側numstatも照合 |
| 文書 | 相対リンクの存在、UTF-8読み取り、code fenceの対応、行末空白を検査 |
| `git diff --check` | 終了0。ただし未追跡の新文書は対象外なので、上記文書検査を別途実施 |
| `style_scan.py . --include-tests --strict` | 終了0。nativeのdirty fileは0で増分走査は省略。既存の構造clone 1、同名helper 40、7行重複pair 10を報告。全面的なclean認定ではない |
| `perf_lint.py --strict` | 終了0、違反0。実行コードは変更なし |
| Simplicity / Maintainability / Extensibility | リポジトリ指定の3監査役によるread-only監査。出自とReuse分類の混同、engine.h変更の記述を修正して設計範囲でPASS。hardware成立の判定ではない |
| 履歴保全 | 作業後もHEAD/main/featureのSHAはすべてV。実開発branchのrebase/reset/force pushなし |
| 一時worktree | rebaseをabortして専用worktreeを削除。既存の他worktreeは変更なし |
| build/GPU/model/公開 | 未実施。今回の依頼の制約による。checkpoint内容や私的生成物からの品質検証なし |

本家remote-tracking refのfetch更新とmerge-treeによるGit object生成は行った。調査完了時点では成果物をローカル文書として保存し、branchへのcommitやGitHub pushは行っていない。本記録はその時点の状態を示し、その後のユーザーの追加指示による資料のcommit/pushとは区別する。
