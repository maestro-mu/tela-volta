# Source audit decisions

対象: `23016efa5856ddcca410337f5c7411fc2c48338d`からPhase 3B.3-2の実装。AGENTS.mdに従い3監査役を並列に実施し、追加差分を再監査した。監査役はread-onlyで、GPUを実行したりsourceを変更したりしていない。

| 監査 | 最終判定 | 確認範囲 |
| --- | --- | --- |
| Simplicity | PASS | TextStates、caller、pack copy/move、modernのdtype/features/window shape拒否 |
| Maintainability | PASS | Request version/negative必須field、cacheのchecksum/namespace/identity/commit前検査、failure/retry |
| Extensibility | PASS | 共通host closure、row/head mapping、可変時刻、FP32 window、未対応Ref2VA拒否、C ABI維持 |
| Unslop | APPROVE | source59/59 files。詳細は`unslop-audit.md` |

監査中に発見して修正したもの:

- negative Requestの一部field欠落を正常読込しない。v2のall-or-none検査と回帰を追加。
- malformed Promptをmemory cacheへcommitしない。同keyで正常にretryできることを確認。
- modern prepare/windowのdtype・feature dimension・row数を検査。
- output headのrow indexは加算前に検査。INT_MIN/MAXの直接helper testを追加。
- 有限の極端なshiftから算出したNaNもsort前に拒否。
- 古いsynthetic window fixtureのlayout/寸法、gaze用tag追加とstate行数、BF16 scratch fixtureのshiftを整合させた。Oracle閾値は変更していない。

style scannerの「dirty files」はrule違反のあるfile数である。`--diff`なしの走査は全対象sourceを読む。0 dirty filesを走査対象0と解釈しない。既存informational clone/duplicate一覧はstrict ruleの結果と分ける。

この判定はsource監査であり、実機・性能・bit-exact gateの判定は各実測logとmanifestで確認する。Unslopの任意削減指摘だったRequestの重複shape検査も共有validateへ一本化した。
