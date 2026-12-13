# Source監査

起点は`d8f6a881d3737e7121e4ec2030d1df9315ce708f`。AGENTS.mdの指定に従いSimplicity / Maintainability / Extensibilityを並列に使い、共有IO・Sampler・Weight descriptorと固定Ref2VA Requestの境界を確認した。監査役はread-onlyであり、GPU実行や重いbuildは行っていない。

| 監査 | 判定 | 主な確認点 |
| --- | --- | --- |
| Simplicity | PASS | Segment走査、共有head選択、Sampler/noise stagingの抽出。Volta専用モデル制御のコピーを増やさない |
| Maintainability | PASS | BF16 Request互換、入口でのshape・feature拒否、参照bufferとhiddenの所有、失敗/retry |
| Extensibility | PASS | 非identity mapping、可変timestep、型で選ぶprecision契約、共有Weights/descriptorの接続と残るloader差 |
| Unslop | APPROVE | 当初の20 source/evidence filesと追加trace/status差分。productionの新規blockerなし、必須削減0行 |

監査・検証から修正した点:

- 保存BF16 RequestをFP32へ所有展開する処理を最初のadmissionより前へ移した。FP32限定backendが旧形式を誤って拒否することを防ぐ。
- FP32 audio packingの微小sigma carryは丸めもclampも行わず、BF16の既存契約と型で区別した。壊したproduction実装でL0が失敗することを実証した。
- 新Block試験は出力読取前に`finish()`する。非同期完了を待たない試験の初期数値FAILも保存した。Oracle閾値と当初のmodulation gate値は維持した。
- 実モデルtestの「bit-exact」は浮動小数点`==`からbyte比較へ変更する。符号付きゼロも区別する検査強化であり、inference codeは変えない。計測binaryと最終test binaryは別のhashで記録する。
- Event時間の名称は計測区間の実態を説明する。Attentionはstatus集計、QKV/outは残差Gate、MLPは正規化・準備・残差更新も含む。

strict policyの実モデルFAILは既存backendでも参照接続前に再現した。閾値・kernelを変更せず、normal生成・独立Oracleの成功と分ける。この監査のAPPROVEはstrict gateや本人の視聴承認を代替しない。

証拠scriptの再監査はAPPROVE。空のdirectory同士を比較してPASSしないようone=11/eight=25の期待集合を必須化し、CLIのdtype・要素数・payload bytesとMP4不一致を検査する。再現手順のcwd、script/prompt配置、新しい空root、CMake設定、spill scriptのpathも明確にした。`performance.py`は両workloadの2run、Ref2VAの16step、profile成功とprewarm residencyを必須にする。

実測確定後の最終判定もAPPROVE。source18件の測定版/最終版hash、Ref2VA25保存fileと固定fixture8件、最終verifier11/25file、T2VAの2runと前Phase媒体/Latent、時間・VRAM/RSS/write、final-byte-check全8 commandを確認した。数値矛盾や未達gateのPASS扱いはない。host steady-clockのstep wallがCUDA Event区間と混同されないよう、報告表の見出しとJSONの説明を修正した。
