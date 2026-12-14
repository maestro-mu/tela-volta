# D1　変更前の依存関係

起点 `84680f06f3e5b5ea6efcc2d6008bb9b4473067fd`。両ホストで CUDA 12.9、GCC 14、Release、テスト有効。sweet で [70](before-70.json)、mandarin で [86](before-86.json) を単独構成し、ビルド先の `.cmake/api/v1/query/codemodel-v2` を作ってから configure、[closure.py](closure.py) にビルド先を渡した。全ターゲットの `dependencies` は File API の辺、`closure` は自分を含む推移閉包。interface は消費側に展開される。defines は各 compile group に現れた TELA 名の和集合。製品は tela と tela-cli から到達する target の和集合で、静的アーカイブから抽出した関数や実行された機能の数ではない。

| 時点 | SM70 単位 / パス | SM86 単位 / パス | 主な増減 |
| --- | ---: | ---: | --- |
| [8A](../phase-3b.3-8a/closure.json) | 99 / 96 | 182 / 180 | Dense 専用 registry と pipeline が残っていた |
| [8B](../phase-3b.3-8b/closure-final.json) | 102 / 99 | 184 / 182 | 70 は上記2本を外し registry、pipeline、conditioning、volta、codecs_fp32 を追加。86 は conditioning と modern を分離 |
| 8C 後半承認時 | 106 / 103 | 187 / 185 | 双方に dit_store と embedding、70 に dit_fp32 と dit_render_fp32、86 に H3 checkpoint を追加 |

共通87パスには同じソースから違う契約を選ぶものもある。移行の判断は所有と依存による。

| 分類 | 移行する内容 |
| --- | --- |
| 共通 | core、gpu、vram、common、engine_util、Audio VAE、H3 の Request、pack、条件付け、DiT の配置、Qwen の embedding は標準の所有者に置く |
| ISA 別 | 70 の attention/compat 3本と conv/compat/leaf.cu は限定列挙。86 側の再帰探索と 120 系専用オブジェクトを混入させない。linear/compat/a16 と norm/f32 は既に両方にある |
| 精度別 | NN f32 3本、dense、dit_fp32、dit_render_fp32、codecs_fp32、video_vae_fp16、Qwen f32 と vision_f32 は SM70 に残す。共有ヘッダーの型と encoder の制限には同じ定義を伝える |
| 機能別 | pipeline/volta と modern、plan の options 単独と全体、LoRA、潜在拡大、他 family、export、codec gazer を分ける。registry とリンク先を揃える |
| 診断専用 | tela-volta-* 3本とモデル必須 test は配布しない。trajectory.cpp は本番の検査も持ち、fixture 変換部分だけが診断用 |
| 重複 | 両系統の library、Engine、CLI、Test と install の定義。70 の engine.cpp は標準の OBJECT に移す。registry と c_api の static / shared コンパイルは ABI の区別を維持 |
| 廃止候補 | tela_volta 系6ライブラリ、部分構成用マクロ、専用早期 return。外部依存の固定・拒否、数値 backend と診断の機能は残す |
