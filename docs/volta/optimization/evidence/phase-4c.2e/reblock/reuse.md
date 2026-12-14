# 4C.2E-1　本家関数と独立経路の対応

[本家 2ec10aa の kernels](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/kernels/attn/spark) と [plan](https://github.com/sfumato-ai/tela/tree/2ec10aadba0d95899f587c38952504ca92bfe151/native/src/plan) を確認した。Reuse は既存コードまたは記載した規則の維持、Adapt は境界や表現を合わせた実装、Replace は演算・実行方式の置換。対象外の関数は変更せず独立 runner から呼ばない。

| 参照関数 | 区分 | 今回の扱い |
|---|---|---|
| reblock.h の Domain / Source、fit_factor、reblock、reblock_bytes | Adapt | 静的 table と sample、head 別 sparse ID、明示的な shape と実メモリを Runner で管理。d=128、64～30,950 sparse 行、最大 56 heads、非 chunk で検証 |
| reblock_project.cu の hilbert_distance、hilbert_samples | Reuse | fork の同名関数をビルド時に抽出。通常 planner と同じ (1,1,sparse) で CPU が準備。4C.1 の独立 Hilbert 順と全 sample を照合 |
| gram_offset、round_bf16、factor_kernel、fit_factor、launch_factor_samples、factor_smem_bytes | Replace | 本家は詰めた三角領域と平均による中心化、fork の旧 kernel には平均項がない。sample_q と center_q で平均を先に引き、FP64 batched GEMM と大域メモリの cholesky で処理。pivot 不正は無効化 |
| project_kernel、launch_project、project_smem_bytes | Replace | pack_k と FP64 DGEMM または FP32 SGEMM。元の FP32 K を使い、後段で使う FP16 行指数とは別管理。RMS / RoPE を再適用しない |
| reblock.cu の children_of、child_of、decode_node、walk、fill_child_cum、child_at | Adapt | Tree に行内容に依存しない二分木の開始位置と容量を展開。最大 4 二分ごとに landmark を再取得。奇数 leaf の余分な 1 枚は左 |
| load_landmarks、centre_of、unit_of、direction_of、split_record、build_directions、root_kernel、level_directions_kernel | Adapt | landmarks の 256 threads が 32 区間の中点を読み、正の重みの最遠ペアを添字順で選ぶ。単一候補では同一点を使う。方向による重み付き分割を 2 回更新し、子に配分を引き継ぐ。正規化の下限 1e−12 は 4C.1 と同じ |
| div_full、warp_sum、unpack8、score_tile、load_wanted、root_score_kernel、level_score_kernel | Replace | 元の BF16 変換、ldmatrix、後発 MMA に依存せず、warp 内の FP64 積和で row_scores を計算 |
| make_key、key_score、shfl_xor_key、quant_of、sort_keys、radix_route、block_ballot_prefix、deal_to_children、route_kernel、level_route_kernel、level_kernel | Replace | 4C.1 の score 順、同点は小さい sparse ID を維持。FP64 の ±0 を同一視し、順序保存キーを 8 bit ずつ選択。warp ballot と prefix で元順を保って scatter。余りは大きい norm を優先し ID 順に末尾へ。本家の大 node の量子化キーや half score との同値性は主張しない |
| level_layout、max_node_rows_for_smem、route_smem_max_tokens_for_smem、carve、device_node_rows、reblock_bytes_for_cap、reblock_max_node_rows_for_smem、reblock_max_node_rows | Replace | projection、32 点、方向、score と 2 枚の ID を直接計上。radix 用 shared は CTA ごとに固定。動的な node 上限探索を不要にした |
| validate_inputs、launch_root、launch_level_t、launch_level、launch_level_global、execute、reblock | Adapt | Runner の shape 検査、compute の各階層、mapping と gather へ。分割中に host へ score を転送しない |
| reblock_chunked、note_margin、reblock_probed | Reuse（対象外） | chunk、teacher、margin は製品のまま。検証用 dump は GPU 完了後に独立照合 |
| plan/spark.cpp の is_sparse、sparse_rows、order、samples | Reuse（規則） | 4C.1 layout と同じ sparse-first の安定順。logical から engine への表を連結。active_only と compact query は対象外 |
| state_bytes、scratch_bytes、begin、tables、make | Adapt | CPU は静的対応と所有者を用意。Q/K が同一の sparse 置換を使い、sink は固定。出力・LSE は engine 順に戻す |
| reuse_permutation、make.cpp の is_dense_step、warmup_steps、wants_reblock_cache | Reuse（規則） | warmup 後の最初は計算。保存 step が同一 block の直前のみ hit。hit では保存しない。最終 step で新規保存しない |
| plan/cache.h と cache.cu の host_pin_budget_bytes、ReblockCache の構築・破棄、prepare、wait_d2h、invalidate、can_reuse、store_async、issue_prefetch_unlocked、load_async、slot、host_bytes、sync、release | Reuse（コード） | fork の cache.cu をそのままコンパイル。SlotCache が所有者照合、実 pin 確認、両 stream の完了と破棄を補う。0 step の −1 sentinel を拒否 |
| make.cpp の Resources、open、close、release_caches、sync、state_bytes、scratch_bytes、begin、begin_block、make、finish | Adapt | 独立 runner が attempt 内でのみ確保。shape、layout、engine 配列、request、device、model、weights、方式、attempt を照合。共有 DiT からは未接続 |
| spark_rows_in_range、resolve_qkv_chunk、dense_state_bytes、log_spark_fallback、cached_reuse_blocks、ref_cache_is_full_step、step_reuse_max_blocks、reusable_begin、ref_cache_active、record_ref_cache_perf、reuse_max_blocks、reuse_blocks_for_step、decide_rows、should_skip_step | Reuse（対象外） | 既存製品の shape 制約、参照 K/V、step skip、Dense の判断を温存。独立試験では固定 shape と連続した合成 step のみ使用 |
| parse_on_off、parse_ref_cache、format_step_mask、ref_cache_steps_label、ref_cache_mode_label、parse_cuda_graph、set、AdaptiveBoundary の prepare / release、cache の ReuseCache 全関数、raw_kv_bytes、rel_l1_accum_gpu / kernel、forecast_x0_gpu / kernel | Reuse（対象外） | CLI、Graph、適応境界、予測と参照 cache の既存動作を変更しない |

ソースの再利用元は開始点の BUSL-1.1 と既存第三者 notice を維持する。生成した接続用翻訳単位と外部依存の派生 header は sweet の検証ディレクトリだけに置く。
