# sweet で使用できる profiler と追加計測案

対象は実行ホスト sweet の Linux、Tesla V100 PCIe (GV100/SM70)、driver 580.196.07、CUDA Toolkit 12.9.86。WSL は SSH のクライアント。4B の読み取り確認で `ncu` / `nsys` は PATH になく、既設 nvprof 12.9.79、`RmProfilingAdminOnly: 1`。4A は /usr、/opt も検索済み。CUPTI のサイズ照会と range enable は通ったが実読出しは error 35、nvprof の単一 metric 試行は内部エラー4212:27。いずれも counter 値は欠測。[4A Range 試行](evidence/phase-4a/range.log)・[nvprof 試行](evidence/phase-4a/counters.log)・[対象環境・revision](evidence/phase-4a/identity.json)

| 選択 | 対象と手順 | 得られる判断 |
|---|---|---|
| 現状のまま | CUDA Event、nvprof の concurrent kernel/activity、CUPTI Activity、NVML、ptxas / cuobjdump。特徴が異なる通常 head、補正 head、V partial、GEMM を単独で選ぶ | call数、GPU時間、静的 register/shared、命令と tail の確認。Tensor 利用率、L2 hit、DRAM bytes、warp stall は取得できない |
| 既設 CUPTI に限定権限 | 承認後、管理者が既存4Aの `range.cpp` と対象 kernel を確認し、lock 下で **その子プロセスだけ** に必要な権限を与える。最初に1回の `sm__ctas_launched.sum` で実読出し確認 | カウンタ access 自体を検証。nvprof metric 一覧は権限の証明にならず、旧 API の内部エラー解消も保証されない |
| Nsight Compute | CUDA 12.9 Update 1 に同梱される **2025.2.1.3** の Linux x86_64 CLI。2025.2 GPU 表の GV100 は Deprecated（計測対象）。現行版の GPU 表は Volta=No。版を固定し既存 binary と driver を維持 | occupancy の実績、SM 計算、warp stall、L2／DRAM で Dense の改良案を選別。解析の replay 倍率・cache 条件が変わるので通常 wall は別計測 |
| Nsight Systems | 同 Toolkit 表で **2025.1.3.140**。対象 GPU/driver の CUDA timeline を小さなプロセスで smoke test。 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o short ./bench` → `nsys stats short.nsys-rep` | CUDA API、kernel/copy の重なりと stage 境界。既存 NVTX の DiT 粒度は不足。GPU metrics sampling の機種対応と CUDA tracing は別。全尺で重複計測する意義は低い |

版の根拠は [Toolkit 12.9 Update 1 の構成表](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)・[Nsight Compute 2025.2 の GPU 表](https://archive.docs.nvidia.com/nsight-compute/2025.2/ReleaseNotes/index.html#gpu-support)・[現行版の GPU 表](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#gpu-support)・[Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/)。

## 導入・権限・復旧

1. まず既設 nvprof/CUPTI の非特権計測を使う。追加導入の承認後は NVIDIA の archived Linux x86_64 standalone CLI を選び、版、ハッシュ、依存関係と空き容量を記録。ドライバ、toolkit メタパッケージ、GUI の自動追加を避けて専用ディレクトリに展開、あるいは管理者が対象バージョンの profiler パッケージだけを導入する。絶対パスの `--version` と `ncu --list-sets` を確認する。既存環境に永続 PATH を足す必要はない。
2. 個別承認があれば、sweet 管理者が限定した単体試験を1回実行する。NVIDIA は root/CAP_SYS_ADMIN に加えて R565 以後の CAP_PERFMON を案内する（secure execution 制約あり）。専用プロセスへの最小付与で成否を読み取り、シェル・Python 等の汎用 binary に永続 capability を付けない。ユーザー全員へのアクセス開放は他ジョブの挙動を推定できるため影響が広い。[NVIDIA の権限説明](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)
3. `ncu --query-metrics` で GV100 の実名と単位を取得。例は tensor pipe/SMSP active、warps active と eligible、long scoreboard・barrier stall、L2 hit/throughput、DRAM read/write。存在する指標だけを選ぶ。代表の full、mixed_full、semantic と V 旧／tile を kernel name・launch count で各1起動に制限。clock-control none を指定し、cache-control と replay mode、温度・clock、metric 取得拒否も記録。利用前後に lock、free、常駐ジョブを確認。元の eager A/B のレイテンシと対応させる。
4. 恒久設定が不可避な場合の選択肢は R580 の `NVreg_RestrictProfilingToAdminUsers`。0は一般ユーザーに全体開放、1は制限を復元。変更前の modprobe 設定・initramfs 状態を記録し、承認された保守時間にだけ反映する。ドライバモジュール再読み込みまたは再起動は GPU クライアントに影響する。復旧時は元設定・必要な initramfs を戻し、再読み込みまたは再起動後に /proc 値と通常ユーザーの拒否、既存サービスを確認。単発の権限付与の場合は子の終了で解除し、導入物は対象版のみ除去できる。

今回は追加パッケージ、管理者計測、driver 設定変更・再起動を実施していない。SM70 の stall 原因は未確定であり、カウンタ取得が承認されなくても [Dense の時間・数値 A/B](dense-attention-design.md) は独立して実行できる。
