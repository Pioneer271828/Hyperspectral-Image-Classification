# WP11／WP12 冻结路径部署成本

在授权 LXC 从同一份干净检出运行。完整提交 SHA 与输出均由正常入口校验。旧的 `register` 和 `run` 子命令仍消费原 WP11 冻结清单，默认完整 FP32 路径保持原样。

## 预登记和执行

```bash
repo_sha=$(git rev-parse HEAD)
python_bin=/home/lbx/hsi-pioneer271828/envs/hsi/bin/python
runs=/home/lbx/hsi-pioneer271828/runs
out="$runs/wp11-deployment-review"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
"$python_bin" -B scripts/run_wp11_execution.py --expected-commit "$repo_sha" \
  deployment-register --runs "$runs" --out "$out"
plan_sha=$(sha256sum "$out/measurement-plan.json" | cut -d' ' -f1)
"$python_bin" -B scripts/run_wp11_execution.py --expected-commit "$repo_sha" \
  deployment-measure --runs "$runs" --out "$out" --plan-sha "$plan_sha"
"$python_bin" -B scripts/run_wp11_execution.py --expected-commit "$repo_sha" \
  deployment-synthetic --runs "$runs" --out "$out.synthetic"
"$python_bin" -B scripts/run_wp11_execution.py --expected-commit "$repo_sha" \
  deployment-audit --runs "$runs" --out "$out" --plan-sha "$plan_sha" --synthetic "$out.synthetic"
```

登记固定三景已授权原生开发 Bank 的中位面积块，每景全带和中心缺带两个请求。另封存徐州已有匹配轻/重模型的相同五个无标签模型输入，沿用历史比例、原始波形和开发角色。选择依据只用块几何和已发布资格。真实路径均为固定只读推理。Issue 249 的残差头与上面这些轻重模型来自不同合同，保留只读引用。历史 54 例纯常驻装载/计时仍作为旧统计口径单列。

| 范围 | 所计工作 |
|---|---|
| 冷启动到首个可用预测 | 全新进程、导入、入站权限核查、模型载入、输入 I/O、必要预处理/构图、同步前向、CPU 预测物化。另记进程退出耗时 |
| 暖态端到端 | 模型驻留，重新读取登记输入、共享预处理、设备传输、实际路径和预测物化 |
| 纯常驻前向 | 模型和输入驻留，包含模型内计算与原生图构建。移出输入 I/O 和输出校验 |
| 并发吞吐 | 两个独立进程均准备完成后同时放行。以到最后预测物化的壁钟计算吞吐，另保留逐请求时延 |

“冷”指新进程。OS 页缓存不人为清理和控制。分位数由原始重复样本计算。每条数据保留批量、总像素、同步、预热、模型/图调用和各自设备。并发的 RSS/显存峰值按单工作进程取最大。CUDA 另用事件记录同步 GPU 工作，和进程端到端计时分别汇报。轻路完成时图构建为零，完整路按实际请求构图。图缓存只用于经验证模型、完全相同原生请求与生成特征的冻结测试，不作为真实计时默认路径。

CUDA 用同一物理 UUID 映射和资源锁。样本准入需至少 12,288 MiB 空闲且利用率至多 60%，确定 UUID 后可给 `deployment-measure` 和 `deployment-synthetic` 加 `--gpu "$gpu_uuid"`。设置 `CUDA_VISIBLE_DEVICES` 为该 UUID。CUDA 前向使用已登记的确定性稀疏计算协议。新进程继承同一租约和算术合同。设备各自发布，切换物理卡产生独立证据。若阶段失败，保留 attempt 日志并再次运行同一计划。已接受的阶段复用，未发布的阶段重新测量。并发采集到预定的阶段锁后，禁止覆盖已有记录。

## 校准和确认边界

合成模式复用独立 Bank 的审批接口，以校准角色拟合固定 margin 网格，写入冻结记录后才从独立父块读取确认请求。两组覆盖与回退预算共享相同输入、模型种子和支持种子。达到预算以外仍安全回退并记超额。匹配随机控制在波段、块大小和覆盖分层内匹配实际轻、重调用次数。确认只消费冻结阈值。独立真实校准与确认尚待数据授权方发布，真实动态收益表保持空缺。

WP12 发布包含分设备的真实四范围计时、旧版引用和单独的合成路径质量。探针、温度介入和可变光谱缓存不进入部署计时。源码实例中使用现有常驻语义，没有开真实训练、原始真值或 query。

## 逐请求工程入口

`deploy-stream` 只开放已冻结合成夹具。它复用 WP11 合成验收的 margin 阈值 0 与覆盖下限 0.8。已发布真实开发路径继续使用其原有准入，真实阈值还需原独立校准和确认。该命令接收逐请求 JSON Lines，不要求预告流长、未来分层或整批请求列表。

```bash
printf '%s\n' '{"seq":0,"fixture_id":4,"kind":"known"}' '{"seq":1,"fixture_id":9,"kind":"unknown"}' |
  python -B scripts/run_wp11_execution.py --expected-commit "$repo_sha" deploy-stream \
    --engineering-fixture --heavy-budget 1 --out /dev/shm/wp11-stream-example
```

每次到达只执行并提交一个请求，然后立即输出一行状态。重调用预算是软上限，结束时允许剩余。覆盖不足、固定 margin 拒绝或轻路失败仍走原重路，超额按原因记账。要求的重路失败时发布错误，无预测输出。逐条提交保留模型、请求及端点身份与实际轻、重、建图计数。EOF 发送汇总，可继续从下一序号接收。

同目录恢复要求同代码、冻结模型和预算。已提交序号重送相同请求可返回原结果而不做新前向。若仅存在写入意图，`--retry-interrupted` 仅允许重试同一请求，收据将既往可能已做的工作按未确定次数及上界单列。该入口不使用闭批内容排名、已知清单随机计划或新阈值。源码测试以外，`scripts/audit_wp11_online.py` 用真实进程管道在递交后续输入之前等待首个结果，并核对换尾、重排与强制中断恢复。延迟仅描述合成工程过程。

### 已发布开发影像逐请求重放

`publish-released-stream` 核对论文 C 原 2036 开发方案和既有无标签输入包，生成仅供该封存发布使用的模型与坐标描述。发布范围限原五个开发块及其四个已交付波段视图。服务进程只在收到一条 `{"seq":0,"request_id":"已发布视图ID"}` 后读取和物化对应原始开发块。该入口与合成 `deploy-stream` 分开。它使用授权目录的固定发布身份和已认证视图，呼叫次序与流长由实际到达决定。

`deploy-released-stream` 需要 `--paper-case`、`--release`、`--release-sha256`、`--policy` 和仓外内存日志目录。支持 `fixed_light`、`fixed_full` 和 `hash_direct`。直达对照另要求预登记 `--seed` 和 `--heavy-budget`。种子与当前合法身份的固定哈希产生计划，预算只按累计重调用及未提交尝试的保守上界兑现。短流可余留预算，耗尽后可将非必需的重路分配转到已获准轻路。轻路失败仍需重路但无余量时返回显式错误。已提交重送只回读原结果，同一待提交尝试的显式重试仍受硬预算。持久化范围为进程间保留的 LXC 内存目录。

真实只读重放仅验证调用、端点及部署时间。不同路由的冻结端点比较与真实阈值独立确认仍各自遵循原合同。

九个已批准的徐州开发模型也可用 `--policy spectral_support_direct --heavy-budget 10` 做原 FP32 的流式对照。它仅比较已到达请求的保留轴和已认证名义轴。保留轴首尾之间若缺去至少一半名义间隔，优先执行重路。连续裁剪按裁剪后区间内的支持判断。缺少可信元数据沿用必须重路的回退，达到硬预算时返回明确的未发布状态。预算消耗包含可能已经执行重路的中断尝试。可选 `--record-request-cost` 单列支持检查耗时，恢复回读不生成新的推理计时。

原顺序、逆序与稀疏输入后置顺序在[固定计划](../references/wp11-quality-online.json)登记。四臂各自一次不计时热身及六次重复，模型两臂在同一物理卡。对照完成后的标签评分只使用原开发点。此规则以波段支持为依据，无拟合，正式独立校准和确认仍按原合同。

### WP10 冻结压缩生产暖态

已验收的徐州单层 INT8 可用 `scripts/run_wp10_fixed_session.py` 做五块整扫的常驻进程对照。每一条输入行只有连续的 `seq`，对照两版已合格整数实现与原同预算 FP32。每扫重新校验并装载原胶囊，在原执行器跑固定重路和既有整扫 FP32 回退，通过旧设备端点指纹后再提交。入口使用原冻结的源码、观测、两个各自的证明和物理 GPU 身份。原默认精度由原入口继续决定。

资格、重复数和限制见[固定会话计划](../references/wp10-fixed-precision-session.json)。`scripts/benchmark_wp10_precision_session.py` 做常驻进程与新进程的到达至发布计时。逐层输出差异与实际整数内核在单独的 `scripts/audit_wp10_precision_session.py` 检查。V5 逐类保护通过新旧端点身份继承原回执。

同一授权 LXC 的干净检出，沿用上文 CPU 变量。供给已发布的 WP10 低秩清单和旧独立 CPU 成本回执的绝对路径及 SHA。候选为原三恢复种子各自的 dense 与 r16，端到端暖态每次重新读取已发布的观测包。

~~~bash
entry=scripts/run_frozen_cpu_deployment.py
"$python_bin" "$entry" --expected-commit "$repo_sha" warm-register \
  --input "$manifest" "$manifest_sha" --reference "$cpu_receipt" "$cpu_sha" --out "$runs/wp10-warm-plan"
plan="$runs/wp10-warm-plan/plan.json"
plan_sha=$(sha256sum "$plan" | cut -d' ' -f1)
taskset -c 0 "$python_bin" "$entry" --expected-commit "$repo_sha" warm-cost \
  --input "$plan" "$plan_sha" --out "$runs/wp10-warm"
~~~

WP12 的 `scripts/ingest_wp12_evidence.py --wp10-deployment-review` 接收 `--expected-commit`、新仓外 `--out`，以及 `--warm`、`--cold`、`--cuda`、`--cuda-audit`、`--onednn-quality`、`--onednn-cost`、`--wp11-cpu`、`--wp11-cuda` 各自的绝对路径与 SHA。实际暖态工作提交、旧清单生产提交、冷启动或历史 CUDA 的不同计时范围均在结果中保留。[实际数据与护栏](../../research/reports/WP10_WP12_冻结低秩暖态生产与配对成本_20261120.md)

### 冻结低秩 CUDA 及 oneDNN 配对

先按上文 `warm-register` 形成无标签计划。把同一计划在 CPU 下用 `warm-reference` 生成完整概率与 SHA，一次独立重载核对原 CPU 三头哈希。CUDA 在共享物理锁内验证当前资源及设备。设置单个已达标 UUID 和确定性工作空间，沿用同一正常入口。

~~~bash
"$python_bin" "$entry" --expected-commit "$repo_sha" warm-reference \
  --input "$plan" "$plan_sha" --out "$runs/wp10-rank-reference"
CUDA_VISIBLE_DEVICES="$gpu_uuid" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  "$python_bin" "$entry" --expected-commit "$repo_sha" warm-cost \
  --input "$plan" "$plan_sha" --reference "$reference" "$reference_sha" \
  --gpu "$gpu_uuid" --out "$runs/wp10-rank-cuda"
~~~

`onednn-register` 使用已获批质量回执 `--input PATH SHA` 和原无标签观察 `--reference PATH SHA`。用原兼容 TorchAO 0.15 Python 环境，CPU 隔离下执行 `onednn-cost --input PLAN SHA --torchao-source SOURCE --out OUT`。它按原同预算 FP32、实际整数单层与保护回退进行测量。

WP12 在原 `--wp10-deployment-review` 参数上可附加 `--new-cuda PATH SHA`、`--new-onednn PATH SHA`。输出 `device-quality-cost.csv` 和保留原逐类指标、保护、计时边界的 JSON。当前“首回”从已经重新加载的模型接收请求计时，原历史 CPU 冷启动另有自己的新进程范围。[本轮实测](../../research/reports/WP10_WP11_WP12_冻结推理跨设备与oneDNN复核_20261120.md)
