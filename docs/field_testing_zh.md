# 实机测试与问题反馈

按[构建与启动指南](getting_started.md)选择 ROS 发行版并加载本次安装环境。确认前端持续发布机体坐标系点云和对应里程计，记录使用的 Git 提交、雷达型号和地图来源。

## 每次测试建立独立目录

准备一份自己的完整 YAML 配置，topic、frame、前端外参保持现有已知配置。
localization / map_extension 必须设置已有地图的**绝对路径** `map_path`；
不要用保存输出目录冒充输入地图，也不要原地覆盖原始地图。

```bash
source /opt/ros/humble/setup.bash
# 在此加载本次构建的工作区 setup.bash
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
RUN="$HOME/n3mapping_runs/$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
NODE="$(ros2 pkg prefix n3mapping)/lib/n3mapping/n3mapping_node"

ros2 run n3mapping n3mapping_support_bundle.py prepare \
  --run-dir "$RUN" \
  --config /absolute/path/to/your_n3mapping.yaml \
  --mode localization \
  --node-executable "$NODE" \
  --diagnostics
echo "RUN=$RUN"
```

将 `--mode` 换成 `mapping` 或 `map_extension` 即可测试对应模式。
这个命令只读取节点的 build identity 并准备目录，**不会启动节点**。
它保存配置副本、构建信息和反馈说明，并把本次地图输出导向新目录，不改输入地图路径。
使用普通节点配置；不要与锁定参数的 `n3mapping_product_runtime.py` 混用。

`--diagnostics` 显式开启已有的重定位、回环和逐帧性能 JSONL，适合短时故障复现。
这会增加日志 IO 和计算开销，不应把带诊断的资源数字当作默认配置性能。
正常长期运行可省略该选项；工具不覆盖原配置中的 enable 值。
本候选由共用模块轮转，当前文件和历史文件合计不超过 100 MB。
长期运行应给每个实例配置固定的 `N3MAPPING_LOG_DIR`，跨重启沿用。
下面的 `RUN` 是独立的短时测试实例；验证重启时也沿用这个 `RUN`。
反馈包上限与运行日志上限分别生效；前端、RViz 等进程有各自的日志策略。

同一台机器用 Fast DDS 传大点云时，启动所有参与进程之前，按
[DDS 共享内存说明](logging.md#humble-and-fast-dds-shared-memory)选择
足够的 SHM 段。仓库的 `config/fastdds_local.xml` 为 64 MiB、仅本机的受控配置；
雷达或前端跨机器时先调整网络接口，不能直接照用 loopback 限制。

## 像平常一样分别启动节点

在准备目录的同一终端启动 n3mapping：

```bash
set -o pipefail
N3MAPPING_LOG_DIR="$RUN/managed_logs" ROS_LOG_DIR="$RUN/ros_log" stdbuf -oL -eL "$NODE" \
  --ros-args --params-file "$RUN/config.yaml" \
  --params-file "$RUN/overrides.yaml" \
  2>&1 | tee "$RUN/n3mapping.log"
```

前端、RViz、bag（如需要）仍由你在其他终端启动。不额外设置 domain，不使用
systemd runner。新终端需要重新 source，并将 `RUN` 设为上面打印的同一个目录。
前端命令末尾可加 `2>&1 | tee "$RUN/frontend.log"`，不要记录无关终端输出。
需要 RViz 时可单独执行 `ros2 run rviz2 rviz2 -d "$(ros2 pkg prefix --share n3mapping)/launch/n3.rviz"`。

节点运行时，可在另一终端保存实际参数（先设置同一个 `RUN`）：

```bash
ros2 param dump /n3mapping_node > "$RUN/parameters.yaml"
```

如果服务调用失败，请保留错误，不把空文件当成成功参数快照。其他命令行覆盖也要写入
`issue.md`；准备阶段的配置副本不能代替运行时参数。

mapping / map_extension 测试结束前，在另一终端保存地图：

```bash
ros2 service call /n3mapping/save_map std_srvs/srv/Trigger '{}' \
  2>&1 | tee "$RUN/save_map.log"
```

检查返回 `success=True`。地图保留在本次 `RUN`，**不会进入日志反馈包**。
然后正常 Ctrl+C 停止各节点，让异步日志排空。可以用相同命令在同一
`RUN` 中重启，完整日志会保留并受同一总额约束；不要重复执行 `prepare` 覆盖目录。
查看 `$RUN/managed_logs/runtime.log`，或执行
`ros2 topic echo /n3mapping/logging_status` 检查写入失败及溢出计数。

## 导出反馈包

先填写 `$RUN/issue.md`，特别是问题发生时间、预期/实际行为、复现步骤。
截图或视频单独保存，不能仅凭“程序没报错”判断位置/yaw 正确。

```bash
ros2 run n3mapping n3mapping_support_bundle.py pack \
  --run-dir "$RUN" --output "${RUN}.zip"
unzip -l "${RUN}.zip"
unzip -p "${RUN}.zip" bundle_report.json
```

如果 ROS 环境不可用，可用仓库里的脚本离线打包：

```bash
python3 -B ~/ros_ws/src/n3mapping/tools/product/n3mapping_support_bundle.py pack \
  --run-dir "$RUN" --output "${RUN}-offline.zip"
```

- 只选择本次目录中约定名称的配置/文本日志、`managed_logs/` 的事件和健康记录、数字后缀轮转文件，以及 `ros_log/` 下的 `.log`。
- 不扫描整个 `~/.ros`，不收集环境变量、密钥、地图、bag 或指向外部文件的符号链接。
- 默认单文件最多 8 MiB、总文本最多 64 MiB。大日志保留头尾并以 `.excerpt` 标识，
  `bundle_report.json` 记录保留字节范围；它不是完整 JSONL，不能直接代替原日志跑分析。
- 缺文件、截断或日志在打包时变化都会报告 `incomplete=true`；这不是运行成功/失败判定。
  原始文件不修改、不删除。需要更多原始日志时，在确认磁盘和传输预算后调整
  `--max-file-mib` / `--max-total-mib`，另取一个输出文件名。
- ZIP 不自动脱敏，配置/路径/轨迹仍可能含敏感信息。分享前先解压到独立目录审阅，
  对要分享的副本脱敏，不覆盖原始诊断记录。

将审阅后的 ZIP 和截图发回当前开发任务，或作为 GitHub Issue 附件（上传能力和大小限制
以界面为准）。**不要 git add 日志、地图或 bag，也不要把私密场景材料提交到公开 Issue。**
文本日志通常足以定位阶段和异常；需要重放才能解释的问题，再单独提供最小 bag/地图，
不是每次反馈都上传全量数据。

## 第一轮实机验收

依次测试建图、保存重载、定位、续建图及再次保存重载。记录正确性、失败时是否明确拒绝、
CPU/内存是否满足实机需求。新硬件的预算由实际任务决定，不直接套用 Jammy 上的历史数字。
遇到问题先保留本次运行目录，不靠反复调阈值掩盖。修复只针对可复现问题，并保留对应回归。
