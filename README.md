# XR hand tracking

独立的手追踪仓库，分别生成核心与可选 Quest 后端两个 Debian 源码包。当前可选 Quest DSP 后端复用原始
DETV62、DPEV30MG backbone/fusion、MGV30MG 权重，在 Hexagon 执行原子图，
ARM 执行原 FP32 头与几何解码。不使用 Mercury。

原模型的 `valid_multi_view` 支持每手单目/双目独立选择。只有一个真实相机
检出时，用该图填充固定 DSP batch 的两格，但 FP32 头明确选择单目特征；
不会把重复图当成双目。周期重检漏检时，仍用上一帧已跟踪手的几何生成当前
画面裁剪，让存在概率头决定是否丢失，不在推理前清空该手。过期、生产者切换
和无效输出仍重置状态，不发布旧图的手姿。

已从固件原 `libtrackingengines.so` 恢复编译默认置信度：按原模型的单目/双目
`GT_SKEL` 校准系数缩放 sigma，分别计算整手与五指置信度。整手存在性使用
`hand_existence > 0.5`；指尖低置信度不能单独否决整手。原默认指尖阈值
0.035、局部阈值 -0.29、可靠姿态阈值 0.1；`frames.jsonl` 保留各分数、
校准 sigma 与视图数量。不再用额外的“80% 关节点在检测框内”或所有指尖
3 厘米至 2.5 米深度门槛否决整手。公共 DPE 输出沿原版转换：负数为 -1，低于 0.5 的非负分数为负零，
大于 1 截断；`smoothed_*` 在这个转换边界复制本帧分数，不添加猜测的 EMA。
已知分支之后的应用级发布回调不据此宣称全部等价。

MGV30MG 的 169 帧零填充历史包含原 DPE 前八个关节角和 128 维图像特征，
不插帧或复制首帧。Hexagon 执行原 51 节点/342 常量图，ARM 使用原 64→8
Linear 权重和 softmax。按原版 0.3333 阈值及重复事件抑制输出滑动、轻触、
PinchStart/PinchEnd；双手首次输出按原版 warmup 抑制，不强制等满 169 帧。捏合起止驱动现有桌面的保持动作，
源丢失独立释放每手；抓握仍使用几何弯曲分数。原 DPEConfig 编译默认关闭的 HeuristicsDetector 未额外启用；
运行时配置覆盖及应用级动作锁仍与整套 Quest 交互策略有所区别。

`xr-device-io` / `xr-head-tracking` 保持唯一相机和 IMU 所有权。
本服务只收匹配曝光阶段的只读 memfd，输出手姿态和手势，不打开相机。
慢消费者被断开，手推理不阻塞头部生产者。服务失败不停止 SLAM。

## 软件包与启动

- `xr-hand-tracking`：MIT 服务管理、姿态/手势 IPC、状态工具。
- `xr-hand-backend-quest-dsp`：可选 ARM64 后端；包含 CC BY-NC 4.0
  的 UmeTrack 几何适配，归非自由组件选择，原始 DSP/模型二进制不随包分发。
- `libxr-hand-dev`：唯一维护的公开 ABI、C++ 客户端、CMake `XRHand::api`。
- `xr-hexagonrpc-daemon` 由 FastRPC 仓库提供，不复制维护第二套传输代码。

核心在仓库根目录构建：`dpkg-buildpackage -A -us -uc`；可选后端在
`backends/quest/` 运行 `dpkg-buildpackage -b -us -uc`。核心源码归档明确排除
Quest 后端代码，SDK 安装到架构无关的 `share/cmake/XRHand`。交叉构建使用目标发行版的库与
shlibs 元数据；可显式提供 `XR_CROSS_LIBDIR`、`XR_CROSS_SHLIBS`。
安装不启动、启用服务或切换 XR。`openkylin-xr-hands` 仅选择组件，
`vr-hands` 组合锁固定源码提交与头文件摘要。

配置 `/etc/xr/hand-tracking.json` 的私有标定、型号运行库和模型目录。
已验证的本地模型包可用 `xr-hand-import-assets --from-bundle <目录>` 导入；
导入校验原模型身份和每个资产 SHA-256，失败不会覆盖已有资产。
每次启动再次核对锁。标定不进入源码、通用型号资产或公开包。

会话配置中显式启用：

```json
{"hand_tracking":{"enabled":true,"unit":"xr-hand-tracking.service",
"camera_socket":"/run/xr-hand-tracking/camera/input.sock",
"state_socket":"/run/xr-hand-tracking/state.sock"}}
```

会话管理器先启动已有头追踪生产者，确认真实头数据后启动手消费者；
退出时先清理手 DSP PD，再清理头部采集。可选手输入配置通过
`XR_HAND_STATE_SOCKET` 选择 Monado 手设备对；默认配置继续注册物理手柄。
只注册一对左右手角色，避免两个来源争用同一角色。
Shell 设置 `XR_SHELL_INPUT_MODE=hands` 时保留射线与落点，隐藏实体手柄外观；
捏合沿现有触发动作选中/拖动，抓握沿 squeeze 动作执行 6DoF 抓取与双手缩放。
系统保持原手柄配置可切换。Shell 从标准关节绘制掌面、圆润指节与指骨表面；不嵌入厂商手部美术资产。

## 接口

`/run/xr-hand-tracking/state.sock` 为只读语义的本机 SOCK_SEQPACKET 发布流，
每包 704 字节、小端；权威声明见 `include/xr/hand/state.h`。
`xr-hand-status --samples 10` 查看原始关节、左右手、有效性和时间戳。
消费者校验 root 发布者、版本、有限数值、源有效期，并拒绝 replay 输入。
无手、断连或过期立即释放动作。重连后不复用旧握持状态。

位置为米，姿态为 xyz + xyzw，坐标为头追踪所用的 OpenVR 原始 driver world；
从 QVR 转换使用同一个 Rz(+90°) 基变换，运行时负责 recenter/origin。
手槽 0=左、1=右，不按屏幕左右重标。grip 由手掌几何确定，aim 由腕部至中指掌指关节的掌部轴确定，避免合指改变瞄准方向；
使用随运动速度调整的平滑，以及捏合准备阶段的小范围连续死区，
移动手掌可平滑退出死区继续拖动，失踪或过期会清空历史。
两个动态 pose component 独立传给运行时，未使用头向替代手向。
捏合按拇指/食指尖距离除以掌宽，抓握按四指弯曲程度，均有 .65/.35 迟滞。
这些是本服务交互策略，不宣称复原 Quest 私有交互策略。

21 个 landmark 顺序：thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip,
wrist, thumb_mcp, thumb_ip, index_mcp, index_pip, index_dip, middle_mcp,
middle_pip, middle_dip, ring_mcp, ring_pip, ring_dip, pinky_mcp, pinky_pip,
pinky_dip, palm_center。这是模型输出的组件间传输格式，v1 保持兼容；并非模型或权重的所有权声明。

SDK 的 `joints.hpp` 将这些位置转换为 OpenXR 默认顺序的 26 关节。
五个掌骨位置按已解码掌部几何估计，`Joint::inferred` 明确标记；
朝向由掌背法向和相邻骨段建立，半径按掌宽估计。这五点不是新增神经检测结果。
实际运行时由 Monado OpenVR 适配提供 31 根父坐标骨骼与独立原始 grip/aim，
SteamVR 的 `XR_EXT_hand_tracking` 再提供标准 26 关节 API、半径、有效性和空间变换。
适配声明 partial skeletal tracking，避免声称所有关节具有独立传感器精度。
31 骨骼的掌腕偏移来自实测掌腕位置，不沿用实体手柄的默认手腕偏移。

Shell 启用扩展后分别创建左右手 tracker，在同一 recenter 后空间与预测显示时间查询关节。
模型与射线使用该空间，捏合/抓握沿已存在的 trigger/squeeze 6DoF 路由进入桌面，
失踪时关节模型隐藏，动作释放并取消捕获；不会用默认张手姿态冒充有效追踪。

标准参考：[Khronos 手关节接口](https://registry.khronos.org/OpenXR/specs/1.1/man/html/XrHandJointLocationEXT.html)、
[Valve 31 骨骼约定](https://github.com/ValveSoftware/openvr/wiki/Hand-Skeleton)。

保存画面可用于离线原权重解码与手势映射核对；replay 永不作为实时输入进入桌面。
生产日志轮转到有限大小，默认不保存相机像素或神经中间张量。

调试配置 `exercise_inactive: true` 可在无手时用真实当前像素执行全部子图，
输出仍标为无效；用于测量计算链路，正常配置应保持关闭。

`xr-hand-status --follow` 输出凭据校验后的只读 JSON 行供调试后端订阅；
`observer_schema=1`，时间为 CLOCK_BOOTTIME，不打开相机或启动服务。
安装及升级均不自动启停运行中的手服务；会话管理器负责切换。
RuntimeDirectory 保留 IPC 命名空间；相机/状态监听 socket 属于手消费者，
头生产者仅导出已有共享帧并重连，不因消费者退出而释放自己的相机。

DSP 故障诊断可在独立构建目录设置
`-DXR_QUEST_DIAGNOSTIC_INNER_LOG=ON`。此构建仅供独占的诊断私有 PD，
必须配合另外校验摘要的 legacy GetLog 桥接库副本；不能搭配原始 DSP 库，
不能替换正常手服务的客户端或资产。RPC44 在该副本中以容量编码内部图 ID，
扫描 1–128，只在同步执行返回之后读取并清空日志。正常构建仍读取原始
Meta 日志，模型权重和运算图不变。1042 只表示内部节点执行失败；应以
内部日志定位具体原因，不能单凭该号码判断供电、内存或 SLAM 冲突。

执行错误 1042 只允许一次自动重建手服务的私有 DSP 会话，前提是原进程已退出、
模块关闭成功，且映射计数显示全部释放。先关闭旧帧和状态消费者，再重建；
不重启头部 SLAM，不复用过期手势，不用 CPU 回退。再次失败则交给会话管理器
关闭手输入并保留错误。此恢复策略不代表已查明 1042 的内部根因。

V66 内部日志曾报告 `NO VTCM` / `vtcm acquire error`。系统配置以
`vtcm_bytes: 16384` 设置外层图的 VTCM 申请提示，避免沿用外层默认 256 KiB
挤占内部传统算子的工作区；这不是整条模型仅用 16 KiB。原始 DSP 库和
模型权重保持不变。诊断构建可用 `QUEST_PIPELINE_FAILURE_DIRECTORY` 指向
已创建的私有目录，只在失败时保存该次输入，供相同数据重放。


内层 VTCM 资源策略：后端包从 `vtcm_policy.c` 构建 64 KiB 工作区选择函数。
服务校验导入库的完整摘要，只在私有运行目录的副本中替换已确认的选择函数；
原资产、权重、算子、资源申请和释放代码均保留。默认实现把瞬时空闲量用作
申请大小，零空闲会在真正申请前退出；固定预算消除该分支，申请失败仍按原错误
处理，不重复执行或发布失败输出。该适配只支持代码中固定摘要的库版本；
新增版本必须重新确认接口和数值。构建需要主机 LLVM 21 Hexagon 后端。
资源与自动运行验证不代表实体手势或佩戴体验验收。

MIX 发行镜像已安装手势服务与 Quest DSP 后端。持有配套私有模型包时，
可在头显运行 `sudo apt install ./xr-hand-assets-quest_1.0_arm64.deb`。
下次进入 openKylin 后在系统输入设置中开启手势。卸载用
`sudo apt remove xr-hand-assets-quest`，下次启动时重新检测可用性。
已有手工导入的模型目录优先，安装与卸载均保留该目录。

维护者可将 `XR_HAND_ASSET_BUNDLE` 指向本地完整模型目录，通过
`xr-build-components build --profile quest-hand-assets --only xr-hand-tracking --output PRIVATE_OUTPUT`
生成独立 DEB。模型与 DSP 二进制按原权利人的条款私下提供。
