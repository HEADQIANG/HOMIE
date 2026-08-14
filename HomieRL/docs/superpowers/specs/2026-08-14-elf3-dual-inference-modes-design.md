# ELF3 下蹲与走路双模式推理设计

## 背景

当前 `play.py` 已能根据显式 `--command_stage` 加载 H0～H4、V1～V3 policy，
但推理模式仍由代码和 `--height_trajectory` 分散控制。直接运行脚本无法通过标准命令行
设置走路速度，用户需要 Python 包装脚本调用 `play(args, x_vel=...)`。入口中手动写入的
`x_vel=0.2` 也会使下蹲轨迹同时携带前进命令，不能清晰表达互斥的下蹲与走路行为。

## 目标

- 用 `--play_mode crouch|walk` 显式切换下蹲和走路模式。
- 走路模式直接通过命令行设置 x、y 和 yaw 速度。
- 下蹲模式执行一次下蹲站起，随后保持站立，且整个过程速度为零。
- 两种模式继续使用所选阶段的 `walk_height`、速度范围和 checkpoint manifest 合约。
- 保留旧 `--height_trajectory` 命令的兼容行为。
- 将当前手动设置的 `0.2 m/s` 前进意图转化为正式的走路模式默认值。

## 非目标

- 不实现循环下蹲。
- 不实现运行期间通过键盘、遥控器或网络动态切换模式。
- 不修改训练课程、奖励、PPO 参数、observation、action 或网络结构。
- 不改变 H0～H4、V1～V3 的阶段高度和速度范围。
- 不放宽 checkpoint manifest 的阶段一致性校验。
- 不启动 GPU 推理或中断现有训练进程。

## 命令行接口

新增参数：

```text
--play_mode {crouch,walk}
--x_vel FLOAT
--y_vel FLOAT
--yaw_vel FLOAT
```

`--play_mode` 未指定时默认进入走路模式。走路模式的默认命令为：

```text
x_vel = 0.2 m/s
y_vel = 0.0 m/s
yaw_vel = 0.0 rad/s
```

三个速度参数在 argparse 中使用 `None` 作为内部默认值，由模式解析器设置实际默认值。
这是必要的，因为下蹲模式未传速度时必须得到 `0/0/0`，同时还要区分用户是否显式给
下蹲模式传入了非零速度。

现有 `--height_start`、`--height_min` 和四个轨迹时间参数继续保留。走路模式将
`height_start` 作为固定行走高度；下蹲模式将其作为下蹲前和站起后的高度。未传
`--height_start` 时，两种模式都使用所选阶段的 `walk_height`。

## 模式解析与兼容规则

模式在创建环境前解析，规则按以下顺序执行：

1. 显式 `--play_mode crouch` 选择下蹲模式。
2. 显式 `--play_mode walk` 选择走路模式。
3. 未传 `--play_mode` 但传入旧 `--height_trajectory` 时，选择下蹲模式。
4. 两者都未传时，选择走路模式。
5. `--play_mode walk` 与 `--height_trajectory` 同时出现时抛出 `ValueError`。
6. `--play_mode crouch` 与 `--height_trajectory` 同时出现时允许执行，后者视为兼容性
   冗余参数。

旧脚本入口 `play(args, x_vel=...)` 不再是标准用法。入口改为从解析后的 CLI 命令读取
速度，`__main__` 调用 `play(args)`。现有手动 `x_vel=0.2` 不直接保留在函数调用中，而是
成为走路模式的正式默认值。

## 下蹲模式

下蹲模式将最终速度命令固定为 `0/0/0`。未传速度参数时直接使用零速度；显式传入任何
非零 `--x_vel`、`--y_vel` 或 `--yaw_vel` 时在创建环境前报错，不静默忽略。

高度轨迹保持当前单次行为：

1. 在 `height_start` 保持 `height_initial_hold_s`。
2. 用 `height_down_s` 平滑下降到 `height_min`。
3. 在低位保持 `height_low_hold_s`。
4. 用 `height_up_s` 平滑回到 `height_start`。
5. 后续一直保持 `height_start`，不重复循环。

轨迹范围和时间继续由现有 `validate_height_trajectory()` 校验。

## 走路模式

走路模式始终使用固定 `height_start`，不调用随时间变化的高度轨迹。三个速度必须是有限
值。对于 ELF3 等启用 crouch/walk curriculum 的任务，还必须处于所选阶段 preset 的
训练范围：

- `x_vel` 对应 `lin_vel_x`。
- `y_vel` 对应 `lin_vel_y`。
- `yaw_vel` 对应 `ang_vel_yaw`。

上下边界均允许。超出范围时错误信息包含参数名、实际值、阶段名和允许范围，并在创建
Isaac Gym 环境前失败。没有阶段 preset 的非课程任务只执行有限值校验。

## 代码边界

在独立的纯 Python 推理命令解析函数中完成以下工作：

- 解析显式模式与旧 `--height_trajectory`。
- 填充模式相关的速度默认值。
- 拒绝冲突模式和下蹲非零速度。
- 校验走路速度的有限性和阶段范围。
- 返回最终模式和三个最终速度。

该函数不导入 Isaac Gym，可直接单元测试。`play.py` 负责把 argparse 参数和
`configure_inference_stage()` 返回的 stage 传给解析函数，然后把最终命令写入环境与
observation。现有高度轨迹、policy 加载和 manifest 校验模块保持原职责。

## 数据流

推理顺序为：

1. argparse 读取阶段、模式、速度和高度参数。
2. `configure_inference_stage()` 应用阶段并返回 stage preset。
3. 模式解析器生成最终模式及速度，必要时在此处报错。
4. 解析阶段默认高度并校验高度轨迹参数。
5. 创建环境并加载与阶段匹配的 checkpoint。
6. 下蹲模式每步计算单次高度轨迹；走路模式每步保持固定高度。
7. 每步通过 `set_policy_commands()` 同步环境命令和最新 observation。

## 测试与验证

纯 Python 单元测试覆盖：

- 显式 `crouch` 和 `walk` 模式。
- 未传模式时默认走路和 `0.2/0/0` 速度。
- 旧 `--height_trajectory` 自动选择下蹲模式。
- `walk` 与旧轨迹参数冲突。
- 下蹲默认零速度和显式非零速度错误。
- 走路速度有限性、阶段边界接受和越界拒绝。
- H0～H4、V1～V3 preset 均可用于速度校验。

`play.py` 结构和静态测试覆盖：

- 四个新参数已注册。
- 模式解析发生在 `make_env()` 前。
- 下蹲模式调用单次 `height_at_time()`。
- 走路模式保持固定高度。
- `__main__` 不再硬编码 `x_vel`，只调用 `play(args)`。
- README 中分别提供可直接运行的下蹲和走路命令。

完成后运行 command curriculum、高度轨迹、checkpoint、推理脚本和 ELF3 静态 CPU
测试，并执行 Python 语法检查。GPU 推理不属于本次自动验证范围。

## 标准命令示例

H3 下蹲站起：

```bash
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --play_mode crouch \
  --height_min 0.30 \
  --freeze_upper_body
```

H3 以 `0.2 m/s` 前进：

```bash
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --play_mode walk \
  --x_vel 0.2 \
  --y_vel 0.0 \
  --yaw_vel 0.0 \
  --freeze_upper_body
```
