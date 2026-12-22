# ReLiEF-VSR

面向视频人脸超分辨率的区域精修代码，包含训练、评估、基线对比与回归测试。版本为 20261208_1543。

## 运行环境与目录

从本仓库根目录执行命令。默认将仓库的上一级作为工作目录，在该目录下读取 `data/`、`weights/` 和 `external/`，并向 `runs/` 写入结果。数据集、预训练权重和历史运行目录需要自行准备。

```bash
export RELIEF_PROJECT="${RELIEF_PROJECT:-$(cd .. && pwd -P)}"
export RELIEF_PYTHON="${RELIEF_PYTHON:-$(command -v python)}"
"$RELIEF_PYTHON" -m pip install -r requirements.txt
"$RELIEF_PYTHON" run.py --help
bash run_stage3.sh help
```

如需指定其他目录，请将 `RELIEF_PROJECT` 设为绝对路径。训练脚本默认使用 `$RELIEF_PROJECT/.venv/bin/python`，设置 `RELIEF_PYTHON` 可改用已激活环境的解释器。原生 BasicSR 接口还有单独的依赖清单 `basicsr_integration/requirements.txt`。

**检查点兼容性**  本版本移除了本机绝对路径。部分训练、续训和迁移流程会校验源码指纹。若旧检查点校验失败，请用生成该检查点的原始代码继续，或在此版本下新建运行目录。不要覆盖旧实验。

## 阶段 3 训练

阶段 3 使用 1447 均衡训练权重进行免重训校准，并训练三个数据集共享的 PhaseProposer。入口为 `bash run_stage3.sh`。正式配置、GPU 定宽与断点续跑见[阶段 2 冻结与阶段 3 主训练](docs/阶段2冻结与阶段3主训练.md)。

## 历史实验与复现

本版针对阶段 2 的 AU12 幅值与零值失衡开展同窗复测。先运行 `bash run_disfa_balance.sh diagnose` 读取旧权重，然后运行 `bash run_disfa_balance.sh all` 训练与评估。命令、数据和报告说明见[均衡复测](docs/DISFA均衡复测.md)。

1129 版的原始定向复测入口为 `bash run_disfa_repair.sh all`，只使用训练、开发和校准数据。运行要求、指标和结果路径见 [定向复测说明](docs/DISFA定向复测.md)。

## 旧实验入口（供复现历史运行）

从 2210 的 DISFA 对齐中断恢复时，先运行 `bash run_disfa_stage2.sh prepare-subject --subject SN021`。通过数及逐窗口排除原因记录在新的运行目录中。

阶段 2 使用独立入口 `bash run_disfa_stage2.sh all`。真实训练与封存验收的流程和输出见 [DISFA 双 AU 体检](docs/DISFA阶段2.md)。

阶段 1 已通过预设的两项合成纹理验收。256 个新片段上，完整方法第 3 轮相对第 2 轮的汇总 PSNR 差为 +0.05183 dB，配对 95% 区间为 [+0.01537, +0.08924] dB。第 3 轮相对运动网格为 +0.03011 dB，区间为 [−0.01953, +0.08000] dB，下界超过非劣界值 −0.02 dB。真人视频效果待独立验证。配置、种子和冻结流程见[阶段 1 协议](tests/stage1_protocol.json)及[验收程序](tests/stage1.py)。


**早期三数据集实验使用 `run_shared.sh`。** 该入口读取旧裁判与旧划分。 每个 DFEW 折对应一套同时应用于 DISFA、VFHQ 和 DFEW 的恢复参数。VFHQ、DFEW 的旧像素分支和 DISFA 的旧独立训练仍可用于复现实验。新模型、测试表和消融表写入独立目录。

| 阶段 | 命令 |
|---|---|
| 联合训练和开发集选模 | `bash run_shared.sh train --fold 1` |
| 冻结后在三个测试划分评分 | `bash run_shared.sh test --fold 1` |
| 同输入外部方法比较 | `bash run_shared.sh compare --fold 1` |
| 模块干预及独立重训对照 | `bash run_shared.sh ablate --fold 1` |
| 独立重训架构对照，与主模型逐片段比较 | `bash run_shared.sh architecture --fold 1` |
| 上述五步依次执行 | `bash run_shared.sh all --fold 1` |

服务器默认目录、训练目标、比较口径、恢复训练和结果判读见 [三数据集实验说明](docs/三数据集实验.md)。[网络与极限预算](docs/网络与极限预算.md) 给出张量、实现、适用条件、构造实验及其局限。

## 旧实验入口与基础组件

视频人脸超分、面部动作保真与表情识别实验代码。日常训练和评测从根目录的 Shell 脚本启动。

| 想做什么 | 去哪里找 |
|---|---|
| 修改极限引导细化、更新上限或区域选择 | `relief/core/`。完整区域约束位于 `relief_vsr_core.py`，像素分支的更新上限位于 `vfhq_pixel_step.py`。 |
| 修改网络或训练流程 | 主修正网络在 `relief/core/motion_detail.py`，训练入口在 `relief/study/fit.py`，AU 估计器和旧修正网络在 `relief/core/models.py`。 |
| 处理视频和训练清单 | `relief/data/` 包含清单读取、视频窗口、对齐与跟踪。 |
| 查看一套数据的完整实验 | `relief/datasets/` 按 `vfhq/`、`disfa/`、`dfew/`、`ravdess/` 分组。DFEW 的恢复、表情识别和上限消融均在 `dfew/`。 |
| 对比方法和计算指标 | 各数据集的适配器和汇总表在相应的数据集目录。共享的 DicFace、KEEP 接口在 `relief/baselines/`，通用指标和事件评分在 `relief/evaluation/`。 |
| 查看或验证上游实现 | `basicsr_integration/` 包含 BasicSR 原生训练接口和配置，`third_party/` 包含 BasicSR 运行时、紧凑后端与 MAE-DFER 源码及其许可，`tests/` 是项目的回归测试。 |

## 实验入口

以下示例从仓库根目录运行。表中使用的已有模型和数据路径相对于 `RELIEF_PROJECT`。

| 实验 | 从项目根目录运行 |
|---|---|
| VFHQ 盲 ×4 恢复及 DicFace 对比 | `bash run_numeric.sh vfhq` |
| DISFA 区域模型与 AU 评测 | `bash run_numeric.sh disfa` |
| DFEW 第 1 折恢复及表情分类 | `bash run_numeric.sh dfew 1` |
| DFEW 五折 | `bash run_numeric.sh dfew-five` |
| 用已有 DFEW 权重做上限消融 | `python dfew_cap_ablation.py --fold 1 --split dev` |
| VFHQ 对比 BFVR-STC，使用 GPU 0 和分块注意力 | `CUDA_VISIBLE_DEVICES=0 BFVR_WEIGHT="$RELIEF_PROJECT/ckpt-bfvr.pth" bash run_vfhq_bfvr_stc.sh --query-chunk 256` |

原有的 `run_*.sh` 以及 `basicvsr_run.py`、`train_relief.py`、`dfew_cap_ablation.py` 都可以按原命令调用。其他原来在根目录单独运行的 Python 工具统一通过 `run.py` 调用，子命令参数沿用原格式。

```bash
python run.py --help
python run.py prepare_disfa_train --help
python run.py dfew_official_reader inspect "$RELIEF_PROJECT/data/DFEW/pretrained_weight/mc3_18"
```

DFEW 的数据准备、恢复导出与识别步骤见 [DFEW 实验说明](docs/DFEW实验说明.md)。

## 在没有真实数据时验证代码

```bash
python -m unittest discover -s tests
python -m tests.verify_limits --device cpu
python run.py smoke_basicvsr --device cpu
```

第二条命令在临时目录生成合成视频，执行训练、权重回读、推理和评分。原生 BasicSR 的训练与测试可通过 `python -m basicsr_integration.verify` 验证。
