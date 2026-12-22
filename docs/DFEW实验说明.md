# 在 DFEW 上训练和评估 ReLiEF-VSR

本实验使用 DFEW 的连续对齐人脸帧和官方单标签五折。准备程序逐帧检查尺寸。原生 224×224 帧保留原网格，256×256 帧在读取时用 Pillow 双三次插值将整帧缩小到 224×224。两者都以 224×224 RGB8 为参考，在每个通道上取不重叠 4×4 块的均值并量化至 RGB8，生成统一的 56×56 输入。超分训练和测试、识别器训练以及用于对比的导出帧共享同一参考。原始文件保持原样。参考图像来自影片裁剪，可能含有压缩或模糊。表情标签用于训练集内的分层划分和识别实验。超分网络以重建误差学习像素修正。

## 从第一折开始

将代码包解压到服务器项目目录。默认使用项目现有的 .venv、官方 blind ×4 BasicVSR 权重和之前学到的 64 通道 full_accepted/fit/best.pt。程序冻结 BasicVSR，并在 DFEW 上继续训练修正网络。需要从零初始化修正网络时，设置 `DFEW_INIT=none`，并使用单独的 `DFEW_RUN` 目录保存这项对照。

```bash
export RELIEF_PROJECT="${RELIEF_PROJECT:-$(cd .. && pwd -P)}"
export DFEW_FOLD=1
bash run_dfew.sh inspect
bash run_dfew.sh prepare
bash run_dfew.sh pilot
```

也可直接运行 `bash run_dfew.sh train`。当所选折的 manifest.csv 缺失时，训练脚本会先准备这一折，然后开始正式训练；数据准备失败会在开始训练前退出。

inspect 根据官方清单核对可读的片段。prepare 从 Clip/clip_224x224 的 ZIP 分卷提取被选中的片段，解出的源帧在 data/dfew_prepared_mean4/frames 下跨折共享。已解压的片段可直接读取。处理使用 Clip/clip_224x224、EmoLabel_DataSplit；original、AVI 和 16f 版本均可留在原处。五折分别在官方训练集内按类别划出约 10% 作开发集，官方测试成员保留。这里验证的是按片段的官方划分，人物与电影层面的无重叠尚未验证。

pilot 在第一折（或指定折）最多用 256 个训练片段和 64 个开发片段训练一轮，验证读帧、退化、梯度和保存；结果仅用于检查流程。正式训练使用该折内部划分后的全部训练集，默认 5 轮，按开发集 RGB8 片段等权 MSE 最低选择 best.pt。可在开始正式训练前通过 DFEW_EPOCHS 设置训练轮数。根据开发集决定实验设置，冻结后再运行 test。

```bash
bash run_dfew.sh train
bash run_dfew.sh test
bash run_dfew.sh official
```

第一折的训练文件在 runs/dfew_mean4/fold_1/sr/。test 导出官方测试片段的 lr_native、lr（bicubic 展示）、ref、basicvsr 和 relief 图片，以及 export/summary.csv 和 export/per_clip.csv。评测在 224×224 RGB8 上计算每段 MSE，再等权汇总所有片段并换算 PSNR。训练前为解压保留空间，测试前为多组 PNG 保留空间。应先跑第一折再决定其余折的计算安排。

official 使用 DFEW 发布的同折 MC3-18 对相同片段进行固定权重识别。I3D 权重不参与这一配置。也支持 DFEW_OFFICIAL_ARCH=r3d_18。文件名有歧义时，检查真实权重清单，并显式传入作者标记为该折的文件。

```bash
python run.py dfew_official_reader inspect "$RELIEF_PROJECT/data/DFEW/pretrained_weight/mc3_18"
```

## 与外部方法对比

```bash
bash run_dfew.sh dicface
bash run_dfew.sh official
```

dicface 读取上一步导出的同一批 56×56 RGB8 帧，加载服务器已有的官方 bfr_100k.pth，用固定 5 帧窗口在其原生 512×512 空间恢复，再以面积插值回到 224×224。该适配、权重标识和输入记录写入结果目录，已完整导出的 DicFace 片段可复用。sr_vs_dicface/summary.csv 提供同协议像素比较。official 会在 DicFace 完成后另存 mc3_18_with_dicface/metrics.csv 与 predictions.csv，保留原有 mc3_18_native 结果。

可选的独立强识别器 MAE-DFER 使用作者发布的 DFEW 各折微调权重。第一折文件放到 `$RELIEF_PROJECT/weights/MAE-DFER/fold_1.pth`，或用 DFEW_MAE_WEIGHT 指定。运行以下命令，逐片段评分时固定同折权重和 16 帧采样。采样使用 16 个时间区间的中心位置，缩放至 160×160，单视图。作者的公开数字使用其原始视频处理和测试视图协议，引用时另列。官方源模型的许可包含在 third_party/mae_dfer/LICENSE.txt。[各折官方权重和报告成绩](https://github.com/sunlicai/MAE-DFER#%EF%B8%8F-fine-tuning-with-pre-trained-models)

```bash
bash run_dfew.sh mae
```

若需训练自己的紧凑视觉识别器，reader 在原始训练帧上训练 ResNet18 时序平均分类器，在内部开发集按 UAR 选权重。score 固定这份权重，对相同片段的各恢复条件打分。也可以直接使用上面的官方识别器开展实验。表中 WAR 对应单标签准确率，UAR 对七类召回率等权平均，macro-F1 对七类 F1 等权平均。CSV 指标取值为 0 到 1。

```bash
bash run_dfew.sh reader
bash run_dfew.sh score
```

## 正式五折结果

第一折已完成 train、test、dicface、official 后，可以运行下列命令。每折使用自己的 SR 权重与匹配的官方识别权重。aggregate 读取五份逐片段预测，对每折单独计算指标，再对五折结果算术平均。

```bash
(
  set -e
  bash run_dfew.sh prepare-all
  for fold in 2 3 4 5; do
    export DFEW_FOLD="$fold"
    bash run_dfew.sh train
    bash run_dfew.sh test
    bash run_dfew.sh dicface
    bash run_dfew.sh official
  done
  bash run_dfew.sh aggregate mc3_18_with_dicface
)
```

判断上限模块的作用，可在同一 manifest、BasicVSR、初始化、训练轮数和随机种子下，用 python run.py dfew_sr train 的 --schedule uncapped 训练独立对照。仅当恢复精度、同一识别器下的识别效果以及逐片段配对比较分别给出证据时，才能就相应目标下结论。
