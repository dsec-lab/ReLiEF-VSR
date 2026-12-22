# ReLiEF-VSR

面向视频人脸超分辨率的区域精修代码，包含训练、评估、基线对比与回归测试。

| 阶段 | 命令 |
|---|---|
| 联合训练和开发集选模 | `bash run_shared.sh train --fold 1` |
| 冻结后在三个测试划分评分 | `bash run_shared.sh test --fold 1` |
| 同输入外部方法比较 | `bash run_shared.sh compare --fold 1` |
| 模块干预及独立重训对照 | `bash run_shared.sh ablate --fold 1` |
| 独立重训架构对照，与主模型逐片段比较 | `bash run_shared.sh architecture --fold 1` |
| 上述五步依次执行 | `bash run_shared.sh all --fold 1` |
