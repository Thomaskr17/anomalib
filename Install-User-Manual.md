# 🌟 **Install User Manual !** 🌟

2025-12-24 by Thomas.

## github 코드 클론

https://github.com/open-edge-platform/anomalib

소스 코드를 직접 내려받은 후, 성공적으로 라이브러리를 구동하기 위해 가장 먼저 수행해야 할 작업은 개발 환경(Development Environment)의 구축과 의존성 동기화입니다.

Anomalib은 최신 패키지 매니저인 uv를 권장하므로, 이를 기준으로 단계별 가이드를 분석해 드립니다.

## 1️⃣ 소스 코드 설치 후 첫 단계: 환경 구축 (Environment Setup)



```sh
# 1. 프로젝트 폴더로 이동
cd anomalib

# 2. 가상 환경 생성 (uv 사용 시 매우 빠릅니다)
uv venv

# 3. 가상 환경 활성화
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 4. 하드웨어 가속기(예: CUDA 12.4) 및 개발 도구 동기화
uv sync --extra cu124 --extra dev
```

## 2️⃣ 설정 진단 및 검증 (Diagnosis & Verification)

환경 설정이 올바르게 되었는지 확인하기 위해 다음을 체크해야 합니다.

- 오류 예방: anomalib은 PyTorch와 Lightning 버전에 민감합니다. uv sync를 통해 pyproject.toml에 명시된 정확한 버전이 설치되었는지 확인하는 과정이 필수적입니다.

- 설치 확인 명령어:
```bash
# Anomalib CLI가 정상적으로 작동하는지 확인
anomalib --help
```
이 명령어를 입력했을 때 도움말 메시지가 출력된다면 엔진이 정상적으로 로드된 것입니다.

```sh
(anomalib) thomas@LDD-ML:~/LDD/2025/Q4/251222_anomalib/anomalib$ anomalib --help
/home/thomas/LDD/2025/Q4/251222_anomalib/anomalib/.venv/lib/python3.12/site-packages/FrEIA/modules/all_in_one_block.py:54: SyntaxWarning: invalid escape sequence '\m'
  '''
/home/thomas/LDD/2025/Q4/251222_anomalib/anomalib/.venv/lib/python3.12/site-packages/timm/models/layers/__init__.py:48: FutureWarning: Importing from timm.models.layers is deprecated, please import via timm.layers
  warnings.warn(f"Importing from {__name__} is deprecated, please import via timm.layers", FutureWarning)
╭─ Arguments ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ Options:                                                                                                                                  │
│   -h, --help            Show this help message and exit.                                                                                  │
│   -c, --config CONFIG   Path to a configuration file in json or yaml format.                                                              │
│   --print_config [=flags]                                                                                                                 │
│                         Print the configuration after applying all other arguments and exit. The optional flags customizes the output and │
│                         are one or more keywords separated by comma. The supported flags are: skip_default, skip_null.                    │
│                                                                                                                                           │
│ Subcommands:                                                                                                                              │
│   For more details of each subcommand, add it as an argument followed by --help.                                                          │
│                                                                                                                                           │
│                                                                                                                                           │
│   Available subcommands:                                                                                                                  │
│     install             Install the full-package for anomalib.                                                                            │
│     fit                 Runs the full optimization routine.                                                                               │
│     validate            Perform one evaluation epoch over the validation set.                                                             │
│     test                Perform one evaluation epoch over the test set. It's separated from fit to make sure you never run on your        │
│     train               Fit the model and then call test on the trained model.                                                            │
│     predict             Run inference on a model.                                                                                         │
│     export              Export the model to ONNX or OpenVINO format.                                                                      │
│     benchmark           Benchmarking pipeline for evaluating anomaly detection models.                                                    │
│                                                                                                                                           │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

성공적으로 anomalib CLI가 활성화되었습니다! 출력된 화면은 현재 개발 환경이 정상적으로 구축되었음을 의미합니다.

전문 코드 분석가로서, 출력된 로그의 경고(Warning) 메시지에 대한 진단과 핵심 서브커맨드 활용법을 정리해 드립니다.

## 1️⃣ 로그 진단 및 디버깅 (Warning Diagnosis)
출력 상단에 나타난 메시지들은 치명적인 에러는 아니지만, 유지보수 측면에서 인지해 두어야 할 부분입니다.

- SyntaxWarning (FrEIA 패키지):

  - 원인: FrEIA 라이브러리 내의 docstring에서 이스케이프 시퀀스(\m)가 잘못 처리되었습니다. 이는 Python 3.12의 엄격해진 문법 검사 때문입니다.

  - 영향: 라이브러리 실행에는 지장이 없습니다.

- FutureWarning (timm 패키지):

  - 원인: anomalib이 의존하는 timm 라이브러리의 구조가 변경되었습니다. (models.layers → layers)

  - 영향: 향후 timm 버전이 올라가면 문제가 될 수 있으나, 현재는 호환성을 위해 anomalib 내부적으로 처리되고 있으므로 무시하셔도 됩니다.


## 2️⃣ 핵심 서브커맨드 알고리즘 분석

| 커맨드 | 주요 역할 및 로직 | 추천 사용 현황 |
| -- | -- | -- |
| train | Fit + Test 과정을 연속으로 수행합니다. 모델을 학습시킨 후 즉시 테스트 데이터셋으로 성능(AUROC 등)을 측정합니다. | 가장 일반적으로 모델 성능을 뽑을 때 |
| fit | 모델의 가중치 최적화만 수행합니다. 테스트 단계 없이 학습 데이터의 특징(Feature) 추출 및 학습에 집중합니다. | 중간 체크포인트만 저장하고 싶을 때 |
| predict | 학습된 .ckpt 파일을 로드하여 새로운 이미지의 이상 여부를 판별하고 히트맵을 생성합니다 | 실제 현장 데이터에 적용해 볼 때 |
| export | PyTorch 모델을 ONNX나 OpenVINO 포맷으로 변환합니다. | 배포 및 추론 속도 최적화가 필요할 때 |

## 3️⃣ 다음 단계 제안 (Optimization Step)
가장 먼저 학습 결과가 정상적으로 저장되는지 확인하기 위해 아래 명령어로 테스트 실행을 해보시는 것을 추천합니다.

환경 구축이 끝났다면, 코드가 실제로 작동하는지 확인하기 위해 가장 가벼운 모델로 테스트 학습을 진행해 보는 것이 좋습니다.

알고리즘 및 데이터: Padim 모델은 별도의 훈련 과정이 매우 짧아 검증용으로 적합합니다.

실행 명령어:
```sh
# MVTecAD 데이터셋의 bottle 카테고리에 대해 Padim 모델로 테스트 학습
anomalib train --model Padim --data MVTecAD --data.category bottle

# 또는
anomalib train --model Padim --data anomalib.data.MVTecAD --data.category bottle
```

## 💡 전문가의 추가 제안 (Optimization Tips)
<s>Editable Mode 활용: 소스를 내려받아 직접 수정하며 개발할 계획이라면, pip install -e . 명령어를 통해 수정 사항이 즉시 반영되도록 설치하세요.

Pre-commit Hook 설정: 기여(Contribution)를 계획 중이라면, 코드 품질 유지를 위해 pre-commit install을 실행하여 커밋 전 자동 코드 검사 기능을 활성화하는 것이 좋습니다.

Docker 활용: 만약 의존성 문제가 계속 발생한다면, 프로젝트 내의 Dockerfile을 사용하여 컨테이너 기반으로 환경을 빌드하는 것도 효율적인 방법입니다.</s>

## Tip!

- ./datasets/ 폴더안에,
- MVTecAD/ 및 
- imagenette/ 폴더 생성 및 이미지 파일 복사 후 위 커맨드를 실행해도 된다.
- 다운로드에 시간이 많이 걸린다.

## 실행 결과

```sh
(anomalib) thomas@LDD-ML:~/LDD/2025/Q4/251222_anomalib/anomalib$ anomalib train --model Padim --data anomalib.data.MVTecAD --data.category bottle
/home/thomas/LDD/2025/Q4/251222_anomalib/anomalib/.venv/lib/python3.12/site-packages/timm/models/layers/__init__.py:48: FutureWarning: Importing from timm.models.layers is deprecated, please import via timm.layers
  warnings.warn(f"Importing from {__name__} is deprecated, please import via timm.layers", FutureWarning)
2025-12-24 17:50:15,041 - anomalib.models.components.base.anomalib_module - INFO - Initializing Padim model.
[12/24/25 17:50:15] INFO     Initializing Padim model.                                                                                anomalib_module.py:131
2025-12-24 17:50:15,178 - timm.models._builder - INFO - Loading pretrained weights from Hugging Face hub (timm/resnet18.a1_in1k)
                    INFO     Loading pretrained weights from Hugging Face hub (timm/resnet18.a1_in1k)                                        _builder.py:217
2025-12-24 17:50:15,426 - timm.models._hub - INFO - [timm/resnet18.a1_in1k] Safe alternative available for 'pytorch_model.bin' (as 'model.safetensors'). Loading weights using safetensors.
                    INFO     [timm/resnet18.a1_in1k] Safe alternative available for 'pytorch_model.bin' (as 'model.safetensors'). Loading        _hub.py:232
                             weights using safetensors.                                                                                                     
2025-12-24 17:50:15,455 - timm.models._builder - INFO - Missing keys (fc.weight, fc.bias) discovered while loading pretrained weights. This is expected if model is being adapted.
                    INFO     Missing keys (fc.weight, fc.bias) discovered while loading pretrained weights. This is expected if model is     _builder.py:282
                             being adapted.                                                                                                                 
2025-12-24 17:50:15,463 - anomalib.callbacks - INFO - Loading the callbacks
                    INFO     Loading the callbacks                                                                                           __init__.py:114
2025-12-24 17:50:15,464 - anomalib.engine.engine - INFO - Overriding max_epochs from None with 1 for Padim
                    INFO     Overriding max_epochs from None with 1 for Padim                                                                  engine.py:102
2025-12-24 17:50:15,465 - anomalib.engine.engine - INFO - Overriding val_check_interval from None with 1.0 for Padim
                    INFO     Overriding val_check_interval from None with 1.0 for Padim                                                        engine.py:102
2025-12-24 17:50:15,466 - anomalib.engine.engine - INFO - Overriding num_sanity_val_steps from None with 0 for Padim
                    INFO     Overriding num_sanity_val_steps from None with 0 for Padim                                                        engine.py:102
2025-12-24 17:50:15,466 - anomalib.engine.engine - INFO - Overriding devices from auto with 1 for Padim
                    INFO     Overriding devices from auto with 1 for Padim                                                                     engine.py:102
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
`Trainer(val_check_interval=1.0)` was configured so validation will run at the end of the training epoch..
You are using a CUDA device ('NVIDIA GeForce RTX 3080 Ti') that has Tensor Cores. To properly utilize them, you should set `torch.set_float32_matmul_precision('medium' | 'high')` which will trade-off precision for performance. For more details, read https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
2025-12-24 17:50:15,592 - anomalib.data.datamodules.image.mvtecad - INFO - Found the dataset.
                    INFO     Found the dataset.                                                                                               mvtecad.py:217
2025-12-24 17:50:15,622 - lightning.pytorch.accelerators.cuda - INFO - LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
[12/24/25 17:50:15] INFO     LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]                                                                            cuda.py:61
/home/thomas/LDD/2025/Q4/251222_anomalib/anomalib/.venv/lib/python3.12/site-packages/lightning/pytorch/core/optimizer.py:183: `LightningModule.configure_optimizers` returned `None`, this fit will run with no optimizer
┏━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━┓
┃   ┃ Name           ┃ Type          ┃ Params ┃ Mode  ┃ FLOPs ┃
┡━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━┩
│ 0 │ pre_processor  │ PreProcessor  │      0 │ train │     0 │
│ 1 │ post_processor │ PostProcessor │      0 │ train │     0 │
│ 2 │ evaluator      │ Evaluator     │      0 │ train │     0 │
│ 3 │ model          │ PadimModel    │  2.8 M │ train │     0 │
└───┴────────────────┴───────────────┴────────┴───────┴───────┘
Trainable params: 2.8 M                                                                                                                                     
Non-trainable params: 0                                                                                                                                     
Total params: 2.8 M                                                                                                                                         
Total estimated model params size (MB): 11                                                                                                                  
Modules in train mode: 19                                                                                                                                   
Modules in eval mode: 69                                                                                                                                    
Total FLOPs: 0                                                                                                                                              
/home/thomas/LDD/2025/Q4/251222_anomalib/anomalib/.venv/lib/python3.12/site-packages/lightning/pytorch/loops/fit_loop.py:534: Found 69 module(s) in eval mode at the start of training. This may lead to unexpected behavior during training. If this is intentional, you can ignore this warning.
Epoch 0/0  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7/7 0:00:01 • 0:00:00 64.88it/s  2025-12-24 17:50:17,050 - anomalib.models.image.padim.lightning_model - INFO - Fitting a Gaussian to the embedding collected from the training set.
[12/24/25 17:50:17] INFO     Fitting a Gaussian to the embedding collected from the training set.                                     lightning_model.py:161
Epoch 0/0  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7/7 0:00:01 • 0:00:00 64.88it/s  `Trainer.fit` stopped: `max_epochs=1` reached.
2025-12-24 17:50:18,228 - anomalib.callbacks.timer - INFO - Training took  2.51 seconds
[12/24/25 17:50:18] INFO     Training took  2.51 seconds                                                                                         timer.py:96
Epoch 0/0  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7/7 0:00:01 • 0:00:00 64.88it/s  
The following callbacks returned in `LightningModule.configure_callbacks` will override existing callbacks passed to Trainer: Evaluator, ImageVisualizer, PostProcessor, PreProcessor
2025-12-24 17:50:18,232 - anomalib.data.datamodules.image.mvtecad - INFO - Found the dataset.
                    INFO     Found the dataset.                                                                                               mvtecad.py:217
2025-12-24 17:50:18,233 - lightning.pytorch.accelerators.cuda - INFO - LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
[12/24/25 17:50:18] INFO     LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]                                                                            cuda.py:61
Testing ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3/3 0:00:02 • 0:00:00 0.69it/s  2025-12-24 17:50:23,167 - anomalib.callbacks.timer - INFO - Testing took 4.806400299072266 seconds
Throughput (batch_size=32) : 17.26864073639907 FPS
[12/24/25 17:50:23] INFO     Testing took 4.806400299072266 seconds                                                                             timer.py:150
                             Throughput (batch_size=32) : 17.26864073639907 FPS                                                                             
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│        image_AUROC        │    0.9968254566192627     │
│       image_F1Score       │    0.9841269850730896     │
│        pixel_AUROC        │    0.9803611040115356     │
│       pixel_F1Score       │    0.6901638507843018     │
└───────────────────────────┴───────────────────────────┘
Testing ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3/3 0:00:02 • 0:00:00 0.69it/s  
```

# <font color=orange>실행 결과 분석</font>

## 1️⃣ 모델 학습 과정 분석 (Training Phase)
모델 초기화: ResNet-18을 백본(Backbone)으로 사용하는 Padim 모델이 로드되었습니다.

Hugging Face에서 사전 학습된 가중치(resnet18.a1_in1k)를 자동으로 내려받아 사용했습니다.

학습 방식: Padim은 일반적인 딥러닝처럼 역전파(Backpropagation)로 가중치를 업데이트하는 대신, 정상 데이터의 특징들을 추출하여 **다변량 가우시안 분포(Gaussian Distribution)**를 생성합니다.

로그의 Fitting a Gaussian... 메시지가 바로 이 과정을 의미합니다.

학습 속도: 단 2.51초 만에 학습이 완료되었습니다. 이는 Padim이 매우 효율적인 알고리즘임을 보여줍니다.

## 2️⃣ 하드웨어 및 성능 최적화 진단
GPU 사용: NVIDIA GeForce RTX 3080 Ti가 정상적으로 인식되어 CUDA 가속이 적용되었습니다.

성능 팁: 로그 중에 torch.set_float32_matmul_precision('medium' | 'high') 설정 권고가 있습니다. 추후 학습 속도를 더 높이고 싶다면 코드 상단이나 환경 변수에 이를 추가하여 Tensor Core를 최적화할 수 있습니다.

## 3️⃣ 테스트 결과 해석 (Evaluation Metrics)
가장 중요한 최종 성적표입니다. bottle 카테고리에 대한 결과는 다음과 같습니다.

| 메트릭 (Metric) | 수치 | 의미 분석 |
| -- | -- | -- |
| image_AUROC | 0.9968 | 매우 우수. 이미지 전체가 정상인지 불량인지 판별하는 능력이 99.6% 정확도에 가깝습니다. |
| pixel_AUROC | 0.9803 | 우수. 이미지 내에서 어느 부위가 이상 부위(Anomaly)인지 찾아내는 픽셀 단위 탐지 능력입니다 |
| image_F1Score | 0.9841 | 정밀도(Precision)와 재현율(Recall)의 조화 평균으로, 클래스 불균형이 있어도 매우 안정적인 판별을 하고 있습니다. |
| pixel_F1Score | 0.6901 | AUROC에 비해 낮게 보일 수 있으나, 이상 부위의 경계면 정밀도에 따라 결정되는 수치로 일반적인 이상 탐지에서 준수한 수치입니다. |


## 4️⃣ 생성된 결과물 확인 방법
현재 실행하신 위치의 하위 폴더를 확인해 보세요.

- 경로: ./results/Padim/MVTecAD/bottle/latest/ (혹은 날짜별 폴더)

- 확인할 내용:

  1. run_config.yaml: 이번 실험에 사용된 모든 설정값.

  2. images/: 테스트 결과 이미지들이 저장됩니다. 원본 이미지 옆에 Heatmap이 그려져 있어 어느 부분이 불량으로 판정되었는지 시각적으로 확인할 수 있습니다.

  3. weights/: 학습된 모델의 체크포인트(.ckpt) 파일.

---
<br>

#  전문가의 다음 단계 제안
현재 bottle 카테고리에서 완벽에 가까운 성능을 확인하셨습니다. 이제 다음 단계를 시도해 보시는 건 어떨까요?

더 어려운 데이터셋 도전: bottle은 상대적으로 쉽습니다. 구조적 변형이 많은 **transistor**나 grid 카테고리로 테스트해 보세요.

anomalib train --model Padim --data MVTecAD --data.category transistor

SOTA 모델 사용: Padim보다 성능이 더 강력하다고 알려진 Patchcore 모델을 적용해 보세요.

anomalib train --model Patchcore --data MVTecAD --data.category bottle

방금 생성된 시각화 이미지(Heatmap)를 확인해 보셨나요? 결과 이미지가 만족스러운지 궁금합니다!