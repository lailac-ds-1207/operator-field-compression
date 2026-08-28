# Operator Field Compression

Pretrained Transformer의 operator collection에 strong local compression 이후에도
cross-tensor redundancy가 남는지 측정하는 실험 저장소입니다. 현재 구현은 결론이 아니라
가설을 가장 싸게 기각하거나 다음 단계로 넘기기 위한 **G0/G1 spike**입니다.

## 현재 구현 범위

- **G0**: target tensor마다 독립적인 block-coordinate MLP
- **G1**: 모든 tensor가 generator를 공유하고 tensor latent와 module embedding만 별도 보유
- FP16 SVD와 group-wise symmetric 8/4/3-bit baseline
- decoder, latent, embedding, shape metadata를 포함한 bit accounting
- relative weight MSE, calibration activation distortion, PPL/ΔPPL
- field parameter의 16/8/4-bit post-training fake quantization

기본 target은 `Qwen/Qwen2.5-0.5B`의 Q/K/V/O projection입니다. 처음부터 0.5B 전체
operator를 대상으로 삼지 않은 이유는, attention family에서 G0→G1 신호가 없으면 더 큰
실험을 일찍 중단하기 위해서입니다.

> 현재 group quantization은 sanity baseline입니다. GPTQ/AWQ의 대체물이 아닙니다.
> 이 spike에서 신호가 나온 뒤 AutoGPTQ/AutoAWQ 결과를 같은 result schema로 넣어야
> "strong local compression을 넘었다"는 claim을 할 수 있습니다.

## RunPod에서 실행

권장 시작점은 CUDA 12 계열 PyTorch template과 VRAM 24GB 이상입니다. 저장소를 clone한 뒤:

```bash
cd operator-field-compression
bash scripts/run_runpod.sh
```

Hugging Face gated model을 쓰도록 config를 바꾼 경우 먼저 `HF_TOKEN`을 설정합니다. 기본
Qwen 모델과 WikiText-2에는 토큰이 필요하지 않습니다. 결과와 중간 checkpoint는
`outputs/qwen2.5-0.5b-spike/`에 저장됩니다. RunPod volume을 `/workspace`에 붙여 두면 pod를
내려도 Hugging Face cache와 결과를 유지할 수 있습니다.

빠른 배선 확인은 config를 복사해 `steps: 20`, `max_sequences: 2`로 낮춰 실행하십시오.

```bash
cp configs/qwen2.5-0.5b-spike.yaml configs/smoke.yaml
ofc configs/smoke.yaml
```

## 결과 읽기

`results.json`의 candidate마다 다음 값이 기록됩니다.

- `bits_per_original_parameter`: 선택된 원본 dense weight parameter 하나당 전체 표현 bit
- `relative_weight_mse`: 진단용 `D_W`
- `activation_distortion`: 원본 hidden state에서의 상대 operator error `D_H`
- `delta_ppl`: 동일 evaluation text에서의 whole-model distortion `D_F`
- `fit_seconds`: offline compression cost

핵심 비교는 같은 `delta_ppl` 또는 retention 허용치에서 G0와 G1의
`bits_per_original_parameter`입니다. G1이 왼쪽으로 이동해야 cross-tensor sharing의 증거가
됩니다. G1이 G0와 비슷하거나 group quantization에도 크게 지면 G2/G3로 확장하지 않습니다.

## 실험상 주의점

1. PPL 평가 corpus와 fitting용 block sample은 현재 분리되어 있지만, weight fitting은
   activation-aware objective가 아닙니다. 다음 단계에서는 train/eval calibration corpus도
   명시적으로 분리해야 합니다.
2. `16/8/4-bit field`는 저장률을 세고 parameter를 fake-quantize하지만 packed checkpoint를
   생성하지는 않습니다. storage claim은 이론 payload+실제 JSON metadata 기준입니다.
3. SVD는 CPU에서 큰 matrix마다 시간이 걸릴 수 있습니다. 최초 smoke에서는
   `svd_rank_fractions`를 하나만 남겨도 됩니다.
4. broad capability retention, GPTQ/AWQ, sequential reconstruction, G2 이상은 아직 범위 밖입니다.

## 개발 검증

```bash
python -m pip install -e ".[dev]"
pytest -q
```

코드 구조는 `targets.py`(operator/block indexing), `fields.py`(G0/G1),
`training.py`(fitting/reconstruction), `baselines.py`, `metrics.py`, `experiment.py` 순서입니다.

