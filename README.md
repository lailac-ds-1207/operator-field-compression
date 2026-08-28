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

### GPU 추천

현재 `Qwen2.5-0.5B`의 attention Q/K/V/O만 fitting하는 기본 설정에는 **RTX 4090 24GB
1장**을 권장합니다. 모델, 원본 target weight, reconstruction candidate와 activation 평가가
한 장에 들어가며 G0/G1의 작은 MLP를 반복 학습할 때 48GB Ampere 카드보다 빠른 편입니다.
이 코드는 single-GPU이므로 4090 두 장을 빌려도 자동으로 빨라지지 않습니다.

| 용도 | GPU | 판단 |
|---|---|---|
| 가장 저렴한 smoke test | RTX 3090 24GB | 실행 가능하지만 4090보다 느림 |
| **현재 실험 권장** | **RTX 4090 24GB** | 기본 config의 속도/비용 균형이 가장 좋음 |
| MLP projection까지 target 확대 | RTX A6000 또는 A40 48GB | reconstruction과 activation 평가의 VRAM 여유 확보 |
| 1B 이상 모델·전체 operator sweep | A100 80GB | 현재 단계에는 과투자, 확장 실험에서만 고려 |

2026-08-28 RunPod 표시 가격 기준 Community Cloud는 RTX 3090 약 $0.22/hr, RTX 4090
약 $0.34/hr, RTX A6000/A40 약 $0.33/$0.35/hr부터입니다. Secure Cloud는 대체로 더
비싸며, 지역과 재고에 따라 가격이 달라지므로 생성 직전에 [RunPod GPU 가격표][runpod-pricing]를
다시 확인하십시오.

Pod 설정 권장값:

- Template: RunPod PyTorch, CUDA 12 계열
- GPU: RTX 4090 1장
- Container disk: 최소 30GB
- Persistent volume: 50GB 이상, 반복 sweep이면 100GB
- Volume mount path: `/workspace`

`/workspace`에 persistent volume을 연결하면 Pod를 삭제해도 model cache와 결과를 보존할 수
있습니다. Community Cloud는 싸지만 장시간 실험의 안정성이나 보안 요구가 중요하면 Secure
Cloud를 선택하십시오.

### 새 Pod에서 GitHub 소스 가져오기

RunPod Web Terminal 또는 SSH 터미널을 열고 `/workspace`에서 저장소를 clone합니다.

```bash
cd /workspace
git clone https://github.com/lailac-ds-1207/operator-field-compression.git
cd operator-field-compression
git switch main
```

이미 한 번 clone한 Pod/volume이라면 새로 clone하지 말고 다음처럼 갱신합니다.

```bash
cd /workspace/operator-field-compression
git pull --ff-only origin main
```

GPU와 CUDA가 보이는지 확인한 다음 설치 및 실험을 시작합니다.

```bash
nvidia-smi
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

추가 진단 metric:

- `reconstruction_energy_ratio`: `||W_hat||² / ||W||²`; zero predictor인지 nonzero noise인지 구분
- `cosine_similarity`: 원본과 reconstruction의 전역 방향 정렬 정도
- `per_tensor`: tensor별 reconstruction error, energy ratio, cosine

핵심 비교는 같은 `delta_ppl` 또는 retention 허용치에서 G0와 G1의
`bits_per_original_parameter`입니다. G1이 왼쪽으로 이동해야 cross-tensor sharing의 증거가
됩니다. G1이 G0와 비슷하거나 group quantization에도 크게 지면 G2/G3로 확장하지 않습니다.

## G0 representability 진단

최초 전체 spike에서 G0/G1의 relative weight MSE가 zero-predictor 수준에 머물렀기 때문에,
G1/G2 확장 전에 단일 tensor를 충분히 overfit하는 진단을 먼저 실행합니다.

```bash
cd /workspace/operator-field-compression
git pull --ff-only origin main
bash scripts/run_g0_diagnostic.sh
```

기본 진단은 `model.layers.0.self_attn.q_proj` 하나의 모든 16×16 block을 100 epoch씩
빠짐없이 순회합니다. 다음 representation을 비교합니다.

- `coordinate_h*`: 기존 Fourier coordinate G0의 hidden capacity sweep
- `block_latent_z*`: 좌표 smoothness 가정을 제거한 block별 latent + decoder
- `direct_block_lookup`: block output을 직접 학습하는 optimizer/reconstruction plumbing control

결과는 `outputs/g0-single-tensor-diagnostic/diagnostic_results.json`에 candidate별로 즉시
저장됩니다. `direct_block_lookup`조차 수렴하지 않으면 optimizer/objective/pipeline 문제이고,
lookup은 수렴하지만 coordinate만 실패하면 matrix index의 spatial smoothness 가정이 원인입니다.
`relative_weight_mse <= 0.2`인 candidate만 activation distortion과 PPL을 계산해 명백히 실패한
representation에 evaluation 시간을 쓰지 않습니다.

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

[runpod-pricing]: https://www.runpod.io/pricing
