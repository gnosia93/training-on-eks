# Amazon EKS와 Capacity Blocks for ML로 대규모 분산 트레이닝 손쉽게 하기 (1편: Karpenter로 예약 용량 운영하기) #

> **시리즈**
> * **1편: Karpenter로 예약 용량 운영하기** (이 글)
> * [2편: Capacity Block 만료에 대비하는 학습 파이프라인과 플랫폼 비교](eks-capacity-block-part2-expiry-handling.md)

대규모 모델 학습에서는 GPU를 **필요할 때 확실하게 확보하는 것**이 가장 먼저 풀어야 할 문제입니다. p5, p4d 같은 GPU 인스턴스는 온디맨드로 요청해도 `InsufficientInstanceCapacity`로 실패하는 경우가 많아서, 많은 팀이 **On-Demand Capacity Reservation(ODCR)** 이나 **Capacity Blocks for ML**로 용량을 미리 예약해 둡니다. 어떤 예약 방식을 고를지는 AWS 기술 블로그의 [분산 학습을 위한 AWS 컴퓨트 선택 가이드 (2편: 초대규모 스케일링과 인스턴스 확보)](https://aws.amazon.com/ko/blogs/tech/aws-compute-distributed-training-guide-massive-scaling/)에 잘 정리되어 있습니다.

이 글은 그다음 단계를 다룹니다. 예약을 하면 새로운 고민이 생기는데, 예약한 용량은 인스턴스를 띄우지 않아도 요금이 나간다는 점입니다. 그래서 예약 용량을 **빈틈없이 쓰고**, 예약을 넘는 수요는 **온디맨드나 Spot으로 자연스럽게 넘기고**, 예약 노드가 **자동 축소로 내려가지 않게** 해야 합니다. Amazon EKS에서 [Karpenter](https://karpenter.sh/)로 이를 구성하는 방법을 정리합니다.

* Karpenter가 용량 예약을 다루는 방식과 Managed Node Group(MNG)과의 차이
* 예약 노드가 Consolidation이나 Expiration으로 내려가지 않게 하는 NodePool 구성
* 파드가 없어도 예약 수량만큼 노드를 띄워 두는 Static NodePool(`spec.replicas`)
* 예약을 넘는 수요를 받는 weight 기반 fallback

> [!NOTE]
> 이 글은 **Karpenter v1.16.0** (2026-12-24 릴리스) 기준으로 작성했습니다. Static NodePool, terminate-first 교체, ReservedCapacityMigration은 **Alpha** 기능이라 버전에 따라 동작이 바뀔 수 있습니다. 적용 전에 사용하는 버전의 문서를 확인하세요.

---

## 1. 배경: ODCR과 Capacity Blocks for ML ##

세 방식 모두 **"특정 인스턴스 타입을 특정 AZ에 N대 띄울 수 있는 용량"**을 미리 확보합니다. GPU 장 수가 아니라 **인스턴스 대수(instance count)** 단위로 예약합니다.

| | ODCR (즉시 시작) | Future-dated ODCR | Capacity Blocks for ML |
|---|---|---|---|
| 대상 인스턴스 | 대부분의 인스턴스 타입 | C, G, I, M, R, T, U, X 패밀리 | P 계열(p4d, p5 등), Trainium 같은 ML 학습용 가속기 |
| 예약 방식 | 요청 즉시 생성 (용량과 On-Demand 할당량이 있으면 바로 `active`) | 시작일과 수량을 요청 → AWS **assessment(심사)** 후 결정 | 구매 가능한 offering을 조회해서 바로 구매 |
| 요청 시점 | 지금 | 시작 5~120일 전 (8주 이상 전 권장) | 시작 시각 최대 8주 전까지. 빠르면 30분 뒤 시작하는 offering도 조회됨 |
| 최소 규모 / 기간 | 1대, 기간 제한 없음 | 최소 32 vCPU, 최소 약정 기간 14일(C, G, I, M, R, T) / 12주(U, X) | 1대부터, 1~14일(1일 단위) 또는 15~182일(7일 단위) |
| 최대 규모 | On-Demand Instance 할당량(vCPU) 이내 | On-Demand Instance 할당량 이내 | **블록당 최대 64대**, 특정 날짜 기준 AWS Organization 전체 **최대 256대**. 64대 블록은 일부 타입 / 리전에서 지원되지 않음. On-Demand 할당량에는 포함되지 않음 |
| 결제 | 온디맨드 요금. 쓰든 안 쓰든 예약 수량만큼 과금 | ODCR과 같음 | 예약 요금은 구매 시 전액 선결제, 취소 불가. OS 요금은 실행 중에 별도 과금 |
| 가격 수준 | 온디맨드와 같음 | 온디맨드와 같음 | 온디맨드보다 **약 40~50% 낮은** 시간당 요금(AWS ML 블로그 기준). 가격은 수요 / 공급에 따라 **매월** 바뀌고, 구매 시점의 가격으로 고정 |
| 예약 조건 | 인스턴스 타입 + AZ + 플랫폼 + 테넌시 + 수량 | ODCR과 같음 | 인스턴스 타입 + AZ + 기간 + 수량 |
| 종료 후 | 인스턴스는 일반 온디맨드로 계속 실행 | ODCR과 같음 | 블록은 **11:30 UTC**에 끝나고, EC2는 마지막 날 **11:00 UTC**부터 인스턴스를 terminate |
| 인스턴스 매칭 | open 또는 targeted | ODCR과 같음 | targeted만 (예약 ID 지정 필요) |
| Karpenter 라벨 (`capacity-reservation-type`) | `default` | `default` | `capacity-block` |

* **Capacity Block 할인율:** AWS ML 블로그 기준으로, us-east-1의 `p5.48xlarge`는 Capacity Block이 시간당 $34.608, 온디맨드가 $55.04입니다(약 37% 낮음). 블로그는 "40~50% 낮은 시간당 요금"이라고 설명합니다. 다만 EC2 가격 페이지에는 할인율이 따로 적혀 있지 않고, 가격이 매월 바뀌므로 구매 전에 offering의 `UpfrontFee`로 확인하세요.
* Capacity Block은 placement group을 지원하지 않습니다. 대신 블록 안의 인스턴스는 자동으로 EC2 UltraCluster 안에 가깝게 배치됩니다.
* **Future-dated ODCR**은 일반 ODCR을 미래 날짜부터 시작하게 예약하는 것입니다. 시작한 뒤에는 일반 ODCR과 똑같이 동작합니다.
* **p5, p4d 같은 학습용 대형 GPU는 future-dated ODCR 대상 패밀리에 들어 있지 않습니다.** 그래서 이런 GPU를 미래 날짜로 확보하려면 사실상 Capacity Block을 써야 합니다.
* 반대로 G 계열(g5, g6, g6e 등)은 Capacity Block 대상이 아니고 ODCR로 예약합니다.

예약의 전체 수량과 남은 수량은 `TotalInstanceCount`, `AvailableInstanceCount`로 확인합니다.

```bash
aws ec2 describe-capacity-reservations \
  --query 'CapacityReservations[].{ID:CapacityReservationId,Type:InstanceType,AZ:AvailabilityZone,Total:TotalInstanceCount,Available:AvailableInstanceCount}' \
  --output table
```

띄우는 인스턴스가 예약 조건(타입, AZ 등)과 **모두 같아야** 예약 용량이 쓰입니다. 하나라도 다르면 일반 온디맨드로 따로 과금되거나, 아예 뜨지 않습니다.

---

## 2. 왜 Karpenter인가 ##

EKS MNG도 Launch Template으로 ODCR을 지정할 수 있고, 2024년 7월부터는 Capacity Blocks for ML도 기본 지원합니다. 그런데 예약 용량과 일반 용량을 **섞어서** 운영할 때는 Karpenter가 더 유연합니다.

| 항목 | Managed Node Group | Karpenter |
|---|---|---|
| 기반 | EC2 Auto Scaling Group | EC2 Fleet API 직접 호출 (Groupless) |
| 예약 지정 | Launch Template에 설정 | `EC2NodeClass`의 `capacityReservationSelectorTerms` (ID / 태그) |
| 예약 소진 시 | 노드 그룹마다 인스턴스 타입과 서브넷이 고정되어 다른 용량으로 넘어가기 어려움 | 같은 NodePool 안에서 온디맨드 / Spot으로 fallback |
| 스케일 다운 | 노드 수만 줄임 (Cluster Autoscaler 필요) | Consolidation 때 예약 용량을 남기고 온디맨드 / Spot 노드를 먼저 정리 |
| 여러 예약 | 예약마다 노드 그룹을 분리 | 태그로 여러 예약을 묶어 NodePool 하나에서 관리 |

Karpenter는 이미 비용을 낸 예약 용량을 **가장 싼 용량**으로 취급합니다. 그래서 새 노드를 띄울 때는 예약을 먼저 쓰고, Consolidation 때는 파드를 예약 노드로 모읍니다.

Karpenter는 v1.3부터 용량 예약을 지원했습니다(`ReservedCapacity` feature gate). v1.6에서 Capacity Blocks for ML이 추가되었고, 같은 버전에서 이 gate가 Beta(기본으로 켜짐)가 되었습니다.

| 기능 | Feature Gate | 도입 | v1.16 기준 단계 / 기본값 |
|---|---|---|---|
| ODCR (`karpenter.sh/capacity-type: reserved`) | `ReservedCapacity` | v1.3 | Beta / true |
| Capacity Blocks for ML | `ReservedCapacity` | v1.6 | Beta / true |
| Static NodePool (`spec.replicas`) | `StaticCapacity` | v1.8 | Alpha / false |
| 한도 도달 시 terminate-first 교체 | `TerminateFirstDrift`, `TerminateFirstRepair` | v1.15 | Alpha / false |
| 온디맨드 노드를 ODCR로 migration | `ReservedCapacityMigration` (AWS) | v1.16 | Alpha / false |

---

## 3. 구성 1: EC2NodeClass에서 예약 지정 ##

Karpenter는 **open matching을 지원하지 않습니다.** 인스턴스 자격(instance eligibility)이 open인 ODCR이라도 `capacityReservationSelectorTerms`에 명시해야 Karpenter가 사용합니다.

```yaml
apiVersion: karpenter.k8s.aws/v1
kind: EC2NodeClass
metadata:
  name: gpu-reserved
spec:
  # role, amiSelectorTerms, subnetSelectorTerms, securityGroupSelectorTerms 생략
  capacityReservationSelectorTerms:
    - id: cr-0123456789abcdef0          # 예약 ID로 지정
    - tags:                             # 또는 태그로 지정
        karpenter.sh/discovery: my-cluster
```

예약을 살 때 태그를 붙여 두면, 예약이 늘어도 EC2NodeClass를 고칠 필요 없이 Karpenter가 자동으로 찾아 씁니다.

예약 용량으로 뜬 노드에는 아래 라벨이 붙습니다.

| 라벨 | 값 |
|---|---|
| `karpenter.sh/capacity-type` | `reserved` |
| `karpenter.k8s.aws/capacity-reservation-type` | `default` (ODCR) / `capacity-block` |
| `karpenter.k8s.aws/capacity-reservation-id` | `cr-...` |

> [!TIP]
> 학습 파드를 `capacity-reservation-id`로 특정 예약에 고정하면, 그 예약이 끝났을 때 파드가 다른 곳으로 가지 못하고 Pending 상태에 머뭅니다. 대체 용량으로도 갈 수 있어야 한다면 `nodeSelector` 대신 preferred affinity를 고려하세요.

---

## 4. 구성 2: 예약 노드가 내려가지 않게 하기 ##

Karpenter의 기본 설정은 빈 노드나 사용률이 낮은 노드를 Consolidation으로 정리합니다. 일반 온디맨드라면 비용이 줄어서 좋지만, 예약 노드는 내려도 요금이 그대로 나갑니다. 오히려 다음 잡을 위해 노드를 다시 띄우는 시간(GPU 노드는 AMI 부팅, 드라이버, 이미지 pull까지 수 분)만 늘어납니다.

**예약 전용 NodePool**을 따로 만들고, 그 NodePool에서만 축소를 막는 구성을 권장합니다.

```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: gpu-reserved
spec:
  weight: 100                           # 일반 NodePool보다 먼저 선택
  disruption:
    consolidationPolicy: WhenEmptyOrUnderutilized
    budgets:
      - nodes: "0"                      # Empty / Underutilized 사유로는 한 대도 내리지 않음
        reasons: ["Empty", "Underutilized"]
  template:
    spec:
      expireAfter: Never                # 기본값 720h → 30일 뒤 Expiration으로 교체됨
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: gpu-reserved
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]
```

설정별로 막는 범위가 다르므로 정확히 구분해야 합니다.

* **`disruption.budgets`:** NodePool에서 **동시에 중단할 수 있는 노드 수**의 상한입니다. `nodes: "0"`이면 한 대도 내리지 않습니다.
  * `reasons`로 Consolidation 사유(`Empty`, `Underutilized`)만 막으면, AMI 변경 같은 `Drifted` 교체는 기본 budget(`10%`)에 따라 계속 진행됩니다.
  * budget은 **graceful disruption**(Consolidation, Drift)에만 적용됩니다. Expiration, Spot Interruption, Capacity Block 종료 같은 **forceful disruption**은 막지 못합니다.
* **`expireAfter: Never`:** 기본값 `720h`가 그대로 있으면 30일마다 노드가 Expiration으로 교체됩니다. Expiration은 budget으로 막을 수 없으니 따로 꺼야 합니다.
* Consolidation 자체를 끄고 싶다면 `consolidationPolicy: WhenEmpty` + `consolidateAfter: Never`를 써도 됩니다. EKS 문서도 Capacity Block NodePool에는 `consolidateAfter: Never`를 권장합니다.

> [!IMPORTANT]
> 이 설정은 **한 번 뜬 노드를 유지**할 뿐입니다. Karpenter는 Pending 파드가 있어야 노드를 띄우므로, 파드가 없을 때 노드를 미리 띄워 두지는 않습니다. 미리 띄워 두려면 다음 장의 Static NodePool을 씁니다.

---

## 5. 구성 3: Static NodePool로 예약 수량만큼 미리 띄워 두기 ##

v1.8에서 Alpha로 추가된 Static NodePool은 `spec.replicas: N`을 지정하면 **파드가 없어도 노드 N대를 항상 유지**합니다. 예약 수량만큼 노드를 미리 띄워 두면, 학습 잡을 제출하자마자 노드 부팅을 기다리지 않고 바로 스케줄링됩니다.

self-managed Karpenter에서는 `StaticCapacity` feature gate를 켜야 합니다. EKS Auto Mode는 gate 없이 지원합니다.

```bash
helm upgrade karpenter oci://public.ecr.aws/karpenter/karpenter \
  --namespace kube-system \
  --set "settings.featureGates.staticCapacity=true" \
  --reuse-values
```

`us-east-1a`의 `p5.48xlarge` 4대 예약(H100 32장)을 모두 채우는 예시입니다.

```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: gpu-reserved-static
spec:
  replicas: 4                           # 예약 수량(TotalInstanceCount)과 맞춤
  limits:
    nodes: 4                            # static NodePool은 limits에 nodes만 허용
  disruption:
    consolidateAfter: Never
    budgets:
      - nodes: "1"
  template:
    spec:
      expireAfter: Never
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: gpu-reserved
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["p5.48xlarge"]       # 예약과 같은 인스턴스 타입 하나만
        - key: topology.kubernetes.io/zone
          operator: In
          values: ["us-east-1a"]        # 예약과 같은 AZ
      taints:
        - key: nvidia.com/gpu
          effect: NoSchedule
```

```bash
kubectl scale nodepool gpu-reserved-static --replicas=2
```

### `replicas`와 GPU 수 ###
`replicas`는 **노드(EC2 인스턴스) 수**입니다. GPU 수는 `replicas × 인스턴스당 GPU 수`입니다. 예를 들어 `replicas: 4`이면 `g6.12xlarge`(L4 × 4)는 16장, `p5.48xlarge`(H100 × 8)는 32장입니다. `requirements`에 인스턴스 타입을 여러 개 넣으면 노드마다 타입이 따로 선택되어 전체 GPU 수가 일정하지 않습니다. 예약에 쓸 때는 예약과 같은 타입 하나만 지정하세요.

* `replicas`를 예약 수량보다 크게 잡으면, 넘치는 NodeClaim은 들어갈 예약이 없어서 계속 실패합니다.
* 작게 잡으면 남는 예약 용량은 비어 있는 채로 요금만 나갑니다.

### 제약 사항 ###
* `replicas`는 한 번 설정하면 **제거할 수 없습니다.** static과 dynamic 모드는 서로 바꿀 수 없습니다.
* `limits`에는 `nodes`만 쓸 수 있고, `weight`는 설정할 수 없습니다.
* Consolidation 대상이 아닙니다. `kubectl scale`로 줄일 때는 노드 disruption budget을 무시하지만 PodDisruptionBudget은 지킵니다.
* AZ 분산을 자동으로 하지 않습니다. AZ마다 static NodePool을 하나씩 만듭니다.

### 예약이 꽉 찼을 때의 drift 교체 ###
Karpenter는 drift나 unhealthy 노드를 교체할 때 **새 노드를 먼저 띄운 뒤** 기존 노드를 지웁니다. 예약 수량을 모두 쓰고 있으면 새 노드가 들어갈 예약이 없어서, `limits.nodes`를 늘려도 교체가 진행되지 않습니다.

v1.15에서 추가된 `TerminateFirstDrift` / `TerminateFirstRepair` gate(Alpha)를 켜면, 한도에 도달했을 때 **기존 노드를 먼저 terminate한 뒤** 새 노드를 띄웁니다. 그래서 꽉 찬 예약 안에서도 교체할 수 있습니다. 교체하는 동안 노드 한 대분의 용량이 줄어드니, 학습 잡이 없을 때 진행하는 것이 안전합니다.

---
## 6. 예약을 넘는 수요: weight 기반 fallback ##

예약 전용 NodePool(`weight: 100`) 옆에 온디맨드 / Spot용 NodePool을 낮은 `weight`(예: `10`)로 하나 더 둡니다.

1. 파드가 생기면 weight가 높은 예약 NodePool에 먼저 노드가 뜹니다.
2. 예약 수량을 모두 쓰면 weight가 낮은 일반 NodePool이 노드를 띄웁니다.
3. 부하가 줄면 일반 NodePool의 노드만 Consolidation으로 정리되고, 예약 노드는 그대로 남습니다.

Static NodePool은 `weight`를 설정할 수 없어서 이 경쟁에 참여하지 않습니다. 항상 떠 있는 기본 용량으로 두고, 넘치는 수요만 dynamic NodePool이 받게 구성하면 됩니다.

v1.16에서 추가된 `ReservedCapacityMigration` gate(Alpha)를 켜면 반대 방향도 됩니다. 온디맨드 노드가 돌고 있을 때 새 ODCR을 만들면, Karpenter가 노드를 재시작하지 않고 예약으로 migration합니다. Karpenter 컨트롤러 IAM 역할에 `ec2:ModifyInstanceCapacityReservationAttributes` 권한이 필요하고, Capacity Block은 대상이 아닙니다.


---

## 7. 정리 ##

| 목표 | 설정 |
|---|---|
| 특정 예약 사용 | `EC2NodeClass.capacityReservationSelectorTerms` (open matching 미지원) |
| 예약 먼저, 넘치면 온디맨드 / Spot | `capacity-type: reserved` + 낮은 weight의 일반 NodePool |
| 예약 노드 축소 방지 | `budgets: nodes "0"` 또는 `consolidateAfter: Never` + `expireAfter: Never` |
| 파드 없이도 예약 수량만큼 유지 | Static NodePool `spec.replicas` (`StaticCapacity` gate) |
| 꽉 찬 예약에서 drift 교체 | `TerminateFirstDrift` / `TerminateFirstRepair` |

여기까지가 예약 용량을 "잘 쓰는" 방법입니다. 하지만 Capacity Block은 **끝나는 시각이 정해진 예약**이라, 블록이 끝날 때 학습을 어떻게 안전하게 마무리하고 이어 갈지가 더 중요합니다. [2편](eks-capacity-block-part2-expiry-handling.md)에서는 Capacity Block 만료 시점의 동작을 시간 순서로 살펴보고, Karpenter, Managed Node Group, AWS ParallelCluster를 비교합니다.

---

## 참고 자료 ##
* [Karpenter - Utilizing On-Demand Capacity Reservations and Capacity Blocks](https://karpenter.sh/docs/tasks/odcrs/)
* [Amazon EC2 - Create a Capacity Reservation (즉시 / future-dated)](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-reservations-create.html)
* [Amazon EC2 - Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)
* [Amazon EC2 Capacity Blocks for ML 가격](https://aws.amazon.com/ec2/capacityblocks/pricing/)
* [AWS ML Blog - Secure short-term GPU capacity for ML workloads with EC2 Capacity Blocks for ML and SageMaker training plans](https://aws.amazon.com/blogs/machine-learning/secure-short-term-gpu-capacity-for-ml-workloads-with-ec2-capacity-blocks-for-ml-and-sagemaker-training-plans/)
* [Karpenter - NodePools](https://karpenter.sh/docs/concepts/nodepools/)
* [Karpenter - Disruption](https://karpenter.sh/docs/concepts/disruption/)
* [Karpenter - Settings (Feature Gates)](https://karpenter.sh/docs/reference/settings/)
* [Karpenter Blueprints - Static NodePool](https://aws-samples.github.io/karpenter-blueprints/blueprints/static-nodepool/)
* [Karpenter Blueprints - Reserved Capacity](https://aws-samples.github.io/karpenter-blueprints/blueprints/reserved-capacity/)
* [Amazon EKS - Manage compute for AI/ML workloads with EKS Auto Mode and Karpenter](https://docs.aws.amazon.com/eks/latest/userguide/ml-node-pools.html)
* [AWS 기술 블로그 - 분산 학습을 위한 AWS 컴퓨트 선택 가이드 (2편: 초대규모 스케일링과 인스턴스 확보)](https://aws.amazon.com/ko/blogs/tech/aws-compute-distributed-training-guide-massive-scaling/)
* [AWS 기술 블로그 - 분산 학습을 위한 AWS 컴퓨트 선택 가이드 (3편: 클러스터 구축과 운영)](https://aws.amazon.com/ko/blogs/tech/cluster-construction-and-operation/)
