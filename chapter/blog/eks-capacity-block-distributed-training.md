# Amazon EKS와 Capacity Blocks for ML로 대규모 분산 트레이닝 손쉽게 하기 - Karpenter 활용 #

대규모 모델 학습에서는 GPU를 **필요할 때 확실하게 확보하는 것**이 가장 먼저 풀어야 할 문제입니다. p5, p4d 같은 GPU 인스턴스는 온디맨드로 요청해도 `InsufficientInstanceCapacity`로 실패하는 경우가 많아서, 많은 팀이 **On-Demand Capacity Reservation(ODCR)** 이나 **Capacity Blocks for ML**로 용량을 미리 예약해 둡니다.

예약을 하면 새로운 고민이 생깁니다. 예약한 용량은 인스턴스를 띄우지 않아도 요금이 나갑니다. 따라서 예약 용량을 **빈틈없이 쓰고**, 예약을 넘는 수요는 **온디맨드나 Spot으로 자연스럽게 넘기고**, 예약 노드가 **자동 축소로 내려가지 않게** 하는 것이 중요합니다.

이 글에서는 Amazon EKS에서 [Karpenter](https://karpenter.sh/)로 GPU 용량 예약을 운영하는 방법을 정리합니다. 다음 내용을 다룹니다.

* Karpenter가 용량 예약을 다루는 방식과 Managed Node Group(MNG)과의 차이
* 예약 노드가 Consolidation이나 Expiration으로 내려가지 않게 하는 NodePool 구성
* 파드가 없어도 예약 수량만큼 노드를 띄워 두는 Static NodePool(`spec.replicas`)
* Capacity Block 종료 시점에 학습 잡을 안전하게 마무리하는 방법
* 참고: AWS ParallelCluster(Slurm)의 Capacity Block 만료 처리와 알려진 이슈

> [!NOTE]
> 이 글은 **Karpenter v1.16.0** (2026-12-24 릴리스) 기준으로 작성했습니다. Alpha 기능은 버전에 따라 동작이 바뀔 수 있으니, 적용 전에 사용하는 버전의 문서를 확인하세요.

---

## 1. 배경: ODCR과 Capacity Blocks for ML ##

두 방식 모두 **"특정 인스턴스 타입을 특정 AZ에 N대 띄울 수 있는 용량"**을 미리 확보합니다. GPU 장 수가 아니라 **인스턴스 대수(instance count)** 단위로 예약합니다.

| | On-Demand Capacity Reservation (ODCR) | Capacity Blocks for ML |
|---|---|---|
| 예약 조건 | 인스턴스 타입 + AZ + 플랫폼 + 테넌시 + 수량 | 인스턴스 타입 + AZ + 기간 + 수량 |
| 기간 | 종료일 없이 유지하거나 종료일 지정 | 정해진 시작 / 종료 시각 |
| 종료 후 | 인스턴스는 일반 온디맨드로 계속 실행 | EC2가 인스턴스를 terminate |
| 인스턴스 매칭 | open 또는 targeted | targeted만 (예약 ID 지정 필요) |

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

## 6. Capacity Block 종료 시점 대응 ##

Capacity Block은 종료 시각이 되면 온디맨드로 전환되지 않고 **EC2가 인스턴스를 terminate**합니다. 시간 순서는 다음과 같습니다.

```
종료 40분 전  Karpenter가 노드 cordon + drain 시작 (파드마다 Eviction API 호출)
              ├ PDB가 허용 → SIGTERM → 체크포인트 저장 → 정상 종료
              └ PDB가 거부 → SIGTERM이 오지 않고 eviction만 재시도
종료 30분 전  EC2가 인스턴스 terminate 시작 (UltraServer 타입은 60분 전)
              └ 남아 있던 파드는 인스턴스와 함께 종료
```

drain은 Karpenter가 **자동으로** 합니다. 하지만 drain은 파드를 내보낼 뿐이고 **학습 상태를 저장해 주지는 않습니다.** 체크포인트는 학습 코드와 잡 설정에서 직접 챙겨야 합니다.

### 체크리스트 ###
- [ ] **주기적 체크포인트:** N step / N분마다 저장합니다. 가장 기본이고, 시그널 처리가 실패해도 잃는 양을 줄여 줍니다.
- [ ] **SIGTERM 핸들러:** 신호를 받으면 현재 step을 마치고 체크포인트를 저장한 뒤 종료합니다. 분산 학습에서는 종료 플래그를 `all_reduce` 등으로 모든 rank에 맞춘 뒤 다 같이 저장해야 합니다.
- [ ] **SIGTERM이 PID 1까지 전달되는지:** `sh -c "python train.py"`처럼 셸로 감싸면 Python이 신호를 받지 못할 수 있습니다. `exec`, `tini`를 쓰거나 `torchrun`을 PID 1로 실행하세요.
- [ ] **`terminationGracePeriodSeconds`:** 기본값 30초는 큰 모델을 저장하기에 너무 짧습니다. drain 시작부터 EC2 terminate까지 약 10분이므로 그 안쪽(예: 480초)으로 늘립니다.
- [ ] **노드 밖 스토리지:** 로컬 NVMe나 `emptyDir`는 인스턴스와 함께 사라집니다. FSx for Lustre, S3 등에 저장합니다. 저장이 10분 안에 끝나지 않으면 PyTorch DCP(Distributed Checkpoint)로 병렬 저장을 고려하세요.
- [ ] **자동 재개:** 학습 코드는 시작할 때 최신 체크포인트를 불러오고, 잡에는 restart policy나 Kueue requeue를 설정합니다. 다음 블록이나 대체 용량도 준비해 둡니다.
- [ ] **PDB:** 학습 파드에 `minAvailable: 100%` 같은 PodDisruptionBudget이 걸려 있으면 drain이 막힙니다. PDB는 voluntary disruption만 막고 EC2 terminate는 막지 못합니다. 그래서 저장할 수 있는 10분만 날리고 결국 강제로 종료됩니다. `kubectl get pdb`에서 `ALLOWED DISRUPTIONS`가 0인 PDB가 있는지 확인하세요.
- [ ] **리허설:** `kubectl drain <node>`로 신호 전달 → 저장 → 재개까지 미리 확인합니다.

> [!NOTE]
> PDB는 Kubernetes 기본 리소스(`policy/v1`)로 **파드**를 보호하고, Eviction을 쓰는 모든 주체가 지킵니다. NodePool의 `disruption.budgets`는 Karpenter 필드로 **노드** 중단 수를 제한합니다. Karpenter는 budget이 허용해야 drain을 시작하고, drain 중에는 PDB가 허용해야 파드를 내보냅니다.

### 참고: AWS ParallelCluster(Slurm)에서는 Capacity Block 만료를 어떻게 처리하나 ###

Slurm 기반 [AWS ParallelCluster](https://docs.aws.amazon.com/parallelcluster/latest/ug/launch-instances-capacity-blocks.html)도 Capacity Block을 지원합니다. 다만 만료 시점의 동작이 Karpenter와 다르고, 알려진 이슈도 있습니다.

**동작 방식** (ParallelCluster 문서 기준)
* 큐에 `CapacityType: CAPACITY_BLOCK`과 `CapacityReservationId`를 지정합니다. Capacity Block 인스턴스는 모두 **static node**로 관리되므로 `MinCount`와 `MaxCount`가 같아야 합니다.
  ```yaml
  SlurmQueues:
    - Name: gpu-cb
      CapacityType: CAPACITY_BLOCK
      ComputeResources:
        - Name: p5
          InstanceType: p5.48xlarge
          MinCount: 4               # MaxCount와 같아야 함
          MaxCount: 4
          CapacityReservationTarget:
            CapacityReservationId: cr-0123456789abcdef0
  ```
* 블록 시작 전에는 `clustermgtd`가 해당 노드를 `pcluster-{capacity_block_reservation_id}`라는 Slurm maintenance reservation에 넣어 둡니다. 잡을 제출할 수는 있지만 pending 상태로 기다립니다. 블록이 active가 되면 reservation이 지워지고 인스턴스가 뜹니다.
* **블록 종료 시각이 되면** 노드는 다시 reservation/maintenance 상태로 돌아가고 인스턴스는 terminate됩니다. 문서는 *"It's up to users to resubmit/requeue the jobs to a new queue/compute resource when the CB is no longer active"* 라고 설명합니다. 즉 **다른 큐나 compute resource로 잡을 옮기는 일은 자동으로 이뤄지지 않습니다.**
* Karpenter처럼 terminate 전에 노드를 미리 drain한다는 설명은 문서에 없습니다. 그래서 종료 시각까지 돌고 있던 잡은 인스턴스가 terminate될 때 함께 실패한다고 보고 대비해야 합니다.

**알려진 이슈** (aws-parallelcluster GitHub)
| 이슈 | 영향 버전 | 내용 | 회피 방법 |
|---|---|---|---|
| [#6870](https://github.com/aws/aws-parallelcluster/issues/6870) | 3.8.0 ~ 3.13.1 | compute resource가 **만료된** Capacity Reservation을 참조하고, 그 compute resource에 `InstanceType`이 없으면 `pcluster update-cluster` / `update-compute-fleet`가 `The capacity reservation ID 'cr-xxxxx' was not found` 오류로 실패할 수 있음 | compute resource에 `InstanceType`을 명시하고, 만료된 예약은 설정에서 정리 |
| [#7465](https://github.com/aws/aws-parallelcluster/issues/7465) | 3.8.0 ~ 3.15.1 | 사용자가 static node에 직접 maintenance reservation(`Flags=maint`)을 만들면, ParallelCluster는 `pcluster-` 접두사가 붙은 reservation만 Capacity Block용으로 인식합니다. 그래서 그 노드를 교체할 때 새 인스턴스를 bootstrap 도중에 terminate하고 다시 띄우는 일을 무한 반복함 | static node에 직접 maintenance reservation을 만들지 않기. 이미 반복 중이면 `scontrol delete reservationname=<name>` |

**만료 대비 (Slurm)**
* 잡의 `--time` 제한을 블록 종료 시각보다 충분히 앞서 끝나도록 잡습니다.
* 블록이 끝나기 전에 해당 파티션으로 새 잡이 들어가지 않게 막습니다: `scontrol update partitionname=<queue> state=INACTIVE`
* 종료 직전에 체크포인트를 저장하게 하려면 Slurm의 `--signal` 옵션으로 time limit 전에 신호를 보낼 수 있습니다. 블록 종료 시각에 의한 terminate는 time limit과 별개이므로, 기본은 역시 **주기적 체크포인트**입니다.
* 블록이 끝난 뒤에는 다음 블록이나 다른 큐로 잡을 다시 제출(requeue)하는 절차를 운영 스크립트로 준비해 둡니다.

| | Karpenter (EKS) | ParallelCluster (Slurm) |
|---|---|---|
| 노드 관리 | NodeClaim (dynamic 또는 Static NodePool) | static node (`MinCount = MaxCount`) |
| 블록 시작 전 | 블록 시작 전에는 노드가 뜨지 않음 | `pcluster-{id}` maintenance reservation으로 잡 pending |
| 종료 전 drain | EC2 terminate 10분 전에 자동 cordon / drain | 문서에 사전 drain 설명 없음 |
| 종료 후 잡 처리 | Pending 파드는 다른 NodePool(예: 온디맨드)로 스케줄링 가능 | 새 큐 / compute resource로 resubmit / requeue는 사용자 몫 |

---

## 7. 예약을 넘는 수요: weight 기반 fallback ##

예약 전용 NodePool(`weight: 100`) 옆에 온디맨드 / Spot용 NodePool을 낮은 `weight`(예: `10`)로 하나 더 둡니다.

1. 파드가 생기면 weight가 높은 예약 NodePool에 먼저 노드가 뜹니다.
2. 예약 수량을 모두 쓰면 weight가 낮은 일반 NodePool이 노드를 띄웁니다.
3. 부하가 줄면 일반 NodePool의 노드만 Consolidation으로 정리되고, 예약 노드는 그대로 남습니다.

Static NodePool은 `weight`를 설정할 수 없어서 이 경쟁에 참여하지 않습니다. 항상 떠 있는 기본 용량으로 두고, 넘치는 수요만 dynamic NodePool이 받게 구성하면 됩니다.

v1.16에서 추가된 `ReservedCapacityMigration` gate(Alpha)를 켜면 반대 방향도 됩니다. 온디맨드 노드가 돌고 있을 때 새 ODCR을 만들면, Karpenter가 노드를 재시작하지 않고 예약으로 migration합니다. Karpenter 컨트롤러 IAM 역할에 `ec2:ModifyInstanceCapacityReservationAttributes` 권한이 필요하고, Capacity Block은 대상이 아닙니다.

---

## 8. 정리 ##

| 목표 | 설정 |
|---|---|
| 특정 예약 사용 | `EC2NodeClass.capacityReservationSelectorTerms` (open matching 미지원) |
| 예약 먼저, 넘치면 온디맨드 / Spot | `capacity-type: reserved` + 낮은 weight의 일반 NodePool |
| 예약 노드 축소 방지 | `budgets: nodes "0"` 또는 `consolidateAfter: Never` + `expireAfter: Never` |
| 파드 없이도 예약 수량만큼 유지 | Static NodePool `spec.replicas` (`StaticCapacity` gate) |
| 꽉 찬 예약에서 drift 교체 | `TerminateFirstDrift` / `TerminateFirstRepair` |
| Capacity Block 종료 대비 | 주기적 체크포인트 + SIGTERM 처리 + `terminationGracePeriodSeconds` + PDB 점검 |

GPU 예약은 비싼 자원입니다. Karpenter로 예약을 먼저 쓰고, 예약 노드가 쉬지 않게 하고, Capacity Block이 끝나도 학습이 이어지게 구성하면 예약한 용량을 끝까지 활용할 수 있습니다.

---

## 참고 자료 ##
* [Karpenter - Utilizing On-Demand Capacity Reservations and Capacity Blocks](https://karpenter.sh/docs/tasks/odcrs/)
* [Karpenter - NodePools](https://karpenter.sh/docs/concepts/nodepools/)
* [Karpenter - Disruption](https://karpenter.sh/docs/concepts/disruption/)
* [Karpenter - Settings (Feature Gates)](https://karpenter.sh/docs/reference/settings/)
* [Karpenter Blueprints - Static NodePool](https://aws-samples.github.io/karpenter-blueprints/blueprints/static-nodepool/)
* [Amazon EKS - Manage compute for AI/ML workloads with EKS Auto Mode and Karpenter](https://docs.aws.amazon.com/eks/latest/userguide/ml-node-pools.html)
* [Amazon EKS - Capacity Blocks for ML with managed node groups](https://docs.aws.amazon.com/eks/latest/userguide/capacity-blocks.html)
* [Amazon EC2 - Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)
* [Kubernetes - Disruptions](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/)
