# Amazon EKS와 Capacity Blocks for ML로 대규모 분산 트레이닝 손쉽게 하기 (2편: Capacity Block 만료에 대비하는 학습 파이프라인과 플랫폼 비교) #

> **시리즈**
> * [1편: Karpenter로 예약 용량 운영하기](eks-capacity-block-part1-karpenter-reserved-capacity.md)
> * **2편: Capacity Block 만료에 대비하는 학습 파이프라인과 플랫폼 비교** (이 글)

Capacity Blocks for ML은 GPU를 정해진 기간 동안 확실하게 확보할 수 있지만, **끝나는 시각도 정해져 있습니다.** 블록이 끝나면 인스턴스는 온디맨드로 전환되지 않고 EC2가 terminate합니다. 며칠씩 도는 대규모 학습에서 블록 종료를 제대로 처리하지 못하면, 마지막 체크포인트 이후의 GPU 시간을 그대로 잃습니다.

1편에서 Karpenter로 예약 용량을 운영하는 방법을 다뤘다면, 이 글에서는 블록이 끝나는 순간에 집중합니다.

* 블록 종료 시점에 Karpenter와 EC2가 무엇을 언제 하는지 (시간 순서)
* 자동으로 처리되는 것과 학습 코드 / 잡 설정에서 직접 챙겨야 하는 것
* PodDisruptionBudget(PDB)이 오히려 학습을 망치는 경우
* Karpenter, Managed Node Group(MNG), AWS ParallelCluster(Slurm)의 블록 만료 동작 비교

> [!NOTE]
> 이 글은 **Karpenter v1.16.0** (2026-12-24 릴리스) 기준이며, 시간 값은 각 서비스의 공식 문서를 따릅니다. 실제 환경에서 측정할 항목과 절차는 [검증 시나리오](eks-capacity-block-test-scenario.md)에 정리했습니다.

---

## 1. 블록 종료 시점에 일어나는 일 ##

```
종료 40분 전  Karpenter가 노드 cordon + drain 시작 (파드마다 Eviction API 호출)
              ├ PDB가 허용 → SIGTERM → 체크포인트 저장 → 정상 종료
              └ PDB가 거부 → SIGTERM이 오지 않고 eviction만 재시도
종료 30분 전  EC2가 인스턴스 terminate 시작 (UltraServer 타입은 60분 전)
              └ 남아 있던 파드는 인스턴스와 함께 종료
```

* Capacity Block은 **11:30 UTC**(한국 시간 20:30)에 끝나고, EC2는 마지막 날 **11:00 UTC**부터, 즉 종료 **30분 전**(UltraServer 타입은 60분 전)부터 인스턴스를 terminate합니다.
* Karpenter는 그보다 **10분 먼저** 노드를 cordon하고 drain합니다. 따라서 학습 파드에게 주어지는 시간은 drain 시작부터 EC2 terminate까지 **약 10분**입니다.

| 구분 | 내용 |
|---|---|
| **자동 (Karpenter)** | 블록 종료 시각에 맞춘 cordon / drain. v1.6 이상에서 `ReservedCapacity`가 켜져 있고 `capacityReservationSelectorTerms`로 블록을 선택했다면 따로 설정할 것이 없습니다. |
| **직접 (학습 코드 / 잡 설정)** | 체크포인트 저장, 종료 신호 처리, 재개. drain은 파드를 내보낼 뿐이고 학습 상태를 저장해 주지는 않습니다. |

파드가 eviction될 때는 다음 순서로 진행됩니다.
1. 컨테이너의 PID 1에 **SIGTERM**이 갑니다.
2. `terminationGracePeriodSeconds` 동안 기다립니다(기본 **30초**).
3. 그래도 끝나지 않으면 **SIGKILL**로 강제 종료합니다.

---

## 2. 학습 코드: 주기적 체크포인트 + SIGTERM 처리 ##

### 2.1 주기적 체크포인트가 기본 ###
SIGTERM 처리는 실패할 수 있습니다. 신호가 전달되지 않을 수도 있고, 저장이 10분 안에 끝나지 않을 수도 있습니다. 그래서 **N step 또는 N분마다 저장하는 주기적 체크포인트가 기본**이고, SIGTERM 처리는 마지막 구간의 손실을 줄이는 보조 수단입니다.

### 2.2 분산 학습에서의 SIGTERM 처리 ###
분산 학습에서는 rank마다 신호를 받는 시점이 조금씩 다를 수 있습니다. 한 rank만 먼저 저장하고 빠지면 나머지 rank는 collective 연산에서 멈춥니다. 그래서 **종료 플래그를 모든 rank에 맞춘 뒤 다 같이 저장하고 종료**해야 합니다.

```python
import signal, sys
import torch
import torch.distributed as dist

_stop_requested = False

def _on_sigterm(signum, frame):
    global _stop_requested
    _stop_requested = True              # 핸들러에서는 플래그만 세움

signal.signal(signal.SIGTERM, _on_sigterm)

def should_stop() -> bool:
    flag = torch.tensor([1.0 if _stop_requested else 0.0], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)   # 한 rank라도 받았으면 모두 종료
    return flag.item() > 0

for step, batch in enumerate(loader, start=start_step):
    train_step(batch)

    if step % ckpt_every == 0:
        save_checkpoint(step)           # 주기적 체크포인트 (모든 rank 호출, 예: DCP)

    if step % stop_check_every == 0 and should_stop():
        save_checkpoint(step)
        dist.destroy_process_group()
        sys.exit(143)                   # 0으로 끝내면 Job이 "완료"로 처리됨
```

* `should_stop()`은 `all_reduce`를 호출하므로, 매 step이 아니라 `stop_check_every` step마다 확인해서 오버헤드를 줄입니다.
* **종료 코드는 0이 아닌 값**으로 끝냅니다. 0으로 끝내면 Kubernetes Job은 학습이 끝난 것으로 보고 다시 실행하지 않습니다.
* 시작할 때는 최신 체크포인트를 찾아 `start_step`부터 이어서 학습합니다.

### 2.3 신호가 PID 1까지 가는지 ###
SIGTERM은 컨테이너의 **PID 1**에만 갑니다. `command: ["sh", "-c", "python train.py"]`처럼 셸로 감싸면 셸만 신호를 받고 Python은 받지 못할 수 있습니다.
* `exec python train.py`로 실행하거나, `tini`를 PID 1로 쓰거나, `torchrun`을 PID 1로 직접 실행합니다. `torchrun`은 받은 신호를 워커 프로세스에 전달합니다.

### 2.4 저장 위치와 시간 ###
* 로컬 NVMe(`instanceStorePolicy: RAID0`)나 `emptyDir`는 인스턴스와 함께 사라집니다. **FSx for Lustre, S3 등 노드 밖 스토리지**에 저장합니다.
* 저장이 10분 안에 끝나는지 미리 측정합니다. 오래 걸리면 PyTorch DCP(Distributed Checkpoint)로 rank별 병렬 저장을 하거나 비동기 저장을 고려합니다.

---

## 3. 잡 설정: grace period, 재시작, fallback ##

단일 파드 Job 예시입니다. PyTorchJob, TrainJob, JobSet 같은 분산 학습 리소스에도 같은 원칙이 적용됩니다.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: train
spec:
  backoffLimit: 3
  podFailurePolicy:
    rules:
      - action: Ignore                  # eviction(DisruptionTarget)은 실패 횟수에 넣지 않고 다시 실행
        onPodConditions:
          - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never              # podFailurePolicy를 쓰려면 Never
      terminationGracePeriodSeconds: 480   # 저장 시간보다 길게, 10분보다 짧게
      affinity:
        nodeAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 100
              preference:
                matchExpressions:
                  - key: karpenter.sh/capacity-type
                    operator: In
                    values: ["reserved"]   # 예약 용량을 선호하되, 없으면 다른 용량으로
      containers:
        - name: trainer
          image: <training-image>
          command: ["torchrun", "--nproc-per-node=8", "train.py"]   # torchrun이 PID 1
          resources:
            limits:
              nvidia.com/gpu: 8
          volumeMounts:
            - name: ckpt
              mountPath: /ckpt
      volumes:
        - name: ckpt
          persistentVolumeClaim:
            claimName: fsx-ckpt         # 노드 밖 스토리지
```

* **`podFailurePolicy` + `DisruptionTarget`:** eviction으로 종료된 파드는 `DisruptionTarget` 조건을 가집니다. 이 경우를 `Ignore`로 처리하면 `backoffLimit`을 소모하지 않고 새 파드를 만듭니다.
* **preferred affinity:** `nodeSelector`나 `capacity-reservation-id`로 특정 블록에 고정하면, 블록이 끝난 뒤 새 파드가 갈 곳이 없어 Pending에 머뭅니다. 선호(preferred)로 두면 1편의 fallback NodePool이나 다음 블록으로 갈 수 있습니다.
* **잡 일정:** 블록이 끝날 무렵 잡이 중간에 잘리지 않게, 종료 직전에는 새 잡을 시작하지 않는 것이 가장 안전합니다(예: Kueue로 admission 제어).

---

## 4. PDB가 오히려 학습을 망치는 경우 ##

PodDisruptionBudget(PDB)은 "이 파드들 중 최소 몇 개는 항상 살아 있어야 한다"는 Kubernetes 기본 리소스(`policy/v1`)입니다. 학습 파드를 보호하려고 `minAvailable: 100%` 같은 PDB를 거는 경우가 있는데, Capacity Block에서는 역효과가 납니다.

* Karpenter의 drain은 **Eviction API**를 쓰므로 PDB를 지킵니다. PDB가 거부하면 **SIGTERM 자체가 가지 않습니다.**
* 하지만 EC2는 PDB를 모르고 정해진 시각에 인스턴스를 terminate합니다. PDB는 **voluntary disruption**만 막고, 인스턴스 종료 같은 **involuntary disruption**은 막지 못합니다.
* 결국 저장할 수 있었던 10분만 날리고, 파드는 정상 종료를 보장받지 못한 채 인스턴스와 함께 종료됩니다.

```bash
kubectl get pdb -n <학습-네임스페이스>
# ALLOWED DISRUPTIONS가 0이면 그 PDB에 걸린 파드는 하나도 내보낼 수 없음
kubectl get pdb <pdb-name> -n <ns> -o jsonpath='{.spec.selector}'
```

| 상황 | 방법 |
|---|---|
| 직접 만든 PDB | 학습 잡에는 필요 없으니 삭제 |
| Helm chart / operator가 만든 PDB | values에서 PDB 생성 끄기 |
| PDB가 꼭 필요함 | `maxUnavailable: 1` 이상으로 eviction 허용 |

* **`karpenter.sh/do-not-disrupt: "true"`:** consolidation을 막으려고 학습 파드에 자주 붙이는 어노테이션입니다. 블록 종료 drain에도 적용되는지는 [검증 시나리오](eks-capacity-block-test-scenario.md)의 확인 항목에 넣었습니다.
* **안전장치:** NodePool의 `spec.template.spec.terminationGracePeriod`를 설정하면, 그 시간이 지난 뒤에는 PDB나 `do-not-disrupt`가 있어도 Karpenter가 파드를 강제로 지웁니다. EC2 terminate 전에 끝나도록 10분 안쪽으로 잡습니다.

---

## 5. 체크리스트 ##

- [ ] 주기적 체크포인트 (N step / N분)
- [ ] SIGTERM 처리: 종료 플래그를 모든 rank에 맞추고, 0이 아닌 종료 코드로 끝내기
- [ ] SIGTERM이 PID 1까지 전달되는지 (`exec`, `tini`, `torchrun`)
- [ ] 노드 밖 스토리지에 저장 (FSx for Lustre, S3)
- [ ] 저장 시간 측정 (10분 이내)
- [ ] `terminationGracePeriodSeconds` (저장 시간 < 값 < 10분)
- [ ] 재시작 설정 (`podFailurePolicy`, restart policy, Kueue requeue)과 최신 체크포인트에서 재개
- [ ] 특정 블록에 고정하지 않기 (preferred affinity + fallback 용량)
- [ ] drain을 막는 PDB가 없는지
- [ ] `kubectl drain`으로 리허설: 신호 전달 → 저장 → 재개

---

## 6. 플랫폼별 Capacity Block 만료 동작 비교 ##

같은 Capacity Block이라도 어떤 플랫폼에서 쓰느냐에 따라 만료 시점의 동작이 다릅니다.

### 6.1 Amazon EKS Managed Node Group ###
* 2024년 7월부터 MNG가 Capacity Block을 기본 지원합니다. Launch Template에 블록을 지정하고, 노드 그룹은 블록과 같은 AZ의 서브넷을 써야 합니다.
* EKS 문서 기준으로 블록 종료 **40분 전**에 노드 그룹이 자동으로 drain되도록 구성됩니다.
* 블록이 active가 되기 전에 노드 그룹을 만든다면 desired capacity를 0으로 둡니다.

### 6.2 AWS ParallelCluster (Slurm) ###
* 큐에 `CapacityType: CAPACITY_BLOCK`과 `CapacityReservationId`를 지정합니다. 블록 인스턴스는 모두 **static node**로 관리되므로 `MinCount`와 `MaxCount`가 같아야 합니다.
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
* 블록 시작 전에는 `clustermgtd`가 노드를 `pcluster-{capacity_block_reservation_id}`라는 Slurm maintenance reservation에 넣어 둡니다. 잡은 제출할 수 있지만 pending으로 기다리고, 블록이 active가 되면 reservation이 지워지면서 인스턴스가 뜹니다.
* **블록 종료 시각이 되면** 노드는 다시 reservation/maintenance 상태로 돌아가고 인스턴스는 terminate됩니다. 문서는 *"It's up to users to resubmit/requeue the jobs to a new queue/compute resource when the CB is no longer active"* 라고 설명합니다. 다른 큐로 잡을 옮기는 일은 자동으로 이뤄지지 않습니다.
* 문서에는 Karpenter처럼 terminate 전에 노드를 미리 drain한다는 설명이 없습니다. 종료 시각까지 돌던 잡은 인스턴스와 함께 실패한다고 보고 대비해야 합니다.

**알려진 이슈** (aws-parallelcluster GitHub)

| 이슈 | 영향 버전 | 내용 | 회피 방법 |
|---|---|---|---|
| [#6870](https://github.com/aws/aws-parallelcluster/issues/6870) | 3.8.0 ~ 3.13.1 | compute resource가 **만료된** Capacity Reservation을 참조하고 `InstanceType`이 없으면 `pcluster update-cluster` / `update-compute-fleet`가 `The capacity reservation ID 'cr-xxxxx' was not found` 오류로 실패할 수 있음 | compute resource에 `InstanceType`을 명시하고, 만료된 예약은 설정에서 정리 |
| [#7465](https://github.com/aws/aws-parallelcluster/issues/7465) | 3.8.0 ~ 3.15.1 | 사용자가 static node에 직접 maintenance reservation(`Flags=maint`)을 만들면, ParallelCluster는 `pcluster-` 접두사가 붙은 것만 Capacity Block용으로 인식합니다. 그래서 그 노드를 교체할 때 새 인스턴스를 bootstrap 도중에 terminate하고 다시 띄우는 일을 무한 반복함 | static node에 직접 maintenance reservation을 만들지 않기. 이미 반복 중이면 `scontrol delete reservationname=<name>` |

**Slurm에서의 대비**
* 잡의 `--time` 제한을 블록 종료 시각보다 충분히 앞서 끝나도록 잡습니다.
* 블록이 끝나기 전에 해당 파티션으로 새 잡이 들어가지 않게 막습니다: `scontrol update partitionname=<queue> state=INACTIVE`
* `--signal` 옵션으로 time limit 전에 신호를 보내 체크포인트를 저장하게 할 수 있습니다. 다만 블록 종료에 의한 terminate는 time limit과 별개이므로, 기본은 역시 주기적 체크포인트입니다.

### 6.3 AWS PCS (참고) ###
관리형 Slurm인 AWS PCS에서는 블록이 만료돼도 compute node group과 큐 연결은 그대로 남고 인스턴스만 terminate됩니다. 실행 중이던 잡은 Slurm 설정에 따라 requeue되거나 실패할 수 있습니다. 대기 중인 잡은 다른 node group을 붙이거나 launch template을 새 블록으로 바꿀 때까지 pending으로 남습니다.

### 6.4 비교 ###

| | Karpenter (EKS) | Managed Node Group (EKS) | ParallelCluster (Slurm) |
|---|---|---|---|
| 노드 관리 | NodeClaim (dynamic 또는 Static NodePool) | Auto Scaling Group | static node (`MinCount = MaxCount`) |
| 블록 시작 전 | 노드가 뜨지 않음 | desired capacity 0으로 대기 | `pcluster-{id}` maintenance reservation, 잡 pending |
| 종료 전 drain | EC2 terminate 10분 전 (종료 40분 전) | 종료 40분 전 | 문서에 사전 drain 설명 없음 |
| 종료 후 잡 처리 | Pending 파드가 다른 NodePool로 스케줄링 가능 | 다른 노드 그룹이 있으면 스케줄링 가능 | 새 큐 / compute resource로 resubmit / requeue는 사용자 몫 |
| 예약 넘는 수요 | 같은 NodePool 또는 낮은 weight NodePool로 fallback | 별도 노드 그룹 필요 | 별도 큐 / compute resource 필요 |

---

## 7. 정리 ##

Capacity Block의 만료는 피할 수 없는 **forceful disruption**입니다. Karpenter는 블록 종료에 맞춰 노드를 자동으로 비워 주지만, 학습을 잃지 않게 하는 것은 결국 학습 코드와 잡 설정의 몫입니다.

1. **주기적 체크포인트**를 기본으로, SIGTERM 처리로 마지막 구간을 보완합니다.
2. drain부터 EC2 terminate까지 **약 10분** 안에 저장이 끝나게 `terminationGracePeriodSeconds`와 저장 방식을 맞춥니다.
3. **PDB로 drain을 막지 않습니다.**
4. 특정 블록에 고정하지 않고, 다음 블록이나 fallback 용량에서 **자동으로 재개**되게 합니다.

---

## 참고 자료 ##
* [Karpenter - Utilizing On-Demand Capacity Reservations and Capacity Blocks](https://karpenter.sh/docs/tasks/odcrs/)
* [Karpenter - Disruption](https://karpenter.sh/docs/concepts/disruption/)
* [Amazon EKS - Manage compute for AI/ML workloads with EKS Auto Mode and Karpenter](https://docs.aws.amazon.com/eks/latest/userguide/ml-node-pools.html)
* [Amazon EKS - Capacity Blocks for ML with managed node groups](https://docs.aws.amazon.com/eks/latest/userguide/capacity-blocks.html)
* [Amazon EC2 - Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)
* [AWS ParallelCluster - Launch instances with Capacity Blocks](https://docs.aws.amazon.com/parallelcluster/latest/ug/launch-instances-capacity-blocks.html)
* [AWS ParallelCluster - processes (clustermgtd)](https://docs.aws.amazon.com/parallelcluster/latest/ug/processes-v3.html)
* [AWS PCS - Using Capacity Blocks for ML](https://docs.aws.amazon.com/pcs/latest/userguide/capacity-blocks.html)
* [Kubernetes - Disruptions](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/)
* [Kubernetes - Handling retriable and non-retriable pod failures with Pod failure policy](https://kubernetes.io/docs/tasks/job/pod-failure-policy/)
* [PyTorch - Distributed Checkpoint (DCP)](https://pytorch.org/docs/stable/distributed.checkpoint.html)
