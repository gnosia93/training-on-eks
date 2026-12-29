# Karpenter로 ODCR / Capacity Block 프로비저닝하기 #

EKS에서 ODCR(On-Demand Capacity Reservation)이나 Capacity Blocks for ML로 확보한 GPU 용량을 쓸 때, Managed Node Group(MNG) 대신 Karpenter를 쓰는 이유와 예약 노드가 자동으로 내려가지 않게 설정하는 방법을 정리합니다.

> [!NOTE]
> 이 문서는 **Karpenter v1.16.0** (2026-12-24 릴리스, 작성 시점 최신) 기준입니다. 기능별 도입 버전과 feature gate는 아래와 같습니다.
>
> | 기능 | Feature Gate | 도입 버전 | 현재 단계 / 기본값 |
> |---|---|---|---|
> | ODCR 지원 (`capacity-type: reserved`) | `ReservedCapacity` | v1.3 | v1.3~v1.5 Alpha(false), v1.6부터 Beta(**true**) |
> | Capacity Blocks for ML | `ReservedCapacity` | v1.6 | Beta(true) |
> | Static NodePool (`spec.replicas`) | `StaticCapacity` | v1.8 | Alpha(**false**) |
> | Static NodePool 한도 도달 시 기존 노드 terminate 후 교체 (terminate-first) | `TerminateFirstDrift`, `TerminateFirstRepair` | v1.15 | Alpha(false) |
> | 실행 중인 온디맨드 노드를 ODCR로 migration | `ReservedCapacityMigration` (AWS gate) | v1.16 | Alpha(false) |

### Feature Gate와 성숙도 단계 ###
**Feature gate**는 새 기능을 켜고 끄는 스위치입니다. 아직 충분히 검증되지 않은 기능은 코드에 들어 있어도 기본으로 꺼져 있고, 사용자가 직접 켜야 동작합니다. self-managed Karpenter에서는 Helm 값으로 켜며, 컨트롤러의 `FEATURE_GATES` 환경변수에 반영됩니다(AWS 전용 gate는 `AWS_FEATURE_GATES`).

```bash
--set "settings.featureGates.staticCapacity=true"
```

| 단계 | 기본값 | 의미 | 운영 환경 사용 |
|---|---|---|---|
| **Alpha** | 꺼짐 | 실험 기능. 다음 버전에서 동작이나 설정 방식이 바뀌거나 아예 빠질 수 있음 | 스테이징에서 먼저 검증한 뒤 신중하게 |
| **Beta** | 보통 켜짐 | 충분히 검증됨. 세부 동작은 바뀔 수 있음 | 대체로 괜찮음 |
| **Stable (GA)** | 항상 켜짐 | 정식 기능. gate 자체가 없어짐 (예: Drift는 v1에서 Stable) | 사용 |

* 위 표 기준으로, v1.6 이상에서는 `ReservedCapacity`가 기본으로 켜져 있어 ODCR / Capacity Block을 바로 쓸 수 있습니다. 나머지 Alpha 기능은 직접 켜야 합니다.
* Alpha 기능을 쓰고 있다면 Karpenter를 업그레이드하기 전에 릴리스 노트에서 변경 사항을 확인하세요.
* EKS Auto Mode는 AWS가 Karpenter를 관리하므로 사용자가 gate를 직접 조정하지 않습니다. Static NodePool처럼 gate 없이 바로 쓸 수 있는 기능도 있습니다.

## 1. MNG 대신 Karpenter를 쓰는 이유 ##

### 1.1 특정 예약 지정과 우선순위 제어 ###
* **Karpenter:** `EC2NodeClass`의 `capacityReservationSelectorTerms`로 사용할 예약을 ID나 태그로 지정합니다. NodePool의 `karpenter.sh/capacity-type`에 `reserved`와 `on-demand`를 함께 넣으면 Karpenter가 예약 용량을 먼저 쓰고, 예약이 다 차면 일반 온디맨드로 넘어갑니다(Fallback).
* **MNG:** 내부적으로 Auto Scaling Group(ASG)과 Launch Template을 씁니다. 특정 예약을 지정하려면 Launch Template의 `CapacityReservationSpecification`을 직접 구성해야 하고, 예약 용량과 일반 용량을 섞어 쓰려면 노드 그룹을 따로 만들어야 합니다.

### 1.2 예약 소진 시 Fallback ###
* **Karpenter:** 예약 수량을 모두 쓰면 같은 NodePool 안에서(또는 weight가 낮은 다른 NodePool로) 온디맨드나 Spot 인스턴스를 바로 띄웁니다. 그래서 Pending 파드가 오래 기다리지 않습니다.
* **MNG:** 노드 그룹 단위로 인스턴스 타입과 서브넷(AZ)이 고정됩니다. 예약 용량이 다 차면 다른 AZ나 다른 인스턴스 타입으로 넘어가기 어렵습니다.
* **반대 방향 (온디맨드 → 예약 migration):** v1.16부터 AWS feature gate `ReservedCapacityMigration`(Alpha)을 켜면, 온디맨드 노드가 돌고 있는 상태에서 새 ODCR을 만들었을 때 Karpenter가 그 노드를 **교체 없이** 예약으로 옮깁니다. 파드와 노드는 재시작되지 않습니다.
  * `ReservedCapacity` gate도 켜져 있어야 동작합니다.
  * **Karpenter 컨트롤러(파드)의 IAM 역할**에 `ec2:ModifyInstanceCapacityReservationAttributes` 권한이 필요합니다. 이 API는 Karpenter 파드가 직접 호출합니다. 그래서 EC2NodeClass `spec.role`에 적는 **노드 역할**(`KarpenterNodeRole-*`)이 아니라, IRSA나 EKS Pod Identity로 Karpenter ServiceAccount에 연결된 **컨트롤러 역할**(`KarpenterControllerRole-*`)에 추가해야 합니다.
    ```bash
    # IRSA: ServiceAccount에 연결된 역할 ARN 확인 (네임스페이스는 설치 위치에 맞춤)
    kubectl -n kube-system get sa karpenter \
      -o jsonpath='{.metadata.annotations.eks\.amazonaws\.com/role-arn}'

    # EKS Pod Identity
    aws eks list-pod-identity-associations --cluster-name <클러스터명> \
      --namespace kube-system --service-account karpenter
    ```
    ```json
    {
      "Effect": "Allow",
      "Action": "ec2:ModifyInstanceCapacityReservationAttributes",
      "Resource": "*"
    }
    ```
    `Resource`는 예시입니다. 운영 환경에서는 태그 조건 등으로 범위를 좁히는 것을 권장합니다.
  * 옮겨진 노드에는 `karpenter.sh/capacity-type: reserved` 라벨이 붙고, 되돌릴 수 없습니다.
  * 대상은 일반(default) ODCR뿐이고, Capacity Block은 migration 대상이 아닙니다.

### 1.3 비용을 고려한 Consolidation ###
* ODCR은 인스턴스를 띄우지 않아도 예약 기간 동안 요금이 나갑니다. 그래서 예약을 넘어서 띄운 온디맨드 노드를 줄이는 것이 비용 절감의 핵심입니다.
* Karpenter는 예약 용량을 온디맨드보다 싼 용량으로 취급합니다. 그래서 Consolidation 때 온디맨드 노드를 먼저 정리하고, 파드를 이미 비용을 낸 예약 노드로 옮기는 쪽을 택합니다.

### 1.4 Capacity Blocks for ML ###
* Capacity Block은 open 매칭이 안 되는 **targeted 예약**이라서 예약 ID를 반드시 지정해야 합니다.
* Karpenter에서는 `capacityReservationSelectorTerms`에 여러 Capacity Block을 태그나 ID로 묶어서 NodePool 하나로 관리할 수 있습니다.
* Capacity Block은 종료 시각이 정해져 있고, 끝나도 온디맨드로 전환되지 않습니다. EC2는 종료 **30분 전**(UltraServer는 60분 전)부터 인스턴스를 종료(terminate)합니다. Karpenter는 그보다 **10분 먼저** 노드 drain을 시작하므로, 실제로는 종료 약 40분 전(UltraServer는 70분 전)부터 파드가 빠집니다.

#### 자동인 것 / 직접 해야 하는 것 ####
| 구분 | 내용 |
|---|---|
| **자동 (Karpenter)** | Capacity Block으로 뜬 노드는 Karpenter가 블록 종료 시각을 알고 있어서, EC2가 종료(terminate)를 시작하기 10분 전에 노드를 자동으로 cordon / drain합니다. v1.6 이상에서 `ReservedCapacity`가 켜져 있고 `capacityReservationSelectorTerms`로 블록을 선택한 경우에 해당하며, 따로 설정할 것은 없습니다. |
| **직접 (학습 코드 / 잡 설정)** | 체크포인트 저장. drain은 파드를 내보낼 뿐이고 학습 상태를 저장해 주지는 않습니다. |

파드가 빠질 때는 다음 순서로 진행됩니다.
1. 컨테이너에 **SIGTERM**이 갑니다.
2. `terminationGracePeriodSeconds` 동안 기다립니다(기본 **30초**).
3. 그래도 끝나지 않으면 **SIGKILL**로 강제 종료합니다.

SIGTERM을 받아도 학습 코드가 아무것도 하지 않으면 그대로 죽고, 마지막 체크포인트 이후 진행분을 잃습니다. 또 기본값 30초는 큰 모델의 체크포인트를 저장하기에 너무 짧습니다. drain이 시작되고 EC2가 종료(terminate)를 시작하기까지 약 **10분**밖에 없으므로, 저장은 이 시간 안에 끝나야 합니다.

#### 대응 방법 ####
1. **주기적 체크포인트 (필수):** N step 또는 N분마다 저장합니다. 시그널 처리가 실패해도 잃는 양이 줄어듭니다.
2. **SIGTERM 핸들러 (보조):** 시그널을 받으면 현재 step을 마치고 체크포인트를 저장한 뒤 종료합니다. 분산 학습에서는 모든 rank가 함께 저장해야 해서 구현이 까다로우므로, 1번을 우선하고 이것은 보조로 둡니다.
   ```python
   import signal

   stop_requested = False
   def handle_sigterm(signum, frame):
       global stop_requested
       stop_requested = True

   signal.signal(signal.SIGTERM, handle_sigterm)

   for step, batch in enumerate(loader):
       train_step(batch)
       if step % ckpt_interval == 0 or stop_requested:
           save_checkpoint(step)        # 분산 학습이면 모든 rank가 호출
       if stop_requested:
           break
   ```
   > 이 예시는 간단히 하려고 rank마다 자기 플래그만 봅니다. 실제 분산 학습에서는 신호를 늦게 받은 rank가 있을 수 있으므로, `stop_requested`를 `all_reduce` 같은 방법으로 모든 rank에 맞춘 뒤 다 같이 저장하고 종료하세요.
3. **`terminationGracePeriodSeconds` 늘리기:** 저장 시간보다 길게, 그러면서 10분보다는 짧게 설정합니다.
   ```yaml
   spec:
     terminationGracePeriodSeconds: 480   # 8분 (drain 시작 ~ EC2 terminate 시작 사이 10분 이내)
   ```
4. **블록 종료 시각에 맞춘 잡 일정 관리:** 블록이 끝날 무렵 잡이 중간에 잘리지 않게 스케줄링 단계에서 조절하는 것이 가장 안전합니다(예: Kueue로 잡 시작 시각 제한, 종료 직전에는 새 잡을 제출하지 않기).

#### 체크리스트 ####
- [ ] **주기적 체크포인트:** N step / N분마다 저장합니다. SIGTERM 핸들러는 보조입니다.
- [ ] **SIGTERM이 PID 1까지 전달되는지:** SIGTERM은 컨테이너의 PID 1에만 갑니다. `sh -c "python train.py"`처럼 셸로 감싸면 Python이 신호를 받지 못할 수 있습니다. `exec`로 실행하거나, `tini`를 쓰거나, `torchrun`을 PID 1로 직접 실행하세요(`torchrun`은 받은 신호를 워커에 전달합니다).
- [ ] **노드 밖 스토리지에 저장:** 로컬 NVMe(`instanceStorePolicy: RAID0`)와 `emptyDir`는 노드가 종료(terminate)될 때 같이 사라집니다. FSx for Lustre, S3, EFS 등에 저장하세요.
- [ ] **저장 시간 측정:** 저장이 10분 안에 끝나는지 미리 재 봅니다. 오래 걸리면 PyTorch DCP(Distributed Checkpoint)로 병렬 저장하거나 비동기 저장을 고려합니다.
- [ ] **`terminationGracePeriodSeconds`:** 저장 시간보다 길게, 10분보다는 짧게 설정합니다.
- [ ] **자동 재개:** 학습 코드는 시작할 때 최신 체크포인트를 불러와야 합니다. 잡 쪽에도 재시작 설정이 있어야 합니다(TrainJob / PyTorchJob restart policy, Kueue requeue). 블록이 끝난 뒤 이어서 돌릴 다음 블록이나 대체 용량(온디맨드 NodePool)도 준비해 둡니다.
- [ ] **PDB가 drain을 막지 않는지:** 아래 "PDB와 drain" 참고.
- [ ] **미리 테스트:** `kubectl drain <node>`로 실제와 같은 상황을 만들어, 신호 전달 → 저장 → 재개까지 처음부터 끝까지 확인합니다.

#### PDB와 drain ####
PodDisruptionBudget(PDB)은 "이 파드들 중 최소 몇 개는 항상 살아 있어야 한다"는 규칙입니다. Karpenter의 drain은 파드를 바로 지우지 않고 **Eviction API**로 내보내도 되는지 묻는데, PDB가 이를 거부하면 파드는 노드에 남습니다.

```
종료 40분 전  Karpenter가 노드 cordon + drain 시작 (파드마다 Eviction 호출)
              ├ PDB가 허용 → SIGTERM → 체크포인트 저장 → 정상 종료 ✅
              └ PDB가 거부 → SIGTERM 자체가 오지 않음, 학습은 계속 돌고 eviction만 재시도 ⛔
종료 30분 전  EC2가 인스턴스 종료(terminate) 시작 (EC2는 PDB를 모름)
              └ 남아 있던 파드는 인스턴스와 함께 종료 ❌
```

* PDB는 **자발적 중단(voluntary disruption)**(drain, eviction)만 막고, 인스턴스 종료 같은 **비자발적 중단(involuntary disruption)**은 막지 못합니다.
* 종료 시점에 kubelet의 graceful node shutdown이 설정돼 있으면 SIGTERM이 갈 수도 있습니다. 하지만 기본 설정에 의존할 수 없고 시간도 짧습니다. 따라서 **정상 종료(SIGTERM과 저장 시간)를 보장받지 못하고 강제로 종료될 수 있다**고 보고 대비해야 합니다.
* 결국 PDB로 drain을 막으면 미리 저장할 수 있는 10분만 날리고, 종료 자체는 피하지 못합니다.

**확인 방법:**
```bash
kubectl get pdb -n <학습-네임스페이스>
# ALLOWED DISRUPTIONS가 0이면 그 PDB에 걸린 파드는 하나도 내보낼 수 없음

kubectl get pdb <pdb-name> -n <ns> -o jsonpath='{.spec.selector}'
kubectl get pods -n <ns> -l <위에서 나온 라벨>   # 학습 파드가 나오면 해당
```

**해결 방법:**
| 상황 | 방법 |
|---|---|
| 누군가 직접 만든 PDB | 학습 잡에는 필요 없으니 삭제 |
| Helm chart / operator가 만든 PDB | values에서 PDB 생성 끄기 (옵션 이름은 chart마다 다름) |
| 다른 파드와 selector가 겹침 | 학습 파드와 겹치지 않는 라벨로 selector 변경 |
| PDB가 꼭 필요함 | `minAvailable: 100%` 대신 `maxUnavailable: 1` 이상으로 eviction 허용 |

* **`karpenter.sh/do-not-disrupt: "true"` 어노테이션:** 학습 파드가 consolidation으로 쫓겨나지 않게 하려고 자주 붙입니다. 이 어노테이션이 Capacity Block 종료 시 drain에도 적용되는지는 [Disruption 문서](https://karpenter.sh/docs/concepts/disruption/)와 테스트로 확인하세요.
* **안전장치:** NodePool의 `spec.template.spec.terminationGracePeriod`를 설정하면, 그 시간이 지난 뒤에는 PDB나 `do-not-disrupt`가 있어도 Karpenter가 파드를 강제로 지웁니다. EC2 terminate 전에 끝나도록 10분 안쪽으로 잡으세요.

> [!NOTE]
> PDB는 Karpenter NodePool 설정이 아니라 Kubernetes 기본 리소스(`policy/v1`)입니다. 파드가 있는 네임스페이스에 독립된 리소스로 만들고, Karpenter, `kubectl drain`, Cluster Autoscaler, MNG 업그레이드 등 Eviction을 쓰는 모든 주체가 지킵니다. NodePool의 `disruption.budgets`와는 다른 것입니다(2.2절 참고).

### 1.5 비교 ###

| 비교 항목 | Managed Node Group (MNG) | Karpenter |
|---|---|---|
| 기반 아키텍처 | EC2 Auto Scaling Group 기반 | EC2 Fleet API 직접 호출 (Groupless) |
| 예약 지정 | Launch Template에 직접 설정 | EC2NodeClass에서 ID / 태그로 선택 |
| 예약 소진 시 | 노드 그룹 조건에 묶여 스케일링 실패 가능 | 온디맨드 / Spot으로 자동 Fallback |
| 스케일 다운 | 노드 수만 줄임 (Cluster Autoscaler 필요) | 파드를 재배치해 예약 노드 활용 극대화 |
| Capacity Blocks | 예약마다 노드 그룹 분리, 수동 관리 | 태그 / ID 기반으로 NodePool 하나에서 관리 |

## 2. 예약 노드가 자동으로 내려가지 않게 하기 ##

Karpenter는 기본 설정에서 빈 노드나 사용률이 낮은 노드를 Consolidation으로 정리합니다. 그런데 ODCR은 노드를 내려도 요금이 그대로 나갑니다. 그래서 콜드 스타트를 막으려면 예약 노드를 계속 띄워두는 것이 유리합니다.

예약 전용 NodePool과 일반(on-demand / spot) NodePool을 나누고, 예약 전용 NodePool에서만 자동 축소를 막는 구성을 권장합니다.

### 2.1 EC2NodeClass - 예약 지정 ###
```yaml
apiVersion: karpenter.k8s.aws/v1
kind: EC2NodeClass
metadata:
  name: odcr-gpu
spec:
  # role, amiSelectorTerms, subnetSelectorTerms, securityGroupSelectorTerms 등은 생략
  capacityReservationSelectorTerms:
    - id: cr-0123456789abcdef0          # 예약 ID로 지정
    - tags:                             # 또는 태그로 지정
        karpenter.sh/discovery: my-cluster
```

### 2.2 방법 A - disruption budget으로 차단 ###
`Empty`와 `Underutilized` 사유의 축소만 막습니다. AMI 변경 같은 `Drifted` 교체는 계속 허용됩니다.

```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: odcr-reserved-pool
spec:
  weight: 100                           # 일반 NodePool보다 높은 우선순위
  disruption:
    consolidationPolicy: WhenEmptyOrUnderutilized
    budgets:
      - nodes: "0"
        reasons:
          - "Empty"
          - "Underutilized"
  template:
    spec:
      expireAfter: Never                # 기본값 720h(30일)이면 노드가 만료되어 교체됨
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: odcr-gpu
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]          # 예약 용량만 사용
```

#### `disruption.budgets` 란 ####
"이 NodePool에서 Karpenter가 **동시에 몇 개의 노드까지** 내릴 수 있는가"를 정하는 상한입니다. `nodes: "0"`은 동시에 0개, 즉 **하나도 내리지 말라**는 뜻입니다.

| 필드 | 의미 |
|---|---|
| `nodes` | 동시에 중단할 수 있는 노드의 최대 수. `"0"`, `"2"` 같은 개수나 `"20%"` 같은 비율. **문자열이라서 따옴표를 붙임** |
| `reasons` | 적용할 중단 이유: `Empty`(빈 노드), `Underutilized`(저사용 노드), `Drifted`(설정이나 AMI 변경). 생략하면 모든 이유에 적용 |
| `schedule` + `duration` | 적용 시간대(cron + 기간). 생략하면 항상 적용 |

```yaml
# 예: 평일 09~19시에는 중단 금지, 그 외 시간에는 20%까지 허용
budgets:
  - nodes: "0"
    schedule: "0 9 * * mon-fri"
    duration: 10h
  - nodes: "20%"
```

* `budgets`를 쓰지 않으면 기본값은 `nodes: "10%"`입니다.
* budget이 여러 개 걸리면 **가장 엄격한 것**이 적용됩니다.
* 위 방법 A에서는 `Drifted`가 `reasons`에 없으므로 기본 budget에 따라 교체됩니다. 그래서 AMI 업데이트는 계속 반영됩니다.
* **자발적 중단(graceful disruption: Consolidation, Drift)에만 적용됩니다.** Spot Interruption, Capacity Block 종료, `expireAfter`에 의한 Expiration 같은 강제 중단(forceful disruption)은 budget으로 막을 수 없습니다. `expireAfter: Never`를 따로 설정하는 이유가 이것입니다.

| | PDB | NodePool `disruption.budgets` |
|---|---|---|
| 종류 | Kubernetes 기본 리소스 | Karpenter NodePool 필드 |
| 대상 | 파드 (라벨로 선택) | 노드 (NodePool 단위) |
| 설정 위치 | 파드가 있는 네임스페이스 | NodePool 스펙 안 |
| 지키는 주체 | Eviction을 쓰는 모든 것 | Karpenter만 |
| 의미 | "노드를 비우는 중에도 이 파드는 쫓아내지 마" | "이 NodePool의 노드를 내리기 시작하지 마" |

Karpenter는 노드를 내릴 때 둘 다 확인합니다. 먼저 NodePool budget이 허용해야 drain을 시작하고, drain 중에는 PDB가 허용해야 파드를 내보냅니다.

### 2.3 방법 B - consolidateAfter: Never ###
이 NodePool에서는 Consolidation 자체가 일어나지 않습니다.

```yaml
spec:
  disruption:
    consolidationPolicy: WhenEmpty
    consolidateAfter: Never
  template:
    spec:
      expireAfter: Never
```

> [!IMPORTANT]
> * `consolidateAfter`와 budget은 **Consolidation만** 막습니다. NodePool의 `expireAfter` 기본값은 `720h`입니다. 따로 바꾸지 않으면 30일 뒤에 노드가 만료되어 교체됩니다. 예약 노드는 `expireAfter: Never`로 설정하세요.
> * Karpenter는 **Pending 파드가 생겨야** 노드를 띄웁니다. 위 설정은 "한 번 뜬 노드를 유지"하는 것이고, 파드가 없을 때 노드를 미리 띄워두지는 않습니다.

### 2.4 방법 C - Static NodePool (replicas) ###
방법 A, B는 "한 번 뜬 노드를 유지"할 뿐이고, 노드를 띄우려면 Pending 파드가 있어야 합니다. 반면 Static NodePool은 NodePool에 `spec.replicas: N`을 지정해서 **파드가 없어도 N개 노드를 항상 유지**합니다. 이미 요금을 내고 있는 예약 수량만큼 노드를 미리 띄워두면 학습 잡을 제출하자마자 바로 스케줄링할 수 있습니다.

* **도입:** v1.8 (Alpha, `StaticCapacity` feature gate, 기본값 `false`)
* **EKS Auto Mode:** feature gate 없이 기본 지원합니다.

#### Feature Gate 활성화 (self-managed Karpenter) ####
```bash
helm upgrade karpenter oci://public.ecr.aws/karpenter/karpenter \
  --namespace kube-system \
  --set "settings.featureGates.staticCapacity=true" \
  --reuse-values
```
`--namespace`는 Karpenter를 설치한 네임스페이스에 맞추세요. 적용되었는지는 deployment의 `FEATURE_GATES` 환경변수에 `StaticCapacity=true`가 있는지로 확인합니다.
```bash
kubectl -n kube-system get deploy karpenter \
  -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="FEATURE_GATES")].value}'
```

#### 예약 용량용 Static NodePool 예시 ####
p5.48xlarge 4대짜리 ODCR(또는 Capacity Block)이 `us-east-1a`에 있다고 가정합니다. 2.1의 `odcr-gpu` EC2NodeClass를 그대로 씁니다.

```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: odcr-static
spec:
  replicas: 4                           # 예약 수량(TotalInstanceCount)과 맞춤
  limits:
    nodes: 4                            # static NodePool은 limits에 nodes만 허용
  disruption:
    consolidateAfter: Never             # 필수 필드 (static NodePool은 consolidation 대상이 아님)
    budgets:
      - nodes: "1"                      # drift 교체 시 한 번에 1대씩
  template:
    spec:
      expireAfter: Never                # 만료로 인한 노드 교체 방지
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: odcr-gpu
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["p5.48xlarge"]       # 예약과 같은 인스턴스 타입
        - key: topology.kubernetes.io/zone
          operator: In
          values: ["us-east-1a"]        # 예약과 같은 AZ
      taints:
        - key: nvidia.com/gpu
          effect: NoSchedule
```

스케일 조정은 `kubectl scale`로 합니다.
```bash
kubectl scale nodepool odcr-static --replicas=2
kubectl get nodepool odcr-static -o jsonpath='{.status.nodes}'   # 현재 노드 수
```

#### replicas / 예약 수량 / GPU 수 ####
**예약 수량은 인스턴스 대수입니다.** ODCR은 "인스턴스 타입 + AZ + 플랫폼(OS) + 테넌시" 조합으로 **인스턴스 N대**를 띄울 용량을 미리 떼어 두는 것입니다. Capacity Block도 "인스턴스 타입 + AZ + 기간"으로 **인스턴스 N대**를 삽니다. GPU 단위로 예약하는 것이 아닙니다.

* 띄우는 인스턴스가 이 조건과 **모두 같아야** 예약 용량이 쓰입니다. 타입이나 AZ가 다르면 예약에 들어가지 못하고, 일반 온디맨드로 따로 과금되거나 아예 뜨지 않습니다. 예시의 `requirements`에서 인스턴스 타입과 AZ를 예약과 똑같이 고정한 이유가 이것입니다.
* 전체 수량과 남은 수량은 아래 명령으로 확인합니다. Karpenter는 `AvailableInstanceCount`가 남아 있으면 그 예약으로 인스턴스를 띄웁니다.
  ```bash
  aws ec2 describe-capacity-reservations \
    --query 'CapacityReservations[].{ID:CapacityReservationId,Type:InstanceType,AZ:AvailabilityZone,Total:TotalInstanceCount,Available:AvailableInstanceCount}' \
    --output table
  ```
  ```
  | ID                   | Type         | AZ         | Total | Available |
  | cr-0123456789abcdef0 | p5.48xlarge  | us-east-1a |   4   |     1     |   ← 3대 사용 중, 1대분 남음
  ```

**`replicas`도 노드(EC2 인스턴스) 수입니다.** GPU 수나 파드 수가 아닙니다. GPU 수는 인스턴스 타입에 따라 달라집니다.

```
GPU 수 = replicas × 인스턴스당 GPU 수
```

| 인스턴스 타입 | 인스턴스당 GPU | `replicas: 4`일 때 GPU 수 |
|---|---|---|
| g6.xlarge | L4 × 1 | 4 |
| g6.12xlarge | L4 × 4 | 16 |
| g6e.12xlarge | L40S × 4 | 16 |
| p4d.24xlarge | A100 × 8 | 32 |
| p5.48xlarge | H100 × 8 | 32 |

**예시 값의 의미** (`p5.48xlarge` 4대 예약 = H100 32장):
* `replicas: 4`: 예약 수량(`TotalInstanceCount`)과 맞춥니다.
  * 예약 수량보다 크게 잡으면 넘치는 노드는 띄울 곳이 없습니다(`requirements`가 `reserved`만 허용). 그래서 NodeClaim이 계속 실패합니다.
  * 작게 잡으면 남는 예약 용량은 비어 있는 채로 요금만 나갑니다.
* `limits.nodes: 4`: 이 NodePool의 노드 수 상한입니다. drift나 장애로 교체할 때 새 노드를 먼저 띄우므로, 원래는 `replicas`보다 크게 잡아서 여유를 둡니다. 하지만 예약을 모두 쓰고 있으면 추가 인스턴스가 들어갈 곳이 없어서, 늘려도 의미가 없습니다. 그래서 예약 수량과 같게 둡니다. 교체는 아래의 `TerminateFirstDrift` / `TerminateFirstRepair`로 처리합니다.
* **`limits`에 `nodes`만 쓸 수 있는 이유:** 일반 NodePool은 cpu, memory, `nvidia.com/gpu` 같은 리소스 총량으로 한도를 겁니다. Static NodePool은 "노드 N대 유지"라는 개수 기반 모델이라 한도도 노드 수로만 겁니다. GPU 총량은 `replicas` × 인스턴스당 GPU로 계산해서 맞춥니다.
* **인스턴스 타입은 하나만:** `requirements`에 여러 타입을 넣으면 노드마다 타입이 따로 선택됩니다. 그러면 같은 `replicas`여도 전체 GPU 수가 일정하지 않습니다. 예약 용량에 쓸 때는 예약과 같은 타입 하나만 지정하세요.

#### 제약 사항 ####
* `replicas`는 **한 번 설정하면 제거할 수 없습니다.** static과 dynamic 모드는 서로 바꿀 수 없고, 기존 dynamic NodePool에 `replicas`를 추가할 수도 없습니다. 새 NodePool을 만들어야 합니다.
* `limits`에는 `nodes`만 쓸 수 있습니다(cpu, memory, GPU 한도는 쓸 수 없음).
* `weight`를 설정할 수 없습니다. 그래서 3장의 weight 기반 Fallback 구성에서 static NodePool은 weight 경쟁에 참여하지 않습니다. 그냥 항상 떠 있는 노드 풀로 생각하면 됩니다.
* Consolidation 대상이 아닙니다. `kubectl scale`로 줄일 때는 노드 disruption budget을 무시하지만 **PodDisruptionBudget은 지킵니다.**
* AZ 분산을 자동으로 해주지 않습니다. 여러 AZ에 예약이 있으면 AZ마다 static NodePool을 하나씩 만듭니다.
* `requirements`는 NodeClaim을 만들 때마다 평가됩니다. 그래서 여러 인스턴스 타입을 허용하면 같은 NodePool 안에서도 노드마다 타입이 다를 수 있습니다.

#### 예약 용량에서 주의할 점: drift / 장애 노드 교체 ####
Karpenter는 drift나 장애(unhealthy) 노드를 교체할 때 **새 노드를 먼저 띄우고** 나서 기존 노드를 지웁니다. 교체하는 동안에는 기존 노드와 새 노드가 둘 다 `limits.nodes`에 포함됩니다.

* 일반 온디맨드라면 `limits.nodes`를 `replicas`보다 크게 잡아서 여유를 두면 됩니다.
* 그런데 **예약 수량을 모두 쓰고 있으면** 여유를 둬도 새 노드를 띄울 자리가 없어서 교체가 진행되지 않습니다. 위 예시처럼 4대 예약에 `replicas: 4`이면 AMI 업데이트로 drift가 생겨도 교체가 멈춰 있게 됩니다.
* v1.15부터 `TerminateFirstDrift` / `TerminateFirstRepair` gate(Alpha)를 켜면, 한도에 도달했을 때 **기존 노드를 먼저 terminate하고** 새 노드를 띄웁니다. 그래서 꽉 찬 예약에서도 교체할 수 있습니다. 교체 중에는 그 노드의 용량이 잠시 줄어들기 때문에, 학습 잡이 돌고 있지 않을 때 진행하는 것이 안전합니다.
* 만료(`expireAfter`)된 노드는 교체 노드를 미리 띄우지 않고 바로 종료한 뒤 `replicas`만큼 다시 채웁니다. 예약 노드는 `expireAfter: Never`로 두는 것을 권장합니다.
* Capacity Block은 종료 시각 전에 EC2가 terminate하므로 static NodePool이라도 노드가 사라집니다. 블록이 끝난 뒤 Karpenter가 `replicas`를 다시 채우려고 시도할 때 남은 예약이 없으면 노드를 띄우지 못합니다. 블록이 끝나면 `replicas`를 0으로 줄이거나 NodePool을 삭제하세요.

## 3. 운영 팁 - weight 기반 Fallback ##

예약 전용 NodePool 외에 on-demand / spot용 NodePool을 하나 더 만들고 `weight`를 낮게(예: `weight: 10`) 설정합니다.

1. 파드가 생기면 `weight: 100`인 예약 NodePool에 먼저 노드가 뜹니다.
2. 예약 용량이 다 차면 `weight: 10`인 일반 NodePool이 새 노드를 띄웁니다.
3. 부하가 줄면 일반 NodePool의 노드만 Consolidation으로 정리되고, 예약 노드는 그대로 남습니다.

## 레퍼런스 ##
* [Karpenter - Utilizing On-Demand Capacity Reservations and Capacity Blocks](https://karpenter.sh/docs/tasks/odcrs/)
* [Karpenter - Disruption](https://karpenter.sh/docs/concepts/disruption/)
* [Karpenter - NodePools (Static NodePool)](https://karpenter.sh/docs/concepts/nodepools/)
* [Karpenter - Settings (Feature Gates)](https://karpenter.sh/docs/reference/settings/)
* [Karpenter Blueprints - Static NodePool](https://aws-samples.github.io/karpenter-blueprints/blueprints/static-nodepool/)
* [Karpenter Releases](https://github.com/aws/karpenter-provider-aws/releases)
* [AWS - Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)
