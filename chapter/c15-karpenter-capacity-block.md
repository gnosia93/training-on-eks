# Karpenter로 ODCR / Capacity Block 프로비저닝하기 #

EKS에서 ODCR(On-Demand Capacity Reservation)이나 Capacity Blocks for ML로 확보한 GPU 용량을 쓸 때, Managed Node Group(MNG) 대신 Karpenter를 쓰는 이유와 예약 노드가 자동으로 내려가지 않게 설정하는 방법을 정리합니다.

> [!NOTE]
> * Karpenter의 Capacity Reservation 지원(`karpenter.sh/capacity-type: reserved`)은 **v1.3** 에서 `ReservedCapacity` feature gate(alpha)로 도입되었습니다. 사용하는 버전에서 feature gate 기본값을 꼭 확인하세요.
> * Capacity Blocks for ML 지원은 그 이후 버전에서 추가되었습니다. 사용 전에 [Karpenter 공식 문서](https://karpenter.sh/docs/tasks/odcrs/)에서 버전별 지원 범위를 확인하세요.

## 1. MNG 대신 Karpenter를 쓰는 이유 ##

### 1.1 특정 예약 지정과 우선순위 제어 ###
* **Karpenter:** `EC2NodeClass`의 `capacityReservationSelectorTerms`로 사용할 예약을 ID나 태그로 지정합니다. NodePool의 `karpenter.sh/capacity-type`에 `reserved`와 `on-demand`를 함께 넣으면 Karpenter가 예약 용량을 먼저 쓰고, 예약이 다 차면 일반 온디맨드로 넘어갑니다(Fallback).
* **MNG:** 내부적으로 Auto Scaling Group(ASG)과 Launch Template을 씁니다. 특정 예약을 지정하려면 Launch Template의 `CapacityReservationSpecification`을 직접 구성해야 하고, 예약 용량과 일반 용량을 섞어 쓰려면 노드 그룹을 따로 만들어야 합니다.

### 1.2 예약 소진 시 Fallback ###
* **Karpenter:** 예약 슬롯이 모두 차면 같은 NodePool 안에서(또는 weight가 낮은 다른 NodePool로) 온디맨드나 Spot 인스턴스를 바로 띄웁니다. 그래서 Pending 파드가 오래 기다리지 않습니다.
* **MNG:** 노드 그룹 단위로 인스턴스 타입과 서브넷(AZ)이 고정됩니다. 예약 용량이 다 차면 다른 AZ나 다른 인스턴스 타입으로 넘어가기 어렵습니다.

### 1.3 비용을 고려한 Consolidation ###
* ODCR은 인스턴스를 띄우지 않아도 예약 기간 동안 요금이 나갑니다. 그래서 예약을 넘어서 띄운 온디맨드 노드를 줄이는 것이 비용 절감의 핵심입니다.
* Karpenter는 예약 용량을 온디맨드보다 싼 용량으로 취급합니다. 그래서 Consolidation 때 온디맨드 노드를 먼저 정리하고, 파드를 이미 비용을 낸 예약 노드로 옮기는 쪽을 택합니다.

### 1.4 Capacity Blocks for ML ###
* Capacity Block은 open 매칭이 안 되는 **targeted 예약**이라서 예약 ID를 반드시 지정해야 합니다.
* Karpenter에서는 `capacityReservationSelectorTerms`에 여러 Capacity Block을 태그나 ID로 묶어서 NodePool 하나로 관리할 수 있습니다.
* Capacity Block은 종료 시각이 되면 인스턴스가 회수됩니다. Karpenter는 종료 전에 노드를 drain하므로, 학습 잡은 그 전에 체크포인트를 저장하도록 구성해야 합니다.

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
최신 Karpenter에는 NodePool에 `spec.replicas`를 지정하는 Static NodePool 기능이 있습니다(feature gate 필요). 이 기능을 쓰면 파드가 있든 없든 지정한 수만큼 노드를 유지합니다. 확보한 예약 슬롯 수만큼 `replicas`를 맞추면 노드를 미리 띄워두고 계속 유지할 수 있습니다. 지원 버전과 feature gate 이름은 사용하는 Karpenter 버전의 문서에서 확인하세요.

## 3. 운영 팁 - weight 기반 Fallback ##

예약 전용 NodePool 외에 on-demand / spot용 NodePool을 하나 더 만들고 `weight`를 낮게(예: `weight: 10`) 설정합니다.

1. 파드가 생기면 `weight: 100`인 예약 NodePool에 먼저 노드가 뜹니다.
2. 예약 용량이 다 차면 `weight: 10`인 일반 NodePool이 새 노드를 띄웁니다.
3. 부하가 줄면 일반 NodePool의 노드만 Consolidation으로 정리되고, 예약 노드는 그대로 남습니다.

## 레퍼런스 ##
* [Karpenter - Utilizing On-Demand Capacity Reservations and Capacity Blocks](https://karpenter.sh/docs/tasks/odcrs/)
* [Karpenter - Disruption](https://karpenter.sh/docs/concepts/disruption/)
* [AWS - Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)
