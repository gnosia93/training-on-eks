
eks 에서 odcr 프로비저닝용으로 manged node 그룹대신 카펜터로 설정하는 이유는 뭐야?

EKS에서 ODCR(On-Demand Capacity Reservations) 용량을 효율적으로 프로비저닝하기 위해 Managed Node Group(MNG) 대신 Karpenter를 사용하는 핵심 이유는 세밀한 용량 예약 타겟팅(Targeted ODCR)과 예약 소진 시 즉각적인 폴백(Fallback) 및 통합 관리가 가능하기 때문입니다.
MNG와 Karpenter는 ODCR을 다루는 방식과 아키텍처에서 큰 차이를 보입니다.

1. MNG 대신 Karpenter를 선택하는 주요 이유

• 특정 ODCR 지정 및 우선순위 제어 (Targeted Selection)
	• Karpenter: EC2NodeClass의 capacityReservationSelectorTerms 속성을 통해 특정 ODCR ID나 태그를 명확히 지정할 수 있습니다. 또한 NodePool에서 karpenter.sh/capacity-type: ["reserved", "on-demand"] 순으로 설정해 예약된 용량(ODCR)을 최우선으로 채운 뒤 일반 온디맨드로 자연스럽게 확장(Fallback)하도록 제어할 수 있습니다.
	• MNG: 내부적으로 Auto Scaling Group(ASG)과 Launch Template을 사용합니다. 특정 ODCR ID를 타겟팅하려면 별도의 커스텀 Launch Template을 수동으로 구성해야 하며, 예약 용량과 일반 용량 간의 유연한 전환 및 스케일링 정책을 세밀하게 제어하기 어렵습니다.
• 용량 소진 및 만료 시 유연한 전환 (Seamless Fallback & Migration)
	• Karpenter: 미리 확보해 둔 ODCR 슬롯이 모두 차면 대기 시간 없이 즉시 일반 On-Demand나 Spot 인스턴스를 띄워 파드 스케줄링 지연을 막습니다. 반대로 온디맨드 노드가 돌고 있을 때 새로운 ODCR을 생성하면, 노드나 파드의 재시작 없이 실행 중인 노드를 ODCR 슬롯으로 자동 편입(Migration)시키는 기능도 지원합니다.
	• MNG: ASG 단위로 고정된 스펙(인스턴스 타입, 가용 영역 등)을 유지하려 하므로, 특정 가용 영역(AZ)의 ODCR 용량이 다 찼을 때 다른 가용 영역이나 대체 인스턴스 타입으로 유연하게 우회하는 데 한계가 있습니다.
• 비용 효율적인 빈 패킹(Bin-packing)과 회수(Consolidation)
	• ODCR은 인스턴스를 띄우지 않아도 예약 기간 동안 비용이 발생하지만, 예약 용량을 초과해 띄운 일반 인스턴스들은 비용 최적화가 필수적입니다.
	• Karpenter는 워크로드가 줄어들 때 일반 온디맨드 노드를 우선적으로 정리하고, 남은 파드들을 이미 비용이 지불된 ODCR 노드로 재배치(Consolidation)하여 불필요한 추가 과금을 막아줍니다.
• GPU 및 Capacity Blocks for ML 지원
	• AI/ML 워크로드를 위해 단기 GPU 용량을 예약하는 Capacity Blocks for ML의 경우 AWS 정책상 오픈 매칭(자동 할당)이 불가능하며 반드시 예약 ID를 명시해야 합니다. Karpenter는 이를 네이티브하게 지원해 단일 NodePool 안에서 여러 예약 블록을 태그나 ID로 묶어 손쉽게 관리할 수 있습니다.

2. 한눈에 보는 비교


비교 항목	Managed Node Group (MNG)	Karpenter
기반 아키텍처	EC2 Auto Scaling Group (ASG) 기반	EC2 Fleet API 직접 호출 (Groupless)
ODCR 타겟팅	커스텀 Launch Template 수동 설정 필요	EC2NodeClass에서 ID 및 태그로 네이티브 선택
예약 소진 시 대처	설정된 ASG 조건에 묶여 스케일링 실패 가능성 존재	즉시 On-Demand / Spot으로 자동 폴백(Fallback)
스케일 다운/통합	단순 노드 수 축소만 가능	파드 재배치(Bin-packing)로 예약 노드 활용 극대화
Capacity Blocks (GPU)	별도 노드 그룹 분리 및 수동 관리 번거로움	공식 네이티브 지원 (태그/ID 기반 자동 매핑)

현재 구성하시려는 환경에 대해 알려주시면 구체적인 설정 예시를 안내해 드릴 수 있습니다.
• 사용하려는 ODCR 유형 (일반 EC2 인스턴스용 또는 GPU Capacity Blocks)
• 현재 사용 중인 Karpenter 버전 (v1.0 이상 여부 또는 EKS Auto Mode 사용 여부)
AI 대답에는 오류가 있을 수 있습니다. 자세히 알아보기
+8
• 
티스토리
[AWS] EKS Auto Mode 아키텍처와 기존 Managed Node Group ...
2026. 10. 28. — # 최대 21일(Maximum 21-day lifetime) 노드의 최대 수명이 21일로 강제된다는 것은, ...
• 
악분의 블로그
custom EKS AMI 만들기 - Managed Node Group과 Karpenter ...
2026. 3. 29. — Managed Node Group로 EKS custom AMI를 사용하면, 사용자가 직접 user data에...
• 
Karpenter
Utilizing On-Demand Capacity Reservations and ... - Karpenter
번역됨 — Migrating From Previous Versions. Although it was not native...
모두 표시
        
       
그런데.카펜터의 경우.. 안쓰면 자동으로 내려가지 않아?.. odcr 인데 안내려가게 할수 있어?

네, 가능합니다. Karpenter의 NodePool 설정에서 disruption.budgets를 "0"으로 지정하거나 consolidateAfter: Never로 설정하면 파드가 비어도 ODCR 노드가 자동으로 내려가지(종료되지) 않도록 막을 수 있습니다.
ODCR은 EC2 인스턴스를 띄우지 않아도 예약 기간 동안 과금되므로, 파드 스케줄링 속도(콜드 스타트 방지)를 위해 노드를 항상 띄워두고 싶을 때 유용합니다. 목적에 따라 아래 두 가지 방식 중 하나를 선택하시면 됩니다.

1. ODCR 전용 NodePool 분리 후 축소 원천 차단 (가장 권장)

ODCR(reserved) 전용 NodePool과 일반(on-demand/spot) NodePool을 분리하고, ODCR용 NodePool의 자동 축소(Consolidation) 기능을 끄는 방식입니다.
• 방법 A: budgets로 Empty와 Underutilized 차단
노드가 비거나 사용률이 낮아도 절대 내리지 않으면서, AMI 업데이트(Drifted)나 장애 복구(Unhealthy)는 허용할 수 있습니다.yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: odcr-reserved-pool
spec:
  weight: 100 # 일반 NodePool보다 높은 우선순위 부여
  disruption:
    consolidationPolicy: WhenEmpty
    budgets:
      - nodes: "0"
        reasons:
          - "Empty"
          - "Underutilized"
  template:
    spec:
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"] # ODCR 전용으로 제한
코드를 사용할 때는 주의가 필요합니다.
• 방법 B: consolidateAfter: Never 설정
Karpenter v1.0 이상에서는 consolidateAfter: Never를 지정해 해당 NodePool의 Consolidation 자체를 비활성화할 수 있습니다.yaml
spec:
  disruption:
    consolidationPolicy: WhenEmpty
    consolidateAfter: Never
코드를 사용할 때는 주의가 필요합니다.

2. Static NodePool(replicas)으로 고정 운영

최신 Karpenter에서는 NodePool에 spec.replicas를 지정해 파드 유무와 관계없이 항상 지정된 수만큼의 노드를 유지(Static NodePool)하는 방식도 지원합니다. 확보한 ODCR 슬롯 개수만큼 replicas를 맞추면 워커 노드가 항상 대기 상태를 유지합니다.

💡 운영 팁: 가중치(weight) 기반 폴백 구성

위처럼 ODCR 전용 NodePool을 분리한 뒤, 일반 on-demand 또는 spot용 NodePool을 하나 더 만들고 weight 값을 낮게(예: weight: 10) 설정해 보세요.
1. 파드가 생기면 weight: 100인 ODCR 노드에 먼저 배치됩니다.
2. ODCR 용량이 꽉 차면 weight: 10인 일반 NodePool이 새 노드를 띄워줍니다.
3. 트래픽이 줄어들면 일반 NodePool의 노드만 자동으로 내려가고, ODCR 노드는 내려가지 않고 계속 유지됩니다.
추가로 구성에 도움이 필요하시면 알려주세요.
• 초기 노드 부팅 방식 (파드가 없어도 미리 띄워둘지, 첫 파드 생성 시 띄운 뒤 유지할지)
• 현재 사용 중인 Karpenter 버전
