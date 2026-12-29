# 검증 시나리오: Karpenter + Capacity Blocks for ML #

[1편](eks-capacity-block-part1-karpenter-reserved-capacity.md)과 [2편](eks-capacity-block-part2-expiry-handling.md)은 공식 문서를 기준으로 작성했습니다. 이 문서는 그 내용을 **실제 환경에서 확인하기 위한 테스트 절차, 매니페스트, 측정 항목**입니다. 측정한 값은 각 표의 "측정값" 칸에 채워서 블로그에 반영합니다.

테스트는 비용 기준으로 **두 단계**로 나눕니다.
* **1단계 (ODCR, 저비용):** 작은 인스턴스로 ODCR을 만들어 Karpenter의 예약 용량 동작과 drain 리허설을 모두 확인합니다. ODCR은 언제든 취소할 수 있고, 유지하는 동안만 온디맨드 요금이 나갑니다.
* **2단계 (Capacity Block, 고비용):** 블록 종료 시점의 동작만 확인합니다. 1단계를 미리 끝내 두면 CB 기간에는 종료 측정만 하면 됩니다.

> [!WARNING]
> Capacity Block은 **구매할 때 전액을 선결제**하고, 구매 후에는 취소할 수 없습니다. 구매 전에 offering의 `UpfrontFee`를 꼭 확인하세요. 비용을 줄이려면 가능한 가장 작은 인스턴스 타입, 1대, 최소 기간(1일)으로 삽니다.

---

## 0. 확인 목표 ##

| # | 확인할 내용 | 근거 / 불확실한 점 |
|---|---|---|
| G1 | 블록이 시작되면 Static NodePool이 파드 없이 노드를 띄우는지, 예약 라벨이 붙는지 | Karpenter 문서 |
| G2 | 예약 전용 NodePool에서 빈 노드가 Consolidation으로 내려가지 않는지 | Karpenter 문서 |
| G3 | 예약이 꽉 찬 상태에서 drift 교체가 멈추는지, `TerminateFirstDrift`를 켜면 진행되는지 | Karpenter 문서 (Alpha) |
| G4 | 블록 종료 시 drain 시작 시각과 EC2 terminate 시각 (문서상 각각 종료 40분 전, 30분 전) | Karpenter / EC2 문서 |
| G5 | drain 시작부터 EC2 terminate까지 SIGTERM 수신, 체크포인트 저장이 끝나는지 | 측정 필요 |
| G6 | 파드가 fallback 용량에서 다시 떠서 최신 체크포인트부터 재개하는지 | 측정 필요 |
| G7 | PDB가 drain을 막는지 (`kubectl drain` 리허설) | Kubernetes 문서 |
| G8 | `karpenter.sh/do-not-disrupt` 어노테이션이 블록 종료 drain을 막는지 | **문서에서 확인하지 못함** |
| G9 | `ReservedCapacityMigration`: 실행 중인 온디맨드 노드가 재시작 없이 ODCR로 migration되는지 | Karpenter 문서 (Alpha). ODCR 전용 |
| G10 | 예약 수량을 넘는 파드가 weight 낮은 fallback NodePool로 가는지 | Karpenter 문서 |
| G11 | ODCR을 취소하면 노드가 terminate되지 않고 라벨만 `on-demand`로 바뀌는지 | Karpenter 문서. ODCR 전용 |

### 0.1 단계별 범위 ###

| 목표 | 1단계 (ODCR) | 2단계 (CB) | 비고 |
|---|---|---|---|
| G1, G2, G3 | O | - | ODCR에서는 라벨이 `capacity-reservation-type=default` |
| G5, G6, G7 | O | O (실측) | 1단계는 `kubectl drain` 리허설, 2단계는 실제 블록 종료 |
| G9, G11 | O | - | Capacity Block은 migration 대상이 아니고, 종료 후 온디맨드로 전환되지 않음 |
| G10 | O | - | |
| G4, G8 | - | O | 블록 종료 drain은 CB에서만 일어남 |

---

## 1. 사전 준비 ##

### 1.1 1단계: ODCR 만들기 ###
Karpenter의 예약 용량 기능은 GPU 전용이 아니므로, 1단계는 작은 인스턴스로 진행합니다.
```bash
aws ec2 create-capacity-reservation \
  --instance-type m5.large \
  --instance-platform Linux/UNIX \
  --availability-zone us-east-1a \
  --instance-count 1 \
  --instance-match-criteria targeted \
  --tag-specifications 'ResourceType=capacity-reservation,Tags=[{Key=purpose,Value=cb-test}]'

# 테스트가 끝나면 (G11 확인 겸) 취소
aws ec2 cancel-capacity-reservation --capacity-reservation-id <cr-id>
```

> [!NOTE]
> **즉시 시작하는 ODCR에는 AWS 승인 절차가 없습니다.** 요청하는 순간 용량이 있으면 바로 `active`가 됩니다. 대신 다음 경우에는 요청이 바로 실패합니다.
> * 해당 AZ에 용량이 부족할 때 → 다른 AZ나 다른 인스턴스 타입으로 다시 요청
> * 요청 수량이 그 인스턴스 패밀리의 **On-Demand Instance 할당량(vCPU)** 을 넘을 때 → Service Quotas에서 증가 요청 (이 승인에는 시간이 걸릴 수 있음)
>
> 승인(assessment) 절차가 있는 것은 **미래 시작(future-dated) ODCR**입니다. 5~120일 전에 요청해야 하고, 최소 32 vCPU, 최소 약정 기간 14일(C, G, I, M, R, T 패밀리) 같은 조건이 있어 테스트 용도에는 맞지 않습니다. 1단계는 즉시 시작 ODCR로 진행합니다.

1단계에서는 2장 매니페스트를 아래처럼 바꿔서 씁니다.
* NodePool `requirements`의 인스턴스 타입: `p5.48xlarge` → `m5.large`, fallback의 `g6.xlarge` → `m5.large`
* NodePool의 `nvidia.com/gpu` taint와 Job의 `nvidia.com/gpu` limit, toleration 삭제
* 체크포인트 크기(`CKPT_GB`)는 2단계에서 쓸 크기로 맞춰 저장 시간을 미리 측정

### 1.2 2단계: Capacity Block 구매 ###
```bash
# 구매 가능한 offering 조회 (인스턴스 타입, 대수, 기간)
aws ec2 describe-capacity-block-offerings \
  --instance-type p5.48xlarge \
  --instance-count 1 \
  --capacity-duration-hours 24 \
  --query 'CapacityBlockOfferings[].{Id:CapacityBlockOfferingId,AZ:AvailabilityZone,Start:StartDate,End:EndDate,Fee:UpfrontFee,Currency:CurrencyCode}' \
  --output table

# 구매 (선결제, 취소 불가)
aws ec2 purchase-capacity-block \
  --capacity-block-offering-id <offering-id> \
  --instance-platform Linux/UNIX \
  --tag-specifications 'ResourceType=capacity-reservation,Tags=[{Key=karpenter.sh/discovery,Value=<cluster-name>},{Key=purpose,Value=cb-test}]'
```
* 구매할 수 있는 인스턴스 타입과 가격은 리전과 시점에 따라 다릅니다. offering 조회 결과로 결정합니다.
* 가장 작은 CB 대상 타입은 **`p5.4xlarge`(H100 1장)**입니다. EC2 문서 기준으로 us-east-1, us-east-2, us-west-2, ap-northeast-1 등에서는 지원하지만 **서울(ap-northeast-2)에서는 지원하지 않습니다.** 비용을 줄이려면 이 타입이 지원되는 리전에서 테스트하는 것을 고려하세요.
* G8(`do-not-disrupt`)까지 한 블록에서 확인하려면 **2대**가 필요합니다(5장 참고). 1대만 산다면 G8은 별도 블록에서 확인합니다.
* 이 문서의 2단계 예시는 `us-east-1a`, `p5.48xlarge` 1대, 예약 ID `cr-0123456789abcdef0`입니다.

### 1.3 Karpenter ###
* 버전: **v1.16.0**
* Feature gate: `ReservedCapacity`(v1.6부터 기본으로 켜짐), `StaticCapacity`, `TerminateFirstDrift`
  ```bash
  helm upgrade karpenter oci://public.ecr.aws/karpenter/karpenter \
    --namespace kube-system --reuse-values \
    --set "settings.featureGates.staticCapacity=true" \
    --set "settings.featureGates.terminateFirstDrift=false"   # G3에서 true로 바꿈
  kubectl -n kube-system get deploy karpenter \
    -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="FEATURE_GATES")].value}'
  ```
  > `terminateFirstDrift`의 Helm 값 이름은 `staticCapacity`와 같은 규칙으로 적은 것입니다. 적용한 뒤 `FEATURE_GATES` 값으로 반영됐는지 꼭 확인하세요.
* G9(1단계)에서는 AWS gate `ReservedCapacityMigration`도 켭니다. AWS gate는 `AWS_FEATURE_GATES` 환경변수에 반영되며, Helm 값 이름은 사용하는 chart의 values에서 확인하세요. Karpenter 컨트롤러 IAM 역할에 `ec2:ModifyInstanceCapacityReservationAttributes` 권한도 필요합니다.

### 1.4 체크포인트 스토리지 ###
* FSx for Lustre(또는 EFS) PVC `fsx-ckpt`를 `cb-test` 네임스페이스에 준비합니다. FSx 구성은 [C11. Lustre on EKS](../c11-lustre-eks.md)를 참고합니다.
* FSx 데이터 압축(LZ4)을 켰다면, 테스트 스크립트가 쓰는 0 바이트 데이터는 압축되어 저장 시간이 실제보다 짧게 나옵니다. 압축을 끄거나 랜덤 데이터로 바꿔서 측정하세요.

---

## 2. 매니페스트 ##

### 2.1 EC2NodeClass ###
```yaml
apiVersion: karpenter.k8s.aws/v1
kind: EC2NodeClass
metadata:
  name: cb-test
spec:
  role: KarpenterNodeRole-<cluster-name>
  amiSelectorTerms:
    - alias: al2023@latest
  subnetSelectorTerms:
    - tags:
        karpenter.sh/discovery: <cluster-name>
  securityGroupSelectorTerms:
    - tags:
        karpenter.sh/discovery: <cluster-name>
  capacityReservationSelectorTerms:
    - tags:
        purpose: cb-test
```

### 2.2 NodePool: 예약용 Static NodePool ###
```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: cb-static
spec:
  replicas: 1                           # 예약 수량
  limits:
    nodes: 1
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
        name: cb-test
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["p5.48xlarge"]
        - key: topology.kubernetes.io/zone
          operator: In
          values: ["us-east-1a"]
      taints:
        - key: nvidia.com/gpu
          effect: NoSchedule
```

### 2.3 NodePool: 예약용 dynamic NodePool (G2용) ###
G2는 Static NodePool이 아닌 1편 "방법 A" 구성으로 확인합니다. 한 블록(1대)으로 둘을 동시에 띄울 수 없으므로, **G2를 먼저 하고 이 NodePool을 지운 뒤** `cb-static`을 만듭니다.
```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: cb-dynamic
spec:
  weight: 100
  disruption:
    consolidationPolicy: WhenEmptyOrUnderutilized
    consolidateAfter: 1m                # 짧게 잡아서 "내려갈 상황"을 만듦
    budgets:
      - nodes: "0"
        reasons: ["Empty", "Underutilized"]
  template:
    spec:
      expireAfter: Never
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: cb-test
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["reserved"]
      taints:
        - key: nvidia.com/gpu
          effect: NoSchedule
```

### 2.4 NodePool: fallback (G6용) ###
블록이 끝난 뒤 재개할 곳입니다. 비용을 줄이려고 작은 GPU 온디맨드 인스턴스를 씁니다.
```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: fallback-ondemand
spec:
  weight: 10
  disruption:
    consolidationPolicy: WhenEmptyOrUnderutilized
    consolidateAfter: 5m
  template:
    spec:
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: cb-test
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["on-demand"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["g6.xlarge"]
      taints:
        - key: nvidia.com/gpu
          effect: NoSchedule
```

### 2.5 테스트용 학습 시뮬레이터 ###
GPU 연산은 하지 않고, 학습 루프, 주기적 체크포인트, SIGTERM 처리, 재개만 흉내 냅니다. 모든 이벤트를 UTC 타임스탬프가 붙은 JSON 한 줄로 남깁니다.

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: train-sim
  namespace: cb-test
data:
  train.py: |
    import os, sys, json, time, signal, datetime, pathlib

    CKPT_DIR = pathlib.Path(os.environ.get("CKPT_DIR", "/ckpt"))
    CKPT_GB = float(os.environ.get("CKPT_GB", "10"))       # 체크포인트 크기
    STEP_SEC = float(os.environ.get("STEP_SEC", "1"))       # step 하나에 걸리는 시간
    CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "600"))   # 주기적 체크포인트 간격 (step)
    NODE = os.environ.get("NODE_NAME", "")
    stop = False

    def log(event, **kw):
        print(json.dumps({"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          "event": event, "node": NODE, **kw}), flush=True)

    def on_sigterm(signum, frame):
        global stop
        stop = True
        log("sigterm_received")

    signal.signal(signal.SIGTERM, on_sigterm)

    def save(step):
        t0 = time.time()
        tmp = CKPT_DIR / f"ckpt-{step}.tmp"
        chunk = b"\0" * (64 << 20)
        with open(tmp, "wb") as f:
            for _ in range(int(CKPT_GB * 1024 / 64)):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(CKPT_DIR / f"ckpt-{step}.bin")
        (CKPT_DIR / "latest.json").write_text(json.dumps({"step": step}))
        log("checkpoint_saved", step=step, seconds=round(time.time() - t0, 1))

    def latest_step():
        p = CKPT_DIR / "latest.json"
        return json.loads(p.read_text())["step"] if p.exists() else 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    step = latest_step()
    log("start", resume_step=step)
    while True:
        time.sleep(STEP_SEC)
        step += 1
        if step % CKPT_EVERY == 0:
            save(step)
        if stop:
            log("final_checkpoint_start", step=step)
            save(step)
            log("exit", code=143)
            sys.exit(143)               # 0이면 Job이 완료로 처리됨
```

### 2.6 Job ###
```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: train-sim
  namespace: cb-test
spec:
  backoffLimit: 3
  podFailurePolicy:
    rules:
      - action: Ignore
        onPodConditions:
          - type: DisruptionTarget
  template:
    metadata:
      labels:
        app: train-sim
      # annotations:
      #   karpenter.sh/do-not-disrupt: "true"    # G8에서만 사용
    spec:
      restartPolicy: Never
      terminationGracePeriodSeconds: 480
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      affinity:
        nodeAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 100
              preference:
                matchExpressions:
                  - key: karpenter.sh/capacity-type
                    operator: In
                    values: ["reserved"]
      containers:
        - name: trainer
          image: python:3.12-slim
          command: ["python", "-u", "/app/train.py"]   # python이 PID 1
          env:
            - name: CKPT_GB
              value: "10"
            - name: NODE_NAME
              valueFrom:
                fieldRef:
                  fieldPath: spec.nodeName
          resources:
            limits:
              nvidia.com/gpu: 1
          volumeMounts:
            - name: app
              mountPath: /app
            - name: ckpt
              mountPath: /ckpt
      volumes:
        - name: app
          configMap:
            name: train-sim
        - name: ckpt
          persistentVolumeClaim:
            claimName: fsx-ckpt
```

---

## 3. 기록 수집 ##

테스트 내내 아래 4가지를 파일로 남깁니다. 시각은 모두 UTC로 맞춥니다.

```bash
mkdir -p logs

# 1) Kubernetes 이벤트
kubectl get events -A --watch-only \
  -o custom-columns=TIME:.lastTimestamp,NS:.metadata.namespace,KIND:.involvedObject.kind,NAME:.involvedObject.name,REASON:.reason,MSG:.message \
  | tee logs/events.log &

# 2) Karpenter 컨트롤러 로그
kubectl logs -n kube-system deploy/karpenter -f --timestamps | tee logs/karpenter.log &

# 3) 노드 상태 (10초 간격)
while true; do
  echo "== $(date -u +%FT%TZ)"
  kubectl get nodes -L karpenter.sh/capacity-type,karpenter.k8s.aws/capacity-reservation-type,node.kubernetes.io/instance-type \
    -o wide --no-headers
  kubectl get nodes -o custom-columns=NAME:.metadata.name,UNSCHED:.spec.unschedulable,TAINTS:.spec.taints[*].key --no-headers
  sleep 10
done | tee logs/nodes.log &

# 4) 학습 시뮬레이터 로그 (파드가 바뀌어도 이어서 수집)
kubectl logs -n cb-test -l app=train-sim -f --prefix --max-log-requests 5 | tee -a logs/train.log &
```

EC2 쪽 기록:
```bash
# 예약 상태와 남은 수량
aws ec2 describe-capacity-reservations --capacity-reservation-ids cr-0123456789abcdef0 \
  --query 'CapacityReservations[].{State:State,Total:TotalInstanceCount,Available:AvailableInstanceCount,Start:StartDate,End:EndDate}'

# 인스턴스 상태 변화 이유 (terminate 시각 확인)
aws ec2 describe-instances --instance-ids <instance-id> \
  --query 'Reservations[].Instances[].{State:State.Name,Reason:StateTransitionReason}'
```
* CloudTrail에서 해당 인스턴스의 `TerminateInstances` 이벤트 시각과 호출 주체도 확인합니다.
* 블록 종료와 관련된 EventBridge 이벤트가 오는지도 확인해서, 오면 블로그에 추가합니다.

---

## 4. 테스트 케이스 ##

1단계(T1~T6, T9~T11)는 ODCR로 먼저 끝내고, 2단계(T7, T8)는 블록 기간 안에 진행합니다. T10은 ODCR이 없는 상태에서 시작해야 하므로 1단계의 맨 처음이나 T11 뒤에 진행합니다.

| 순서 | 단계 | 케이스 | 목표 | 절차 | 판정 기준 |
|---|---|---|---|---|---|
| 1 | 1 | **T1. dynamic 예약 NodePool + Consolidation 보호** | G2 | `cb-dynamic` 생성 → Job 실행으로 노드 띄움 → Job 삭제로 노드를 비움 → 30분 관찰 | 빈 노드가 30분 동안 내려가지 않음. Karpenter 로그에 해당 노드의 disruption 기록 없음 |
| 2 | 1 | **T2. Static NodePool 노드 생성** | G1 | `cb-dynamic` 삭제(노드 terminate 확인) → `cb-static` 생성, 파드는 없음 | 파드 없이 노드 1대가 뜨고 `capacity-type=reserved`, `capacity-reservation-type` 라벨이 붙음(1단계 `default`, 2단계 `capacity-block`). `AvailableInstanceCount=0` |
| 3 | 1 | **T3. 꽉 찬 예약에서 drift (gate 끔)** | G3 | EC2NodeClass에 태그를 추가해 drift 유도 (`spec.tags`) → 20분 관찰 | NodeClaim이 Drifted가 되지만 교체 노드를 띄우지 못하고 기존 노드 유지 |
| 4 | 1 | **T4. 꽉 찬 예약에서 drift (`TerminateFirstDrift` 켬)** | G3 | gate를 켜서 Karpenter 재배포 → 관찰 | 기존 노드가 먼저 terminate되고 새 노드가 같은 예약으로 뜸. 노드가 없던 시간 기록 |
| 5 | 1 (2단계 시작 전 한 번 더) | **T5. drain 리허설** | G5, G6 | Job 실행 → 체크포인트 1회 이상 저장된 뒤 `kubectl drain <node> --ignore-daemonsets --delete-emptydir-data` → 끝나면 `kubectl uncordon` | SIGTERM 수신 → 마지막 체크포인트 저장 → exit 143. 새 파드가 떠서 `resume_step`이 마지막 저장 step과 같음 |
| 6 | 1 | **T6. PDB 리허설** | G7 | `minAvailable: 1` PDB 생성 → `kubectl drain` 시도 → **확인 후 PDB 삭제** | drain이 `Cannot evict pod as it would violate the pod's disruption budget`으로 막히고 SIGTERM이 오지 않음 |
| 7 | 2 | **T7. 블록 종료 (본 측정)** | G4, G5, G6 | 블록 종료 1시간 전까지 Job을 실행해 둠 → 종료까지 기록 | 5장 측정표 채움 |
| 8 | 2 | **T8. `do-not-disrupt`** | G8 | 2대로 샀다면 T7과 동시에, 어노테이션을 붙인 Job을 다른 노드에 하나 더 실행 | drain에서 eviction되는지, 아니면 EC2 terminate까지 남는지 기록 |
| 9 | 1 | **T9. weight fallback** | G10 | `cb-dynamic`(weight 100)과 `fallback-ondemand`(weight 10)를 둔 상태에서 Job `parallelism: 2`로 파드 2개 실행 | 1개는 예약 노드(`reserved`), 1개는 fallback 노드(`on-demand`)에 뜸 |
| 10 | 1 | **T10. ReservedCapacityMigration** | G9 | ODCR이 없는 상태에서 fallback 노드(`m5.large`, `us-east-1a`)를 띄움 → 같은 타입 / AZ로 ODCR 생성 → 관찰 | 노드가 재시작 없이 `capacity-type=reserved`로 바뀌고 `AvailableInstanceCount`가 줄어듦. 노드 `creationTimestamp`와 파드 restart 횟수 변화 없음 |
| 11 | 1 | **T11. ODCR 취소** | G11 | 예약 노드가 떠 있는 상태에서 ODCR 취소 | 노드는 계속 실행되고 라벨이 `on-demand`로 바뀜 |

> [!CAUTION]
> T6의 PDB는 확인한 뒤 **반드시 삭제**합니다. PDB가 남아 있으면 T7 블록 종료 drain도 막힙니다.

---

## 5. 측정표 (T7 블록 종료) ##

| # | 이벤트 | 문서상 기대값 | 측정 방법 | 측정값 (UTC) |
|---|---|---|---|---|
| M1 | 블록 종료 시각 (`EndDate`) | - | `describe-capacity-reservations` | |
| M2 | Karpenter가 노드를 cordon / taint한 시각 | M1 - 40분 | `karpenter.log`, `nodes.log` | |
| M3 | 파드 SIGTERM 수신 | M2 직후 | `train.log` `sigterm_received` | |
| M4 | 마지막 체크포인트 저장 시간 | < 10분 | `train.log` `checkpoint_saved.seconds` | |
| M5 | 파드 종료 (exit 143) | M3 + M4 | `train.log` `exit` | |
| M6 | EC2 terminate 시작 | M1 - 30분 | `StateTransitionReason`, CloudTrail | |
| M7 | 새 파드가 fallback 노드에 스케줄링된 시각 | - | `events.log` | |
| M8 | fallback 노드 Ready까지 걸린 시간 | - | `nodes.log` | |
| M9 | 재개 step = 마지막 저장 step인지 | 같아야 함 | `train.log` `start.resume_step` | |
| M10 | 잃은 학습 시간 | 0에 가까움 | M5 - 마지막 저장 시각 | |

T7을 체크포인트 크기를 바꿔 가며(예: `CKPT_GB` 10 / 50 / 100) 리허설(T5)로 미리 돌려 보면, 10분 안에 저장할 수 있는 크기의 한계를 함께 측정할 수 있습니다.

---

## 6. 정리 ##

```bash
kubectl delete job train-sim -n cb-test
kubectl delete nodepool cb-static cb-dynamic fallback-ondemand --ignore-not-found
kubectl delete ec2nodeclass cb-test
# feature gate 원복 (TerminateFirstDrift, StaticCapacity)
# FSx 파일 시스템과 PVC 정리
```

---

## 7. 블로그 반영 계획 ##

| 측정 결과 | 반영 위치 |
|---|---|
| M2, M6 (실제 drain / terminate 시각) | 2편 1장 타임라인에 "실측" 값 추가 |
| M4 (체크포인트 크기별 저장 시간) | 2편 2.4절 |
| T3, T4 (drift 동작) | 1편 5장 "예약이 꽉 찼을 때의 drift 교체" |
| T6, T8 (PDB, `do-not-disrupt`) | 2편 4장. G8 결과로 "확인 필요" 문구 교체 |
| M7 ~ M10 (재개) | 2편 3장 |
