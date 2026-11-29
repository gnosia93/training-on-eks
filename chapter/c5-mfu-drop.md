![](https://github.com/gnosia93/training-on-eks/blob/main/chapter/images/mfu-drop-debug.jpg)



## 1. 프로파일러로 병목 구간 시각화 ##

전체 학습 스텝 시간 중 연산(Compute), 통신(Communication), 유휴(Idle) 시간의 비율을 먼저 파악해야 한다.
PyTorch Profiler(torch.profiler)나 NVIDIA Nsight Systems(nsys)를 사용해 2~3 스텝만 짧게 캡처한다. nsys 의 경우 CPU 백그라운드 스레드, InfiniBand NIC 하드웨어 데이터 까지 제공해 준다. 

### 1-1. 프로파일러 설정 ###
```
import os
import torch
import torch.distributed as dist
from torch.profiler import profile, record_function, ProfilerActivity, schedule

rank = dist.get_rank() if dist.is_initialized() else 0

# 1. 프로파일러 스케줄 설정 (초기 웜업 구간 건너뛰고 2스텝만 기록)
prof_schedule = schedule(
    wait=2,    # 처음 2스텝: 무시
    warmup=2,  # 다음 2스텝: 프로파일러 예열
    active=2,  # 그다음 2스텝: 실제 데이터 기록
    repeat=1   # 1회만 수행 후 자동 종료
)

# 2. on_trace_ready 콜백 함수: active=2 스텝이 끝나면 자동 호출됨
def trace_handler(p):
    # 256개 모두 기록하되, 디스크 I/O 병목 방지를 위해 Rank 0만 파일로 저장
    # (스트래글러 비교가 필요하면 `if rank in [0, 127]:` 처럼 여러 개 지정 가능)
    if rank == 0:
        os.makedirs("./profiler_logs", exist_ok=True)
        output_path = f"./profiler_logs/trace_rank{rank}.json"
        p.export_chrome_trace(output_path)
        print(f"[Rank {rank}] Trace saved to {output_path}")

# 3. 모든 Rank에서 동일하게 프로파일러 실행 (오버헤드 동기화로 정확한 통신 시간 측정)
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_schedule,
    on_trace_ready=trace_handler, # 여기에 콜백 함수 연결
    record_shapes=True,
    profile_memory=False,
    with_stack=False
) as prof:
    for step, batch in enumerate(dataloader):
        with record_function("Forward"):
            loss = model(batch)

        with record_function("Backward"):
            loss.backward()

        with record_function("Optimizer_Step"):
            optimizer.step()
            optimizer.zero_grad()

        # 모든 Rank에서 매 스텝마다 호출 (총 6스텝째에 trace_handler가 자동 실행됨)
        prof.step()
        
        if step >= 5:
            break

```

### 1-2. 트레이스 파일 분석 ###
Perfetto UI (ui.perfetto.dev) 에서 트레이스 파일을 분석한다. 
![](https://github.com/gnosia93/training-on-eks/blob/main/chapter/images/perfetto-dev.jpg)


## 2. 노드 간(Inter-node) 통신 병목 및 네트워크 점검 ##

* NCCL Tests 실행: 학습 코드 외부에서 nccl-tests(all_reduce_perf, all_to_all_perf)를 256 GPU 전체에 돌려 스펙 대비 실제 버스 대역폭(Bus Bandwidth)이 나오는지 확인.
* NCCL 환경 변수 및 토폴로지 확인:
  * NCCL_DEBUG=INFO를 켜고 로그에서 예상한 고속 네트워크(예: InfiniBand) 대신 느린 소켓(TCP/IP)으로 폴백(Fallback)되지 않았는지 확인.

## 3. 스트래글러(Straggler) 노드 및 하드웨어 이상 탐지 ##

* slurm
```
srun -N 32 nvidia-smi --query-gpu=index,name,temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv
srun -N 32 nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current --format=csv
```

* k8s
```
kubectl get pods -l app=train -o name | xargs -P 32 -I {} sh -c \
  'echo "=== {} ===" && kubectl exec {} -- nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader'
```

## 4. 병렬화(Parallelism) 및 배치 크기 재조정 ##

스케일 아웃에 맞춰 모델 및 데이터 분할 전략이 최적화되어 있는지 점검합니다.
• Global Batch Size & Gradient Accumulation: GPU 수가 늘어난 만큼 Global Batch Size가 충분히 커야 연산 비중이 높아집니다. 배치가 작다면 Gradient Accumulation을 늘려 통신 빈도를 줄이세요.
• 3D 병렬화 비율 조정:
	• Tensor Parallelism (TP): 반드시 단일 노드 내(NVLink 연결, 보통 TP ≤ 8)로만 제한해야 합니다. 노드 간 TP가 걸리면 심각한 속도 저하가 발생합니다.
	• Pipeline Parallelism (PP): 노드 간 통신량은 적지만, 마이크로 배치(Micro-batch) 수가 충분하지 않으면 Pipeline Bubble(유휴 시간)이 커져 MFU가 급감합니다.
	• FSDP / ZeRO: ZeRO-3(Full Shard)는 통신량이 많으므로, 모델이 메모리에 들어간다면 통신 오버헤드가 적은 ZeRO-1 또는 ZeRO-2(또는 Hybrid Sharding)로 내리는 것이 256 GPU 규모에서 훨씬 유리합니다.

## 5. 데이터 로딩 및 체크포인트 I/O 병목 ##

• 데이터 로더: 256개 프로세스가 동시에 스토리지(S3, NFS, Lustre 등)에 접근하면서 I/O 병목이 생길 수 있습니다. 프로파일러에서 스텝 시작 전 DataLoader 대기 시간이 길다면 num_workers, prefetch_factor를 조정하거나 로컬 NVMe 캐싱을 고려합니다.
• 동기화(Sync) 코드 제거: 학습 루프 내에 torch.cuda.synchronize(), 로깅을 위한 불필요한 .item() 호출, 혹은 잦은 분산 체크포인트 저장이 섞여 있는지 확인합니다.


-----------------
















### 1. 데이터 공급 병목 (Data Ingestion Pipeline) ###
GPU가 연산을 끝냈는데 다음 데이터가 준비되지 않아 노는 현상입니다.
* 발생 원인: 느린 스토리지(Lustre 메타데이터 부하), CPU 코어 부족, 공유 메모리(shm) 부족, 네트워크 스토리지 대역폭 포화.
* 현상: GPU Utilization(사용률)이 주기적으로 요동침, GPU Power Consumption(전력 소모)이 급격히 떨어짐.
* 모니터링 항목:
  * GPU-Util: nvidia-smi에서 사용률이 100% 미만으로 출렁이는지 확인.
  * CPU-Util: 특정 CPU 코어만 100%를 찍고 있는지(I/O Wait).
  * DataLoader Latency: PyTorch Profiler에서 enumerate(dataloader)에 걸리는 시간 측정.

### 2. 통신 병목 (Communication Overheads) ###
분산 훈련 시 가중치와 미분값을 주고받는 과정에서 지연이 발생하는 경우입니다.
* 발생 원인: NVLink 미작동(P2P 통신 실패), 노드 간 네트워크(InfiniBand/RoCE) 대역폭 부족, NCCL 설정 오류.
* 현상: Step Time(한 스텝당 시간)이 비정상적으로 길어짐, GPU 사용률은 높으나 실제 연산 속도가 느림.
* 모니터링 항목:
  * NCCL_P2P_DISABLE: 설정이 0(활성화)인지 확인.
  * Bandwidth: nccl-tests를 돌려 노드 간 실제 대역폭(Gbps) 측정.
  * Bus Bandwidth: nvidia-smi nvlink -gt로 NVLink 통과 데이터량 모니터링.

### 3. 메모리 및 정밀도 병목 (Memory & Precision Issues) ###
메모리 관리가 효율적이지 못해 연산 효율이 떨어지는 지점입니다.
* 발생 원인: FP8/BF16 미적용, 과도한 Checkpointing 주기, ZeRO-3 가중치 수집(Gather) 지연.
* 현상: Out Of Memory(OOM) 발생, 연산 정밀도 하락으로 인한 Loss 발산, 잦은 캐시 미스로 인한 속도 저하.
* 모니터링 항목:
  * GPU Memory Usage: fb_used가 한계치에 도달했는지.
  * Reserved Memory: torch.cuda.memory_reserved()로 실제 할당된 공간 확인.
  * Throughput (TFLOPS): 이론적 최대 성능 대비 실제 계산량(tokens/sec) 비교.

### 4. 소프트웨어 및 커널 병목 (Kernel & Framework) ###
최적화되지 않은 연산 커널이 GPU 자원을 낭비하는 경우입니다.
* 발생 원인: Triton/CUDA 커널 비효율, 비효율적인 Attention 구현(FlashAttention 미사용), Python 인터프리터 오버헤드.
* 현상: GPU 사용률은 100%인데 학습 속도가 예상보다 훨씬 느림.
* 모니터링 항목:
  * Kernel Trace: PyTorch Profiler로 어떤 CUDA 커널(예: aten::add_)이 시간을 가장 많이 잡아먹는지 확인.
  * SM Efficiency: nvidia-smi의 SM 이용률을 세부 분석하여 연산 유닛이 실제로 일하는지 확인..  
  
|구분|	모니터링 지표|	도구|	임계치 및 이상 징후|
|---|---|---|---|
|GPU|	Volatile GPU-Util|	nvidia-smi|	95% 미만 유지 시 데이터/통신 병목 의심|
|Power|	Power Draw|	nvidia-smi|	TDP 대비 현저히 낮으면 GPU Starvation|
|Comm|	NCCL_DEBUG=INFO|	환경변수|	All-Reduce 단계에서 멈춤 현상 발생 여부|
|Storage|	I/O Wait| / Disk| Read	iostat, dstat	Lustre 읽기 속도가 학습 요구량보다 낮음|
|System|	/dev/shm| usage|	df -h	공유 메모리 가득 참 (Bus error 유발)|


## 실전 장애 시나리오별 지표 해석 ##

### 1. "데이터 로딩 병목" (Lustre/CPU 문제) ###
* 지표 변화: GPU-Util이 100% → 0% → 100% 식으로 널뛰기를 합니다.
* 결정적 힌트: Power Draw가 TDP(H100의 경우 약 700W) 근처에 못 가고 200~300W에서 머뭅니다.
* 조치: iostat에서 Disk Read 대역폭이 바닥을 치고 있다면, 로컬 NVMe 캐싱이나 num_workers 상향이 필요합니다.

### 2. "통신 지연/데드락" (NCCL/Network 문제) ###
* 지표 변화: GPU-Util은 100%로 찍히는데, 학습 로그(Loss 출력)가 멈춰 있습니다.
* 결정적 힌트: NCCL_DEBUG=INFO 로그에 net_send나 wait 상태가 무한 반복됩니다.
* 조치: nvidia-smi nvlink -gt로 데이터가 실제로 흐르는지 보고, 안 흐른다면 포트 설정이나 인피니밴드 매핑을 의심해야 합니다.

### 3. "공유 메모리 폭발" (System 문제) ###
* 지표 변화: 학습이 잘 되다가 갑자기 Bus error와 함께 프로세스가 죽어버립니다.
* 결정적 힌트: df -h /dev/shm이 100%를 찍고 있습니다.
* 조치: sizeLimit을 늘리거나, 데이터 로더에서 불필요한 메모리 복사가 일어나는지 체크해야 합니다.

### 4. GPU 온도 ###
* 만약 온도가 80°C를 넘어가기 시작하면 GPU가 스스로 속도를 줄이는 Thermal Throttling이 발생합니다.
* 이때는 GPU-Util은 100%인데 학습 속도만 느려지는 아주 교활한 병목이 생깁니다. (쿨링 팬 속도나 에어컨 가동 상태 확인 필수)
