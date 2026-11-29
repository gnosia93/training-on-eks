
`MFU(Model FLOPs Utilization)` 는 GPU가 이론적으로 낼 수 있는 최대 연산 성능(Peak FLOPs) 대비, 실제 AI 모델 학습에 순수하게 사용된 연산량의 비율(%)을 뜻한다.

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

* NCCL Tests 실행:
  * 학습 코드 외부에서 nccl-tests(all_reduce_perf, all_to_all_perf)를 256 GPU 전체에 돌려 스펙 대비 실제 버스 대역폭(Bus Bandwidth)이 나오는지 확인.

* NCCL 환경 변수 및 토폴로지 확인:
  * NCCL_DEBUG=INFO를 켜고 로그에서 예상한 고속 네트워크(예: InfiniBand) 대신 느린 소켓(TCP/IP)으로 폴백(Fallback)되지 않았는지 확인.

## 3. 스트래글러(Straggler) 노드 및 하드웨어 이상 탐지(Hardware Fault Detection) ##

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

스케일 아웃에 맞춰 모델 및 데이터 분할 전략이 최적화되어 있는지 점검한다.

* Global Batch Size & Gradient Accumulation:
  * GPU 수가 늘어난 만큼 Global Batch Size가 충분히 커야 연산 비중이 높아진다.
  * 배치가 작다면 Gradient Accumulation을 늘려 통신 빈도를 줄인다.

* 3D 병렬화 비율 조정:
  * Tensor Parallelism (TP): 반드시 단일 노드 내(NVLink 연결, 보통 TP ≤ 8)로만 제한.
  * Pipeline Parallelism (PP): 노드 간 통신량은 적지만, 마이크로 배치(Micro-batch) 수가 충분하지 않으면 Pipeline Bubble(유휴 시간)이 커져 MFU가 급감.
  * FSDP / ZeRO: ZeRO-3(Full Shard)는 통신량이 많으므로, 모델이 메모리에 들어간다면 통신 오버헤드가 적은 ZeRO-1 또는 ZeRO-2(또는 Hybrid Sharding)로 내리는 것이 256 GPU 규모에서 훨씬 유리.

## 5. 데이터 로딩 및 체크포인트 I/O 병목 ##

* 데이터 로더:
   * 256개 프로세스가 동시에 스토리지(S3, NFS, Lustre 등)에 접근하면서 I/O 병목이 생길 수 있다.
   * 프로파일러에서 스텝 시작 전 DataLoader 대기 시간이 길다면 num_workers, prefetch_factor를 조정하거나 로컬 NVMe 캐싱을 고려.

* 동기화(Sync) 코드 제거:
   * 학습 루프 내에 torch.cuda.synchronize(), 로깅을 위한 불필요한 .item() 호출, 혹은 잦은 분산 체크포인트 저장이 섞여 있는지 확인








