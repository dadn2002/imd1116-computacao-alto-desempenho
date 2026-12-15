# High-Performance Computing Codebase Analysis (`job12` – `job19`)

* **Course / Context:** IMD1116 – Computação de Alto Desempenho II (NPAD cluster).
* **Source of truth:** `pdf/funny_name.html` (export containing the base `.c`/`.cu` sources and their execution logs/CSVs for jobs 12–19).
* **Scope of this document:** Exhaustive, code-level explanation of every base source file present in that export: `job12/job12.c`, `job13/job13.c`, `job14/job14.cu`, `job15/job15.cu`, `job16/job16.cu`, `job17/mpi_send.c`, `job17/mpi_bsend.c`, `job17/mpi_ssend.c`, `job17/mpi_rsend.c`, `job18/job18.cu`, `job19/job19.c`. Logs/CSVs are referenced only as evidence of what the code measures/produces.

---

## Summary Matrix

| Job / File | Domain / Algorithm | Parallel Paradigm | Key APIs / Directives | Hardware / Evidence (from logs) |
| :--- | :--- | :--- | :--- | :--- |
| `job12/job12.c` | 2D acoustic FDTD (`10000x5000`, `1000` steps) | OpenMP CPU shared memory + affinity sweep | `omp_get_wtime`, `omp_set_num_threads`, `#pragma omp parallel for collapse(2) schedule(static)` | `r1i0n0` (32 CPUs). Peak `~7.03x` at 16 threads (`~35.46 s` vs `~249 s` seq); 32 threads no gain (`~35.55 s`) due to memory-bandwidth saturation. |
| `job13/job13.c` | 2D acoustic FDTD (`3000x2000`, `4000` steps in source; log shows `2000x1000`, `5000`) | OpenMP GPU target offloading (naive vs optimized) | `#pragma omp target teams distribute parallel for collapse(2)`, `target data`, `target update`, `map(to/from/alloc)`, `if(use_gpu)` | `gpunode2` GPU 0. Naive `23.62 s` vs optimized `8.91 s` (`2.65x`). |
| `job14/job14.cu` | 2D acoustic FDTD (CLI sizes) | CUDA: Unified Memory vs Explicit Memory | `__host__ __device__`, `__global__`, `cudaMallocManaged`, `cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize`, `cudaGetLastError` | `gpunode2` (CUDA 12.6). Explicit faster: `46.34x` (500x500), `1.10x` (1000x1000), `1.12x` (2000x1000), `1.09x` (4000x2000). |
| `job15/job15.cu` | RGB box blur `51x51` (`5184x3888`) | CPU seq vs custom CUDA kernel vs NPP + CPU border | `__global__`, `cudaEvent_t`, `nppiFilterBox_8u_C3R`, `NppiSize/Point`, `stb_image` | `gpunode2`. MAE=0, max_diff=0. Best CUDA `32x16`: kernel `0.132 s`, total `0.493 s` (`249.83x` vs CPU `123.12 s`). NPP filter `0.057 s` but total `2.38 s`. |
| `job16/job16.cu` | Conditional vector op (`n=1K,1M,16M`) | CUDA grid-stride loop + Occupancy API | `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxPotentialBlockSize`, `cudaMalloc/Memcpy`, `cudaEvent_t` | A100-SXM4-80GB (CC 8.0, 108 SMs). 100% estimated occupancy for blocks 128–1024; kernel speedup ~78–88x at large `n`, but total dominated by H2D/D2H. |
| `job17/mpi_*.c` | Ping-pong RTT/bandwidth (`8 B`–`4 MiB`) | MPI point-to-point (4 modes) | `MPI_Send/Bsend/Ssend/Rsend`, `MPI_Recv/Irecv/Wait`, `MPI_Barrier`, `MPI_Wtime`, `MPI_Buffer_attach/detach` | `r2n45` (2 ranks). 4 MiB peaks: Send `20129 MB/s`, Bsend `11111 MB/s`, Ssend `20401 MB/s`, Rsend `19806 MB/s`. |
| `job18/job18.cu` | Multi-source 2D FDTD ensemble (`500x500`, `1000` steps, 4–64 sources) | Hybrid MPI master-worker + multi-GPU CUDA | `MPI_Send/Recv` (`MPI_ANY_SOURCE`), `MPI_Barrier/Wtime/Abort`, `cudaSetDevice`, `cudaMalloc/Memcpy/Memset` | `gpunode2`, 1 master + 2 workers on 2x A100. 64 sources: `0.415 s` total; workers got 30/34 tasks (dynamic balance). |
| `job19/job19.c` | Dense $y=Ax$ (512–4096) | MPI row-block collectives + node topology | `MPI_Comm_split_type(SHARED)`, `MPI_Bcast/Scatter/Gather/Reduce(MAX)`, `MPI_Wtime/Barrier` | `r2n00/r2n01` (2 nodes). max_error `0`. Speedup `<1` for tested sizes (communication/latency dominates low arithmetic intensity). |

---

## 1. `job12/job12.c` — 2D Acoustic Wave (FDTD) with OpenMP CPU Threads

### What the program models
A 2D scalar acoustic wave propagated by explicit second-order finite differences in space and time (FDTD). The medium is homogeneous (`VELOCIDADE = 2000.0 m/s`). A Ricker wavelet is injected at a source point each time step; an optional receiver trace and wavefield snapshots can be written. The code's main goal is to measure sequential vs multi-threaded CPU performance and compute speedup/efficiency.

### Compile-time constants (the "model" baked into the binary)
- Grid: `NX=10000` (x), `NZ=5000` (z) => `50,000,000` points per field.
- Time: `NT=1000` steps, `DT=0.001 s`.
- Space: `DX=10.0`, `DZ=10.0` (meters).
- Physics: `VELOCIDADE=2000.0`.
- Source/receiver: `SX=100,SZ=50` (injection index `SZ*NX+SX`), `RX=150,RZ=50`.
- `PI` defined manually (`3.14159265358979323846`) for the Ricker formula.

Memory footprint implication: 4 arrays (`vel`, `u`, `u_old`, `u_new`) of `double` over `NX*NZ` points = `4 * 50,000,000 * 8 bytes = 1.6 GB`. This dominates performance (memory-bound stencil).

### Data layout
All 2D fields are flattened into 1D row-major arrays indexed as `id = iz * NX + ix` (row = `iz`, column = `ix`). This makes `ix±1` contiguous neighbors and `iz±1` neighbors strided by `NX` doubles (80 kB stride here) — important for cache/TLB behavior.

### Function-by-function

#### `double get_time_sec(void)`
- **Code:** `return omp_get_wtime();`
- **Why:** `omp_get_wtime()` returns wall-clock time in seconds as a double, portable across OpenMP implementations. Correct for parallel timing (unlike `clock()`, which sums CPU time over threads and can over-report).

#### `double ricker(double t, double f0)`
- **Math:** Ricker (Mexican-hat) wavelet: `t0 = 1/f0`; `x = PI*f0*(t-t0)`; returns `(1 - 2*x*x) * exp(-x*x)`. Centered at `t0`, peak frequency `f0` (passed as `20.0 Hz`).
- **Role:** Provides the time-varying source signature injected into `u_new` at the source cell.

#### `void inicializa_modelo(double *vel)`
- **Code:** `#pragma omp parallel for collapse(2) schedule(static)` over `iz in [0,NZ), ix in [0,NX)` sets `vel[iz*NX+ix] = VELOCIDADE`.
- **Why `parallel for`:** independent writes, trivially data-parallel.
- **Why `collapse(2)`:** merges the `5,000 x 10,000` nest into one 50M-iteration space, giving the scheduler enough granularity to balance across 1–32 threads without serializing on the outer loop.
- **Why `schedule(static)`:** uniform work per iteration, no runtime scheduling overhead; also yields deterministic contiguous chunks which support first-touch NUMA placement (pages are physically allocated on the NUMA node of the thread that first writes them).

#### `void salva_binario(const char *nome, double *campo)`
- **Code:** Opens file in binary write (`"wb"`), checks for `NULL` (perror+exit on failure), `fwrite(campo, sizeof(double), NX*NZ, fp)`, closes.
- **Role:** Dumps a full wavefield snapshot. Called only when `salvar_arquivos` is true (and in this program's `main` runs use `salvar_arquivos=0`). Note: writes `NX*NZ` doubles per call — very expensive if enabled.

#### `double run_simulation(int num_threads, int salvar_arquivos)`
This is the core: allocates state, runs NT time steps, returns elapsed seconds.

1. **Allocation:**
   - `vel = malloc(NX*NZ*sizeof(double))` (uninitialized, then filled).
   - `u, u_old, u_new = calloc(NX*NZ, sizeof(double))` (zero-initialized). Zeroing matters: it enforces zero initial displacement/velocity and provides zero Dirichlet-like boundary values at the domain edges (edges are never updated).
   - Null-checks all four; exits on failure.

2. **Initialization:** `inicializa_modelo(vel)` (parallel).

3. **Optional receiver file:** opens `receiver.dat` only if `salvar_arquivos` is set.

4. **Constants:** `f0=20.0`, `dt2 = DT*DT` (hoisted out of loops).

5. **Thread control:** `if (num_threads > 0) omp_set_num_threads(num_threads);` — allows the same compiled binary to run the sequential baseline (1) and parallel sweeps (1..32) by programmatically setting the team size. (The `>0` guard is defensive; `main` always passes >=1.)

6. **Timing start:** `start_time = get_time_sec();`

7. **Time loop `for (int it = 0; it < NT; it++)`:** strictly sequential (time dependency: step `it` needs fields from `it` and `it-1`).
   - `t = it * DT`.
   - **Stencil kernel (parallelized):**
     ```c
     #pragma omp parallel for collapse(2) schedule(static)
     for (int iz = 1; iz < NZ - 1; iz++)
       for (int ix = 1; ix < NX - 1; ix++) {
         int id = iz * NX + ix;
         double d2udx2 = (u[id + 1] - 2.0*u[id] + u[id - 1]) / (DX*DX);
         double d2udz2 = (u[id + NX] - 2.0*u[id] + u[id - NX]) / (DZ*DZ);
         u_new[id] = 2.0*u[id] - u_old[id] + vel[id]*vel[id]*dt2*(d2udx2 + d2udz2);
       }
     ```
     - **Discretization:** 2nd-order central differences for $\partial^2 u/\partial x^2$ and $\partial^2 u/\partial z^2$; leapfrog/explicit time update: $u^{n+1} = 2u^n - u^{n-1} + v^2 dt^2 (\nabla^2 u^n)$.
     - **Bounds `1 .. N-2`:** avoids out-of-range neighbor access; leaves a 1-cell zero boundary (absorbing/boundary not modeled — fixed zero).
     - **Why `collapse(2)`:** exposes `4998 * 9998 ≈ 49.97M` independent iterations per time step.
     - **Why `schedule(static)`:** each point does identical work (same flops/memory accesses), so static partitioning has near-zero imbalance and minimal overhead.
     - **Data race safety:** each thread writes a unique `u_new[id]`; reads `u`, `u_old`, `vel` only (read-only during the kernel). No race.
   - **Source injection (serial):** `int source_id = SZ * NX + SX; u_new[source_id] += ricker(t, f0);` — single point, done outside the parallel region to avoid a race and because it's O(1).
   - **Optional output (serial):** if saving, appends `t u_new[receiver_id]` to `receiver.dat` and writes a full `wavefield_%04d.bin` snapshot. Serial to keep file ordering deterministic and avoid concurrent file writes.
   - **Pointer rotation (serial):** `tmp=u_old; u_old=u; u=u_new; u_new=tmp;` — O(1) pointer swap instead of copying 400 MB per step. After swap, the "new" buffer holds stale data but every interior point is overwritten next iteration (boundaries remain zero from initial calloc and are never touched).

8. **Timing end / cleanup:** closes receiver if open, `free`s all four arrays, returns `end_time - start_time`.

#### `void hardcoded_explanation(void)`
- Empty function. Placeholder (likely for instructor notes); called by `main` but does nothing.

#### `int main()`
- Prints grid info.
- **Baseline:** `double time_seq = run_simulation(1, 0);` (1 thread, no file I/O).
- Prints a formatted results table header.
- **Sweep:** `for (int nt = 1; nt <= 32; nt *= 2)` runs `run_simulation(nt, 0)`, computes `speedup = time_seq / time_par` (guarded by `time_par > 0`) and `eficiencia = speedup / nt`, prints each row.
- Calls `hardcoded_explanation()` and returns 0.

### What the log (`job12/data/output_2209993.log`) shows about this code's behavior
- Ran on `r1i0n0.npad.internal`, 32 CPUs allocated, repeated the whole sweep under 4 `OMP_PROC_BIND` settings (`false,true,close,spread`) — the binding was controlled by the job script/environment (the C code itself does not set proc_bind).
- Results are consistent across bindings: ~1.0x (1t), ~1.85–1.90x (2t), ~3.5x (4t), ~5.8–5.9x (8t), ~7.0x (16t), ~7.0x (32t, except `true` showed 6.16x/40.48s noise). 
- **Interpretation grounded in code:** each time step reads 3 fields and writes 1 field over 50M points (≈1.6 GB working set, streamed 1000 times) with only a few flops per point — the stencil is memory-bandwidth bound, so scaling saturates well before 32 cores; affinity makes little difference because the bottleneck is DRAM bandwidth, not cache locality across sockets.

---
## 2. `job13/job13.c` — 2D Acoustic Wave (FDTD) with OpenMP GPU Target Offloading

### What the program models
Same physics/numerics as job12 (2D acoustic FDTD, Ricker source, homogeneous velocity) but the compute target is a GPU via OpenMP `target` directives. The program implements two versions to contrast **naive per-iteration mapping** vs **persistent device data**.

### Constants / configuration (as in source)
- `NX=3000, NZ=2000, NT=4000` (so `total_points = 6,000,000`).
- `DX=10, DZ=10, DT=0.001, VELOCIDADE=2000, SX=100,SZ=50, RX=150,RZ=50, f0=20.0`.
- **Note (source vs log):** the source hardcodes `3000x2000, 4000` steps, but `job13/data/output_2210013.log` reports `Malha: 2000 x 1000 | Passos: 5000` and the same 23.62s/8.91s result. This indicates the logged binary was built from a variant with different macros (or the log corresponds to a different build); the code structure/logic explained here is exactly the one in the export.

### Function-by-function

#### `get_time_sec`, `ricker`, `inicializa_modelo`, `salva_binario`
Identical in purpose to job12:
- `get_time_sec()` -> `omp_get_wtime()`.
- `ricker(t,f0)` same formula.
- `inicializa_modelo` parallelized on CPU with `#pragma omp parallel for collapse(2) schedule(static)`.
- `salva_binario` writes `NX*NZ` doubles (`fwrite` binary).

#### `run_simulation_gpu_nao_otimizada(int salvar_arquivos)` (naive offload)
1. **Host allocation:** `malloc`/`calloc` for `vel,u,u_old,u_new` (zeroed states). Null-check exits.
2. **Host init:** `inicializa_modelo(vel)`; optional `receiver.dat`.
3. `f0=20.0; dt2=DT*DT; total_points=(long)NX*NZ;` start timer.
4. **Time loop `it < NT` (sequential in time):**
   - `t = it*DT;`
   - `int use_gpu = (total_points > 5000) ? 1 : 0;` — heuristic guard: only offload when the grid is large enough to amortize launch/transfer overhead.
   - **Offloaded kernel, mapped per iteration:**
     ```c
     #pragma omp target teams distribute parallel for collapse(2) if(use_gpu)
       map(to: vel[0:total_points], u[0:total_points], u_old[0:total_points])
       map(from: u_new[0:total_points])
     for (iz=1..NZ-2) for (ix=1..NX-2) { ... stencil ... }
     ```
     - `target`: offload enclosed region to default device.
     - `teams distribute parallel for`: creates league of teams (thread blocks) and distributes iterations across teams and threads — the GPU execution model.
     - `collapse(2)`: exposes the 2D interior as one iteration space.
     - `if(use_gpu)`: falls back to host execution when false.
     - `map(to: vel,u,u_old)`: copies these 3 arrays host->device **every iteration**.
     - `map(from: u_new)`: copies `u_new` device->host **every iteration**. (Total 4 full-array transfers per step — the deliberate inefficiency.)
   - **Source injection:** on host: `u_new[source_id] += ricker(t,f0);` (works because `u_new` was just mapped back).
   - **Optional save:** writes receiver/snapshot using host `u_new`.
   - **Pointer swap on host:** swaps `u_old,u,u_new` pointers.
5. Cleanup/free, return elapsed.

**Why it is slow:** for 6M points, each step moves `4 * 6,000,000 * 8 = 192 MB` over PCIe/NVLink-mapped path (plus launch overhead) while doing relatively few flops — completely transfer-bound.

#### `run_simulation_gpu_otimizada(int salvar_arquivos)` (persistent device data)
1. Same allocation/init. Computes `total_points`, `use_gpu` once.
2. **Persistent data region:**
   ```c
   #pragma omp target data if(use_gpu) map(to: vel[0:total_points])
       map(alloc: u[0:total_points], u_old[0:total_points], u_new[0:total_points])
   {  for each time step ... }
   ```
   - `map(to: vel[...])`: copy `vel` to device once on region entry (and it never changes) — no copy back.
   - `map(alloc: u,u_old,u_new)`: allocate device storage once (no initial host->device copy of their contents; they start as device-resident buffers). Lifetime spans the whole time loop.
3. **Per-step kernel (no map clauses):**
   ```c
   #pragma omp target teams distribute parallel for collapse(2) if(use_gpu)
   ```
   Operates directly on the device-resident arrays already mapped by `target data`.
4. **Source injection (point update, not full-array copy):**
   - `#pragma omp target update from(u_new[source_id]) if(use_gpu)` — brings just the single source element to host.
   - Host computes `u_new[source_id] += ricker(t,f0);`
   - `#pragma omp target update to(u_new[source_id]) if(use_gpu)` — writes just that element back.
   This preserves correctness (Ricker evaluated on host, same as naive version) while transferring 8 bytes instead of ~48 MB for `u_new`.
5. **Optional save:** `#pragma omp target update from(u_new[0:total_points]) if(use_gpu)` pulls the full field only when actually saving — correct but expensive (and only on save steps).
6. **Pointer swap + device pointer sync:**
   - Swaps host pointers `u_old,u,u_new`.
   - `#pragma omp target update to(u[0:total_points], u_old[0:total_points]) if(use_gpu)` copies the swapped-in arrays to device so device names `u`/`u_old` hold the right time levels.
   - **Subtlety/cost:** this copies 2 full arrays per step (96 MB/step for 6M points). It is still cheaper than the naive version (which mapped 3 `to` + 1 `from` = 4 full arrays per step and also mapped `vel` every time). A more advanced variant would swap device pointers via `is_device_ptr`/`use_device_ptr`, but this code keeps a simple, explicit mapping model.

#### `main()`
- Prints grid info and a header.
- Runs `run_simulation_gpu_nao_otimizada(0)` then `run_simulation_gpu_otimizada(0)` (no file saving).
- Prints both times and `time_nao_otimizada / time_otimizada`.

### Log evidence (`job13/data/output_2210013.log`)
- `gpunode2.npad.internal`, GPU 0. Non-optimized 23.619590 s, optimized 8.909780 s, speedup 2.65x — consistent with eliminating per-iteration full-array transfers of `vel` and reducing transfer volume, though the remaining `target update to(u,u_old)` per step keeps it from being even faster.

---

## 3. `job14/job14.cu` — 2D Acoustic Wave (FDTD) in CUDA (Unified vs Explicit Memory)

### What the program models
Same 2D acoustic FDTD as jobs 12/13, but implemented in CUDA C++. The point is to compare **Unified Memory** (`cudaMallocManaged`, page-migration model) against **explicit device memory** (`cudaMalloc` + `cudaMemcpy` + device-side pointer swaps).

### Constants / macros
- Defaults: `NX=2000, NZ=1000, NT=5000` (overridden by CLI). `DX/DZ/DT/VELOCIDADE/SX/SZ/RX/RZ/PI` as before.
- `CHECK_CUDA(call)` macro: executes a CUDA runtime call, checks `cudaSuccess`, prints `file:line` + `cudaGetErrorString`, and `exit(EXIT_FAILURE)`. Wrapped in `do{...}while(0)` for safe statement use. Used after allocations, copies, kernel launches (`cudaGetLastError`), and syncs.

### Function-by-function

#### `__host__ __device__ double ricker(double t, double f0)`
- Same formula. Dual compilation attribute means one definition is callable from host code and from device kernels (used by `inject_source_kernel` on device).

#### `double get_time_sec(void)`
- Uses POSIX `clock_gettime(CLOCK_MONOTONIC, &ts)` -> seconds as double. Monotonic clock is immune to wall-clock adjustments; appropriate for benchmarking.

#### `__global__ void wave_kernel(const double *vel, const double *u, const double *u_old, double *u_new, int nx, int nz, double dx, double dz, double dt)`
- **Thread mapping:** `ix = blockIdx.x*blockDim.x + threadIdx.x; iz = blockIdx.y*blockDim.y + threadIdx.y;` (2D grid).
- **Guard:** `if (ix >= 1 && ix < nx-1 && iz >= 1 && iz < nz-1)` — only interior points; also protects against over-launched threads when grid dims don't divide evenly.
- **Stencil:** computes `id = iz*nx+ix`, `dt2=dt*dt`, second derivatives `d2udx2`, `d2udz2` from `u` (current) using neighbors `id±1` and `id±nx`, then writes `u_new[id] = 2*u[id] - u_old[id] + vel[id]*vel[id]*dt2*(d2udx2+d2udz2)`.
- **Why 2D kernel:** maps naturally to the 2D domain; neighboring threads in x (warp-contiguous threadIdx.x) access contiguous `ix` elements, giving coalesced global memory accesses for the dominant `id±1`/`id` loads/stores.

#### `__global__ void inject_source_kernel(double *u_new, int source_id, double t, double f0)`
- Guard `if (threadIdx.x == 0 && blockIdx.x == 0)` makes a single thread perform `u_new[source_id] += ricker(t,f0)`.
- **Why a kernel (not a host write):** in the explicit-memory version `u_new` lives in device memory; a host-side write would require a copy or unified access. Launching a 1-thread kernel keeps the whole time loop device-resident. Overhead is negligible next to the wave kernel (and it's 1 launch per step).

#### `void inicializa_modelo(double *vel, int nx, int nz)`
- CPU-side nested loop sets every `vel[iz*nx+ix] = VELOCIDADE`. (Serial; cheap relative to simulation.)

#### `double run_simulation_unified_memory(int nx, int nz, int nt, int salvar_arquivos, double *time_transfer_out)`
1. **Allocation (timed as "transfer/setup" overhead):**
   - `bytes = (size_t)nx*nz*sizeof(double)`. Allocates `vel,u,u_old,u_new` with `cudaMallocManaged` — one pointer accessible from CPU and GPU; physical pages migrate on demand.
   - Initializes `vel` on CPU (`inicializa_modelo`) and zeroes `u,u_old,u_new` in a CPU loop over `total_points`.
   - Records `*time_transfer_out = t_trans_end - t_trans_start` (includes managed allocations + CPU initialization; actual page migrations happen later on first GPU/CPU touch but the allocation/first-touch cost is partly captured here).
2. **Launch config:** `dim3 block(16,16)` (256 threads/block, 8 warps) and `dim3 grid((nx+block.x-1)/block.x, (nz+block.y-1)/block.y)` — ceiling division ensures full coverage.
3. **Time loop:** for each `it`, computes `t=it*DT`; launches `wave_kernel<<<grid,block>>>(...)`; launches `inject_source_kernel<<<1,1>>>(...)`; checks `cudaGetLastError()` (catches async launch/config errors). Then swaps pointers `u_old,u,u_new` (host pointer variables; the device uses the pointers passed by value per launch — swapping host pointers means next launch receives swapped addresses, which is correct).
4. **Sync + cleanup:** `cudaDeviceSynchronize()` waits for all queued kernels (needed for correct timing and before free). Frees managed allocations with `cudaFree`. Returns compute elapsed (start before loop to after sync).

**Note:** `salvar_arquivos` is unused (no I/O). The function name/param keeps a consistent interface.

#### `double run_simulation_explicit_memory(int nx, int nz, int nt, int salvar_arquivos, double *time_transfer_out)`
1. **Host allocation:** `malloc`/`calloc` for `h_vel,h_u,h_u_old,h_u_new`; initializes `h_vel`.
2. **Device allocation:** `cudaMalloc` for `d_vel,d_u,d_u_old,d_u_new` (device-only).
3. **H2D transfer (timed):** four `cudaMemcpy(..., cudaMemcpyHostToDevice)` for vel,u,u_old,u_new. `*time_transfer_out` accumulates this plus the final D2H.
4. **Launch config:** same `16x16` block/grid.
5. **Time loop:** launches `wave_kernel<<<grid,block>>>` then `inject_source_kernel<<<1,1>>>`; **no `cudaGetLastError()` and no per-iteration memcpy**. Swaps device pointers (`d_u_old,d_u,d_u_new`) — pure host-side pointer variable swaps; no data movement.
6. **Sync:** `cudaDeviceSynchronize()`.
7. **D2H transfer (timed):** copies `d_u` back to `h_u` (`cudaMemcpyDeviceToHost`) — only the final field, since no intermediate results were needed on host.
8. **Cleanup:** frees host (`free`) and device (`cudaFree`) buffers. Returns compute elapsed.

**Why explicit is faster:** data is resident on GPU for the whole NT loop; no page faults/migrations; only 4 H2D + 1 D2H total. Unified memory incurs page migration overhead (especially visible on the small grid where migration dominates).

#### `int main(int argc, char **argv)`
- Parses `nx,nz,nt` from CLI (defaults to macros).
- Prints config.
- Runs unified then explicit, passing `&t_trans_um`/`&t_trans_exp`.
- Reports both times (compute) and transfer overheads, and relative ratio `time_um / time_exp`.

### Log evidence (`job14/data/output_2216516.log`)
- `gpunode2`, CUDA 12.6. Four experiments:
  - `500x500,1000`: UM 0.527652 s (overhead 0.409300 s) vs explicit 0.011386 s (H2D+D2H 0.002610 s) => 46.34x. UM is dominated by migration/setup.
  - `1000x1000,5000`: 0.142174 vs 0.129162 s => 1.10x.
  - `2000x1000,5000`: 0.273423 vs 0.243458 s => 1.12x.
  - `4000x2000,5000`: 0.940860 vs 0.861788 s => 1.09x.
- **Interpretation:** as problem size grows, compute dominates and migration is amortized, but explicit still wins by ~9–12% because it avoids fault-driven migration and keeps control deterministic.

---

## 4. `job15/job15.cu` — 2D Box Blur (51x51) on an RGB Image: CPU vs CUDA vs NPP

### What the program does
Loads an image, forces it to 3-channel RGB, applies a `51x51` box blur (radius 25) three ways (sequential CPU reference, custom CUDA kernel, NVIDIA NPP filter + CPU border fix), validates numerical equality against the CPU reference, saves three JPEG outputs, and prints timing/CSV metrics.

### Key constants / dependencies
- `BLUR_RADIUS=25`, `BLUR_SIZE = 2*BLUR_RADIUS+1 = 51`.
- Includes CUDA runtime and NPP (`npp.h`). Uses STB single-header libraries (`stb_image.h`, `stb_image_write.h`) with `STB_IMAGE_IMPLEMENTATION` / `STB_IMAGE_WRITE_IMPLEMENTATION` defined in this translation unit.
- Timing helper: `seconds(a,b)` using `std::chrono::steady_clock` (host wall clock).

### Border-handling rule (critical for correctness)
"Only existing pixels enter the sum; the count varies at borders" (explicitly stated in code comment). For each output pixel/channel, sum over `dy,dx in [-25,25]` but skip neighbors whose `(ny,nx)` fall outside the image; divide by actual `count`. This is *not* zero-padding and *not* clamping — it's a variable-denominator average. All three implementations must match this rule.

### Function-by-function

#### `blur_sequential(const unsigned char *src, unsigned char *dst, int width, int height, int channels)`
- Triple nested loop over `y`, `x`, `c` (channels). For each, accumulates `unsigned int sum,count` over the 51x51 window, skipping out-of-bounds with `continue`. Writes `(unsigned char)(sum / count)`.
- **Indexing:** interleaved RGB, `((size_t)ny * width + nx) * channels + c`. Cast to `size_t` prevents 32-bit overflow on large images.
- **Role:** golden reference for correctness/MAE.

#### `__global__ void blur_kernel(const unsigned char *src, unsigned char *dst, int width, int height, int channels)`
- **Mapping:** `x = blockIdx.x*blockDim.x + threadIdx.x; y = blockIdx.y*blockDim.y + threadIdx.y;` one thread per pixel. Bounds guard `if (x>=width || y>=height) return;`.
- **Work per thread:** loops `c` over channels and `dy,dx` over the window, same bounds checks and variable `count` as CPU. Writes `dst[((size_t)y*width+x)*channels + c] = (unsigned char)(sum/count)`.
- **Why per-pixel thread, loop over channels:** keeps one thread responsible for all 3 channels of a pixel (good locality for the output pixel, simple mapping); avoids a 3D grid. The window reads are the same spatial neighborhood for each channel but different `c` offsets.
- **Memory access pattern:** for each output pixel, reads up to `51*51` neighbor positions * 3 channels = 7803 byte loads (scattered in y by row stride, contiguous-ish in x). No shared-memory tiling is used (simple/global-memory version) — correctness/clarity over maximum optimization.

#### `blur_edges_cpu(const unsigned char *src, unsigned char *dst, int width, int height, int channels)`
- Iterates all pixels but `continue`s (skips) pixels whose full 51x51 window fits inside the image (`x >= RADIUS && x < width-RADIUS && y >= RADIUS && y < height-RADIUS`). For border pixels, computes the same variable-count box blur.
- **Why it exists:** NPP box filter is applied only to an interior ROI where the mask fits entirely; the outer 25-pixel border is completed on CPU to match the original border rule exactly.

#### `compare_images(const unsigned char *ref, const unsigned char *test, size_t n, const char *label)`
- Computes per-byte absolute difference over `n` values: accumulates `abs_sum` (`unsigned long long`), counts `different`, tracks `max_diff`. Prints MAE (`abs_sum/n`), max diff, differing count.
- **Why:** validates that GPU/NPP results are numerically identical (or quantifies error) vs the sequential reference.

#### `run_cuda(...)` (custom CUDA path)
- Allocates device buffers `d_src,d_dst` (`cudaMalloc`), copies input H2D.
- Configures 2D `block(block_x,block_y)`, `grid(ceil(width/block_x), ceil(height/block_y))`.
- **Timing:** creates CUDA events, records `start`, launches `blur_kernel<<<grid,block>>>`, calls `cudaGetLastError()` (launch error check), records `stop`, `cudaEventSynchronize(stop)`, `cudaEventElapsedTime(&ms,start,stop)`. Sets `*kernel_s = ms/1000.0`.
- Copies result D2H into `h_dst`. Destroys events, frees device memory.
- Note: `*total_s` is set to 0 inside (caller overwrites with end-to-end chrono around `run_cuda`).

#### `run_npp_rgb(const unsigned char *h_src, unsigned char *h_dst, int width, int height, double *filter_s, double *total_s)`
- **Setup:** allocates `d_src,d_dst` (size `width*height*3`), H2D copy of source, then `cudaMemcpyDeviceToDevice` to initialize `d_dst = d_src` (so border area already contains original pixels before CPU overwrites border with blurred values).
- **Interior ROI:** `inner_w = width - 2*BLUR_RADIUS; inner_h = height - 2*BLUR_RADIUS;` (only where 51x51 fits fully). If positive:
  - `NppiSize roi={inner_w,inner_h}`, `mask={BLUR_SIZE,BLUR_SIZE}`, `anchor={BLUR_RADIUS,BLUR_RADIUS}` (anchor = mask center, so output aligns with source center).
  - `offset = ((size_t)BLUR_RADIUS * width + BLUR_RADIUS) * channels` — byte offset to pixel (25,25), the first valid center.
  - Times `nppiFilterBox_8u_C3R(d_src+offset, step, d_dst+offset, step, roi, mask, anchor)` with CUDA events. `step = width*3` bytes per row.
- **Border completion:** copies `d_dst` D2H to `h_dst`, then calls `blur_edges_cpu(h_src, h_dst, ...)` on host to recompute border pixels with the reference's variable-denominator rule.
- Frees device buffers.

**Why this hybrid:** NPP's box filter is highly optimized (vectorized/shared-memory internally). But NPP border modes differ from this code's "count only valid pixels" rule; doing interior with NPP and border with the exact CPU rule yields a result that matches the reference exactly (MAE 0).

#### `main(int argc, char **argv)`
- **Args:** `input_image output_prefix [block_x=16] [block_y=16]`. Validates arg count and block dims (`>0` and `block_x*block_y <= 1024` — CUDA threads-per-block limit).
- **Load:** `stbi_load(..., 3)` forces RGB (3 channels) regardless of source; this matches `nppiFilterBox_8u_C3R` (C3 = 3-channel). Fails cleanly on load/alloc errors.
- Allocates `seq`, `cuda_out`, `npp_out` host buffers.
- **Sequential:** chrono around `blur_sequential` -> `seq_s`.
- **CUDA:** chrono around `run_cuda` -> `cuda_total_s` (end-to-end incl. alloc/copies); kernel time comes from events inside. Prints times, compares vs seq.
- **NPP:** chrono around `run_npp_rgb` -> `npp_total_s`; compares vs seq.
- Prints speedups (`seq/cuda_total`, `seq/npp_total`).
- Saves `*_sequential.jpg`, `*_cuda.jpg`, `*_npp.jpg` via `stbi_write_jpg(..., quality 95)`.
- Prints a CSV line; frees memory.

### Log / CSV evidence (`job15/data/output_2278612.log`, `results_2278612.csv`)
- Image `5184x3888`, 3 channels, box 51x51. CUDA 12.6 on `gpunode2`. (STB warnings are compile-time library warnings, not runtime errors.)
- Sequential CPU: ~123.116 s.
- CUDA blocks tested (kernel / total / speedup): `8x8` 0.3757s/0.7347s/167.6x; `16x16` 0.1373s/0.5117s/240.6x; `32x8` 0.2125s/0.8091s/152.2x; `32x16` 0.1320s/0.4928s/249.8x.
- NPP: filter ~0.0572–0.1875s but total ~2.37–2.50s (49–52x). Validation: `MAE=0.000000 | max_diff=0 | pixels_canais_diferentes=0/60466176` for both CUDA and NPP.
- **Interpretation:** custom CUDA total is best because everything stays on GPU in one pass. NPP's filter itself is very fast, but `run_npp_rgb` does extra D2D copy (`cudaMemcpyDeviceToDevice`), D2H, then a CPU border pass over a 5184x3888 image — that border/transfer overhead dominates total time.

---

## 5. `job16/job16.cu` — Conditional Vector Operation with Grid-Stride Loop & Occupancy API

### What the program does
Computes a conditional element-wise vector operation on `float` arrays `A,B -> C`:
- even index (`(i & 1u) == 0u`): `C[i] = 2*A[i] + B[i]`
- odd index: `C[i] = A[i] + 3*B[i]`

It validates GPU output against a CPU reference, benchmarks CPU vs GPU (H2D, kernel, D2H) for multiple vector sizes and block sizes, and uses the CUDA Occupancy API to size the grid to the hardware's resident capacity.

### Function-by-function / component analysis

#### `__global__ void vector_sum_kernel(const float* A, const float* B, float* C, size_t n)`
- **Indexing:** `i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; stride = (size_t)blockDim.x * gridDim.x;`
- **Grid-stride loop:** `for (; i < n; i += stride) { ... }`
  - **Why:** decouples total work `n` from grid size. A grid sized to "fill the SMs" can process any `n` (even >> grid capacity) by having each thread iterate. Also allows capping grid to occupancy (see below) without leaving elements unprocessed.
- **Branch:** even/odd via bit test `(i & 1u)` — cheap; introduces warp-level divergence pattern (alternating lanes) to exercise predication/memory behavior, though the workload is memory-bound.
- **Memory:** reads `A[i], B[i]`, writes `C[i]` — contiguous, coalesced accesses.

#### `seconds_since(start)`
- Uses `std::chrono::steady_clock::now() - start` in seconds (double). Used for CPU reference timing.

#### `iterations_for(size_t n)`
- Returns repetition count for kernel averaging: `n <= 2^10 -> 2000`, `n <= 2^20 -> 200`, else `30`. Smaller inputs need more repetitions for stable microsecond-scale timing.

#### `cpu_reference(A,B,C,elapsed)`
- Plain loop over `n` computing the same even/odd formula. Times with `seconds_since`. Stores into `C` (reference vector).

#### `ConfigResult` struct
Holds per-configuration metrics: block, grid, active_blocks_per_sm, occupancy_percent, kernel/h2d/d2h/total seconds, max_error, correct.

#### `run_configuration(A,B,reference, block_size, prop, iterations)`
1. **Device alloc:** `cudaMalloc` for `dA,dB,dC` (`n*sizeof(float)`).
2. **Occupancy query:** `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, vector_sum_kernel, block_size, 0)` — asks CUDA how many blocks of this kernel/block_size fit per SM given register/shared-mem limits (dynamic shared mem = 0).
3. **Grid sizing:**
   - `needed_blocks = ceil(n / block_size)` (enough to cover `n` once).
   - `occupancy_grid = prop.multiProcessorCount * active_blocks` (blocks to fully populate all SMs once).
   - `grid_size = min(needed_blocks, occupancy_grid)`, clamped to `>=1` and `<= prop.maxGridSize[0]`.
   - **Why:** caps launches to SM-resident capacity when the problem is large (avoids extra block scheduling overhead) while still covering small `n`. Correctness is preserved by the grid-stride loop.
4. **Events:** creates `start/stop` for timing.
5. **H2D:** record-start, `cudaMemcpy` A and B HostToDevice, record-stop/sync/elapsed -> `h2d_ms`.
6. **Warmup:** one kernel launch + `cudaDeviceSynchronize()` (excluded from measurement) to absorb JIT/module/context warm effects.
7. **Kernel timing:** record-start, launch kernel `iterations` times in a loop, record-stop/sync/elapsed; `kernel_seconds = (total_ms/1000)/iterations`.
8. **D2H:** copy `dC` back, timed.
9. **Validation:** compares `output[i]` vs `reference[i]` (float output vs float reference computed on CPU in same type) with `max_error = max(|out-ref|)`, `correct = (max_error <= 1e-5)`.
10. **Occupancy metric:** `occupancy_percent = 100.0 * active_blocks * block_size / prop.maxThreadsPerMultiProcessor` (theoretical occupancy based on active blocks * threads per SM limit).
11. **Cleanup:** destroys events, frees device memory. Returns result.

#### `main(int argc, char** argv)`
- **Sizes:** default `2^10 (1024), 2^20 (1,048,576), 2^24 (16,777,216)`. If CLI args given, parses them as `unsigned long long` sizes (validates).
- **Device info:** `cudaGetDevice` + `cudaGetDeviceProperties`.
- **Auto block suggestion:** `cudaOccupancyMaxPotentialBlockSize(&auto_min_grid, &auto_block, vector_sum_kernel, 0, 0)`; clamps/aligns `auto_block` to warp multiple within `[warpSize, maxThreadsPerBlock]`.
- Prints device/occupancy metadata.
- Opens `data/job16_results.csv` (writes header).
- **Block sweep:** `{128,256,512,1024}` plus `auto_block` if not already present.
- For each `n`: allocates `A,B,reference` (`std::vector<float>`), fills A/B with deterministic Mersenne Twister (`mt19937` seed 12345) uniform floats in `[-100,100]`; computes CPU reference; for each block (<= maxThreadsPerBlock) runs `run_configuration` (iterations from `iterations_for`), prints and appends CSV row, aborts on validation failure.
- Closes CSV.

### Log / CSV evidence (`job16/data/job16_2278643.log`, `job16_results.csv`)
- **Hardware:** `gpunode2`, NVIDIA A100-SXM4-80GB, CC 8.0, 108 SMs, warp 32, max 1024 threads/block, 2048 max threads/SM. Suggested block = 1024.
- **Occupancy:** all tested blocks (128/256/512/1024) give 100% estimated occupancy (16/8/4/2 active blocks per SM) — kernel is lightweight (no shared mem, low register pressure).
- **n=1024:** CPU 0.621 us; kernel ~2.81–2.97 us; total ~33–47 us (dominated by H2D ~20–32 us + D2H ~10 us + launch overhead) — GPU slower overall.
- **n=1,048,576:** CPU 0.532 ms; kernel ~6.0–6.54 us (~81–88x vs CPU compute); total ~0.877–0.928 ms (H2D ~0.66–0.71 ms, D2H ~0.21 ms dominate).
- **n=16,777,216:** CPU 10.594 ms; kernel ~0.136 ms (~78x); total ~16.6–20.7 ms (H2D ~10.2–14.3 ms, D2H ~6.2 ms dominate). Max error 0 in all cases.
- **Interpretation:** the kernel is trivially fast (memory-throughput limited but tiny compute); for a single pass, PCIe transfer cost dwarfs kernel time, illustrating why real GPU workloads must fuse operations or keep data resident.

---

## 6–9. `job17/` — MPI Point-to-Point Communication Modes (Ping-Pong Microbenchmarks)

### Shared goal
Measure round-trip time (RTT) and effective bidirectional bandwidth for messages of increasing size using MPI's four send modes. Two processes (`rank 0`, `rank 1`) bounce a buffer back and forth `iterations` times.

### Common structure (all four files)

#### Message sizes and iteration counts
```c
int sizes[] = {8, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304}; // 8B .. 4MiB
int iterations = bytes <= 1024 ? 20000 :
                 bytes <= 16384 ? 10000 :
                 bytes <= 65536 ? 3000 :
                 bytes <= 262144 ? 1000 :
                 bytes <= 1048576 ? 300 : 100;
```
- **Why scaled iterations:** keep total runtime reasonable for large messages while giving enough samples for stable small-message latency averages.

#### `main(argc, argv)`
- `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`.
- **Guard:** if `size != 2`, rank 0 prints error and `MPI_Abort(MPI_COMM_WORLD, 1)` — ping-pong is defined for exactly 2 ranks; extra/missing ranks would deadlock.
- Rank 0 prints CSV header: `message_bytes,iterations,total_time_s,avg_roundtrip_us,bandwidth_MB_s`.
- Per size: allocates `buffer` of `bytes` (abort on NULL), fills with a deterministic byte pattern `(unsigned char)((i*31 + 7) & 0xff)` (touches all pages; avoids zero-page optimism; content irrelevant but reproducible).
- `MPI_Barrier(MPI_COMM_WORLD)` — synchronizes both ranks before timing.
- Rank 0: calls `process0(...)`, computes and prints metrics:
  - `avg_roundtrip_us = elapsed * 1.0e6 / iterations`
  - `bandwidth_MB_s = (2.0 * bytes * iterations / elapsed) / 1.0e6` (factor 2 because each iteration sends data both directions: rank0->rank1 and rank1->rank0)
  - `fflush(stdout)`.
- Rank 1: calls `process1(...)`.
- Frees buffer; after loop `MPI_Finalize()`.

#### Rank 0 pattern (`process0`)
- Allocates `reply` buffer. Starts timer with `MPI_Wtime()` (MPI wall-clock, synchronized semantics per MPI spec; suitable for distributed timing).
- Per iteration: **post non-blocking receive first** (`MPI_Irecv(reply, bytes, MPI_BYTE, 1, 100, MPI_COMM_WORLD, &request)`), then **send** payload to rank 1, then `MPI_Wait(&request, &status)`.
- **Why Irecv before send:** ensures a receive is posted before the reply can arrive (avoids buffer/unexpected-message issues) and breaks potential deadlock patterns; also models a realistic "ready to receive reply" pattern.
- Stops timer, frees reply.

#### Rank 1 pattern (`process1`)
- Per iteration: receive from rank 0 (`tag 100`), then send the same buffer back to rank 0 (`tag 100`). Uses `buffer` contents as received (echo).

### 6. `job17/mpi_send.c` — Standard mode (`MPI_Send`)

- **Send call:** `MPI_Send(buffer, bytes, MPI_BYTE, dest, 100, MPI_COMM_WORLD)`.
- **Receive:** `MPI_Recv` (blocking) on rank 1; `MPI_Irecv+MPI_Wait` on rank 0.
- **Semantics:** `MPI_Send` may return after the buffer is reusable; the MPI implementation chooses behavior. For small messages it typically uses **eager** protocol (copies to internal buffer, returns quickly). For large messages it may switch to **rendezvous** (synchronizes with receiver) to avoid large internal copies. This makes it a good baseline but not a fixed-protocol guarantee.
- **Evidence (`job17/data/send.csv`):** 8B RTT 0.314 us (51 MB/s); 16KiB 2.564 us (12782 MB/s); 1MiB 68.498 us (30624 MB/s); 4MiB 416.740 us (20129 MB/s).

### 7. `job17/mpi_bsend.c` — Buffered mode (`MPI_Bsend`)

- **Buffer setup (per message size, per rank):** allocates `attached_buffer` of `buffer_size = bytes + MPI_BSEND_OVERHEAD` and registers it with `MPI_Buffer_attach(attached_buffer, buffer_size)`. `MPI_BSEND_OVERHEAD` is the MPI-defined extra space for envelope/management.
- **Send call:** `MPI_Bsend(...)` on both rank 0 and rank 1.
- **Teardown:** `MPI_Buffer_detach(&detached_buffer, &detached_size); free(detached_buffer);` (detaches the currently attached buffer; frees it).
- **Semantics:** `MPI_Bsend` completes locally as soon as the message is copied into the user-supplied attached buffer (even if no matching receive is posted). This decouples send completion from receiver but adds an explicit memory copy into the attached buffer.
- **Why slower for large payloads:** extra copy (user buffer -> MPI attached buffer -> transport) and memory allocation/attach/detach per size.
- **Evidence (`job17/data/bsend.csv`):** 8B 0.434 us (36.85 MB/s); 16KiB 5.980 us (5479 MB/s); 4MiB 754.985 us (11111 MB/s) — roughly half the large-message bandwidth of standard/sync/ready.

### 8. `job17/mpi_ssend.c` — Synchronous mode (`MPI_Ssend`)

- **Send call:** `MPI_Ssend(...)` on both sides.
- **Semantics:** synchronous send completes only when the destination has started receiving the message (rendezvous handshake). No local buffering shortcut.
- **Implication:** exposes synchronization/handshake latency, especially visible for small/medium messages; for very large messages rendezvous is anyway typical, so throughput can approach standard mode.
- **Evidence (`job17/data/ssend.csv`):** 8B 0.534 us (29.94 MB/s); 16KiB 4.840 us (6770 MB/s); 4MiB 411.191 us (20401 MB/s) — best large-message bandwidth in this run (marginally).

### 9. `job17/mpi_rsend.c` — Ready mode (`MPI_Rsend`)

- **Send call:** `MPI_Rsend(...)` on both sides.
- **Semantics:** ready send may be started only if the matching receive has already been posted; otherwise the result is erroneous/undefined. It allows MPI to skip handshake overhead because receiver readiness is guaranteed by the programmer.
- **How readiness is guaranteed here:**
  - Rank 0: posts `MPI_Irecv` then calls `MPI_Barrier(MPI_COMM_WORLD)` then `MPI_Rsend` then waits for reply.
  - Rank 1: posts `MPI_Irecv` then calls `MPI_Barrier(MPI_COMM_WORLD)` then `MPI_Wait` (completes receive) then `MPI_Rsend` reply.
  - The per-iteration `MPI_Barrier` ensures both ranks have reached the "receive posted / ready" point before either issues `MPI_Rsend`. (This is conservative; it also serializes and adds barrier latency per iteration, which is part of what the benchmark measures.)
- **Evidence (`job17/data/rsend.csv`):** 8B 0.544 us (29.41 MB/s); 16KiB 2.915 us (11240 MB/s); 4MiB 423.536 us (19806 MB/s).
- **Log note (`job17/data/output_2280722.log`):** run on `r2n45.npad.internal`; OpenFabrics `mlx5_0` initialization warnings appear (InfiniBand device init issue) — the benchmark still ran over the available MPI transport.

---

## 10. `job18/job18.cu` — Hybrid MPI Master-Worker + Multi-GPU CUDA Wave Propagation

### What the program does
Runs an ensemble of independent 2D acoustic FDTD simulations (same physics as job14) for multiple source positions. A master MPI rank distributes source tasks dynamically to worker MPI ranks; each worker runs the full simulation on its assigned GPU and returns runtime/amplitude statistics. This demonstrates a two-level parallel model: MPI across processes/GPUs + CUDA within each GPU.

### Constants / tags / types
- Physics/grid constants: `DX=10, DZ=10, DT=0.001, VELOCIDADE=2000, F0=20, PI`.
- MPI tags: `TAG_TASK=100`, `TAG_RESULT=200` (separates task messages from result messages).
- `SourceTask { int source_id; int source_x; int source_z; }` — work unit.
- `SourceResult { int source_id; int worker_rank; double elapsed_s; double max_amplitude; }` — result.
- Default domain (from `main`): `nx=500, nz=500, nt=1000` (overridable by CLI args 1..3).

### Function-by-function

#### `__host__ __device__ double ricker(double t, double f0)`
- Same Ricker wavelet; device-callable for `inject_source_kernel`.

#### `__global__ void wave_kernel(const double *vel, const double *u, const double *u_old, double *u_new, int nx, int nz, double dx, double dz, double dt)`
- Same 2D interior stencil as job14: 2nd-order spatial derivatives, explicit time update. 2D thread index with bounds guard.

#### `__global__ void inject_source_kernel(double *u_new, int source_id, double t, double f0)`
- Single-thread kernel adds `ricker(t,f0)` at `source_id`.

#### `static void cuda_require(cudaError_t status, int rank, const char *operation)`
- Centralized CUDA error handling: on error prints rank, operation, `cudaGetErrorString(status)` and calls `MPI_Abort(MPI_COMM_WORLD, 10)`.
- **Why `MPI_Abort` (not `exit`):** in a multi-process MPI program, a lone `exit` would leave other ranks blocked on collectives/receives; `MPI_Abort` tears down the whole job.

#### `static SourceTask make_task(int source_id, int nx, int nz, int source_count)`
- Places sources on a near-square grid inside the domain with a 20-cell margin.
- Computes `columns = ceil(sqrt(source_count))`, `rows = ceil(source_count/columns)`. `usable_x = nx - 2*margin - 1`, `usable_z = nz - 2*margin - 1`.
- Maps `source_id` to grid position: `source_x = margin + (source_id % columns) * usable_x/(columns-1)` (and analogous for z; guards division by 1 when columns/rows == 1).
- **Why:** spreads sources spatially (deterministic, reproducible) so experiments exercise different locations rather than one point.

#### `static SourceResult run_source(const SourceTask& task, int rank, int nx, int nz, int nt)`
- **Host setup:** creates `h_vel` filled with `VELOCIDADE`, `h_final` zeroed (`std::vector<double>`).
- **Device alloc:** `cudaMalloc` for `d_vel,d_u,d_u_old,d_u_new` (checked via `cuda_require`).
- **H2D/init:** copies `h_vel` to `d_vel`; `cudaMemset` zeros `d_u,d_u_old,d_u_new`.
- **Launch config:** `dim3 block(16,16)`, `dim3 grid(ceil(nx/16), ceil(nz/16))`.
- **Simulation loop:** for `it` in `0..nt-1`, computes `t=it*DT`, launches `wave_kernel` then `inject_source_kernel` for `source_index = task.source_z*nx + task.source_x`; swaps device pointers (`d_u_old,d_u,d_u_new`).
- **Post:** checks last launch error, `cudaDeviceSynchronize()`, measures elapsed via `MPI_Wtime()`. Copies `d_u` (final field) to `h_final` (D2H).
- **Reduction on host:** scans `h_final` for `max_amplitude = max(|value|)`.
- **Cleanup:** `cudaFree` all device buffers.
- Returns `SourceResult{source_id, rank, elapsed, max_amplitude}`.
- **Design:** fully self-contained per task (allocate/run/free) — simple and isolates tasks, at the cost of reallocating per source.

#### `static void run_worker_experiment(int rank, int nx, int nz, int nt)`
- `MPI_Barrier(MPI_COMM_WORLD)` (sync start with master).
- Loop: `MPI_Recv` a `SourceTask` (raw bytes, `sizeof(task)`, `MPI_BYTE`, source `0`, tag `TAG_TASK`). If `task.source_id < 0` break (poison-pill stop). Otherwise `run_source` and `MPI_Send` the `SourceResult` back to rank 0 with `TAG_RESULT`.
- **Why raw `MPI_BYTE` + sizeof struct:** simple for homogeneous cluster/process build; both sides compile same struct. (Assumes same ABI/layout — fine for same binary on same node type.)

#### `static void run_master_experiment(int size, int nx, int nz, int nt, int source_count, FILE *csv)`
- `workers = size-1`; per-worker counters/vectors (`worker_sources`, `worker_time`, `worker_max_amplitude`).
- `MPI_Barrier` then start timer.
- **Initial distribution:** send one task to each worker (or a stop task if no sources). This primes the pipeline.
- **Dynamic scheduling loop:** while `completed < source_count`, `MPI_Recv` any result (`MPI_ANY_SOURCE`, `TAG_RESULT`); update counters; if sources remain send next task to `result.worker_rank` (the worker that just finished) else send stop sentinel `{ -1,0,0 }`.
- **Why `MPI_ANY_SOURCE`:** first-come-first-served — naturally load-balances when task runtimes vary.
- **Termination barrier:** `MPI_Barrier` after all stops sent so master and workers enter next experiment together.
- Prints summary and writes one CSV row per worker (including total_time_s, per-worker sources/compute/avg max amplitude).

#### `main(int argc, char **argv)`
- `MPI_Init`, rank/size. Requires `size >= 3` (1 master + >=2 workers) else abort.
- Parses `nx,nz,nt` (defaults 500/500/1000); validates (`>=64`, `nt>=1`).
- `source_counts = {4,8,16,32,64}`.
- **Rank 0 (master):** prints config, opens `data/job18_results.csv`, writes header, runs `run_master_experiment` for each source count, closes CSV.
- **Worker ranks:** `cudaGetDeviceCount`; abort if none. Selects `device = (rank - 1) % device_count`; `cudaSetDevice`; prints device name. For each experiment calls `run_worker_experiment` then `MPI_Barrier` (matching master's end barrier).
- `MPI_Finalize()`.

### Log / CSV evidence (`job18/data/output_2280783.log`, `job18_results.csv`)
- `gpunode2`, 3 MPI tasks (1 master + 2 workers), GPUs 0,1; both workers on A100-SXM4-80GB. CUDA 12.6 via NVHPC module.
- Results: 4 sources -> 0.055462 s (2/2); 8 -> 0.059607 s (4/4); 16 -> 0.118098 s (8/8); 32 -> 0.207876 s (15/17); 64 -> 0.415496 s (30/34). 
- **Interpretation:** near-linear in total work (more sources => more simulations) with good balance; slight imbalance at 32/64 (17 vs 15, 34 vs 30) is expected from dynamic scheduling granularity and per-task runtime variance. Master-worker keeps both GPUs busy without static partitioning.

---

## 11. `job19/job19.c` — Dense Matrix-Vector Multiplication ($y = A x$) with MPI

### What the program does
Computes dense matrix-vector multiplication $y = A x$ in parallel using MPI with a 1D row-block decomposition. Rank 0 builds/owns the full matrix and reference result, distributes work via collectives, gathers the result, verifies correctness (`max_error` vs serial), and reports timing/speedup/efficiency. It also detects how many physical/shared-memory nodes participate.

### Includes / helpers

#### Includes
`mpi.h`, `stdio.h`, `stdlib.h`, `stdint.h`, `limits.h`, `math.h` — MPI, I/O, allocation/conversions, fixed-width types, `INT_MAX`, `fabs`.

#### `static void *allocate(size_t count, size_t element_size)`
- **Guards:**
  - returns `NULL` if `count==0 || element_size==0` or if `count > SIZE_MAX / element_size` (overflow check prevents undersized allocation).
- **Allocates:** `malloc(count * element_size)`.
- **On failure:** prints error and calls `MPI_Abort(MPI_COMM_WORLD, 1)` (collective-safe termination).
- **Why:** large `M*N` matrices can overflow `size_t` arithmetic or exceed memory; this makes failure explicit and safe under MPI.

#### `static double value_a(int i, int j)`
- Deterministic synthetic matrix entry: `((int64_t)i * 17 + (int64_t)j * 13) % 100) / 100.0`.
- Uses `int64_t` for intermediate to avoid integer overflow in index math. Values in `[0,0.99]`.

#### `static double value_x(int j)`
- Deterministic vector entry: `((j * 7 + 3) % 100) / 100.0`.

**Why deterministic generators:** no input file needed; every rank can reason about the same problem; correctness check is reproducible.

### `main(int argc, char **argv)`

#### 1. MPI init and rank/size
- `MPI_Init(&argc,&argv)`, `MPI_Comm_rank`, `MPI_Comm_size`.

#### 2. Argument parsing / validation
- Expects `M N [repeticoes]` (argc 3 or 4). On bad argc, rank 0 prints usage; all finalize/return.
- Parses with `strtol` (`parsed_m`, `parsed_n`, `parsed_repeats` default 3).
- Validation rejects: non-numeric trailing chars, non-positive values, values > `INT_MAX`, `M % processes != 0` (non-even row partition), `(uint64_t)M*N > INT_MAX` (ensures element counts fit 32-bit MPI `int` counts), bad repeats.
- **Why these checks:** `MPI_Scatter`/`MPI_Gather` take `int` counts; row-block decomposition here assumes equal blocks.

#### 3. Derived sizes
- `M,N,repeats`, `local_rows = M/processes`, `local_elements = local_rows*N`, `matrix_elements = (size_t)M*N`.

#### 4. Node/topology detection (shared-memory communicator)
```c
MPI_Comm node_comm;
MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);
MPI_Comm_rank(node_comm, &local_rank);
int is_node_leader = (local_rank == 0);
MPI_Allreduce(&is_node_leader, &node_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
MPI_Comm_free(&node_comm);
```
- **What it does:** splits `MPI_COMM_WORLD` into sub-communicators of ranks that share memory (same node). The leader of each node-local group contributes 1; `MPI_Allreduce` sums to get total node count.
- **Why:** reports physical node count (`nodes` column) portably (MPI-3). Useful to interpret scaling across 2 nodes.

#### 5. Global allocations (rank 0 only) and local allocations
- Rank 0 allocates `A` (`M*N` doubles), `y` (`M`), `y_serial` (`M`) and fills `A` with `value_a(i,j)`.
- All ranks allocate `x` (`N`), `local_A` (`local_elements`), `local_y` (`local_rows)`.
- **Why:** only rank 0 needs full matrix/result; workers only need their block and the full `x`.

#### 6. Initialize `x` and compute serial reference
- Rank 0 fills `x[j] = value_x(j)`.
- Rank 0 computes serial $y_{serial}[i] = \sum_j A[i*N+j] * x[j]$ timed with `MPI_Wtime()` into `serial_time`.
- **Why serial on rank 0:** provides a correctness baseline and a sequential time for speedup. (Note: `x` is filled on rank 0 before broadcast; serial uses rank 0's `x`.)

#### 7. Repeated parallel runs
`parallel_sum = 0; max_error = 0;` then for `rep` in `0..repeats-1`:

- `MPI_Barrier(MPI_COMM_WORLD);` — synchronize before timing.
- `start = MPI_Wtime();`
- **`MPI_Bcast(x, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);`** — broadcasts the full vector `x` from rank 0 to all ranks. Every rank needs the whole `x` to compute its local dot products.
- **`MPI_Scatter(A, local_elements, MPI_DOUBLE, local_A, local_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);`** — distributes contiguous row blocks of `A` (each block = `local_rows*N` doubles) to each rank's `local_A`.
- **Local compute:**
  ```c
  for (int i = 0; i < local_rows; ++i) {
      double sum = 0.0;
      for (int j = 0; j < N; ++j)
          sum += local_A[(size_t)i * N + j] * x[j];
      local_y[i] = sum;
  }
  ```
  Each rank computes its own rows of `y` independently — no communication during compute.
- **`MPI_Gather(local_y, local_rows, MPI_DOUBLE, y, local_rows, MPI_DOUBLE, 0, MPI_COMM_WORLD);`** — gathers local result blocks into full `y` on rank 0.
- **Timing reduction:** each rank computes `local_elapsed`; `MPI_Reduce(&local_elapsed, &parallel_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD)` collects the maximum (slowest rank = critical path).
- **Rank 0 validation/accumulation:** adds `parallel_elapsed` to `parallel_sum`; computes `max_error = max(|y[i]-y_serial[i]|)`.

**Why collectives:** `Bcast/Scatter/Gather/Reduce` express the data movement pattern clearly and let the MPI implementation optimize (tree algorithms, shared-memory optimizations) versus manual point-to-point.

#### 8. Reporting (rank 0)
- `parallel_time = parallel_sum / repeats`.
- `speedup = serial_time / parallel_time` (guarded), `efficiency = speedup / processes`.
- Prints CSV line: `M,N,processes,nodes,serial_s,parallel_s,speedup,efficiency,max_error` and flushes.

#### 9. Cleanup
Frees `A,y,y_serial,x,local_A,local_y` (safe to free NULL on ranks where A/y/y_serial were not allocated? In C `free(NULL)` is safe). Calls `MPI_Finalize()`.

### Log / CSV evidence (`job19/data/job19_results.csv`, `output_2280801.log`)
- 2 nodes (`r2n00`,`r2n01`), MPI tasks 2/4/8, matrices 512x512 to 4096x4096, `max_error = 0.000e+00` for all.
- Speedups are all `< 1.0` (e.g. 4096x4096: 0.608x@2 tasks, 0.691x@4, 0.504x@8). Efficiency drops sharply with more tasks.
- **Interpretation grounded in code:** the workload per row is only `N` multiply-adds (very low arithmetic intensity, O(N) per row, O(MN) total) while communication moves/scatters `M*N/processes` doubles of `A` and broadcasts `N` doubles of `x` each repeat. For these sizes, communication + collective/synchronization overhead dominates compute; also small matrices fit in cache on one core, making the serial baseline very fast. The log also shows OpenFabrics `mlx5_0` warnings on both nodes (transport initialization warning).

---

## Cross-cutting observations (from the base code)

- **Correctness patterns:** job15 uses MAE/max-diff validation against a CPU reference; job16 uses `max_error <= 1e-5`; job19 uses `max_error` against serial result; job14/18 have no explicit numerical check in code (they rely on physics/timing outputs).
- **Timing discipline:** OpenMP codes use `omp_get_wtime()`; CUDA codes use `cudaEvent_t` for kernels and/or `clock_gettime`/`chrono` for end-to-end; MPI codes use `MPI_Wtime()` and barriers/reductions for fair measurement.
- **Memory/bandwidth theme:** job12/16/19 show bandwidth/latency limits (memory-bound stencil, PCIe transfer dominance, collective overhead). Jobs 13/14/15/18 show how data placement and transfer strategy (persistent mapping, explicit device memory, keeping data on GPU, dynamic task dispatch) determine realized performance.
- **Error handling:** CUDA paths use `CHECK_CUDA` macro or `cuda_require`+`MPI_Abort`; MPI programs use `MPI_Abort` on invalid state; job12/13 use `perror/exit` for file/allocation issues.

*End of code analysis (source: `pdf/funny_name.html`).*
