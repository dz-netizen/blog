# GPU 架构与编程试题

中国科学院大学 · 2026 年 12 月 30 日

全卷共 13 组、50 题，其中单选 45 题，多选 5 题。第 3、16、18、33、49 题为多选题。

同一组内的题目共用该组的题干和代码。代码仅展示与题目相关的片段，省略了部分变量声明、内存分配和数据传输等步骤。

## 一、向量加法与基本 CUDA API（第 1～5 题）

一位同学用长度为 1000 的数组实现逐元素向量加法。每个线程块包含 256 个线程。核函数执行后，程序把结果复制回主机，逐元素校验。

```cpp
#define N 1000
#define BLOCK 256

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// 主机端片段：a[i] = i，b[i] = 2.0f * i，i = 0～N-1
const int grid = (N + BLOCK - 1) / BLOCK;
vecAdd<<<grid, BLOCK>>>(da, db, dc, N);
```

### 1. 【单选】程序中 `grid` 的值是多少？

- (A) 3
- (B) 4
- (C) 256
- (D) 1000

### 2. 【单选】本次 kernel 启动共包含多少个 warp？

- (A) 8
- (B) 16
- (C) 1024
- (D) 32

### 3. 【多选】关于程序中的数据传输与错误检查，正确的有哪些？

- (A) `cudaMemcpyHostToDevice` 表示数据由主机内存复制到设备内存。
- (B) `cudaGetLastError()` 会等待 kernel 的全部计算完成。
- (C) `cudaDeviceSynchronize()` 可等待设备完成此前提交的工作。
- (D) `dc` 是主机指针，可在主机端直接用 `dc[i]` 读取结果。

### 4. 【单选】若删除 kernel 中的 `if (i < n)`，本次启动中会产生越界访问的下标区间是？

- (A) 0～999
- (B) 999～1000
- (C) 1000～1023
- (D) 1024～2047

### 5. 【单选】程序正确运行后，`c[999]` 的值是多少？

- (A) 2997
- (B) 999
- (C) 1998
- (D) 3000

## 二、二维图像映射与边界线程（第 6～9 题）

一位同学用 16 × 16 的二维线程块，把一张 40 行、50 列的浮点图像的每个像素值放大为原来的 2 倍。核函数按行、列下标定位像素，并用两个条件同时判断线程是否落在图像之内。

本组按 CUDA 的线性线程编号规则分析。`threadIdx.x` 变化最快，每个 warp 由 32 个线性编号相邻的线程组成。

```cpp
__global__ void picture(const float* in, float* out, int n, int m) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        out[row * n + col] = 2.0f * in[row * n + col];
    }
}

// 主机端片段：图像有 m = 40 行、n = 50 列
const int m = 40, n = 50;
const dim3 block(16, 16), grid((n + 15) / 16, (m + 15) / 16);
picture<<<grid, block>>>(di, dout, n, m);
```

### 6. 【单选】`grid.x` 和 `grid.y` 分别为多少？

- (A) 3 和 4
- (B) 4 和 2
- (C) 4 和 3
- (D) 5 和 3

### 7. 【单选】整个 kernel 共启动多少个 warp？（每个 16 × 16 线程块含 8 个 warp）

- (A) 96
- (B) 12
- (C) 48
- (D) 3072

### 8. 【单选】不处理有效像素的线程共有多少个？

- (A) 0
- (B) 2000
- (C) 240
- (D) 1072

### 9. 【单选】在 `blockIdx.x = 3`、`blockIdx.y = 2` 的线程块中，无效线程有多少个？

- (A) 0
- (B) 240
- (C) 16
- (D) 256

## 三、warp 内分支发散（第 10～13 题）

程序在同一份输入上先后启动 `uniform` 与 `divergent` 两个核函数。后者根据 lane 编号是否小于 16，将同一个 warp 分成两支。两支执行不同的运算，最后汇合到同一条写回语句。

```cpp
__global__ void uniform(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = a[i];
        for (int k = 0; k < 8; ++k) v = fmaf(v, 1.001f, 0.01f);
        out[i] = v;
    }
}

__global__ void divergent(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = a[i];
        int lane = threadIdx.x & 31;
        if (lane < 16) {
            for (int k = 0; k < 8; ++k) v = fmaf(v, 1.001f, 0.01f);
        } else {
            for (int k = 0; k < 8; ++k) v = fmaf(v, 0.999f, -0.01f);
        }
        out[i] = v;  // 汇合后的公共写回点
    }
}

// 主机端片段：在同一份输入上先后启动两个 kernel
const int n = 512, block = 256, grid = n / block;
uniform<<<grid, block>>>(da, dout, n);
divergent<<<grid, block>>>(da, dout, n);
// 之后才把 dout 复制回主机
```

### 10. 【单选】每次启动 `divergent` kernel 包含多少个 warp？

- (A) 2
- (B) 8
- (C) 16
- (D) 256

### 11. 【单选】`divergent` kernel 中，`if (lane < 16)` 在每个完整 warp 内把线程分成怎样的两组？

- (A) 1 个进入 `if`，31 个进入 `else`。
- (B) 16 个进入 `if`，16 个进入 `else`。
- (C) 31 个进入 `if`，1 个进入 `else`。
- (D) 32 个全部只进入同一分支。

### 12. 【单选】若把条件改为 `if ((blockIdx.x & 1) == 0)`，关于单个 warp 内的分支行为，正确的是？

- (A) 整个 grid 的所有线程条件都必须相同。
- (B) warp 数量会因此加倍。
- (C) 即使启动线程数超过 `n`，也可以安全删除 `if (i < n)` 的边界检查。
- (D) 同一 warp 内条件一致，不由该条件产生 warp 内分支发散。

### 13. 【单选】主机端最后复制并校验的输出（host output）对应哪个 kernel 的结果？

- (A) `divergent`
- (B) `uniform`
- (C) 两个 kernel 必然逐位相同，无法区分。
- (D) 两个 kernel 都没有写出结果。

## 四、全局内存的合并与跨步访问（第 14～16 题）

输入数组共有 2²⁰ 个 `float`。程序使用每块 256 个线程的配置，两次启动的线程总数相同。`coalesced` 按连续下标读取，`strided32` 按 32 个 `float` 的步长读取，两者写入输出时都保持连续。

```cpp
__global__ void coalesced(const float* in, float* out, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = 2.0f * in[i];
}

__global__ void strided32(const float* in, float* out, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = 2.0f * in[i * 32];
}

// 主机端片段：输入共 n = 2^20 个 float，两个 kernel 各输出 m = n/32 个元素
const int n = 1 << 20, m = n / 32, block = 256;
coalesced<<<(m + block - 1) / block, block>>>(di, dout, m);
strided32<<<(m + block - 1) / block, block>>>(di, dout, m);
```

### 14. 【单选】`coalesced` kernel 中，同一 warp 的相邻线程读取 `in` 的方式是？

- (A) 所有线程读取同一个元素。
- (B) 相邻线程读取相邻的 `float` 元素。
- (C) 相邻线程的地址相隔 32 个 `float`。
- (D) 只有 lane 0 发起读取。

### 15. 【单选】`strided32` kernel 中，相邻线程的输入地址相距多少字节？

- (A) 4
- (B) 32
- (C) 64
- (D) 128

### 16. 【多选】关于两个 kernel 的访问与边界，正确的有哪些？

- (A) `coalesced` 的输入读取具有连续、可合并的访问模式。
- (B) `strided32` 的输入读取与 `coalesced` 一样属于连续访问。
- (C) 两个 kernel 对 `out[i]` 的写入都保持相邻线程写相邻元素。
- (D) `strided32` 按给定的 `n`、`m` 会读取超出 `di` 分配范围的元素。

## 五、基于 shared memory 的分块矩阵乘法（第 17～20 题）

程序计算两个 64 × 64 矩阵的乘积。线程块大小为 16 × 16，每个线程负责矩阵 C 的一个元素。沿 K 方向以 16 为单位分块，每轮把 A、B 的子块装入 shared memory，在块内累加。装入与读取之间、累加与下一轮覆盖之间各有一处 `__syncthreads()`。

```cpp
#define T 16

__global__ void tiledMul(const float* a, const float* b, float* c, int n) {
    __shared__ float as[T][T], bs[T][T];
    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    float sum = 0.0f;

    for (int p = 0; p < n / T; ++p) {
        as[threadIdx.y][threadIdx.x] = a[row * n + p * T + threadIdx.x];
        bs[threadIdx.y][threadIdx.x] = b[(p * T + threadIdx.y) * n + col];
        __syncthreads();

        for (int k = 0; k < T; ++k) {
            sum += as[threadIdx.y][k] * bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    c[row * n + col] = sum;
}

// 主机端片段：方阵阶数 n = 64
const int n = 64;
tiledMul<<<dim3(n / T, n / T), dim3(T, T)>>>(da, db, dc, n);
```

### 17. 【单选】本次启动共有多少个线程块？

- (A) 16
- (B) 4
- (C) 64
- (D) 256

### 18. 【多选】关于 kernel 中两处 `__syncthreads()`，正确的有哪些？

- (A) 第一处保证本块 tile 加载完成后，线程才开始读取并计算。
- (B) 第二处避免部分线程在其他线程仍使用当前 tile 时就进入下一轮并覆盖它。
- (C) 两处同步都只是提高速度，删除后不会影响结果正确性。
- (D) `__syncthreads()` 可以同步 grid 中的全部线程块。

### 19. 【单选】每个线程计算一个 C 元素时，循环累加中共执行多少次乘法？

- (A) 16
- (B) 32
- (C) 256
- (D) 64

### 20. 【单选】kernel 先把 A、B 的 tile 装入 shared memory 再计算，主要目的是？

- (A) 减少本次启动需要的线程块数量。
- (B) 让同一 tile 中的元素被块内多个线程重复使用，减少对 global memory 的重复访问。
- (C) 代替 `__syncthreads()` 完成块内同步。
- (D) 把乘法运算搬到主机端执行。

## 六、shared memory 的 bank conflict 与 padding（第 21～24 题）

程序用 32 × 32 线程块做一次转置读写。写入时按行连续，读取时执行 `tile[tx][ty]` 按列取数。模板参数 `PITCH` 分别取 32 和 33 各运行一次，两次都做结果校验。

本组按课程模型分析。shared memory 有 32 个 bank，连续的 32 位字映射到连续的 bank。一个 warp 对应固定的 `ty` 和连续的 `tx`。lane 指 warp 中的一个线程。

```cpp
#define SIDE 32

template<int PITCH>
__global__ void transposeRead(const float* in, float* out) {
    __shared__ float tile[SIDE][PITCH];
    int tx = threadIdx.x, ty = threadIdx.y;
    int base = blockIdx.x * SIDE * SIDE;
    tile[ty][tx] = in[base + ty * SIDE + tx];
    __syncthreads();

    float v = tile[tx][ty];  // 按列读，PITCH = 32 时同一 bank
    out[base + ty * SIDE + tx] = v;
}

// 主机端片段：16 个线程块，先后以 PITCH = 32 与 PITCH = 33 各跑一次
transposeRead<32><<<16, dim3(SIDE, SIDE)>>>(di, dout);
transposeRead<33><<<16, dim3(SIDE, SIDE)>>>(di, dout);
```

### 21. 【单选】`PITCH = 32` 时，执行 `float v = tile[tx][ty]` 会出现什么典型现象？

- (A) 每 2 个 lane 共用一个 bank，形成 2 路冲突。
- (B) 所有 lane 读取同一地址，只形成广播。
- (C) bank conflict 只可能发生在全局内存。
- (D) 32 个 lane 访问同一 bank 的不同地址，形成严重的 bank conflict。

### 22. 【单选】把 `PITCH` 改为 33 能缓解上述冲突的主要原因是？

- (A) 使全局内存读取自动合并。
- (B) 改变相邻行的 bank 映射，使一个 warp 的读取分散到不同 bank。
- (C) 把线程数减半。
- (D) 同步整个 grid。

### 23. 【单选】对于每个 32 × 32 输入 tile，`out` 与 `in` 的关系是？

- (A) 输出与输入完全相同。
- (B) 输出是整个 grid 的逆序。
- (C) 输出是该 tile 的转置。
- (D) 只有对角线元素被保留。

### 24. 【单选】`PITCH = 33` 时，同一个 warp 中 `tx` 为 0～31 的 32 个 lane 读取 `tile[tx][ty]`，会落在多少个不同的 bank 上？

- (A) 1
- (B) 2
- (C) 32
- (D) 16

## 七、一维同尺寸卷积（第 25～30 题）

程序用 5 点掩码 `{1, 2, 3, 2, 1}` 对长度为 14 的数组做同尺寸卷积，输出与输入等长。每个有效线程按自己的输出下标直接读取 5 个输入位置，越界位置按 0 计，不涉及 shared memory。由于数组长度不能被线程块大小整除，最后一个块只有部分线程写出结果。

```cpp
#define BLOCK 8
#define MASK 5
#define R 2

__device__ float load0(const float* x, int i, int n) {
    return (i >= 0 && i < n) ? x[i] : 0.0f;
}

__global__ void conv1d(const float* x, float* y, int n) {
    const float mask[MASK] = {1, 2, 3, 2, 1};
    int g = blockIdx.x * BLOCK + threadIdx.x;
    if (g < n) {
        float sum = 0.0f;
        for (int k = 0; k < MASK; ++k) {
            sum += load0(x, g + k - R, n) * mask[k];
        }
        y[g] = sum;
    }
}

// 主机端片段：n = 14，x[i] = i + 1，i = 0～13
const int n = 14;
conv1d<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(dx, dy, n);
```

### 25. 【单选】本次启动的 block 数以及最后一个 block 中有效输出线程数分别为？

- (A) 1 个 block，8 个有效输出线程。
- (B) 2 个 block，8 个有效输出线程。
- (C) 2 个 block，2 个有效输出线程。
- (D) 2 个 block，6 个有效输出线程。

### 26. 【单选】程序正确运行后，`y[0]` 的值是多少？

- (A) 10
- (B) 6
- (C) 8
- (D) 18

### 27. 【单选】每个输出元素需要读取多少个输入元素（越界位置按 0 计算）？

- (A) 3
- (B) 4
- (C) 5
- (D) 7

### 28. 【单选】14 个输出各做 5 次乘加，整个卷积一共执行多少次乘加？

- (A) 70
- (B) 14
- (C) 65
- (D) 75

### 29. 【单选】若把 `BLOCK` 改为 16，本次启动需要多少个线程块？

- (A) 1
- (B) 2
- (C) 3
- (D) 4

### 30. 【单选】在最后一个线程块中，`g >= n` 的线程实际做了什么？

- (A) 把 0 写入共享内存位置后仍继续计算。
- (B) 既不读取输入也不写出输出，直接跳过计算。
- (C) 把越界数据写入 `y`。
- (D) 使整个线程块提前退出。

## 八、动态 shared memory 与理论 occupancy（第 31～33 题）

程序以 32 KB 动态 shared memory 启动一个块内逆序的核函数，实际只访问前 256 个 `float`。启动后，程序查询设备规格与核函数属性，取得每线程寄存器数和每个 SM 的最大线程数，再用 occupancy 接口查询每个 SM 可同时驻留的线程块数，换算成理论占用率。

本组计算题均使用题中给定条件，不要求记忆或比较某款 GPU 的实测 occupancy。

```cpp
__global__ void reverseBlock(const float* in, float* out) {
    extern __shared__ float tile[];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    tile[t] = in[i];
    __syncthreads();
    out[i] = 2.0f * tile[blockDim.x - 1 - t];
}

// 主机端片段：64 个线程块，每块 256 个线程，动态 shared memory 申请 32 KB
const int block = 256, grid = 64;
const int sharedBytes = 32 * 1024;
reverseBlock<<<grid, block, sharedBytes>>>(di, dout);
```

### 31. 【单选】仅按 `reverseBlock` 实际访问的 `tile[0]`～`tile[255]` 计算，最少需要多少字节动态 shared memory？

- (A) 256
- (B) 1024
- (C) 512
- (D) 4096

### 32. 【单选】理论 occupancy（占用率）指的是？

- (A) 每个 SM 上实际驻留的活跃 warp 数与该 SM 支持的最大 warp 数的比值。
- (B) kernel 的执行时间与理论最短时间之比。
- (C) 全局内存带宽的实际利用率。
- (D) 一个线程块内部活跃线程所占的比例。

### 33. 【多选】通常会影响 kernel 理论 occupancy 的因素有哪些？

- (A) 每线程寄存器使用量。
- (B) 每线程块 shared memory 使用量。
- (C) 每线程块线程数及硬件驻留限制。
- (D) 主机显示器的分辨率。

## 九、线程私有数组与 local memory（第 34～36 题）

程序在核函数中声明线程私有的 `int a[16]`。装入时下标固定，读取时改用依赖输入数据的运行时下标。程序本身只做结果校验，存储位置需要借助 `nvcc -Xptxas -v` 输出的资源报告判断。

本组不要求以某次 ptxas 的精确寄存器数或 spill 字节数作为答案。编译器报告用于核验实现现象。

```cpp
#define BLOCK 256

__global__ void localArray(const int* in, int* out) {
    int a[16];
    int t = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < 16; ++j) a[j] = in[t * 16 + j];

    int k = in[t * 16] & 15;
    int sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += a[(k + j) & 15];
    out[t] = sum;
}

// 主机端片段：只启动 1 个线程块，输入满足 in[i] = i
localArray<<<1, BLOCK>>>(di, dout);
```

### 34. 【单选】kernel 中数组 `a[16]` 的逻辑作用域是？

- (A) 每个线程各自拥有一份。
- (B) 整个 grid 共享一份。
- (C) 每个线程块共享一份。
- (D) 仅主机端拥有一份。

### 35. 【单选】为什么由 `k` 决定的运行时下标可能促使 `a` 使用 local memory，而不能简单地全部静态分配到寄存器？

- (A) 因为 `BLOCK = 256` 不是合法线程块大小。
- (B) 寄存器数组通常需要可静态解析的下标，数据依赖的动态下标妨碍这种分配。
- (C) 因为输入数组总长度只有 16。
- (D) 因为 `cudaMalloc` 不能分配 `int` 数组。

### 36. 【单选】按给定输入，`t = 1` 的线程写出的 `out[1]` 是多少？

- (A) 6
- (B) 22
- (C) 70
- (D) 134

## 十、SIMT 栈与活跃掩码（第 37～43 题）

本组将 8 个线程视为一个 warp。核函数按 `t` 是否小于 4 分成外层两支，内层再按 `t` 的奇偶分成两支，各自写入不同的值。代码注释给出 PC 从 A 到 H 的标号。

- 活跃掩码用 8 位二进制表示，从左到右依次对应 `threadIdx.x` 为 7、6、5、4、3、2、1、0 的线程。
- SIMD 利用率 = 执行该指令时的活跃线程数 ÷ warp 的线程数。

```cpp
__global__ void stackKernel(int* out) {
    int t = threadIdx.x;          // PC = A
    int v = 0;
    if (t < 4) {                  // PC = B
        if ((t & 1) == 0) {       // PC = C
            v = 1;                // PC = D
        } else {
            v = 2;                // PC = E
        }                         // PC = F，内层 if/else 的收敛点
    } else {
        v = 3;                    // PC = G
    }                             // PC = H，外层 if/else 的收敛点
    out[t] = v;
}

// 主机端片段：只启动 1 个线程块、8 个线程
stackKernel<<<1, 8>>>(d);
```

### 37. 【单选】执行 `v = 1` 这条语句时，warp 的活跃掩码是？

- (A) `00000101`
- (B) `00001111`
- (C) `01010101`
- (D) `10101010`

### 38. 【单选】该 kernel 中真正引起 warp 内分支发散的 `if` 语句共有几条？

- (A) 0
- (B) 1
- (C) 2
- (D) 3

### 39. 【单选】执行 `v = 1` 这条语句时，该 warp 的 SIMD 利用率为？

- (A) 12.5%
- (B) 25%
- (C) 50%
- (D) 100%

### 40. 【单选】动态 warp 形成（Dynamic Warp Formation，DWF）的主要目的是？

- (A) 把不同 warp 中处于同一 PC 的线程重新组合成新 warp，减少发散造成的空转，提高 SIMD 利用率。
- (B) 减少每个线程占用的寄存器数量。
- (C) 把 shared memory 中的数据搬到全局内存。
- (D) 让每个线程拥有独立的程序计数器。

### 41. 【单选】一个 warp 中同时存在运行 `v = 1`、`v = 2`、`v = 3` 的线程时，该 warp 需要串行执行几条不同的路径？

- (A) 1
- (B) 2
- (C) 4
- (D) 3

### 42. 【单选】若把内层条件改为 `t < 8`（8 个线程全部满足），内层 `if` 还会引起 warp 内发散吗？

- (A) 仍然会，warp 总是发散。
- (B) 只在部分 warp 中发散。
- (C) 不会，内层所有线程走同一分支。
- (D) 无法判断。

### 43. 【单选】若把外层条件改为 `t < 8`（8 个线程全部满足），该 kernel 还会出现 warp 内发散吗？

- (A) 会出现，来自内层的奇偶分支。
- (B) 不会出现任何发散。
- (C) 会出现，来自外层的 `if`。
- (D) 会出现，来自最后一条写回语句。

## 十一、控制流图与支配、后支配（第 44～48 题）

核函数先判断线程编号是否越界，越界则直接 `return`。通过判断的线程读取输入 `v`，在 `while` 循环中把 `v` 累加到 `s`，并将 `v` 每次减 2。循环结束后，若 `s == 0`，则令 `s = 1`，随后写出结果。注释标出基本块 B1～B6 与提前退出边。

本组统一将函数出口记作 **EXIT**，采用以下定义。

- 若从入口到 Y 的所有路径都经过 X，则 X **支配** Y。
- Y 的**直接支配节点**是支配 Y 的其他节点中离 Y 最近的一个。
- 若从 Y 到出口的每条路径都经过 X，则 X **后支配** Y。
- Y 的**直接后支配节点**是后支配 Y 的其他节点中离 Y 最近的一个。

```cpp
__global__ void cfgKernel(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // B1，入口块
    if (i >= n) return;  // B1 的另一条边直接到 EXIT（提前退出）

    int v = in[i];
    int s = 0;
    while (v > 0) {      // B2，循环头，回边的目标
        s += v;          // B3，循环体
        v -= 2;
    }

    if (s == 0) {        // B4，判断块
        s = 1;           // B5，条件成立时执行
    }
    out[i] = s;          // B6，写回块，随后到 EXIT
}

// 主机端片段：2 个线程块，每块 32 个线程，共 n = 64 个元素
cfgKernel<<<2, 32>>>(di, dout, 64);
```

### 44. 【单选】把函数出口统一记作节点 EXIT，该控制流图中共有多少条边（含 B1 → EXIT 的提前退出边与 B6 → EXIT）？

- (A) 7
- (B) 8
- (C) 9
- (D) 10

### 45. 【单选】在下列基本块中，能支配 B6（写回块）的是？

- (A) B3
- (B) B2
- (C) B5
- (D) EXIT

### 46. 【单选】B6 的直接支配节点（支配块中离 B6 最近的那个）是？

- (A) B1
- (B) B2
- (C) B4
- (D) B5

### 47. 【单选】按后支配定义，下列基本块中后支配 B4 的是？

- (A) B5
- (B) B2
- (C) B1
- (D) B6

### 48. 【单选】B5 的直接后支配节点（后支配块中离 B5 最近的那个）是？

- (A) B6
- (B) B4
- (C) EXIT
- (D) B2

## 十二、AI Coding 编程工具（第 49 题）

### 49. 【多选】关于 AI Coding 工具，下列说法正确的有哪些？

- (A) 通义灵码（阿里）以主流 IDE 插件为主要形态，近年也发展出独立的 IDE 形态。
- (B) CodeBuddy（腾讯）同时提供编辑器插件与独立 IDE。
- (C) CodeArts Snap（华为）属于华为云 CodeArts 研发体系，面向企业级研发与私有化场景。
- (D) Trae（字节跳动）是 AI 原生 IDE，内置对话式 Agent 与 SOLO 全自动模式。

## 十三、CANN 基本概念（第 50 题）

### 50. 【单选】关于 CANN 与昇腾 NPU，下列说法正确的是？

- (A) CANN 只提供驱动，不包含算子开发接口。
- (B) CANN 是昇腾 NPU 的异构计算架构与软件栈，向上适配 PyTorch 等框架，并提供 Ascend C 算子开发、图引擎 GE 等能力。
- (C) DaVinci 架构中的 Cube 单元主要承担标量控制流处理。
- (D) Ascend C 是 CPU 上的通用 C 编译器优化选项。
