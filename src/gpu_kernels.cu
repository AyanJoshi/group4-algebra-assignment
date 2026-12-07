#include "gpu_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace gpu {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

constexpr int tile = 16;     // product: 16 x 16 threads per block
constexpr int line = 256;    // 1-D kernels: threads per block

// v2 tables in GPU memory: every operation is one lookup, same as on the CPU.
struct TableOps {
    const std::uint16_t* __restrict__ add_table;
    const std::uint16_t* __restrict__ mul_table;
    const std::uint16_t* __restrict__ neg_table;
    const std::uint16_t* __restrict__ rec_table;
    std::uint32_t size;

    __device__ std::uint16_t add(std::uint16_t a, std::uint16_t b) const { return __ldg(add_table + a * size + b); }
    __device__ std::uint16_t mul(std::uint16_t a, std::uint16_t b) const { return __ldg(mul_table + a * size + b); }
    __device__ std::uint16_t neg(std::uint16_t a) const { return __ldg(neg_table + a); }
    __device__ std::uint16_t rec(std::uint16_t a) const { return __ldg(rec_table + a); }
};

// GPU-sized cache for GF(P^3). An element's number is c0 + P c1 + P^2 c2, so
// addition and negation work digit by digit mod P with no table. Every nonzero
// element is a power of a generator g, so a * b = g^(log a + log b): two small
// tables (about 8 KB together) that stay in the GPU's on-chip cache.
template<unsigned P>
struct LogOps {
    const std::uint16_t* __restrict__ log_table;  // log_table[a] for a != 0
    const std::uint16_t* __restrict__ exp_table;  // exp_table[e] = g^e, 0 <= e < 2 * order
    std::uint32_t order;                          // size - 1

    __device__ static std::uint16_t add(std::uint16_t a, std::uint16_t b) {
        unsigned d0 = a % P + b % P;
        unsigned d1 = (a / P) % P + (b / P) % P;
        unsigned d2 = a / (P * P) + b / (P * P);
        if (d0 >= P) d0 -= P;
        if (d1 >= P) d1 -= P;
        if (d2 >= P) d2 -= P;
        return static_cast<std::uint16_t>(d0 + P * d1 + P * P * d2);
    }
    __device__ static std::uint16_t neg(std::uint16_t a) {
        const unsigned d0 = a % P, d1 = (a / P) % P, d2 = a / (P * P);
        return static_cast<std::uint16_t>((d0 ? P - d0 : 0) + P * (d1 ? P - d1 : 0) + P * P * (d2 ? P - d2 : 0));
    }
    __device__ std::uint16_t mul(std::uint16_t a, std::uint16_t b) const {
        if (a == 0 || b == 0) return 0;
        return __ldg(exp_table + __ldg(log_table + a) + __ldg(log_table + b));
    }
    __device__ std::uint16_t rec(std::uint16_t a) const {
        return __ldg(exp_table + (order - __ldg(log_table + a)));
    }
};

// Bookkeeping for one elimination, kept on the GPU so no step waits on the CPU.
struct State {
    int pivot;       // smallest row >= k with a nonzero entry in column k (n if none)
    int swap_with;   // row moved into position k this step
    int singular;
    std::uint16_t det;
    std::uint16_t inverse;
};

template<class Ops>
__global__ void product_kernel(Ops ops, const std::uint16_t* __restrict__ a,
                               const std::uint16_t* __restrict__ b, std::uint16_t* __restrict__ c, int n) {
    __shared__ std::uint16_t a_tile[tile][tile];
    __shared__ std::uint16_t b_tile[tile][tile];
    const int row = blockIdx.y * tile + threadIdx.y;
    const int col = blockIdx.x * tile + threadIdx.x;
    std::uint16_t sum = 0;
    for (int start = 0; start < n; start += tile) {
        const int a_col = start + threadIdx.x;
        const int b_row = start + threadIdx.y;
        a_tile[threadIdx.y][threadIdx.x] = (row < n && a_col < n) ? a[static_cast<std::size_t>(row) * n + a_col] : 0;
        b_tile[threadIdx.y][threadIdx.x] = (b_row < n && col < n) ? b[static_cast<std::size_t>(b_row) * n + col] : 0;
        __syncthreads();
        for (int k = 0; k < tile; ++k) {
            sum = ops.add(sum, ops.mul(a_tile[threadIdx.y][k], b_tile[k][threadIdx.x]));
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        c[static_cast<std::size_t>(row) * n + col] = sum;
    }
}

__global__ void init_state(State* state, int n) {
    state->pivot = n;
    state->swap_with = n;
    state->singular = 0;
    state->det = 1;
    state->inverse = 0;
}

__global__ void find_pivot(const std::uint16_t* m, int n, int k, State* state) {
    const int i = k + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && m[static_cast<std::size_t>(i) * n + k] != 0) {
        atomicMin(&state->pivot, i);
    }
}

// One thread: the same bookkeeping as the sequential determinant.
template<class Ops>
__global__ void pivot_step(Ops ops, const std::uint16_t* m, int n, int k, State* state) {
    const int p = state->pivot;
    state->pivot = n;  // reset for the next column
    if (state->singular || p == n) {
        state->singular = 1;
        state->det = 0;
        state->swap_with = n;
        return;
    }
    std::uint16_t det = state->det;
    if (p != k) {
        det = ops.neg(det);
    }
    const std::uint16_t value = m[static_cast<std::size_t>(p) * n + k];
    state->det = ops.mul(det, value);
    state->inverse = ops.rec(value);
    state->swap_with = p;
}

__global__ void swap_rows(std::uint16_t* m, int n, int k, const State* state) {
    const int p = state->swap_with;
    if (p == n || p == k) return;
    const int j = k + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        const std::size_t top = static_cast<std::size_t>(k) * n + j;
        const std::size_t other = static_cast<std::size_t>(p) * n + j;
        const std::uint16_t held = m[top];
        m[top] = m[other];
        m[other] = held;
    }
}

// factor[i] = -(m[i][k] / pivot), so row i becomes row i + factor[i] * row k.
template<class Ops>
__global__ void row_factors(Ops ops, const std::uint16_t* m, int n, int k, const State* state, std::uint16_t* factor) {
    if (state->singular) return;
    const int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        factor[i] = ops.neg(ops.mul(m[static_cast<std::size_t>(i) * n + k], state->inverse));
    }
}

// One thread per entry of the trailing block.
template<class Ops>
__global__ void eliminate(Ops ops, std::uint16_t* m, int n, int k, const State* state, const std::uint16_t* factor) {
    if (state->singular) return;
    const int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    const int i = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        const std::uint16_t f = factor[i];
        if (f != 0) {
            std::uint16_t& entry = m[static_cast<std::size_t>(i) * n + j];
            entry = ops.add(entry, ops.mul(f, m[static_cast<std::size_t>(k) * n + j]));
        }
    }
}

template<class Ops>
__global__ void verify_kernel(Ops ops, TableOps reference, std::uint32_t size, unsigned long long* mismatches) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::size_t>(size) * size) return;
    const auto a = static_cast<std::uint16_t>(index / size);
    const auto b = static_cast<std::uint16_t>(index % size);
    bool bad = ops.add(a, b) != reference.add(a, b) || ops.mul(a, b) != reference.mul(a, b);
    if (b == 0) {
        bad = bad || ops.neg(a) != reference.neg(a);
        if (a != 0) bad = bad || ops.rec(a) != reference.rec(a);
    }
    if (bad) atomicAdd(mismatches, 1ull);
}

int blocks_for(int count, int per_block) { return (count + per_block - 1) / per_block; }

template<class T>
T* device_copy(const std::vector<T>& values) {
    T* pointer = nullptr;
    check(cudaMalloc(&pointer, values.size() * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(pointer, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return pointer;
}

}  // namespace

struct Context::Impl {
    Arithmetic arithmetic;
    std::uint32_t size = 0;
    std::uint16_t generator = 0;
    std::uint16_t* add = nullptr;
    std::uint16_t* mul = nullptr;
    std::uint16_t* neg = nullptr;
    std::uint16_t* rec = nullptr;
    std::uint16_t* log = nullptr;
    std::uint16_t* exp = nullptr;
    std::uint16_t* a = nullptr;
    std::uint16_t* b = nullptr;
    std::uint16_t* c = nullptr;
    std::uint16_t* work = nullptr;
    std::uint16_t* factor = nullptr;
    State* state = nullptr;
    int n = 0;

    TableOps tables() const { return TableOps{add, mul, neg, rec, size}; }
    LogOps<11> logs() const { return LogOps<11>{log, exp, size - 1}; }

    template<class Ops>
    Result run_determinant(Ops ops, const std::uint16_t* source) {
        const auto start = std::chrono::steady_clock::now();
        const std::size_t bytes = static_cast<std::size_t>(n) * n * sizeof(std::uint16_t);
        check(cudaMemcpy(work, source, bytes, cudaMemcpyDeviceToDevice), "copy matrix");
        init_state<<<1, 1>>>(state, n);
        for (int k = 0; k < n; ++k) {
            const int rows = n - k;
            find_pivot<<<blocks_for(rows, line), line>>>(work, n, k, state);
            pivot_step<<<1, 1>>>(ops, work, n, k, state);
            swap_rows<<<blocks_for(rows, line), line>>>(work, n, k, state);
            const int rest = n - k - 1;
            if (rest > 0) {
                row_factors<<<blocks_for(rest, line), line>>>(ops, work, n, k, state, factor);
                const dim3 threads(32, 8);
                const dim3 blocks(blocks_for(rest, 32), blocks_for(rest, 8));
                eliminate<<<blocks, threads>>>(ops, work, n, k, state, factor);
            }
        }
        check(cudaGetLastError(), "determinant kernels");
        State result{};
        check(cudaMemcpy(&result, state, sizeof(State), cudaMemcpyDeviceToHost), "read determinant");
        return Result{result.det, seconds_since(start)};
    }
};

Context::Context(const FieldTables& field, Arithmetic arithmetic) : impl_(new Impl{}) {
    impl_->arithmetic = arithmetic;
    impl_->size = field.size;
    impl_->add = device_copy(field.add);
    impl_->mul = device_copy(field.multiply);
    impl_->neg = device_copy(field.negate);
    impl_->rec = device_copy(field.reciprocal);
    check(cudaMalloc(&impl_->state, sizeof(State)), "cudaMalloc state");

    if (arithmetic == Arithmetic::Logs) {
        if (field.prime != 11 || field.size != 11u * 11u * 11u) {
            throw std::invalid_argument("Log arithmetic is written for GF(11^3)");
        }
        // Find a generator: an element whose powers reach 1 only after size - 1 steps.
        const std::uint32_t size = field.size;
        const std::uint32_t order = size - 1;
        auto mul = [&](std::uint32_t a, std::uint32_t b) { return field.multiply[a * size + b]; };
        std::uint32_t generator = 0;
        for (std::uint32_t g = 2; g < size && generator == 0; ++g) {
            std::uint32_t x = 1;
            std::uint32_t steps = 0;
            do {
                x = mul(x, g);
                ++steps;
            } while (x != 1 && steps < order);
            if (x == 1 && steps == order) generator = g;
        }
        if (generator == 0) throw std::runtime_error("No generator found");
        std::vector<std::uint16_t> exp(2 * order);
        std::vector<std::uint16_t> log(size, 0);
        std::uint32_t x = 1;
        for (std::uint32_t e = 0; e < 2 * order; ++e) {
            exp[e] = static_cast<std::uint16_t>(x);
            if (e < order) log[x] = static_cast<std::uint16_t>(e);
            x = mul(x, generator);
        }
        impl_->generator = static_cast<std::uint16_t>(generator);
        impl_->log = device_copy(log);
        impl_->exp = device_copy(exp);
    }
}

Context::~Context() {
    for (void* pointer : {static_cast<void*>(impl_->add), static_cast<void*>(impl_->mul),
                          static_cast<void*>(impl_->neg), static_cast<void*>(impl_->rec),
                          static_cast<void*>(impl_->log), static_cast<void*>(impl_->exp),
                          static_cast<void*>(impl_->a), static_cast<void*>(impl_->b),
                          static_cast<void*>(impl_->c), static_cast<void*>(impl_->work),
                          static_cast<void*>(impl_->factor), static_cast<void*>(impl_->state)}) {
        if (pointer) cudaFree(pointer);
    }
    delete impl_;
}

std::string Context::device_name() const {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    return properties.name;
}

std::uint16_t Context::generator() const { return impl_->generator; }

unsigned long long Context::verify_arithmetic() const {
    unsigned long long* mismatches = nullptr;
    check(cudaMalloc(&mismatches, sizeof(unsigned long long)), "cudaMalloc mismatches");
    check(cudaMemset(mismatches, 0, sizeof(unsigned long long)), "cudaMemset mismatches");
    const std::size_t pairs = static_cast<std::size_t>(impl_->size) * impl_->size;
    const int blocks = static_cast<int>((pairs + line - 1) / line);
    if (impl_->arithmetic == Arithmetic::Logs) {
        verify_kernel<<<blocks, line>>>(impl_->logs(), impl_->tables(), impl_->size, mismatches);
    } else {
        verify_kernel<<<blocks, line>>>(impl_->tables(), impl_->tables(), impl_->size, mismatches);
    }
    check(cudaGetLastError(), "verify kernel");
    unsigned long long count = 0;
    check(cudaMemcpy(&count, mismatches, sizeof(count), cudaMemcpyDeviceToHost), "read mismatches");
    cudaFree(mismatches);
    return count;
}

double Context::upload(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b, std::size_t n) {
    const auto start = std::chrono::steady_clock::now();
    impl_->n = static_cast<int>(n);
    const std::size_t bytes = n * n * sizeof(std::uint16_t);
    impl_->a = device_copy(a);
    impl_->b = device_copy(b);
    check(cudaMalloc(&impl_->c, bytes), "cudaMalloc C");
    check(cudaMalloc(&impl_->work, bytes), "cudaMalloc work");
    check(cudaMalloc(&impl_->factor, n * sizeof(std::uint16_t)), "cudaMalloc factor");
    check(cudaDeviceSynchronize(), "upload");
    return seconds_since(start);
}

double Context::multiply() {
    const auto start = std::chrono::steady_clock::now();
    const int n = impl_->n;
    const dim3 threads(tile, tile);
    const dim3 blocks(blocks_for(n, tile), blocks_for(n, tile));
    if (impl_->arithmetic == Arithmetic::Logs) {
        product_kernel<<<blocks, threads>>>(impl_->logs(), impl_->a, impl_->b, impl_->c, n);
    } else {
        product_kernel<<<blocks, threads>>>(impl_->tables(), impl_->a, impl_->b, impl_->c, n);
    }
    check(cudaGetLastError(), "product kernel");
    check(cudaDeviceSynchronize(), "product");
    return seconds_since(start);
}

Result Context::determinant(int which) {
    const std::uint16_t* source = which == 0 ? impl_->a : which == 1 ? impl_->b : impl_->c;
    if (impl_->arithmetic == Arithmetic::Logs) {
        return impl_->run_determinant(impl_->logs(), source);
    }
    return impl_->run_determinant(impl_->tables(), source);
}

std::vector<std::uint16_t> Context::download_product() const {
    std::vector<std::uint16_t> product(static_cast<std::size_t>(impl_->n) * impl_->n);
    check(cudaMemcpy(product.data(), impl_->c, product.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
          "download product");
    return product;
}

}  // namespace gpu
