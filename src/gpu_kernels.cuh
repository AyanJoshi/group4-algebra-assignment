#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Plain C++ interface to the GPU code. The host program fills FieldTables from
// the cached (v2) finite field and never sees any CUDA types.
namespace gpu {

struct FieldTables {
    std::uint32_t prime = 0;                 // 11
    std::uint32_t size = 0;                  // 1331, numbered c0 + 11 c1 + 121 c2
    std::vector<std::uint16_t> add;          // add[a * size + b]
    std::vector<std::uint16_t> multiply;     // multiply[a * size + b]
    std::vector<std::uint16_t> negate;       // negate[a]
    std::vector<std::uint16_t> reciprocal;   // reciprocal[a], a != 0
};

// Tables: the v2 tables copied to GPU memory as they are.
// Logs: digit-wise addition plus 1331-entry log and exp tables for multiplication.
enum class Arithmetic { Tables, Logs };

struct Result {
    std::uint16_t value = 0;
    double seconds = 0.0;
};

class Context {
public:
    Context(const FieldTables& field, Arithmetic arithmetic);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    std::string device_name() const;
    std::uint16_t generator() const;               // generator used by Logs (0 for Tables)
    unsigned long long verify_arithmetic() const;  // mismatches against the v2 tables, all pairs
    double upload(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b, std::size_t n);
    double multiply();                             // C = A * B on the GPU
    Result determinant(int which);                 // 0 = A, 1 = B, 2 = C
    std::vector<std::uint16_t> download_product() const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace gpu
