// GPU version of the cached determinant program.
// The host side uses the cached (v2) finite field exactly like main.cpp: same seed,
// same matrices, same output format. The GPU side works on the 2-byte element numbers.
//
// Usage: gpu_determinant <n> [tables|logs] [--cpu]
//   tables : the v2 lookup tables copied to GPU memory
//   logs   : digit-wise addition plus log/exp tables for multiplication
//   --cpu  : also run the same table arithmetic on one CPU core and compare

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <algebra/finite_fields/finite_fields.hpp>

#include "gpu_kernels.cuh"

namespace {

using Field = algebra::FiniteField<11, 3>;
using Element = Field::Element;
using Tables = algebra::FiniteFieldTables<11, 3, algebra::FirstEnumeratedIrreducible>;
constexpr std::uint32_t seed = 123456u;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Same generator as main.cpp, so the matrices are identical.
std::uint32_t draw_coefficient(std::mt19937& generator, std::uint32_t prime) {
    constexpr std::uint64_t range = std::uint64_t{1} << 32;
    const std::uint64_t limit = range - range % prime;
    for (;;) {
        const std::uint64_t value = generator();
        if (value < limit) {
            return static_cast<std::uint32_t>(value % prime);
        }
    }
}

Element next_element(std::mt19937& generator) {
    Element::polynomial_type polynomial;
    for (std::size_t degree = 0; degree < Field::extension_degree; ++degree) {
        const auto coefficient = draw_coefficient(generator, Field::characteristic);
        polynomial.set_coefficient(degree, Element::coefficient_type::from_integer(coefficient));
    }
    return Element::from_polynomial(polynomial);
}

std::uint16_t number_of(const Element& value) {
    return static_cast<std::uint16_t>(Element::get_index(value.representative()));
}

void populate(std::size_t n, std::vector<std::uint16_t>& a, std::vector<std::uint16_t>& b) {
    std::mt19937 generator(seed);
    a.resize(n * n);
    b.resize(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            a[i * n + j] = number_of(next_element(generator));
            b[i * n + j] = number_of(next_element(generator));
        }
    }
}

void print_determinant(const char* name, std::uint16_t number, double elapsed) {
    const Element value = Element::from_index(number);
    std::cout << name << " = " << value << '\n';
    std::cout << "Coefficients [";
    for (std::size_t degree = 0; degree < Field::extension_degree; ++degree) {
        if (degree != 0) {
            std::cout << ", ";
        }
        std::cout << value.coefficient(degree);
    }
    std::cout << "]\nSeconds " << elapsed << '\n' << std::flush;
}

// CPU reference with the same v2 tables, on one core.
std::vector<std::uint16_t> cpu_product(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b,
                                       std::size_t n, const Tables& t) {
    const std::size_t q = t.size;
    std::vector<std::uint16_t> c(n * n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t row = static_cast<std::size_t>(a[i * n + k]) * q;
            for (std::size_t j = 0; j < n; ++j) {
                std::uint16_t& entry = c[i * n + j];
                entry = t.add[entry * q + t.multiply[row + b[k * n + j]]];
            }
        }
    }
    return c;
}

std::uint16_t cpu_determinant(std::vector<std::uint16_t> m, std::size_t n, const Tables& t) {
    const std::size_t q = t.size;
    std::uint16_t det = 1;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        while (p < n && m[p * n + k] == 0) ++p;
        if (p == n) return 0;
        if (p != k) {
            for (std::size_t j = k; j < n; ++j) std::swap(m[k * n + j], m[p * n + j]);
            det = t.negate[det];
        }
        const std::uint16_t pivot = m[k * n + k];
        det = t.multiply[det * q + pivot];
        const std::uint16_t inverse = t.reciprocal[pivot];
        for (std::size_t i = k + 1; i < n; ++i) {
            if (m[i * n + k] == 0) continue;
            const std::uint16_t factor = t.negate[t.multiply[m[i * n + k] * q + inverse]];
            const std::size_t row = static_cast<std::size_t>(factor) * q;
            for (std::size_t j = k + 1; j < n; ++j) {
                std::uint16_t& entry = m[i * n + j];
                entry = t.add[entry * q + t.multiply[row + m[k * n + j]]];
            }
        }
    }
    return det;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto total_start = Clock::now();
        const std::size_t n = argc > 1 ? std::stoul(argv[1]) : 1024;
        const std::string mode = argc > 2 ? argv[2] : "tables";
        const bool run_cpu = argc > 3 && std::string(argv[3]) == "--cpu";
        if (mode != "tables" && mode != "logs") {
            throw std::invalid_argument("Mode must be tables or logs");
        }

        Field::initialize();
        std::cout << std::fixed << std::setprecision(6)
                  << "Matrix dimension " << n << '\n'
                  << "Seed " << seed << '\n'
                  << "Field order " << Field::cardinality() << '\n'
                  << "Modulus " << Field::modulus() << '\n'
                  << "Arithmetic " << mode << '\n';

        const auto tables_start = Clock::now();
        const Tables& t = Tables::get();
        gpu::FieldTables field;
        field.prime = Field::characteristic;
        field.size = static_cast<std::uint32_t>(t.size);
        field.add = t.add;
        field.multiply = t.multiply;
        field.negate = t.negate;
        field.reciprocal = t.reciprocal;
        std::cout << "Table build seconds " << seconds(tables_start) << '\n';

        const auto setup_start = Clock::now();
        gpu::Context context(field, mode == "logs" ? gpu::Arithmetic::Logs : gpu::Arithmetic::Tables);
        std::cout << "GPU " << context.device_name() << '\n';
        if (mode == "logs") {
            std::cout << "Generator " << Element::from_index(context.generator()) << '\n';
        }
        const unsigned long long mismatches = context.verify_arithmetic();
        std::cout << "Arithmetic mismatches on GPU " << mismatches << " of "
                  << static_cast<std::size_t>(field.size) * field.size << " pairs\n"
                  << "GPU setup seconds " << seconds(setup_start) << '\n' << std::flush;
        if (mismatches != 0) {
            throw std::runtime_error("GPU arithmetic does not match the v2 tables");
        }

        std::cout << "Generating A and B\n" << std::flush;
        const auto generation_start = Clock::now();
        std::vector<std::uint16_t> a;
        std::vector<std::uint16_t> b;
        populate(n, a, b);
        std::cout << "Generation seconds " << seconds(generation_start) << '\n';
        std::cout << "Upload seconds " << context.upload(a, b, n) << '\n';

        std::cout << "Computing C = A * B\n" << std::flush;
        std::cout << "Product seconds " << context.multiply() << '\n' << std::flush;

        const char* names[] = {"det(A)", "det(B)", "det(C)"};
        std::uint16_t dets[3] = {};
        for (int which = 0; which < 3; ++which) {
            std::cout << "Computing " << names[which] << '\n' << std::flush;
            const gpu::Result result = context.determinant(which);
            dets[which] = result.value;
            print_determinant(names[which], result.value, result.seconds);
        }

        const Element product = Element::from_index(dets[0]).multiply(Element::from_index(dets[1]));
        const bool identity = product == Element::from_index(dets[2]);
        std::cout << "det(A) * det(B) = " << product << '\n'
                  << "Identity verified " << (identity ? "true" : "false") << '\n' << std::flush;

        bool cpu_matches = true;
        if (run_cpu) {
            const auto product_start = Clock::now();
            const std::vector<std::uint16_t> c = cpu_product(a, b, n, t);
            std::cout << "CPU product seconds " << seconds(product_start) << '\n';
            const bool same_product = c == context.download_product();
            std::cout << "CPU product matches GPU " << (same_product ? "true" : "false") << '\n';
            cpu_matches = same_product;
            const std::vector<std::uint16_t>* inputs[] = {&a, &b, &c};
            for (int which = 0; which < 3; ++which) {
                const auto det_start = Clock::now();
                const std::uint16_t value = cpu_determinant(*inputs[which], n, t);
                std::cout << "CPU " << names[which] << " seconds " << seconds(det_start)
                          << " matches GPU " << (value == dets[which] ? "true" : "false") << '\n' << std::flush;
                cpu_matches = cpu_matches && value == dets[which];
            }
        }

        std::cout << "Total seconds " << seconds(total_start) << '\n';
        return identity && cpu_matches ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
