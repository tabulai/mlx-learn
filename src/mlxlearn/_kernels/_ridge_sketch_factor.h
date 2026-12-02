// Build B from selected Gram columns C = A.T @ A[:, J] so I - B.T @ B
// preconditions the shifted normal matrix. B is used only for approximate PCG.
#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static bool ridge_sketch_factor(float* cross, const uint32_t* columns, uint32_t side,
                                uint32_t rank, float alpha, float* basis) {
    std::vector<float> gram(size_t(rank) * rank);
    cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, rank, side, 1.f, cross, rank,
                0.f, gram.data(), rank);
    float largest = 0;
    for (uint32_t i = 0; i < rank; ++i) largest = std::max(largest, gram[i * rank + i]);
    if (!std::isfinite(largest) || largest <= 0) return false;

    // Factor C.T @ C + alpha * C[J, :]. The relative diagonal floor keeps
    // nearly dependent columns from creating large binary32 weights.
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double a = gram[i * rank + j] + double(alpha) * cross[columns[i] * rank + j];
            for (uint32_t k = 0; k < j; ++k)
                a -= double(gram[i * rank + k]) * gram[j * rank + k];
            if (i == j) {
                a += largest * 3.e-6;
                if (!(a > 0) || !std::isfinite(a)) return false;
                gram[i * rank + i] = float(std::sqrt(a));
            } else {
                gram[i * rank + j] = float(a / gram[j * rank + j]);
            }
        }
    }
    // cross stores C in row-major order. Solve B.T = C L^-T.
    cblas_strsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                side, rank, 1.f, gram.data(), rank, cross, rank);
    for (uint32_t i = 0; i < side; ++i)
        for (uint32_t j = 0; j < rank; ++j) basis[j * side + i] = cross[i * rank + j];
    return true;
}
