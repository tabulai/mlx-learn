// The lower half of A'A for a matrix A with k columns and n rows, or that added to the output.
#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>

// Accelerate keeps a narrow symmetric product on the core: below 8 columns if A is stored by rows, below 32 if it
// is stored by columns. A general product does twice the work on the matrix unit and is 3 to 15 times faster. It
// has to add to its output, or Accelerate recognizes the symmetric case again.
inline void gram_product(CBLAS_ORDER order, int k, int n, const double* a, int lead, bool add,
                         double* gram, int stride) {
    if (k >= (order == CblasRowMajor ? 8 : 32)) {
        cblas_dsyrk(order,CblasLower,CblasTrans,k,n,1.,a,lead,add ? 1. : 0.,gram,stride);
        return;
    }
    if (!add) for (int i=0; i<k; ++i) std::fill_n(gram+size_t(i)*stride,k,0.);
    cblas_dgemm(order,CblasTrans,CblasNoTrans,k,k,n,1.,a,lead,a,lead,1.,gram,stride);
}
