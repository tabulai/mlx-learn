// Apple Accelerate panels shared by the host and hybrid coordinate solvers.
#pragma once
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <memory>

namespace coordinate_gram {

inline bool supported(size_t rows, size_t columns) {
    return rows >= 32768 && rows <= 131072 && columns >= 384 && columns < 768;
}

// Each job borrows its rows from the original C-order array. Independent SYRK
// calls use both CPU clusters without packing a centered copy of the design.
struct Panels {
    static constexpr size_t count = 4;
    const float* data;
    size_t rows, columns, cells;
    std::unique_ptr<float[]> partial;

    Panels(const float* x, size_t n, size_t d) : data(x), rows(n), columns(d),
        cells(d*d), partial(new float[count*cells]) {}

    static void multiply(void* context, size_t panel) {
        const auto& self = *static_cast<const Panels*>(context);
        const size_t start = panel*self.rows/count, end = (panel+1)*self.rows/count;
        const int d = int(self.columns);
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, d, int(end-start), 1.f,
                    self.data+start*d, d, 0.f, self.partial.get()+panel*self.cells, d);
    }

    double value(size_t row, size_t col) const {
        const size_t index = row*columns+col;
        double sum = 0.;
        for (size_t p=0; p<count; ++p) sum += partial[p*cells+index];
        return sum;
    }
};

inline double mean_product(const double* center, size_t n, size_t i, size_t j) {
    return center ? (double(n)*center[i])*center[j] : 0.;
}

} // namespace coordinate_gram
