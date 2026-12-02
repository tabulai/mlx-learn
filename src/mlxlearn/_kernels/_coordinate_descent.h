// A sweep works in feature space for a cached Gram, or in sample space for
// wide designs. Both forms keep their residual up to date after each change.
struct CoordinateFit {
    const double *matrix, *rhs, *initial;
    int features, width, max_iter;
    double l1, l2, tolerance, energy;
    bool positive;
};

template <bool Gram>
int coordinate_sweeps(const CoordinateFit& fit, double* coef, double* residual,
                      double* diagonal, int* active) {
    const auto [matrix,rhs,initial,d,width,max_iter,l1,l2,tol,energy,positive] = fit;
    std::copy_n(rhs,width,residual);
    for (int j=0; j<d; ++j) {
        const double* column = matrix+size_t(j)*width;
        diagonal[j] = Gram ? column[j] : cblas_ddot(width,column,1,column,1);
        coef[j] = initial[j];
        if (coef[j]!=0.) cblas_daxpy(width,-coef[j],column,1,residual,1);
    }
    bool full = true;
    int active_count = d;
    for (int sweep=0; sweep<max_iter; ++sweep) {
        double update = 0., peak = 0.;
        for (int k=0; k<(full ? d : active_count); ++k) {
            const int j = full ? k : active[k];
            const double* column = matrix+size_t(j)*width;
            const double rho = (Gram ? residual[j] : cblas_ddot(width,column,1,residual,1))
                               + diagonal[j]*coef[j];
            const double value = positive ? std::max(rho-l1,0.)
                : std::copysign(std::max(std::abs(rho)-l1,0.),rho);
            const double denom = diagonal[j]+l2;
            const double next = denom>0. ? value/denom : 0.;
            const double step = next-coef[j];
            if (step!=0.) cblas_daxpy(width,-step,column,1,residual,1);
            coef[j] = next;
            update = std::max(update,std::abs(step));
            peak = std::max(peak,std::abs(next));
        }
        const bool settled = update <= tol*peak;
        if (settled && full) {
            const double residual_energy = Gram
                ? std::max(0., energy-cblas_ddot(d,rhs,1,coef,1)-cblas_ddot(d,residual,1,coef,1))
                : cblas_ddot(width,residual,1,residual,1);
            double dual_norm = 0., norm2 = 0., kkt2 = 0., gap = 0.;
            for (int j=0; j<d; ++j) {
                const double* column = matrix+size_t(j)*width;
                const double gradient = (Gram ? residual[j] : cblas_ddot(width,column,1,residual,1))
                                        - l2*coef[j];
                dual_norm = std::max(dual_norm,positive ? gradient : std::abs(gradient));
                norm2 += coef[j]*coef[j];
                if (l1==0.) {
                    const double violation = positive && coef[j]==0. ? std::max(gradient,0.) : gradient;
                    kkt2 += violation*violation;
                }
            }
            const double scale = dual_norm>l1 ? l1/dual_norm : 1.;
            if (l1==0.) {
                gap = kkt2/(2*l2);
            } else {
                for (int j=0; j<d; ++j) {
                    if (coef[j]==0.) continue;
                    const double* column = matrix+size_t(j)*width;
                    const double gradient = (Gram ? residual[j] : cblas_ddot(width,column,1,residual,1))
                                            - l2*coef[j];
                    gap += std::max(0.,l1*std::abs(coef[j])-scale*coef[j]*gradient);
                }
                gap += .5*(1-scale)*(1-scale)*(residual_energy+l2*norm2);
            }
            if (gap <= tol*energy) return sweep+1;
        }
        if constexpr (!Gram) {
            if (full) {
                active_count = 0;
                for (int j=0; j<d; ++j) if (coef[j]!=0.) active[active_count++]=j;
            }
            // Periodically revisit the full problem even if the active
            // variables still move. An omitted feature can enter next.
            full = settled || active_count==d || (sweep+1)%8==0;
        }
    }
    return max_iter;
}

PyObject* coordinate_descent(PyObject*, PyObject* args) {
    PyObject *matrix, *rhs, *initial;
    double l1, l2, tol, energy;
    int max_iter, positive, gram;
    if (!PyArg_ParseTuple(args,"OOOddddipp",&matrix,&rhs,&initial,&l1,&l2,&tol,&energy,
                          &max_iter,&positive,&gram)) return nullptr;
    Buffer data, target, start;
    if (!data.get(matrix,2) || data.v.itemsize!=8 || !target.get(rhs,1,data.v.shape[1]) ||
        !start.get(initial,1,data.v.shape[0]) || data.v.shape[0]>INT_MAX || data.v.shape[1]>INT_MAX ||
        (gram && data.v.shape[0]!=data.v.shape[1]) || max_iter<=0 || l1<0. || l2<0. ||
        !(l1+l2>0.)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"Invalid coordinate descent inputs");
        return nullptr;
    }
    const int d = int(data.v.shape[0]), width = int(data.v.shape[1]);
    try {
        std::vector<double> coef(d), residual(width), diagonal(d);
        std::vector<int> active(d);
        CoordinateFit fit{data.doubles(),target.doubles(),start.doubles(),d,width,max_iter,
                          l1,l2,tol,energy,bool(positive)};
        int passes;
        Py_BEGIN_ALLOW_THREADS
        passes = gram ? coordinate_sweeps<true>(fit,coef.data(),residual.data(),diagonal.data(),active.data())
            : coordinate_sweeps<false>(fit,coef.data(),residual.data(),diagonal.data(),active.data());
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(y#i)",reinterpret_cast<const char*>(coef.data()),
                             Py_ssize_t(d)*sizeof(double),passes);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error&) {
        return PyErr_NoMemory();
    }
}
