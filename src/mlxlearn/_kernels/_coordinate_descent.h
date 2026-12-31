// Least squares with an L1 and an L2 penalty: coordinate passes, joined by Newton steps where those are cheaper.
// GramSolver works on X'X. WorkingSetSolver works on the design and keeps to the features that matter.

// Accelerate runs axpy on the matrix unit from about 250 elements, but dot only from about 900 (1,860 in
// binary32). In between, a loop that alternates them waits for its residual to move back and forth, and code
// that stays on the core is 2 to 4 times faster. Just above, it is hardly slower.
template <typename T>
inline T short_dot(int n, const T* a, const T* b) {
#pragma clang fp reassociate(on) contract(fast)
    T sum = 0;
#pragma clang loop vectorize(enable) interleave_count(8)
    for (int i=0; i<n; ++i) sum += a[i]*b[i];
    return sum;
}

template <typename T>
inline void short_axpy(int n, T scale, const T* a, T* b) {
#pragma clang fp contract(fast)
#pragma clang loop vectorize(assume_safety) interleave_count(8)
    for (int i=0; i<n; ++i) b[i] += scale*a[i];
}

inline double dot(int n, const double* a, const double* b) {
    return n<1000 ? short_dot(n,a,b) : cblas_ddot(n,a,1,b,1);
}
inline double dot(int n, const float* a, const float* b) {
    return n<1920 ? short_dot(n,a,b) : cblas_sdot(n,a,1,b,1);
}
inline void axpy(int n, double scale, const double* a, double* b) {
    n<1000 ? short_axpy(n,scale,a,b) : cblas_daxpy(n,scale,a,1,b,1);
}
inline void axpy(int n, float scale, const float* a, float* b) {
    n<1920 ? short_axpy(n,scale,a,b) : cblas_saxpy(n,scale,a,1,b,1);
}

struct Penalty {
    double l1, l2;
    bool positive;
    double unit = 0.;    // norm of the target, in rounding errors

    // Smaller gradients of a feature may be nothing but rounding errors. These grow with its norm.
    double noise(double curvature) const { return curvature>0. ? unit*std::sqrt(curvature) : 0.; }

    // How much of a gradient counts against the L1 bound.
    double size(double gradient) const { return positive ? gradient : std::abs(gradient); }

    double minimizer(double rho, double curvature) const {
        const double value = positive ? std::max(rho-l1,0.) : std::copysign(std::max(std::abs(rho)-l1,0.),rho);
        return curvature+l2>0. ? value/(curvature+l2) : 0.;
    }

    // Duality gap from the products X'r. The ridge penalty acts like extra rows sqrt(l2) I with target zero, and
    // their residual is scaled until it is feasible for the L1 bound.
    template <typename T>
    double gap(int count, const double* coef, const T* products, const double* curvature, size_t stride,
               double residual_energy) const {
        double bound = l1, norm2 = 0., kkt2 = 0., sum = 0.;
        for (int j=0; j<count; ++j) {
            const double gradient = products[j]-l2*coef[j];
            const double violation = positive && coef[j]==0. ? std::max(gradient,0.) : gradient;
            if (size(gradient)>bound && size(gradient)>l1+noise(curvature[j*stride])) bound = size(gradient);
            norm2 += coef[j]*coef[j];
            kkt2 += violation*violation;
        }
        if (l1==0.) return kkt2/(2*l2);
        const double scale = l1/bound;
        for (int j=0; j<count; ++j)
            if (coef[j]!=0.) sum += std::max(0.,l1*std::abs(coef[j])-scale*coef[j]*(products[j]-l2*coef[j]));
        return sum+.5*(1-scale)*(1-scale)*(residual_energy+l2*norm2);
    }
};

// What one pass over the coordinates shows about convergence.
struct Pass {
    double violation = 0., excess = 0., norm1 = 0., step = 0., peak = 0.;
    bool same = true;    // no coefficient became zero or nonzero

    void record(double change, double curvature, double next, const Penalty& p) {
        const double moved = std::abs(change)*curvature;
        violation = std::max(violation,moved);
        if (moved>excess && moved>p.noise(curvature)) excess = moved;    // more than rounding
        norm1 += std::abs(next);
        same &= (next==0.)==(next==change);
        step = std::max(step,std::abs(change));
        peak = std::max(peak,std::abs(next));
    }
    bool settled(double tol) const { return step<=tol*peak; }
    // Estimate of the gap when the violation has shrunk by a factor.
    double gap(const Penalty& p, double shrink, size_t count, double energy) const {
        const double left = violation*shrink, above = excess*shrink/p.l1;
        return p.l1>0. ? norm1*left+.5*above*above*energy : count*left*left/(2*p.l2);
    }
};

// Flops of the matrix unit in the time of one flop of a pass.
constexpr double kMatrixSpeed = 15.;

inline double relative(double goal, double energy) { return energy>0. ? goal/energy : 0.; }

// Minimize 1/2 w'Gw - b'w plus the penalty.
class GramSolver {
    std::vector<double> factor, step, crossing, image;
    std::vector<int> support, stops;

public:
    double room = 0.;     // flops left for Newton steps
    static double step_flops(double s, double m) { return s*(s*(s/(3*kMatrixSpeed)+1)+2*m); }

    // The gradient holds b-Gw on entry and exit. An eager solve takes Newton steps after every pass, otherwise
    // only when passes converge slowly. Returns the number of passes.
    int solve(const double* gram, size_t stride, int m, const double* rhs, const Penalty& p, double energy,
              double goal, int limit, bool eager, double* coef, double* gradient) {
        const bool plain = !eager && limit<20, fresh = std::none_of(coef,coef+m,[](double w) { return w!=0.; });
        const double tol = relative(goal,energy);
        double before = 0.;
        bool last = false, stepped = false;    // by Newton since the last pass
        int wait = eager ? 0 : 1, used = 0;
        while (used<limit) {
            Pass pass;
            for (int j=0; j<m; ++j) {
                const double* column = gram+j*stride;
                const double next = p.minimizer(gradient[j]+column[j]*coef[j],column[j]), change = next-coef[j];
                if (change!=0.) axpy(m,-change,column,gradient);
                coef[j] = next;
                pass.record(change,column[j]+p.l2,next,p);
            }
            ++used;
            const bool fast = !eager && pass.violation<.3*before;
            const double residual = std::max(0.,energy-dot(m,rhs,coef)-dot(m,gradient,coef));
            if (p.gap(m,coef,gradient,gram,stride+1,residual)<=goal) {
                // One more round for the coefficients, unless the last passes or a Newton step made them accurate.
                const bool accurate = plain || (pass.same && (fast || stepped));
                if (last || (accurate && pass.settled(tol))) break;
                last = !plain && (stepped || !fast);
            } else if (pass.step==0.) {
                break;
            }
            before = pass.violation;
            if (plain) continue;
            stepped = used==2 && fresh && !eager && !fast && 2*std::count(coef,coef+m,0.)<=m;
            if (stepped) guess(gram,stride,m,rhs,p,coef,gradient);
            if (!last && (wait-->0 || fast)) continue;
            // Solve for the nonzero coordinates, again without those that reached zero on the way.
            wait = 5;
            stepped = true;
            for (bool more=true; more && room>0.;)
                if (newton(gram,stride,m,rhs,p,coef,gradient,more)) wait = 0;
        }
        return used;
    }

private:
    static double objective(const Penalty& p, int m, const double* rhs, const double* coef, const double* gradient) {
        double sum = 0.;
        for (int j=0; j<m; ++j) sum += p.l1*std::abs(coef[j])+.5*coef[j]*(p.l2*coef[j]-rhs[j]-gradient[j]);
        return sum;
    }

    // When most coordinates are in use, the signs of b may already be those of the solution.
    void guess(const double* gram, size_t stride, int m, const double* rhs, const Penalty& p,
               double* coef, double* gradient) {
        std::vector<double> signs(m), left(rhs,rhs+m);
        for (int j=0; j<m; ++j) if (p.size(rhs[j])>p.l1) signs[j] = std::copysign(1e-100,rhs[j]);
        bool more;
        if (!newton(gram,stride,m,rhs,p,signs.data(),left.data(),more) || more ||
            objective(p,m,rhs,signs.data(),left.data())>=objective(p,m,rhs,coef,gradient)) return;
        std::copy(signs.begin(),signs.end(),coef);
        std::copy(left.begin(),left.end(),gradient);
    }

    // A step towards the solution for the nonzero coordinates. With an L1 penalty or a bound their signs are fixed,
    // and those that would change sign stop at zero. Returns whether the objective fell, and whether another step can
    // follow.
    bool newton(const double* gram, size_t stride, int m, const double* rhs, const Penalty& p,
                double* coef, double* gradient, bool& more) {
        more = false;
        support.clear();
        for (int j=0; j<m; ++j) if (coef[j]!=0.) support.push_back(j);
        __CLPK_integer s = __CLPK_integer(support.size()), one = 1, info;
        if (!s) return false;
        room -= step_flops(s,m);
        factor.resize(size_t(s)*s);
        image.resize(s);
        double before = 0.;
        const auto shift = [&](int j) { return p.l2+1e-10*gram[j*stride+j]; };  // copes with dependent features
        for (int k=0; k<s; ++k) {
            const int j = support[k];
            const double* from = gram+j*stride;
            double* to = factor.data()+size_t(k)*s;
            for (int i=k; i<s; ++i) to[i] = from[support[i]];
            to[k] += shift(j);
            image[k] = gradient[j]-p.l2*coef[j]-std::copysign(p.l1,coef[j]);
            before += p.l1*std::abs(coef[j])+.5*coef[j]*(p.l2*coef[j]-rhs[j]-gradient[j]);
        }
        step = image;
        char lower[] = "L";
        dpotrf_(lower,&s,factor.data(),&s,&info);
        if (info) return false;
        dpotrs_(lower,&s,&one,factor.data(),&s,step.data(),&s,&info);
        stops.clear();
        crossing.assign(s,INFINITY);
        double slope = 0., curvature = 0.;
        for (int k=0; k<s; ++k) {
            const double old = coef[support[k]], next = old+step[k];
            slope -= step[k]*image[k];
            image[k] -= shift(support[k])*step[k];
            curvature += step[k]*(image[k]+p.l2*step[k]);
            if ((p.l1==0. && !p.positive) || old*next>0.) continue;
            crossing[k] = old/(old-next);
            stops.push_back(k);
        }
        double length = lowest_point(gram,stride,p,coef,gradient,slope,curvature,1e-16*std::abs(before));
        const bool fell = length>0.;
        // The gap follows the gradient, not the objective. A whole step still helps it when the objective does not
        // show it.
        if (!fell) {
            if (!stops.empty()) return false;
            length = 1.;
        }
        for (int k=0; k<s; ++k) {
            const int j = support[k];
            const double next = crossing[k]<=length ? 0. : coef[j]+length*step[k];
            axpy(m,coef[j]-next,gram+j*stride,gradient);
            coef[j] = next;
        }
        more = !stops.empty();
        return fell;
    }

    // Along a step the objective is a quadratic function from each stop to the next. Returns where it is lowest, or
    // zero when it falls by no more than rounding. `image` is the product of the Gram matrix and the step.
    double lowest_point(const double* gram, size_t stride, const Penalty& p, const double* coef,
                        const double* gradient, double slope, double curvature, double rounding) {
        double at = 0., value = 0., lowest = -rounding, best = 0., largest = curvature;
        const auto advance = [&](double to) {
            const double way = to-at;
            if (slope<0. && slope+curvature*way>0. && value-.5*slope*slope/curvature<lowest) {
                lowest = value-.5*slope*slope/curvature;
                best = at-slope/curvature;
            }
            value += way*(slope+.5*curvature*way);
            slope += way*curvature;
            at = to;
            if (value<lowest) { lowest = value; best = to; }
        };
        std::sort(stops.begin(),stops.end(),[&](int a, int b) { return crossing[a]<crossing[b]; });
        for (size_t c=0; c<stops.size(); ++c) {
            const int k = stops[c], j = support[k];
            const double* column = gram+j*stride;
            advance(crossing[k]);
            double pull = image[k], left = gradient[j]-at*image[k];
            for (size_t e=0; e<c; ++e) {
                const double common = step[stops[e]]*column[support[stops[e]]];
                pull -= common;
                left += (at-crossing[stops[e]])*common;
            }
            slope += step[k]*(left-std::copysign(p.l1,coef[j]));
            curvature -= step[k]*(2*pull-step[k]*column[j]+p.l2*step[k]);
            // Dependent features take steps so long that nothing but their rounding is left once they have stopped.
            // The next step goes on from the best point so far.
            largest = std::max(largest,curvature);
            if (curvature<=1e-8*largest) return best;
        }
        advance(1.);
        return best;
    }
};

// Solve for a working set: the features in use and those that violate optimality most. When there are many, the
// L1 penalty falls in steps, so that the set stays close to the final support.
template <typename T>
class WorkingSetSolver {
    static constexpr int kPasses = 5;              // before their results are combined
    static constexpr double kGramRoom = 1<<25;     // numbers a Gram system may hold, or as many as the design
    static constexpr double kShare = .2;           // of the cost of a Gram system for all features
    static constexpr double kFall = .5;            // the penalty falls at least by this factor from step to step
    static constexpr double kDense = .7;           // features in use per row that make the dual problem worthwhile
    const T* design;
    const double* target;
    const int n, d;
    const Penalty full;
    const double energy;
    std::vector<T> residual, products, iterates, residuals, mixed;
    std::vector<double> curvature, mixed_coef;
    std::vector<int> set, fresh;
    // Gram system of the packed features: their columns, and products with each other and with the target.
    std::vector<int> packed, position;
    std::unique_ptr<double[]> columns, gram;
    std::vector<double> rhs, right, values, gradient, exact;
    size_t stride = 0;
    double room = 0., tol = 0., level = INFINITY;
    double coupling = -1.;    // mean squared correlation of two features
    bool settled = true, partial = false, whole = false;
    GramSolver solver;

    const T* column(int j) const { return design+size_t(j)*n; }

public:
    std::vector<double> coef;
    int passes = 0;

    WorkingSetSolver(const T* design_, const double* target_, int n_, int d_, const Penalty& p, double energy_,
                     const double* initial)
        : design(design_), target(target_), n(n_), d(d_), full(p), energy(energy_), residual(target_,target_+n_),
          products(d_), curvature(d_,-1.), position(d_,-1), coef(initial,initial+d_) {
        for (int j=0; j<d; ++j) if (coef[j]!=0.) axpy(n,T(-coef[j]),column(j),residual.data());
    }

    // Stops at the goal, after `limit` passes, or when rounding hides further progress.
    void solve(double goal, int limit) {
        tol = relative(goal,energy);
        whole = limit>=20 && limit<100 && n>=8*d && d<=1024;
        // Plain passes get further than a solver stopped halfway.
        if (limit<100 && !whole) return cycle(goal,limit);
        // Costs are in flops of a pass. Passes over long columns run on the matrix unit, too.
        const double speed = n<1000 ? 18. : 5., scale = sizeof(T)/8., most = std::max(kGramRoom,double(n)*d);
        const double full_system = (n+1.5*d)*d*d/speed;
        room = 4.*n*d*limit;    // Newton steps may cost as much as the passes that the limit allows
        double expected = 0., lowest = INFINITY, spent = 0., swept = 0., first = 0.;
        int start = -1;    // passes before the first gap at the full penalty
        bool done = false, dense = full.l2>0. && n*(n+128.)<=most;    // the dual problem may be worthwhile
        double largest = 0., square = 0.;
        multiply();
        for (T product : products) {
            largest = std::max(largest,full.size(product));
            square += double(product)*product;
        }
        // A strong ridge penalty leaves little to each feature, and there may be more of them in use than rows.
        const bool spread = full.l1*largest<=full.l2*energy;
        // With more features than rows and a small penalty, almost every fit of the target meets the goal. Passes
        // find one soon.
        const bool loose = d>n && full.l1*energy/largest+.5*full.l2*energy*energy/square<=goal;
        // Passes converge the slower, the more a feature has in common with the others.
        const auto estimate = [&](double m, double gap) {
            const double common = coupling<0. ? INFINITY : coupling*(m-1);
            return (5+30*common*(1+common))*std::min(1.,std::log(std::max(gap/goal,2.))/10);
        };
        const auto dual_cost = [&](double m) { return 90/speed*(n*(6.*n+d+10*m)+150.*d); };
        if (dense && spread && std::none_of(coef.begin(),coef.end(),[](double w) { return w!=0.; })) {
            // Over long columns passes are fast, and the system for the residual is not small.
            bool worthwhile = n<1000;
            if (!worthwhile) {
                choose(false);
                level = INFINITY;
                if (set.size()>64) sample();
                const double m = double(set.size());
                worthwhile = dual_cost(m)<estimate(m,.5*energy)*4*n*m*scale;
            }
            if (worthwhile) {
                if (dual(goal,limit,kDense*n)) return;
                if (passes && sizeof(T)==4) return;    // the caller goes on in binary64
                dense = !passes;
            }
        }
        for (int stalled=0; passes<limit; multiply()) {
            const double left = dot(n,residual.data(),residual.data());
            const double gap = full.gap(d,coef.data(),products.data(),curvature.data(),1,left);
            if (gap<=goal) {
                if (settled || done || gap<=1e-3*goal) return;
                done = true;    // after one more round for the coefficients
            }
            const bool late = 2*passes>=limit;
            Penalty p = choose(!late && !loose);
            if (p.l1==full.l1) {
                stalled = gap<.9*lowest ? 0 : stalled+1;
                lowest = std::min(lowest,gap);
                if (set.empty() || (sizeof(T)==4 && stalled>5)) return;
            }
            // Take what is cheaper: passes to the goal, or a Gram system and its solution. The latter also when
            // passes alone may not get there.
            if (!loose && coupling<0. && set.size()>64) sample();
            const double m = double(set.size()), needed = loose ? 0. : estimate(m,gap);
            const double pass_cost = 4*n*m*scale, sweeps = std::max(std::max(needed,expected)*pass_cost,.5*swept);
            const double used = double(std::count_if(set.begin(),set.end(),[&](int j) { return coef[j]!=0.; }));
            // The estimate misses a small part that all features have in common. The pace so far shows it.
            double pace = 0.;
            if (p.l1==full.l1) {
                if (start<0) { start = passes; first = gap; }
                if (passes>=start+10) pace = gap<first ? (passes-start)*std::log(gap/goal)/std::log(first/gap) : INFINITY;
            }
            if (dense && !loose && (used>=2*n || (spread && m>=kDense*n)) && dual_cost(m)<std::max(sweeps,pace*pass_cost)) {
                dense = false;
                if (dual(goal,limit,0.) || sizeof(T)==4) return;
                continue;
            }
            const double added = double(std::count_if(set.begin(),set.end(),[&](int j) { return position[j]<0; }));
            // More features than rows depend on each other. Newton steps then drop them a few at a time, unless the
            // ridge penalty is strong.
            const double excess = spread && !loose ? 0. : std::max(0.,used-n);
            const double build = n*added*(2*m-added)/speed, solve = (1.5+.2*excess)*m*m*m/speed;
            spent += build+.4*n*d;
            // All features may cost little more than this set, or the sets so far, or the next ones.
            if (!whole && n>=d && d*(2.*d+n)<=most && (full_system<sweeps || late) &&
                (2*m>d || (partial && d<=128) || spent>kShare*full_system)) {
                whole = true;
                room -= full_system-build;
            }
            // A higher limit alone is no reason for a costly system: the first thousand passes may be enough.
            const double allowed = passes<1000 ? std::min(room,4e3*n*d) : room;
            if (whole || ((build+solve<sweeps || late) && build+solve<allowed && m*(2*m+n)<=most)) {
                room -= build;
                gram_step(whole ? full : p,whole ? .5*goal : std::max(.3*gap,.5*goal),whole || p.l1==full.l1,limit);
            } else {
                if (partial) p = choose(false);
                const int before = passes;
                expected = sweep(p,std::max(.3*gap,.5*goal),left,limit);
                swept += (passes-before)*pass_cost;
            }
        }
    }

private:
    void multiply() {
        if constexpr (sizeof(T)==8)
            cblas_dgemv(CblasColMajor,CblasTrans,n,d,1.,design,n,residual.data(),1,0.,products.data(),1);
        else
            cblas_sgemv(CblasColMajor,CblasTrans,n,d,1.f,design,n,residual.data(),1,0.f,products.data(),1);
    }

    void measure() {
        for (int j : set) if (curvature[j]<0.) curvature[j] = dot(n,column(j),column(j));
    }

    // Plain passes. Between those over all features, up to seven stay with the features in use after the last.
    void cycle(double goal, int limit) {
        for (bool all=true; passes<limit;) {
            if (all) {
                set.resize(d);
                std::iota(set.begin(),set.end(),0);
                measure();
            }
            const Pass pass = pass_over(full);
            const bool rest = pass.settled(tol);
            if (all) {
                if (rest) {
                    multiply();
                    if (full.gap(d,coef.data(),products.data(),curvature.data(),1,
                                 dot(n,residual.data(),residual.data()))<=goal) return;
                }
                set.erase(std::remove_if(set.begin(),set.end(),[&](int j) { return coef[j]==0.; }),set.end());
            }
            all = rest || int(set.size())==d || passes%8==0;
        }
    }

    // Choose the working set, and the penalty at which no other feature would enter if it may still be higher.
    Penalty choose(bool gradual) {
        Penalty p = full;
        partial = false;
        set.clear();
        fresh.clear();
        for (int j=0; j<d; ++j) {
            if (coef[j]!=0.) set.push_back(j);
            else if (full.size(products[j])>full.l1) fresh.push_back(j);
        }
        const size_t most = std::max(size_t(32),set.size());
        // Features that hardly affect each other keep their gradients, so all of these will be used.
        const bool independent = coupling>=0. && coupling*fresh.size()<.3;
        if (gradual && !independent && fresh.size()>most) {
            std::nth_element(fresh.begin(),fresh.begin()+most,fresh.end(),
                             [&](int a, int b) { return full.size(products[a])>full.size(products[b]); });
            p.l1 = std::max(full.l1,std::min(full.size(products[fresh[most]]),kFall*level));
            fresh.resize(most);
            partial = true;
        }
        level = p.l1;
        set.insert(set.end(),fresh.begin(),fresh.end());
        std::sort(set.begin(),set.end());
        return p;
    }

    // Estimate the coupling from some features of the set.
    void sample() {
        std::vector<int> some;
        for (size_t k=0; k<32; ++k) some.push_back(set[k*set.size()/32]);
        some.swap(set);
        pack();
        some.swap(set);
    }

    void estimate_coupling() {
        const size_t m = packed.size(), step = std::max(size_t(1),m/48);
        double sum = 0.;
        size_t pairs = 0;
        for (size_t i=0; i<m; i+=step) for (size_t k=0; k<i; k+=step) {
            // The ridge penalty leaves less of what features have in common.
            const double scale = (gram[i*stride+i]+full.l2)*(gram[k*stride+k]+full.l2), product = gram[i*stride+k];
            if (scale>0.) sum += product*product/scale;
            ++pairs;
        }
        if (pairs) coupling = sum/pairs;
    }

    Pass pass_over(const Penalty& p) {
        Pass pass;
        for (int j : set) {
            const double rho = dot(n,column(j),residual.data())+curvature[j]*coef[j];
            const double next = p.minimizer(rho,curvature[j]), change = next-coef[j];
            if (change!=0.) axpy(n,T(-change),column(j),residual.data());
            coef[j] = next;
            pass.record(change,curvature[j]+p.l2,next,p);
        }
        ++passes;
        return pass;
    }

    // A few passes over the set and an extrapolation from them. After the first, those stay with the features in
    // use. Returns how many more the goal may take.
    double sweep(const Penalty& p, double goal, double left, int limit) {
        measure();
        std::vector<double> start(set.size());
        for (size_t i=0; i<set.size(); ++i) start[i] = coef[set[i]];
        residuals.resize(size_t(n)*(kPasses+1));
        double first = 0., before = 0.;
        Pass pass;
        for (int k=1; k<=kPasses; ++k) {
            if (passes>=limit) return 0.;
            pass = pass_over(p);
            settled = pass.settled(tol);
            const double shrink = k==1 ? 1. : std::min(1.,pass.violation/before);
            if (settled && (pass.step==0. || (k>1 && pass.gap(p,shrink,set.size(),left)<=goal))) return 0.;
            before = pass.violation;
            if (k==1) {
                first = before;
                size_t m = 0;
                for (size_t i=0; i<set.size(); ++i) if (coef[set[i]]!=0.) { start[m] = start[i]; set[m++] = set[i]; }
                set.resize(m);
                iterates.resize(m*(kPasses+1));
                std::copy_n(start.begin(),m,iterates.begin());
            }
            const size_t m = set.size();
            for (size_t i=0; i<m; ++i) iterates[k*m+i] = T(coef[set[i]]);
            std::copy_n(residual.data(),n,residuals.data()+size_t(k)*n);
        }
        const size_t m = set.size();
        extrapolate(p,m);
        const double shrink = std::pow(before/first,1./(kPasses-1));
        const double ratio = pass.gap(p,std::min(1.,shrink),m,left)/goal;
        return shrink<1. ? std::max(1.,std::log(ratio)/-std::log(shrink)) : INFINITY;
    }

    // Combine the last passes with weights that make their joint change as small as possible.
    void extrapolate(const Penalty& p, size_t m) {
        constexpr int K = kPasses;
        double system[K*K], weight[K], total = 0., trace = 0.;
        for (int a=0; a<K; ++a) for (int b=0; b<=a; ++b) {
            const T *x = &iterates[a*m], *y = &iterates[b*m];
            double sum = 0.;
            for (size_t i=0; i<m; ++i) sum += double(x[m+i]-x[i])*double(y[m+i]-y[i]);
            system[a*K+b] = system[b*K+a] = sum;
        }
        for (int a=0; a<K; ++a) trace += system[a*K+a];
        for (int a=0; a<K; ++a) { system[a*K+a] += 1e-12*trace; weight[a] = 1.; }
        char lower[] = "L";
        __CLPK_integer size = K, one = 1, info;
        dposv_(lower,&size,&one,system,&size,weight,&size,&info);
        for (double w : weight) total += w;
        if (info || !std::isfinite(total) || total==0.) return;
        mixed_coef.assign(m,0.);
        mixed.assign(n,T(0));
        for (int a=0; a<K; ++a) {
            const double share = weight[a]/total;
            for (size_t i=0; i<m; ++i) mixed_coef[i] += share*iterates[(a+1)*m+i];
            axpy(n,T(share),&residuals[size_t(a+1)*n],mixed.data());
        }
        double old = .5*dot(n,residual.data(),residual.data()), next = .5*dot(n,mixed.data(),mixed.data());
        for (size_t i=0; i<m; ++i) {
            const double u = coef[set[i]], v = mixed_coef[i];
            if (p.positive && v<0.) return;
            old += p.l1*std::abs(u)+.5*p.l2*u*u;
            next += p.l1*std::abs(v)+.5*p.l2*v*v;
        }
        if (!(next<old)) return;
        for (size_t i=0; i<m; ++i) coef[set[i]] = mixed_coef[i];
        residual.swap(mixed);
    }

    void gram_step(const Penalty& p, double goal, bool last, int limit) {
        whole ? pack_all() : pack();
        const int m = int(packed.size());
        for (int i=0; i<m; ++i) curvature[packed[i]] = gram[i*(stride+1)];
        values.resize(m); gradient.resize(m);
        for (int i=0; i<m; ++i) values[i] = coef[packed[i]];
        // Start from the gradient measured on the design: a step then corrects the rounding errors of the last one,
        // which the Gram system alone cannot see. Products in binary32 are too coarse for this.
        right.assign(rhs.begin(),rhs.begin()+m);
        if constexpr (sizeof(T)==8) {
            for (int i=0; i<m; ++i) right[i] = gradient[i] = products[packed[i]];
            cblas_dsymv(CblasColMajor,CblasLower,m,1.,gram.get(),int(stride),values.data(),1,1.,right.data(),1);
        } else {
            std::copy_n(rhs.data(),m,gradient.data());
            cblas_dsymv(CblasColMajor,CblasLower,m,-1.,gram.get(),int(stride),values.data(),1,1.,gradient.data(),1);
        }
        // The next penalty changes the solution again, so a few steps are enough before the last.
        const double most = last ? room : std::min(room,2*GramSolver::step_flops(m,m));
        solver.room = most;
        passes += solver.solve(gram.get(),stride,m,right.data(),p,energy,goal,last ? limit-passes : 1,true,
                               values.data(),gradient.data());
        room -= most-solver.room;
        settled = true;
        for (int i=0; i<m; ++i) coef[packed[i]] = values[i];
        exact.assign(target,target+n);
        if constexpr (sizeof(T)==4) {
            if (whole) for (int j=0; j<d; ++j) if (values[j]!=0.) {
                const T* x = column(j);
                for (int i=0; i<n; ++i) exact[i] -= values[j]*x[i];
            }
        } else if (whole) {
            cblas_dgemv(CblasColMajor,CblasNoTrans,n,d,-1.,design,n,values.data(),1,1.,exact.data(),1);
        }
        if (!whole)
            cblas_dgemv(CblasColMajor,CblasNoTrans,n,m,-1.,columns.get(),n,values.data(),1,1.,exact.data(),1);
        std::copy_n(exact.data(),n,residual.data());
    }

    // The Gram system of all features, straight from the design.
    void pack_all() {
        if (packed.size()==size_t(d)) return;
        constexpr int kRows = 1024;
        std::unique_ptr<double[]> rows;
        columns.reset();
        stride = d;
        gram.reset(new double[size_t(d)*d]);
        rhs.assign(d,0.);
        packed.resize(d);
        std::iota(packed.begin(),packed.end(),0);
        position = packed;
        for (int from=0; from<n; from+=kRows) {
            const int count = std::min(kRows,n-from);
            const double* panel;
            if constexpr (sizeof(T)==8) {
                panel = design+from;
            } else {
                if (!rows) rows.reset(new double[size_t(d)*kRows]);
                for (int j=0; j<d; ++j) std::copy_n(column(j)+from,count,&rows[size_t(j)*kRows]);
                panel = rows.get();
            }
            const int lead = sizeof(T)==8 ? n : kRows;
            gram_product(CblasColMajor,d,count,panel,lead,from>0,gram.get(),d);
            cblas_dgemv(CblasColMajor,CblasTrans,count,d,1.,panel,lead,target+from,1,1.,rhs.data(),1);
        }
        for (int i=0; i<d; ++i) for (int k=i+1; k<d; ++k) gram[size_t(k)*d+i] = gram[size_t(i)*d+k];
    }

    // With a ridge penalty, the residual r alone is a smooth problem with n unknowns: minimize
    //     1/2 r'r - y'r + 1/2 l2 w'w,   w = X'r / l2, moved towards zero by l1 / l2.
    // Its gradient is r - y + Xw, half the squared norm of the gradient is the duality gap, and the second derivative
    // is I + X_S X_S' / l2 for the features S in use. Newton's method is there once S stays the same. Gives up if the
    // first step uses fewer than `least` features. Returns whether it met the goal. If not, the better one of its
    // result and the start remains.
    bool dual(double goal, int limit, double least) {
        if (newton_dual<float>(goal,limit,least)) return true;
        return passes && newton_dual<double>(goal,limit,0.);    // binary32 may not do for a small penalty
    }

    template <typename F>
    bool newton_dual(double goal, int limit, double least) {
        constexpr int kPanel = 256;
        std::vector<double> r(n,0.), z(d,0.), w(d,0.);
        std::vector<T> move(residual), change(products);    // along the residual at first
        double t = lowest(r,z,move,change), before = INFINITY;
        if (std::count_if(change.begin(),change.end(),[&](T c) { return shrunk(t*c)!=0.; })<least) return false;
        const double unit = 1/std::sqrt(full.l2);
        const size_t cells = size_t(n)*n;
        std::unique_ptr<F[]> system(new F[cells]), factor(new F[cells]), panel(new F[size_t(n)*kPanel]);
        std::vector<F> step(n);
        std::vector<T> pull(n), weights(d);
        std::vector<int> joined, dropped;
        const auto identity = [&] {
            std::fill_n(system.get(),cells,F(0));
            for (int i=0; i<n; ++i) system[size_t(i)*(n+1)] = 1;
        };
        const auto update = [&](const std::vector<int>& features, F sign) {
            for (size_t from=0; from<features.size(); from+=kPanel) {
                const int count = int(std::min(features.size()-from,size_t(kPanel)));
                for (int k=0; k<count; ++k) {
                    const T* x = column(features[from+k]);
                    F* to = &panel[size_t(k)*n];
                    for (int i=0; i<n; ++i) to[i] = F(x[i]*unit);
                }
                if constexpr (sizeof(F)==8)
                    cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,n,count,sign,panel.get(),n,1.,system.get(),n);
                else
                    cblas_ssyrk(CblasColMajor,CblasLower,CblasNoTrans,n,count,sign,panel.get(),n,1.f,system.get(),n);
            }
        };
        identity();
        for (int steps=0; steps<40 && passes<limit; ++steps) {
            for (int i=0; i<n; ++i) r[i] += t*move[i];
            joined.clear();
            dropped.clear();
            size_t active = 0;
            for (int j=0; j<d; ++j) {
                z[j] += t*change[j];
                const double next = shrunk(z[j])/full.l2;
                if ((next!=0.)!=(w[j]!=0.)) (next!=0. ? joined : dropped).push_back(j);
                active += next!=0.;
                weights[j] = w[j] = next;
            }
            for (int i=0; i<n; ++i) pull[i] = T(r[i]-target[i]);
            if (6*active>size_t(d)) {
                if constexpr (sizeof(T)==8)
                    cblas_dgemv(CblasColMajor,CblasNoTrans,n,d,1.,design,n,weights.data(),1,1.,pull.data(),1);
                else
                    cblas_sgemv(CblasColMajor,CblasNoTrans,n,d,1.f,design,n,weights.data(),1,1.f,pull.data(),1);
            } else {
                for (int j=0; j<d; ++j) if (weights[j]!=0) axpy(n,weights[j],column(j),pull.data());
            }
            const double gap = .5*dot(n,pull.data(),pull.data());
            const bool same = joined.empty() && dropped.empty();
            ++passes;
            // Take one more step for the coefficients if the last one changed the features in use.
            if (gap<=goal && (same || before<=goal || gap==0.)) {
                for (int i=0; i<n; ++i) residual[i] = T(r[i]-pull[i]);
                multiply();
                if (full.gap(d,w.data(),products.data(),curvature.data(),1,
                             dot(n,residual.data(),residual.data()))<=goal) {
                    coef.swap(w);
                    return true;
                }
            }
            if (!(gap<INFINITY) || (same && gap>.5*before)) break;    // only rounding errors are left
            before = gap;
            if (joined.size()+dropped.size()>active) {
                identity();
                joined.clear();
                dropped.clear();
                for (int j=0; j<d; ++j) if (w[j]!=0.) joined.push_back(j);
            }
            update(joined,1);
            update(dropped,-1);
            std::copy_n(system.get(),cells,factor.get());
            const double length = std::sqrt(2*gap);
            for (int i=0; i<n; ++i) step[i] = F(-pull[i]/length);
            char lower[] = "L";
            __CLPK_integer size = n, one = 1, info;
            if constexpr (sizeof(F)==8) dposv_(lower,&size,&one,factor.get(),&size,step.data(),&size,&info);
            else sposv_(lower,&size,&one,factor.get(),&size,step.data(),&size,&info);
            if (info) break;
            for (int i=0; i<n; ++i) move[i] = T(step[i]*length);
            if constexpr (sizeof(T)==8)
                cblas_dgemv(CblasColMajor,CblasTrans,n,d,1.,design,n,move.data(),1,0.,change.data(),1);
            else
                cblas_sgemv(CblasColMajor,CblasTrans,n,d,1.f,design,n,move.data(),1,0.f,change.data(),1);
            t = lowest(r,z,move,change);
        }
        const auto objective = [&](const std::vector<double>& w) {
            std::copy_n(target,n,residual.begin());
            double sum = 0.;
            for (int j=0; j<d; ++j) if (w[j]!=0.) {
                axpy(n,T(-w[j]),column(j),residual.data());
                sum += full.l1*std::abs(w[j])+.5*full.l2*w[j]*w[j];
            }
            return sum+.5*dot(n,residual.data(),residual.data());
        };
        const double old = objective(coef);
        if (objective(w)<old) coef.swap(w);
        else objective(coef);
        multiply();
        return false;
    }

    // The part of a product that exceeds the L1 bound.
    double shrunk(double z) const {
        const double above = std::max(z-full.l1,0.);
        return full.positive ? above : above+std::min(z+full.l1,0.);
    }

    // Where the dual objective is lowest along a step. Its derivative is an increasing, piecewise linear function.
    double lowest(const std::vector<double>& r, const std::vector<double>& z, const std::vector<T>& move,
                  const std::vector<T>& change) const {
        double along = 0., square = 0., low = 0., high = INFINITY, t = 1.;
        for (int i=0; i<n; ++i) {
            along += (r[i]-target[i])*move[i];
            square += double(move[i])*move[i];
        }
        for (int round=0; round<30; ++round) {
            const auto [slope,bend] = derivatives(z.data(),change.data(),t);
            const double tilt = along+t*square+slope;
            if (std::abs(tilt)<=1e-3*std::abs(along)) break;
            (tilt>0. ? high : low) = t;
            t -= tilt/(square+bend);
            if (!(t>low && t<high)) t = high<INFINITY ? .5*(low+high) : 2*low;
        }
        return t;
    }

    // First and second derivative of 1/2 l2 w'w along a step.
    std::pair<double,double> derivatives(const double* z, const T* change, double t) const {
#pragma clang fp reassociate(on) contract(fast)
        double slope = 0., bend = 0.;
#pragma clang loop vectorize(enable) interleave_count(4)
        for (int j=0; j<d; ++j) {
            const double g = change[j], left = shrunk(z[j]+t*g);
            slope += left*g;
            bend += left!=0. ? g*g : 0.;
        }
        return {slope/full.l2,bend/full.l2};
    }

    // Bring the Gram system to the working set. What it shares with the last one is kept.
    void pack() {
        std::vector<int> kept;
        for (int j : packed) if (std::binary_search(set.begin(),set.end(),j)) kept.push_back(j);
        fresh.clear();
        for (int j : set) if (position[j]<0) fresh.push_back(j);
        const size_t old = kept.size(), m = set.size(), before = stride;
        // There is room for all features from the start. Pages that stay unused take no memory.
        if (!columns) columns.reset(new double[size_t(d)*n]);
        std::unique_ptr<double[]> grown;
        if (m>stride) {
            stride = std::min(size_t(d),m+m/2);
            grown.reset(new double[stride*stride]);
            rhs.resize(stride);
        }
        double* into = grown ? grown.get() : gram.get();
        for (size_t i=0; i<old; ++i) {
            const size_t from = position[kept[i]];
            for (size_t k=0; k<old; ++k) into[i*stride+k] = gram[from*before+position[kept[k]]];
            if (from!=i) { std::copy_n(&columns[from*n],n,&columns[i*n]); rhs[i] = rhs[from]; }
        }
        if (grown) gram.swap(grown);
        for (int j : packed) position[j] = -1;
        packed = std::move(kept);
        for (int j : fresh) {
            double* to = columns.get()+packed.size()*n;
            std::copy_n(column(j),n,to);
            rhs[packed.size()] = dot(n,to,target);
            packed.push_back(j);
        }
        for (size_t i=0; i<m; ++i) position[packed[i]] = int(i);
        if (m==old) return;
        const int added = int(m-old), lead = int(stride);
        const double* tail = columns.get()+old*n;
        if (old) cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,added,int(old),n,1.,tail,n,columns.get(),n,
                             0.,&gram[old],lead);
        gram_product(CblasColMajor,added,n,tail,n,false,&gram[old*stride+old],lead);
        for (size_t i=0; i<m; ++i) for (size_t k=std::max(i+1,old); k<m; ++k) gram[k*stride+i] = gram[i*stride+k];
        if (m>=16) estimate_coupling();
    }
};

PyObject* coordinate_descent(PyObject*, PyObject* args) {
    PyObject *matrix, *rhs, *initial;
    double l1, l2, tol, energy;
    int max_iter, positive, gram;
    if (!PyArg_ParseTuple(args,"OOOddddipp",&matrix,&rhs,&initial,&l1,&l2,&tol,&energy,
                          &max_iter,&positive,&gram)) return nullptr;
    Buffer data, target, start;
    if (!data.get(matrix,2) || !target.get(rhs,1,data.v.shape[1]) || !start.get(initial,1,data.v.shape[0]) ||
        data.v.shape[0]>INT_MAX || data.v.shape[1]>INT_MAX ||
        (gram && (data.v.shape[0]!=data.v.shape[1] || data.v.itemsize!=8)) || max_iter<=0 || l1<0. || l2<0. ||
        !(l1+l2>0.)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"Invalid coordinate descent inputs");
        return nullptr;
    }
    const int d = int(data.v.shape[0]), n = int(data.v.shape[1]);
    const Penalty penalty{l1,l2,bool(positive),8*DBL_EPSILON*std::sqrt(energy)};
    std::vector<double> coef;
    int passes = 0;
    bool failed = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        const auto run = [&](const auto* design) {
            WorkingSetSolver solver(design,target.doubles(),n,d,penalty,energy,start.doubles());
            solver.solve(tol*energy,max_iter);
            coef = std::move(solver.coef);
            passes = solver.passes;
        };
        if (gram) {
            coef.assign(start.doubles(),start.doubles()+d);
            std::vector<double> gradient(target.doubles(),target.doubles()+d);
            for (int j=0; j<d; ++j) if (coef[j]!=0.) axpy(d,-coef[j],data.doubles()+size_t(j)*d,gradient.data());
            GramSolver solver;
            solver.room = 2.*d*d*std::max(max_iter,400);
            passes = solver.solve(data.doubles(),d,d,target.doubles(),penalty,energy,tol*energy,max_iter,false,
                                  coef.data(),gradient.data());
        } else if (data.v.itemsize==4) {
            run(static_cast<const float*>(data.v.buf));
        } else {
            run(data.doubles());
        }
    } catch (const std::exception&) {   // out of memory
        failed = true;
    }
    Py_END_ALLOW_THREADS
    if (failed) return PyErr_NoMemory();
    return Py_BuildValue("(y#i)",reinterpret_cast<const char*>(coef.data()),
                         Py_ssize_t(d)*sizeof(double),std::max(1,passes));
}
