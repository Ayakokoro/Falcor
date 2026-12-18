// Offline first-passage statistics for the stationary 1D cloud experiment.
// A start lies on a knot. The entire cubic between knots participates in
// survival, including intervals with two crossings and equal endpoint signs.
#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

// For every lag, histogram the FIRST failure of u+noise > 0. Each record
// minimum eliminates a contiguous prefix of the surviving mean thresholds.
// A next-larger jump table skips subintervals that cannot change the prefix.
// Caller supplies a periodic jet in units of a knot interval. The four
// measurement cuts per knot do not change the polynomial or resample noise.
extern "C" API void first_passage(const double* y, const double* dy, int n,
                                 double u0, double du, int levels, int lags, int* out)
{
    constexpr int Q = 4;
    const int size = n * Q;
    std::vector<int> threshold(size + lags), next(size + lags);
    const auto cutoff = [=](double value) {
        return std::clamp(int(std::floor((-value-u0)/du))+1, 0, levels);
    };
    for (int i=0; i<n; ++i)
    {
        const int j = (i+1 == n) ? 0 : i+1;
        const double a = y[i], b = dy[i], delta = y[j]-a;
        const double c = 3*delta - 2*b - dy[j], d = b + dy[j] - 2*delta;
        auto eval = [=](double x) { return ((d*x+c)*x+b)*x+a; };
        // Only the stationary point with positive second derivative is a minimum.
        double root = -1;
        const double disc = c*c - 3*d*b;
        if (disc > 0)
        {
            const double r = std::sqrt(disc);
            root = c>=0 ? -b/(c+r) : (d==0 ? -1. : (-c+r)/(3*d));
        }
        double left = a;
        for (int k=0; k<Q; ++k)
        {
            const double end = double(k+1)/Q;
            const double right = k+1==Q ? y[j] : eval(end);
            double lowest = std::min(left,right);
            if (root>double(k)/Q && root<end) lowest = std::min(lowest,eval(root));
            threshold[Q*i+k] = cutoff(lowest);
            left = right;
        }
    }
    std::copy_n(threshold.begin(), lags, threshold.begin()+size);
    const int end = size+lags;
    for (int i=end-1; i>=0; --i)
    {
        int j = i+1;
        while (j<end && threshold[j]<=threshold[i]) j=next[j];
        next[i]=j;
    }
    for (int i=0; i<n; ++i)
    {
        int previous = cutoff(y[i]);
        ++out[0];
        --out[previous];
        const int start = Q*i;
        for (int k=start; k<start+lags; k=next[k])
        {
            const int current = threshold[k];
            if (current>previous)
            {
                int* row = out + (k-start+1)*(levels+1);
                ++row[previous];
                --row[current];
                previous = current;
            }
            if (previous==levels) break;
        }
    }
}
