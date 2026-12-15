#include <stdint.h>
#include <stddef.h>

// One table row per residue. Each order updates a disjoint block of counters.
int scan(int64_t batch, int64_t n, int64_t vocab, int64_t width, int64_t terms,
         const int64_t *tokens, const int64_t *positions, const int64_t *valid,
         int64_t *state, const int64_t *orders, const int64_t *offsets,
         const int64_t *writes, const int64_t *reads, const double *weights,
         double *out, double *channels, int64_t *scratch) {
    for (int64_t b = 0; b < batch; ++b) {
        int64_t *hist = state + b * width * vocab;
        for (int64_t i = b * n; i < (b + 1) * n; ++i) {
            int64_t x = tokens[i], start = 0;
            if (x < 0 || x >= vocab) return 1;
            double *y = out + i * vocab;
            if (offsets && valid[i]) {
                for (int64_t k = 0; k < terms; ++k) {
                    int64_t m = orders[k], r = positions[i] % m;
                    const int64_t *o = offsets + 2 * (start + (r < 0 ? r + m : r));
                    for (int64_t z = o[0]; z < o[2]; ++z)
                        hist[writes[2*z] * vocab + x] += writes[2*z+1];
                    start += m;
                }
                start = 0;
            }
            for (int64_t k = 0; k < terms; ++k) {
                int64_t m = orders[k], r = positions[i] % m;
                int64_t row = start + (r < 0 ? r + m : r);
                start += m;
                const int64_t *h;
                if (offsets == NULL) {
                    if (valid[i]) hist[row * vocab + x] += 1;
                    h = hist + row * vocab;
                } else {
                    const int64_t *o = offsets + 2 * row;
                    for (int64_t v = 0; v < vocab; ++v) scratch[v] = 0;
                    for (int64_t z = o[1]; z < o[3]; ++z) {
                        const int64_t *c = hist + reads[2*z] * vocab;
                        int64_t w = reads[2*z+1];
                        for (int64_t v = 0; v < vocab; ++v) scratch[v] += w * c[v];
                    }
                    h = scratch;
                }
                double *ch = channels ? channels + (i * terms + k) * vocab : NULL;
                for (int64_t v = 0; v < vocab; ++v) {
                    double count = (double) h[v];
                    if (ch) ch[v] = count;
                    y[v] += weights[k] * count;
                }
            }
        }
    }
    return 0;
}
