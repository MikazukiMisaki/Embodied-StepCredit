// Fixed-size generative tree for the two-player, suit-isomorphic Leduc study.
// Decisions share statistics by information set. Hidden nodes are only used to
// simulate transitions and payoffs, never as inputs to the selection rule.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int max_infos = 144;
constexpr int max_depth = 4;

struct Stream {
    uint64_t state;

    // SplitMix64. Use the top 53 bits for a number in [0, 1).
    double draw() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    }
};

struct Node {
    int32_t info, count, payoff, child[3];
    double cdf[2];

    int sample(Stream& rng) const {
        const double u = rng.draw();
        return (u >= cdf[0]) + (u >= cdf[1]);
    }
};

struct Stats {
    int visits, count[3], sum[3], order[3];

    void initialize(int k, Stream& rng) {
        *this = {};
        for (int i = 0; i < k; ++i) order[i] = i;
        for (int i = k - 1; i > 0; --i) {
            const int j = static_cast<int>((i + 1) * rng.draw());
            std::swap(order[i], order[j]);
        }
    }

    int choose(int k, const double* logs) const {
        if (visits < k) return order[visits];
        double best = -1e30;
        int action = -1;
        for (int i = 0; i < k; ++i) {
            const int a = order[i];
            const double score = logs ? sum[a] / (26. * count[a]) + .5 * std::sqrt(logs[visits] / count[a])
                                      : static_cast<double>(sum[a]) / count[a];
            if (score > best) {
                action = a;
                best = score;
            }
        }
        return action;
    }
};

template<bool tree>
bool search(const Node* nodes, const Node& belief, uint64_t seed, const int32_t* budgets,
            int n, const double* logs, uint8_t* output, int64_t* counters) {
    Stream rng{seed};
    Stats stats[max_infos];
    bool seen[max_infos] = {};
    const Node& root = nodes[belief.child[0]];
    int next = 0;
    int64_t below = 0, edges = 0;
    for (int t = 1; t <= budgets[n-1]; ++t) {
        const Node* node = nodes + belief.child[belief.sample(rng)];
        Stats* path[max_depth];
        int actions[max_depth], depth = 0;
        bool expanded = false;
        while (node->count > 0) {
            int action;
            const int id = node->info;
            if (id < 0 || expanded || (!tree && depth)) {
                action = node->sample(rng);
            } else {
                if (depth >= max_depth || id >= max_infos) return false;
                Stats& s = stats[id];
                if (!seen[id]) {
                    s.initialize(node->count, rng);
                    seen[id] = true;
                    expanded = true;
                }
                action = s.choose(node->count, logs);
                path[depth] = &s;
                actions[depth++] = action;
            }
            node = nodes + node->child[action];
            ++edges;
        }
        below += depth - 1;
        for (int j = 0; j < depth; ++j) {
            Stats& s = *path[j];
            ++s.visits;
            ++s.count[actions[j]];
            s.sum[actions[j]] += node->payoff;
        }
        if (t == budgets[next]) {
            const Stats& s = stats[root.info];
            if (s.visits != t || t < root.count) return false;
            output[next++] = static_cast<uint8_t>(s.choose(root.count, nullptr));
        }
    }
    counters[0] = below;
    counters[1] = edges;
    return next == n;
}
}  // namespace

// Python constructs contiguous arrays of the same layout. Each replicate has
// its own stream and output slice, independent of the scheduling order.
int run_search(const Node* nodes, const Node* beliefs, int roots,
               const uint64_t* seeds, int repeats, const int32_t* budgets,
               int n, int tree, int threads, uint8_t* output, int64_t* counts) {
    if (roots <= 0 || roots > max_infos || repeats <= 0 || n <= 0 || budgets[0] < 3) return 1;
    for (int i = 1; i < n; ++i) if (budgets[i] <= budgets[i-1]) return 1;
    std::vector<double> logs(budgets[n-1] + 1);
    for (int i = 0; i <= budgets[n-1]; ++i) logs[i] = std::log(i + 1.);
    const auto kernel = tree ? search<true> : search<false>;
    int errors = 0;
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 32) reduction(+:errors)
    for (int i = 0; i < roots * repeats; ++i) {
        if (!kernel(nodes, beliefs[i/repeats], seeds[i], budgets, n, logs.data(),
                    output + n*i, counts + 2*i)) ++errors;
    }
    return errors;
}

double process_seconds() {
#ifdef _WIN32
    FILETIME start, end, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &start, &end, &kernel, &user)) return -1;
    auto seconds = [](FILETIME t) {
        return ((static_cast<uint64_t>(t.dwHighDateTime) << 32) + t.dwLowDateTime) * 1e-7;
    };
    return seconds(kernel) + seconds(user);
#else
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
#endif
}

template<class T> bool read_array(std::vector<T>& data) {
    return std::fread(data.data(), sizeof(T), data.size(), stdin) == data.size();
}

int main() {
    static_assert(sizeof(Node) == 40);
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    int32_t args[6];
    if (std::fread(args, sizeof(int32_t), 6, stdin) != 6) return 1;
    const auto [size, roots, repeats, n, tree, threads] = args;
    if (size < 1 || size > 10000 || roots < 1 || roots > max_infos || repeats < 1 ||
        repeats > 4096 || n < 1 || n > 32 || threads < 1 || threads > 32) return 2;
    std::vector<Node> nodes(size), beliefs(roots);
    std::vector<uint64_t> seeds(roots * repeats);
    std::vector<int32_t> budgets(n);
    if (!read_array(nodes) || !read_array(beliefs) || !read_array(seeds) || !read_array(budgets)) return 3;
    if (budgets.back() > 1000000) return 4;
    for (const auto* group : {&nodes, &beliefs}) {
        for (int i = 0; i < static_cast<int>(group->size()); ++i) {
            const Node& node = (*group)[i];
            if (node.count < 0 || node.count > 3 || node.info >= max_infos || node.info < -1 ||
                node.payoff < -13 || node.payoff > 13 ||
                !(0 <= node.cdf[0] && node.cdf[0] <= node.cdf[1] && node.cdf[1] <= 1) ||
                (node.count < 3 && node.cdf[1] != 1) || (node.count < 2 && node.cdf[0] != 1)) return 5;
            if (group == &beliefs && node.count == 0) return 6;
            for (int j = 0; j < node.count; ++j) {
                const int child = node.child[j];
                if (child < 0 || child >= size || (group == &nodes && child >= i)) return 7;
                if (group == &beliefs && (nodes[child].info != i || nodes[child].count < 2)) return 8;
            }
        }
    }
    std::vector<uint8_t> output(roots * repeats * n);
    std::vector<int64_t> counters(roots * repeats * 2);
    if (run_search(nodes.data(), beliefs.data(), roots, seeds.data(), repeats, budgets.data(),
                   n, tree, threads, output.data(), counters.data())) return 9;
    const double cpu = process_seconds();
    std::fwrite(&cpu, sizeof(cpu), 1, stdout);
    std::fwrite(output.data(), sizeof(uint8_t), output.size(), stdout);
    std::fwrite(counters.data(), sizeof(int64_t), counters.size(), stdout);
    return std::ferror(stdout) ? 10 : 0;
}
