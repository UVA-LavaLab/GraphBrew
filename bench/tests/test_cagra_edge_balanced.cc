// Edge-balanced Cagra source ranges (partition type 2).
//
// CagraEdgeBalancedBounds is checked against brute force: on every small
// graph, every S and every window, the least bottleneck over all
// compositions of N into S positive parts with each part <= window equals the
// function's heaviest range, and an infeasible case refuses naming the least
// feasible S. Every range's weight is checked against the slicer itself: the
// partition MakeCagraPartitionRange builds holds exactly that many arcs, in
// all three weight directions (pull out-degree, push in-degree, undirected
// degree). Builder type 2 equals the two functions at window N; refusals,
// determinism and a hub's floor are checked.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "benchmark.h"
#include "builder.h"
#include "command_line.h"

namespace
{

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

using Arc = std::pair<NodeID, NodeID>;

Graph Build(std::size_t n, const std::vector<Arc> &arcs, bool directed)
{
    std::vector<std::vector<NodeID>> out(n), in(n);
    for (const auto &[s, d] : arcs)
    {
        out[s].push_back(d);
        if (directed)
            in[d].push_back(s);
        else if (s != d)
            out[d].push_back(s);
    }
    const auto pack = [&](std::vector<std::vector<NodeID>> &rows, NodeID **&index, NodeID *&data) {
        pvector<SGOffset> offsets(n + 1);
        offsets[0] = 0;
        for (std::size_t r = 0; r < n; ++r)
        {
            std::sort(rows[r].begin(), rows[r].end());
            offsets[r + 1] = offsets[r] + rows[r].size();
        }
        data = new NodeID[offsets[n]];
        std::size_t e = 0;
        for (auto &row : rows)
            for (NodeID v : row)
                data[e++] = v;
        index = Graph::GenIndex(offsets, data);
    };
    NodeID **oi, **ii;
    NodeID *od, *id;
    pack(out, oi, od);
    if (!directed)
        return Graph(n, oi, od);
    pack(in, ii, id);
    return Graph(n, oi, od, ii, id);
}

// Weight of source v in the slicer's direction, from the graph's own lists.
std::vector<std::uint64_t> Weights(const Graph &g, bool out)
{
    std::vector<std::uint64_t> w(g.num_nodes());
    for (NodeID v = 0; v < g.num_nodes(); ++v)
        w[v] = static_cast<std::uint64_t>(!g.directed() || !out ? g.out_degree(v) : g.in_degree(v));
    return w;
}

// Least bottleneck over all compositions of n into s parts, each <= window;
// UINT64_MAX when none exists.
std::uint64_t BruteBest(const std::vector<std::uint64_t> &w, std::size_t s, std::size_t window)
{
    const std::size_t n = w.size();
    std::uint64_t best = UINT64_MAX;
    std::vector<std::size_t> cut(s + 1, 0);
    cut[s] = n;
    // Enumerate cut points 0 < c1 < ... < c_{s-1} < n.
    std::function<void(std::size_t, std::size_t)> rec = [&](std::size_t k, std::size_t from) {
        if (k == s)
        {
            std::uint64_t worst = 0;
            for (std::size_t r = 0; r < s; ++r)
            {
                if (cut[r + 1] - cut[r] > window)
                    return;
                std::uint64_t sum = 0;
                for (std::size_t v = cut[r]; v < cut[r + 1]; ++v)
                    sum += w[v];
                worst = std::max(worst, sum);
            }
            best = std::min(best, worst);
            return;
        }
        for (std::size_t c = from; c + (s - k) <= n; ++c)
        {
            cut[k] = c;
            rec(k + 1, c + 1);
        }
    };
    rec(1, 1);
    return best;
}

std::size_t CheckCase(const Graph &g, bool out, std::size_t s, std::size_t window, const std::string &at)
{
    const auto w = Weights(g, out);
    const std::size_t n = w.size();
    const std::uint64_t best = BruteBest(w, s, window);
    std::vector<std::pair<NodeID, NodeID>> bounds;
    std::string refusal;
    try
    {
        bounds = CagraEdgeBalancedBounds(g, int(s), out, window);
    }
    catch (const std::invalid_argument &error)
    {
        refusal = error.what();
    }
    if (best == UINT64_MAX)
    {
        Require(!refusal.empty(), at + ": infeasible case was not refused");
        const std::size_t least = (n + window - 1) / window;
        Require(refusal.find("the least feasible S is " + std::to_string(least)) != std::string::npos,
                at + ": refusal does not name the least feasible S: " + refusal);
        Require(BruteBest(w, least, window) != UINT64_MAX, at + ": named S is not feasible");
        return 0;
    }
    Require(refusal.empty(), at + ": feasible case refused: " + refusal);
    Require(bounds.size() == s, at + ": not exactly S ranges");
    NodeID next = 0;
    std::uint64_t worst = 0;
    for (const auto &[a, b] : bounds)
    {
        Require(a == next && b > a && std::size_t(b - a) <= window, at + ": not a contiguous capped cover");
        std::uint64_t sum = 0;
        for (NodeID v = a; v < b; ++v)
            sum += w[v];
        worst = std::max(worst, sum);
        // The slicer itself holds exactly the range's weight in arcs.
        const auto part = MakeCagraPartitionRange(g, a, b, out);
        // Actual row spans: an undirected slice's constructor halves its arc
        // count, so an odd-arc slice would lose one in num_edges_directed().
        std::uint64_t arcs = 0;
        for (NodeID r = 0; r < part.num_nodes(); ++r)
            arcs += std::uint64_t(g.directed() && !out ? part.in_degree(r) : part.out_degree(r));
        Require(arcs == sum, at + ": slice arcs differ from the range weight");
        next = b;
    }
    Require(std::size_t(next) == n, at + ": cover does not end at N");
    Require(worst == best, at + ": bottleneck " + std::to_string(worst) + " is not the least " +
                               std::to_string(best));
    Require(CagraEdgeBalancedBounds(g, int(s), out, window) == bounds, at + ": not deterministic");
    return 1;
}

std::vector<Arc> RandomArcs(std::size_t n, std::size_t m, std::uint64_t seed, bool skew)
{
    std::vector<Arc> arcs;
    std::uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const auto next = [&]() { x = x * 6364136223846793005ULL + 1442695040888963407ULL; return x >> 33; };
    for (std::size_t i = 0; i < m; ++i)
    {
        NodeID s = NodeID(next() % n), d = NodeID(next() % n);
        if (skew && (next() % 3 != 0))
            s = NodeID(next() % std::min<std::size_t>(n, 2)); // hubs at 0 and 1
        if (s != d)
            arcs.emplace_back(s, d);
    }
    std::sort(arcs.begin(), arcs.end());
    arcs.erase(std::unique(arcs.begin(), arcs.end()), arcs.end());
    return arcs;
}

void CheckBuilderType2()
{
    char path[] = "/tmp/test_cagra_edge_balanced_XXXXXX";
    const int fd = mkstemp(path);
    Require(fd >= 0, "mkstemp");
    close(fd);
    const std::string file = std::string(path) + ".el";
    Require(std::rename(path, file.c_str()) == 0, "rename");
    {
        std::ofstream out(file);
        for (const auto &[s, d] : RandomArcs(23, 90, 7, true))
            out << s << ' ' << d << '\n';
    }
    for (bool pull : {true, false})
    {
        CLBase cli(0, nullptr, "test_cagra_edge_balanced");
        std::string f = file, j = "2:1:5";
        cli.HandleArg('f', &f[0]);
        cli.HandleArg('j', &j[0]);
        if (pull)
            cli.HandleArg('z', nullptr);
        Builder input(cli);
        const auto g = input.MakeGraph();
        Builder partitioner(cli);
        const auto parts = partitioner.MakePartitionedGraph();
        const auto bounds = CagraEdgeBalancedBounds(g, 5, !pull, std::size_t(g.num_nodes()));
        Require(parts.size() == 5, "type 2 partition count");
        for (std::size_t p = 0; p < 5; ++p)
        {
            const auto one = MakeCagraPartitionRange(g, bounds[p].first, bounds[p].second, !pull);
            Require(parts[p].num_edges() == one.num_edges(), "type 2 differs from the two functions");
            for (NodeID r = 0; r < g.num_nodes(); ++r)
            {
                auto a = pull ? parts[p].in_neigh(r) : parts[p].out_neigh(r);
                auto b = pull ? one.in_neigh(r) : one.out_neigh(r);
                Require(std::equal(a.begin(), a.end(), b.begin(), b.end()), "type 2 row differs");
            }
        }
    }
    std::remove(file.c_str());
}

} // namespace

int main()
{
    std::size_t feasible = 0, refused = 0;
    std::uint64_t seed = 1;
    for (std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{5}, std::size_t{8}, std::size_t{9}})
        for (bool skew : {false, true})
            for (bool directed : {true, false})
            {
                const Graph g = Build(n, RandomArcs(n, 3 * n, seed++, skew), directed);
                for (bool out : {false, true})
                {
                    if (!directed && !out)
                        continue;
                    for (std::size_t s = 1; s <= n; ++s)
                        for (std::size_t window = 1; window <= n; ++window)
                        {
                            const std::string at = "n" + std::to_string(n) + (skew ? " skew" : " flat") +
                                (directed ? (out ? " push" : " pull") : " undirected") + " S" +
                                std::to_string(s) + " W" + std::to_string(window);
                            if (CheckCase(g, out, s, window, at)) ++feasible; else ++refused;
                        }
                }
            }
    // A hub heavier than E/S sets the floor: the bottleneck is its degree.
    {
        std::vector<Arc> arcs;
        for (NodeID d = 1; d < 12; ++d) arcs.emplace_back(0, d);
        arcs.emplace_back(5, 6);
        const Graph g = Build(12, arcs, true);
        const auto bounds = CagraEdgeBalancedBounds(g, 4, false, 12);
        std::uint64_t worst = 0;
        const auto w = Weights(g, false);
        for (const auto &[a, b] : bounds)
        {
            std::uint64_t sum = 0;
            for (NodeID v = a; v < b; ++v) sum += w[v];
            worst = std::max(worst, sum);
        }
        Require(worst == 11, "hub floor");
    }
    // Refusals that need no brute force.
    {
        const Graph g = Build(6, {{0, 1}, {1, 2}}, true);
        bool r1 = false, r2 = false, r3 = false;
        try { CagraEdgeBalancedBounds(g, 7, false, 6); } catch (const std::invalid_argument &) { r1 = true; }
        try { CagraEdgeBalancedBounds(g, 2, false, 0); } catch (const std::invalid_argument &) { r2 = true; }
        try { CagraEdgeBalancedBounds(g, 0, false, 6); } catch (const std::invalid_argument &) { r3 = true; }
        Require(r1 && r2 && r3, "S > N, zero window or zero S accepted");
        bool r4 = false;
        try { MakeCagraPartitionRange(g, NodeID(3), NodeID(3), false); } catch (const std::invalid_argument &) { r4 = true; }
        Require(r4, "empty range accepted");
    }
    // Named boundaries (REV2 Y0535 P2): a window at or above N never binds,
    // so SIZE_MAX, 2N, N+1 and N give the same bounds (no size_t wrap), and
    // the type-2 driver refuses non-positive or overflowing p_n * p_m.
    std::size_t boundary = 0;
    for (std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{9}})
        for (bool directed : {true, false})
        {
            const Graph g = Build(n, RandomArcs(n, 3 * n, 91 + n, true), directed);
            for (bool out : {false, true})
            {
                if (!directed && !out)
                    continue;
                for (std::size_t s = 1; s <= n; ++s)
                {
                    const auto at_n = CagraEdgeBalancedBounds(g, int(s), out, n);
                    for (std::size_t window : {n + 1, 2 * n, std::numeric_limits<std::size_t>::max(),
                                               std::numeric_limits<std::size_t>::max() - 1})
                    {
                        Require(CagraEdgeBalancedBounds(g, int(s), out, window) == at_n,
                                "window " + std::to_string(window) + " differs from window N at n" +
                                std::to_string(n) + " S" + std::to_string(s));
                        ++boundary;
                    }
                }
            }
        }
    {
        const Graph g = Build(9, RandomArcs(9, 27, 5, false), true);
        const int big = std::numeric_limits<int>::max();
        for (const auto &[p_n, p_m] : std::vector<std::pair<int, int>>{{0, 1}, {1, 0}, {-1, 2}, {2, -1},
                                                                      {big, 2}, {2, big}, {big / 2 + 1, 2}})
        {
            bool refused = false;
            try { MakeCagraEdgeBalancedPartitionedGraph(g, p_n, p_m, false); }
            catch (const std::invalid_argument &) { refused = true; }
            Require(refused, "type-2 driver accepted p_n=" + std::to_string(p_n) + " p_m=" + std::to_string(p_m));
            ++boundary;
        }
    }
    CheckBuilderType2();
    Require(feasible > 0 && refused > 0, "brute-force sweep must contain both outcomes");
    std::cout << "test_cagra_edge_balanced: PASS feasible=" << feasible << " refused=" << refused
              << " boundary=" << boundary << '\n';
    return 0;
}
