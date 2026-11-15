// One Cagra partition at a time equals the eager driver's partition.
//
// CagraPartitionBounds is checked exhaustively against the eager driver's
// former cumulative rule; MakeCagraPartition(g, p_n, p_m, i, outDegree) is
// checked against MakeCagraPartitionedGraph(g, p_n, p_m, outDegree)[i]:
// extent, direction, edge count, every OUT and IN row (objects and order) and
// every original ID (IN rows where the slice has them: pull), for plain and weighted inputs, directed push and pull and
// undirected, at several partition counts.

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "benchmark.h"
#include "builder.h"

namespace
{

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

bool Same(const WNode &a, const WNode &b) { return a.v == b.v && a.w == b.w; }
bool Same(NodeID a, NodeID b) { return a == b; }

template <typename Range, typename RangeB>
bool SameRow(Range a, RangeB b)
{
    auto i = a.begin();
    auto j = b.begin();
    for (; i != a.end() && j != b.end(); ++i, ++j)
        if (!Same(*i, *j))
            return false;
    return i == a.end() && j == b.end();
}

// The eager driver's rule as it stood before this change: a running start,
// N/p_num each, one more for every i < N%p_num.
std::vector<std::pair<NodeID, NodeID>> FormerBounds(NodeID total, int p_num)
{
    std::vector<std::pair<NodeID, NodeID>> bounds;
    const NodeID per = total / p_num, remaining = total % p_num;
    NodeID start = 0;
    for (int i = 0; i < p_num; ++i)
    {
        NodeID stop = start + per;
        if (i < remaining)
            stop += 1;
        bounds.emplace_back(start, stop);
        start = stop;
    }
    return bounds;
}

void CheckBounds()
{
    for (NodeID total = 0; total <= 64; ++total)
        for (int p_num = 1; p_num <= 17; ++p_num)
        {
            const auto former = FormerBounds(total, p_num);
            for (int i = 0; i < p_num; ++i)
                Require(CagraPartitionBounds<NodeID>(total, p_num, i) == former[i],
                        "bounds differ at N=" + std::to_string(total) + " S=" +
                        std::to_string(p_num) + " i=" + std::to_string(i));
        }
    bool refused = false;
    try { CagraPartitionBounds<NodeID>(10, 3, 3); } catch (const std::invalid_argument &) { refused = true; }
    Require(refused, "out-of-range ordinal accepted");
    refused = false;
    try { CagraPartitionBounds<NodeID>(10, 0, 0); } catch (const std::invalid_argument &) { refused = true; }
    Require(refused, "zero partition count accepted");
}

template <typename G>
void CheckSame(const G &eager, const G &bounded, bool has_in, const std::string &at)
{
    Require(eager.num_nodes() == bounded.num_nodes() && eager.directed() == bounded.directed(),
            at + ": extent or direction");
    Require(eager.num_edges() == bounded.num_edges(), at + ": edge count");
    for (NodeID r = 0; r < eager.num_nodes(); ++r)
    {
        Require(SameRow(eager.out_neigh(r), bounded.out_neigh(r)), at + ": OUT row " + std::to_string(r));
        // A push slice has no IN storage; a pull slice has both.
        if (eager.directed() && has_in)
            Require(SameRow(eager.in_neigh(r), bounded.in_neigh(r)), at + ": IN row " + std::to_string(r));
        Require(eager.get_org_ids()[r] == bounded.get_org_ids()[r], at + ": original ID " + std::to_string(r));
    }
}

template <typename G>
void CheckGraph(const G &g, bool directions, const std::string &name)
{
    for (const auto &[p_n, p_m] : std::vector<std::pair<int, int>>{{1, 1}, {1, 2}, {3, 1}, {1, 5}, {7, 1}})
        for (bool out : {true, false})
        {
            if (!directions && !out)
                continue;
            const auto eager = MakeCagraPartitionedGraph(g, p_n, p_m, out);
            for (int i = 0; i < p_n * p_m; ++i)
            {
                const auto one = MakeCagraPartition(g, p_n, p_m, i, out);
                CheckSame(eager[i], one, !out, name + (out ? " push" : " pull") + " S" +
                          std::to_string(p_n * p_m) + " partition " + std::to_string(i));
            }
        }
}

template <typename G, typename D, typename Make>
G Build(std::size_t n, const std::vector<std::tuple<NodeID, NodeID, WeightT>> &arcs, bool directed,
        Make make)
{
    std::vector<std::vector<D>> out(n), in(n);
    for (const auto &[s, d, w] : arcs)
    {
        out[s].push_back(make(d, w));
        if (directed)
            in[d].push_back(make(s, w));
        else
            out[d].push_back(make(s, w));
    }
    const auto pack = [&](std::vector<std::vector<D>> &rows, D **&index, D *&data) {
        pvector<SGOffset> offsets(n + 1);
        offsets[0] = 0;
        for (std::size_t r = 0; r < n; ++r)
            offsets[r + 1] = offsets[r] + rows[r].size();
        data = new D[offsets[n]];
        std::size_t e = 0;
        for (auto &row : rows)
            for (const auto &v : row)
                data[e++] = v;
        index = G::GenIndex(offsets, data);
    };
    D **oi, **ii;
    D *od, *id;
    pack(out, oi, od);
    if (!directed)
        return G(n, oi, od);
    pack(in, ii, id);
    return G(n, oi, od, ii, id);
}

} // namespace

int main()
{
    CheckBounds();
    // Vertex 6 isolated, vertex 4 without in-edges, weights distinct and not 1.
    const std::vector<std::tuple<NodeID, NodeID, WeightT>> arcs = {
        {0, 1, 3}, {0, 2, 4}, {1, 2, 5}, {2, 0, 6}, {4, 1, 7}, {4, 3, 8},
        {3, 2, 9}, {7, 3, 10}, {1, 7, 11}, {3, 0, 12}, {7, 5, 13}, {5, 8, 14}, {8, 0, 15},
    };
    const auto weighted = [](NodeID v, WeightT w) { return WNode(v, w); };
    const auto plain = [](NodeID v, WeightT) { return v; };
    CheckGraph(Build<WGraph, WNode>(9, arcs, true, weighted), true, "weighted directed");
    CheckGraph(Build<Graph, NodeID>(9, arcs, true, plain), true, "plain directed");
    CheckGraph(Build<WGraph, WNode>(9, arcs, false, weighted), false, "weighted undirected");
    CheckGraph(Build<Graph, NodeID>(9, arcs, false, plain), false, "plain undirected");
    std::cout << "test_cagra_partition_bounded: PASS\n";
    return 0;
}
