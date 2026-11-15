// Cagra source partitions keep every edge's full destination object.
//
// graphSlicer filters each row's neighbors by the source interval. On a
// weighted graph the destination object is a NodeWeight; copying it through a
// plain node ID rebuilt it with weight 1. These checks compare every slice row,
// in order, against the same filter applied to the input's own objects, and
// check that the slices together cover each row's edge sequence exactly once.

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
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

template <typename DestID>
std::vector<DestID> Copy(const DestID *begin, const DestID *end)
{
    return std::vector<DestID>(begin, end);
}

bool Same(const WNode &a, const WNode &b) { return a.v == b.v && a.w == b.w; }
bool Same(NodeID a, NodeID b) { return a == b; }

template <typename DestID>
bool SameRow(const std::vector<DestID> &a, const std::vector<DestID> &b)
{
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!Same(a[i], b[i]))
            return false;
    return true;
}

template <typename DestID>
std::vector<DestID> Filter(const std::vector<DestID> &row, NodeID begin, NodeID end)
{
    std::vector<DestID> kept;
    for (const DestID &edge : row)
    {
        const NodeID id = static_cast<NodeID>(edge);
        if (id >= begin && id < end)
            kept.push_back(edge);
    }
    return kept;
}

// Weights are distinct and never 1, so a rebuilt NodeWeight cannot pass.
WGraph BuildDirectedWeighted()
{
    pvector<SGOffset> out_offsets(6);
    const SGOffset out_degree[5] = {3, 0, 2, 2, 1};
    out_offsets[0] = 0;
    for (int n = 0; n < 5; ++n)
        out_offsets[n + 1] = out_offsets[n] + out_degree[n];
    auto *out = new WNode[8]{
        WNode(1, 5), WNode(3, 7), WNode(4, 9),
        WNode(0, 11), WNode(4, 13),
        WNode(1, 17), WNode(2, 19),
        WNode(0, 23),
    };
    auto **out_index = WGraph::GenIndex(out_offsets, out);
    // The same eight arcs, by destination.
    pvector<SGOffset> in_offsets(6);
    const SGOffset in_degree[5] = {2, 2, 1, 1, 2};
    in_offsets[0] = 0;
    for (int n = 0; n < 5; ++n)
        in_offsets[n + 1] = in_offsets[n] + in_degree[n];
    auto *in = new WNode[8]{
        WNode(2, 11), WNode(4, 23),
        WNode(0, 5), WNode(3, 17),
        WNode(3, 19),
        WNode(0, 7),
        WNode(0, 9), WNode(2, 13),
    };
    auto **in_index = WGraph::GenIndex(in_offsets, in);
    return WGraph(5, out_index, out, in_index, in);
}

WGraph BuildUndirectedWeighted()
{
    pvector<SGOffset> offsets(5);
    const SGOffset degree[4] = {2, 2, 2, 2};
    offsets[0] = 0;
    for (int n = 0; n < 4; ++n)
        offsets[n + 1] = offsets[n] + degree[n];
    auto *neighbors = new WNode[8]{
        WNode(1, 5), WNode(2, 7),
        WNode(0, 5), WNode(3, 11),
        WNode(0, 7), WNode(3, 13),
        WNode(1, 11), WNode(2, 13),
    };
    auto **index = WGraph::GenIndex(offsets, neighbors);
    return WGraph(4, index, neighbors);
}

Graph BuildDirectedPlain()
{
    pvector<SGOffset> out_offsets(5);
    const SGOffset out_degree[4] = {2, 1, 2, 1};
    out_offsets[0] = 0;
    for (int n = 0; n < 4; ++n)
        out_offsets[n + 1] = out_offsets[n] + out_degree[n];
    auto *out = new NodeID[6]{1, 3, 2, 0, 3, 1};
    auto **out_index = Graph::GenIndex(out_offsets, out);
    pvector<SGOffset> in_offsets(5);
    const SGOffset in_degree[4] = {1, 2, 1, 2};
    in_offsets[0] = 0;
    for (int n = 0; n < 4; ++n)
        in_offsets[n + 1] = in_offsets[n] + in_degree[n];
    auto *in = new NodeID[6]{2, 0, 3, 1, 0, 2};
    auto **in_index = Graph::GenIndex(in_offsets, in);
    return Graph(4, out_index, out, in_index, in);
}

// Row r of the input in the requested direction.
template <typename G>
auto Row(const G &g, NodeID r, bool out)
{
    return out ? Copy(g.out_neigh(r).begin(), g.out_neigh(r).end())
               : Copy(g.in_neigh(r).begin(), g.in_neigh(r).end());
}

// Every partition from GraphBrew's own driver: each row is the filtered input
// row (objects and order), and the partitions' rows concatenate to the input
// row's multiset exactly once.
template <typename G>
void CheckDriver(const G &g, int p_n, int p_m, const std::string &name)
{
    const bool directed = g.directed();
    const auto parts = MakeCagraPartitionedGraph(g, p_n, p_m, /*outDegree=*/true);
    const int count = p_n * p_m;
    Require(static_cast<int>(parts.size()) == count, name + ": partition count");
    std::vector<std::size_t> covered(g.num_nodes(), 0);
    NodeID begin = 0;
    std::int64_t edges = 0;
    for (int p = 0; p < count; ++p)
    {
        const NodeID end = begin + g.num_nodes() / count + (p < g.num_nodes() % count);
        Require(parts[p].num_nodes() == g.num_nodes(), name + ": partition keeps N rows");
        for (NodeID r = 0; r < g.num_nodes(); ++r)
        {
            const auto expected = Filter(Row(g, r, true), begin, end);
            const auto actual = Copy(parts[p].out_neigh(r).begin(), parts[p].out_neigh(r).end());
            Require(SameRow(actual, expected),
                    name + ": partition " + std::to_string(p) + " row " + std::to_string(r) +
                    " differs from the filtered input row");
            covered[r] += actual.size();
        }
        edges += directed ? parts[p].num_edges() : parts[p].num_edges_directed();
        begin = end;
    }
    Require(begin == g.num_nodes(), name + ": source intervals cover N");
    for (NodeID r = 0; r < g.num_nodes(); ++r)
        Require(covered[r] == static_cast<std::size_t>(g.out_degree(r)),
                name + ": row " + std::to_string(r) + " not covered exactly once");
    (void)edges;
}

// Direct slicer with both lists: the inverse list is the whole opposite row,
// unfiltered, also with its objects.
template <typename G>
void CheckBothLists(const G &g, bool out_degree, const std::string &name)
{
    const NodeID begin = 1, end = 3;
    const auto part = graphSlicer(g, begin, end, out_degree, /*modifyBothDestlists=*/true);
    for (NodeID r = 0; r < g.num_nodes(); ++r)
    {
        const auto filtered = out_degree
            ? Copy(part.out_neigh(r).begin(), part.out_neigh(r).end())
            : Copy(part.in_neigh(r).begin(), part.in_neigh(r).end());
        const auto inverse = out_degree
            ? Copy(part.in_neigh(r).begin(), part.in_neigh(r).end())
            : Copy(part.out_neigh(r).begin(), part.out_neigh(r).end());
        Require(SameRow(filtered, Filter(Row(g, r, out_degree), begin, end)),
                name + ": filtered row " + std::to_string(r));
        Require(SameRow(inverse, Row(g, r, !out_degree)),
                name + ": inverse row " + std::to_string(r));
    }
}

} // namespace

int main()
{
    const WGraph directed = BuildDirectedWeighted();
    const WGraph undirected = BuildUndirectedWeighted();
    const Graph plain = BuildDirectedPlain();
    CheckDriver(directed, 1, 2, "weighted directed S2");
    CheckDriver(directed, 1, 5, "weighted directed S5");
    CheckDriver(undirected, 2, 1, "weighted undirected S2");
    CheckDriver(undirected, 1, 3, "weighted undirected S3");
    CheckDriver(plain, 1, 2, "plain directed S2");
    CheckDriver(plain, 1, 4, "plain directed S4");
    CheckBothLists(directed, true, "weighted push both lists");
    CheckBothLists(directed, false, "weighted pull both lists");
    CheckBothLists(plain, true, "plain push both lists");
    CheckBothLists(plain, false, "plain pull both lists");
    std::cout << "test_cagra_partition_weights: PASS\n";
    return 0;
}
