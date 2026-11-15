// Directed Cagra pull partitions (outDegree=false) through the real drivers.
//
// A pull partition keeps, in IN storage, every row's in-neighbors whose node
// lies in the partition's source interval. Without modifyBothDestlists its OUT
// storage is the actual inverse of those selected arcs, so the directed
// constructor has real arrays and the partition holds its own arcs once in
// each direction. Checks run through Builder::MakePartitionedGraph (-f, -j,
// -z) and MakeCagraPartitionedGraph, on plain and weighted directed inputs,
// with an isolated vertex, a vertex without in-edges and empty partitions.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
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

using Tuple = std::tuple<NodeID, NodeID, WeightT>; // source, destination, weight

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

NodeID Node(NodeID e) { return e; }
NodeID Node(const WNode &e) { return e.v; }
WeightT Weight(NodeID) { return 0; }
WeightT Weight(const WNode &e) { return e.w; }
bool Same(NodeID a, NodeID b) { return a == b; }
bool Same(const WNode &a, const WNode &b) { return a.v == b.v && a.w == b.w; }

// Vertex 5 is isolated, vertex 3 has no in-edge, every weight is distinct
// and never 1. Ten directed arcs.
const std::vector<Tuple> kArcs = {
    {0, 1, 3}, {0, 2, 4}, {1, 2, 5}, {2, 0, 6}, {3, 1, 7},
    {3, 4, 8}, {4, 2, 9}, {6, 4, 10}, {1, 6, 11}, {4, 0, 12},
};

std::string WriteEdges(bool weighted)
{
    char path[] = "/tmp/test_cagra_pull_XXXXXX";
    const int fd = mkstemp(path);
    Require(fd >= 0, "mkstemp");
    close(fd);
    const std::string named = std::string(path) + (weighted ? ".wel" : ".el");
    Require(std::rename(path, named.c_str()) == 0, "rename");
    std::ofstream out(named);
    for (const auto &[u, v, w] : kArcs)
    {
        out << u << ' ' << v;
        if (weighted)
            out << ' ' << w;
        out << '\n';
    }
    return named;
}

template <typename G>
void CheckPartitions(const G &original, const std::vector<G> &parts, int count,
                     const std::string &name)
{
    Require(original.directed(), name + ": input is directed");
    Require(static_cast<int>(parts.size()) == count, name + ": partition count");
    const NodeID n = original.num_nodes();
    std::vector<Tuple> all;
    NodeID begin = 0;
    for (int p = 0; p < count; ++p)
    {
        const NodeID end = begin + n / count + (p < n % count);
        const auto &part = parts[p];
        const std::string at = name + " partition " + std::to_string(p);
        Require(part.num_nodes() == n && part.directed(), at + ": N directed rows");
        std::vector<Tuple> in_tuples, out_tuples;
        for (NodeID r = 0; r < n; ++r)
        {
            std::vector<typename std::decay<decltype(*original.in_neigh(r).begin())>::type> expected;
            for (const auto &e : original.in_neigh(r))
                if (Node(e) >= begin && Node(e) < end)
                    expected.push_back(e);
            auto row = part.in_neigh(r);
            Require(static_cast<std::size_t>(row.end() - row.begin()) == expected.size(),
                    at + ": IN row " + std::to_string(r) + " size");
            std::size_t i = 0;
            for (const auto &e : row)
            {
                Require(Same(e, expected[i++]), at + ": IN row " + std::to_string(r) + " object");
                in_tuples.emplace_back(Node(e), r, Weight(e));
            }
            NodeID last = -1;
            for (const auto &e : part.out_neigh(r))
            {
                Require(r >= begin && r < end, at + ": OUT arc from a vertex outside the interval");
                Require(Node(e) > last, at + ": OUT row " + std::to_string(r) + " not ascending");
                last = Node(e);
                out_tuples.emplace_back(r, Node(e), Weight(e));
            }
        }
        Require(part.num_edges() == static_cast<std::int64_t>(in_tuples.size()),
                at + ": edge count is the selected arc count");
        std::sort(in_tuples.begin(), in_tuples.end());
        std::sort(out_tuples.begin(), out_tuples.end());
        Require(in_tuples == out_tuples, at + ": OUT is not the exact inverse of IN");
        all.insert(all.end(), in_tuples.begin(), in_tuples.end());
        begin = end;
    }
    Require(begin == n, name + ": intervals cover N");
    std::vector<Tuple> input;
    for (NodeID u = 0; u < n; ++u)
        for (const auto &e : original.out_neigh(u))
            input.emplace_back(u, Node(e), Weight(e));
    std::sort(input.begin(), input.end());
    std::sort(all.begin(), all.end());
    Require(all == input, name + ": partitions do not hold every input arc exactly once");
}

template <typename BuilderT>
void CheckDriver(const std::string &file, int p_n, int p_m, const std::string &name)
{
    CLBase cli(0, nullptr, "test_cagra_pull_partition");
    std::string f = file, j = "0:" + std::to_string(p_n) + ":" + std::to_string(p_m);
    cli.HandleArg('f', &f[0]);
    cli.HandleArg('j', &j[0]);
    cli.HandleArg('z', nullptr);
    Require(!cli.use_out_degree(), name + ": -z selects pull");
    BuilderT input(cli);
    const auto original = input.MakeGraph();
    Require(original.num_nodes() == 7 && original.num_edges() == 10, name + ": input extent");
    BuilderT partitioner(cli);
    const auto parts = partitioner.MakePartitionedGraph();
    CheckPartitions(original, parts, p_n * p_m, name + " driver");
    const auto direct = MakeCagraPartitionedGraph(original, p_n, p_m, /*outDegree=*/false);
    CheckPartitions(original, direct, p_n * p_m, name + " direct");
}

} // namespace

int main()
{
    const std::string plain = WriteEdges(false), weighted = WriteEdges(true);
    try
    {
        for (const auto &[p_n, p_m] : std::vector<std::pair<int, int>>{{1, 1}, {1, 2}, {3, 1}, {1, 7}})
        {
            const std::string s = " S" + std::to_string(p_n * p_m);
            CheckDriver<Builder>(plain, p_n, p_m, "plain" + s);
            CheckDriver<WeightedBuilder>(weighted, p_n, p_m, "weighted" + s);
        }
    }
    catch (...)
    {
        std::remove(plain.c_str());
        std::remove(weighted.c_str());
        throw;
    }
    std::remove(plain.c_str());
    std::remove(weighted.c_str());
    std::cout << "test_cagra_pull_partition: PASS\n";
    return 0;
}
