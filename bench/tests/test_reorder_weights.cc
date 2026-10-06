// Reordering options (-o) reach a weighted graph through
// BuilderBase::MakeGraph, which relabels it once per option, the identity
// map of -o 0 included. A relabelled graph must keep every edge's weight in
// both CSRs: the out-edges a delta-stepping kernel relaxes and the in-edges
// a pull-based kernel gathers.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "benchmark.h"
#include "builder.h"
#include "command_line.h"

namespace
{

using Edge = std::tuple<NodeID, NodeID, WeightT>;

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// Weighted, 0 reaches 3 through 1 and 2 at 300, not over its own edge of
// 1000; with every weight 1 the hops alone decide.
const std::vector<Edge> kEdges = {
    {0, 1, 100}, {1, 2, 100}, {2, 3, 100}, {0, 3, 1000},
    {3, 4, 7}, {4, 5, 9}, {5, 0, 50}, {1, 5, 3}};

std::vector<Edge> Sorted(std::vector<Edge> edges)
{
    std::sort(edges.begin(), edges.end());
    return edges;
}

std::vector<Edge> OutEdges(const WGraph &graph)
{
    std::vector<Edge> edges;
    for (NodeID source = 0; source < graph.num_nodes(); ++source)
    {
        for (WNode destination : graph.out_neigh(source))
            edges.emplace_back(source, destination.v, destination.w);
    }
    return Sorted(edges);
}

std::vector<Edge> InEdges(const WGraph &graph)
{
    std::vector<Edge> edges;
    for (NodeID destination = 0; destination < graph.num_nodes();
         ++destination)
    {
        for (WNode source : graph.in_neigh(destination))
            edges.emplace_back(source.v, destination, source.w);
    }
    return Sorted(edges);
}

std::vector<WeightT> Weights(const std::vector<Edge> &edges)
{
    std::vector<WeightT> weights;
    for (const auto &edge : edges)
        weights.push_back(std::get<2>(edge));
    std::sort(weights.begin(), weights.end());
    return weights;
}

// The graph a weighted kernel builds from `-f path -o order`.
WGraph BuildWithOrder(const std::string &path, const std::string &order)
{
    std::vector<std::string> words = {
        "test_reorder_weights", "-f", path, "-o", order};
    std::vector<char *> argv;
    for (auto &word : words)
        argv.push_back(&word[0]);
    argv.push_back(nullptr);
    optind = 0; // glibc rescans a new argv from the start
    CLBase cli(
        static_cast<int>(words.size()), argv.data(), "reorder weights");
    Require(cli.ParseArgs(), "no graph input");
    WeightedBuilder builder(cli);
    return builder.MakeGraph();
}

void TestIdentityOrderKeepsWeights(const std::string &path)
{
    WGraph graph = BuildWithOrder(path, "0");
    Require(
        OutEdges(graph) == Sorted(kEdges),
        "-o 0 changed the weighted out-edges");
    Require(
        InEdges(graph) == Sorted(kEdges),
        "-o 0 changed the weighted in-edges");
}

void TestReorderingsKeepWeights(const std::string &path)
{
    for (const char *order : {"2", "5"})
    {
        WGraph graph = BuildWithOrder(path, order);
        const auto out_edges = OutEdges(graph);
        Require(
            Weights(out_edges) == Weights(kEdges),
            std::string("-o ") + order + " changed the out-edge weights");
        Require(
            InEdges(graph) == out_edges,
            std::string("-o ") + order +
                " left the in-edges disagreeing with the out-edges");
    }
}

} // namespace

int main(int, char **argv)
{
    const std::string binary = argv[0];
    const auto slash = binary.find_last_of('/');
    const std::string path =
        (slash == std::string::npos ? std::string(".")
                                    : binary.substr(0, slash)) +
        "/test_reorder_weights.wel";
    {
        std::ofstream graph(path);
        for (const auto &[source, destination, weight] : kEdges)
            graph << source << " " << destination << " " << weight << "\n";
    }
    try
    {
        TestIdentityOrderKeepsWeights(path);
        TestReorderingsKeepWeights(path);
    }
    catch (const std::exception &error)
    {
        std::remove(path.c_str());
        std::cerr << "weighted reorder test failed: " << error.what()
                  << std::endl;
        return 1;
    }
    std::remove(path.c_str());
    std::cout << "weighted reorder tests passed" << std::endl;
    return 0;
}
