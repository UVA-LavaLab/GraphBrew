// Keep this registered proof active under GraphBrew's release test flags.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include "graphbrew/partition/cagra/source_ranges.h"
#include "graphbrew/partition/cagra/popt.h"

using graphbrew::partition::CagraSourceRanges;

template <typename Error, typename Function>
void Refuses(Function call, const char *reason)
{
    try { call(); }
    catch (const Error &error)
    {
        assert(std::string(error.what()).find(reason) != std::string::npos);
        return;
    }
    assert(false && "expected named Cagra refusal");
}

int main()
{
    std::size_t cases = 0;
    // Original CPU loop as oracle, including empty graphs and empty tails.
    for (std::size_t nodes = 0; nodes < 97; ++nodes)
    for (std::size_t n = 1; n < 12; ++n)
    for (std::size_t m = 1; m < 13; ++m)
    {
        const auto count = n * m;
        const CagraSourceRanges ranges(nodes, CagraSourceRanges::Product(n, m));
        assert(ranges.size() == count && ranges.nodes() == nodes);
        std::size_t first = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto stop = first + nodes / count;
            if (i < nodes % count) ++stop;
            const auto range = ranges.at(i);
            assert(range.begin == first && range.count == stop - first);
            first = stop;
        }
        assert(first == nodes);
        ++cases;
    }
    // Kept materializer seam: unweighted weak/undirected rows, the CC use.
    // The existing slicer remains the allocation/orientation owner.
    pvector<SGOffset> offsets(9);
    for (int i = 0; i <= 8; ++i) offsets[i] = i * 2;
    auto *neighbors = new std::int32_t[16];
    for (int i = 0; i < 8; ++i)
    {
        neighbors[i * 2] = (i + 1) % 8;
        neighbors[i * 2 + 1] = (i + 7) % 8;
    }
    CSRGraph<std::int32_t> graph(8, CSRGraph<std::int32_t>::GenIndex(offsets, neighbors), neighbors);
    for (const int n : {1, 2, 3})
    for (const int m : {1, 2, 3})
    {
        auto parts = MakeCagraPartitionedGraph(graph, n, m);
        assert(parts.size() == static_cast<std::size_t>(n * m));
        std::size_t begin = 0;
        for (int j = 0; j < n * m; ++j)
        {
            const std::size_t end = begin + 8 / (n * m) + (j < 8 % (n * m));
            assert(parts[j].num_nodes() == 8);
            for (int row = 0; row < 8; ++row)
            {
                std::vector<std::int32_t> expected;
                for (auto source : graph.out_neigh(row))
                    if (static_cast<std::size_t>(source) >= begin && static_cast<std::size_t>(source) < end)
                        expected.push_back(source);
                std::vector<std::int32_t> actual;
                for (auto source : parts[j].out_neigh(row)) actual.push_back(source);
                assert(actual == expected);
            }
            begin = end;
        }
        assert(begin == 8);
    }
    Refuses<std::invalid_argument>([&] { MakeCagraPartitionedGraph(graph, -1, -1); }, "factors must be positive");
    Refuses<std::overflow_error>([&] { MakeCagraPartitionedGraph(graph, std::numeric_limits<int>::max(), 2); }, "CPU partition count exceeds int");
    const auto max = std::numeric_limits<std::size_t>::max();
    for (const auto count : {std::size_t(1), std::size_t(2), std::size_t(3), max})
    {
        const CagraSourceRanges ranges(max, count);
        const auto first = ranges.at(0), last = ranges.at(count - 1);
        assert(first.begin == 0 && first.count >= last.count);
        assert(last.begin <= max && last.count == max - last.begin);
    }
    assert(CagraSourceRanges::Product(max, 1) == max);
    Refuses<std::invalid_argument>([] { CagraSourceRanges(1, 0); }, "count must be positive");
    Refuses<std::invalid_argument>([] { CagraSourceRanges::Product(0, 2); }, "factors must be positive");
    Refuses<std::invalid_argument>([] { CagraSourceRanges::Product(2, 0); }, "factors must be positive");
    Refuses<std::overflow_error>([&] { CagraSourceRanges::Product(max, 2); }, "factor product overflow");
    Refuses<std::out_of_range>([] { CagraSourceRanges(7, 3).at(3); }, "segment out of range");
    std::cout << "CAGRA_SOURCE_RANGES_PASS legacy_shapes=" << cases << " materializers=9 refusals=7\n";
}
