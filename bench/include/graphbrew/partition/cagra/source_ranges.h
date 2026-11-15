#ifndef GRAPHBREW_CAGRA_SOURCE_RANGES_H_
#define GRAPHBREW_CAGRA_SOURCE_RANGES_H_

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace graphbrew {
namespace partition {

struct CagraSourceRange
{
    std::size_t begin;
    std::size_t count;
};

// The same balanced contiguous neighbour-ID ranges used by graphSlicer.
// Pull rows use these as source ranges. This owner allocates no graph or
// range table. Empty tails (S>N) remain legal for the CPU materializer;
// a device consumer must independently admit its nonempty window/layout.
class CagraSourceRanges
{
public:
    CagraSourceRanges(std::size_t nodes, std::size_t segments)
        : nodes_(nodes), segments_(segments)
    {
        if (segments == 0)
            throw std::invalid_argument("CAGRA_SEGMENTS: count must be positive");
    }

    static std::size_t Product(std::size_t n, std::size_t m)
    {
        if (n == 0 || m == 0)
            throw std::invalid_argument("CAGRA_SEGMENTS: factors must be positive");
        if (n > std::numeric_limits<std::size_t>::max() / m)
            throw std::overflow_error("CAGRA_SEGMENTS: factor product overflow");
        return n * m;
    }

    std::size_t size() const { return segments_; }
    std::size_t nodes() const { return nodes_; }

    CagraSourceRange at(std::size_t segment) const
    {
        if (segment >= segments_)
            throw std::out_of_range("CAGRA_SEGMENTS: segment out of range");
        const auto q = nodes_ / segments_;
        const auto r = nodes_ % segments_;
        // Both terms and their sum are <=nodes_, including at SIZE_MAX.
        return {segment * q + std::min(segment, r), q + (segment < r)};
    }

private:
    std::size_t nodes_;
    std::size_t segments_;
};

} // namespace partition
} // namespace graphbrew

#endif
