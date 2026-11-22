#include "maglevcontrol/compensation/passthrough.hpp"

#include <algorithm>

namespace maglevcontrol {

void NoCoilFieldCompensation::compensate(std::span<const double> hall_counts, std::span<const double>,
                                         std::span<double> compensated) {
  std::copy(hall_counts.begin(), hall_counts.end(), compensated.begin());
}

}  // namespace maglevcontrol
