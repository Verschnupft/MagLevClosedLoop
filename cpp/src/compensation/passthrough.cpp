#include "maglevcontrol/compensation/passthrough.hpp"

#include <algorithm>

namespace maglevcontrol {

Status NoCoilFieldCompensation::compensate(std::span<const double> hall_counts, std::span<const double>,
                                           std::span<double> compensated) {
  if (compensated.size() != hall_counts.size()) return {StatusCode::kInvalidArgument, "output size differs from the input"};
  std::copy(hall_counts.begin(), hall_counts.end(), compensated.begin());
  return {};
}

}  // namespace maglevcontrol
