#pragma once

#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Pass Hall data through unchanged (no stator field removed).
class NoCoilFieldCompensation final : public CoilFieldCompensation {
 public:
  Status compensate(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
                    std::span<double> compensated) override;
};

}  // namespace maglevcontrol
