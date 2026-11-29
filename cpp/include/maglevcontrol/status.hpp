#pragma once

// Error handling without exceptions (a TwinCAT kernel module cannot throw). Constructors record a failed check in
// `status()`; methods that can fail in the cycle return a `Status`.
namespace maglevcontrol {

enum class StatusCode {
  kOk,
  kInvalidArgument,   // configuration or input sizes; a programming or set-up error
  kNotInitialized,
  kNumericalFailure,  // a computation without a valid result (singular matrix, non-finite value)
  kDeviceError,       // GPU stages only
  kEstimatorLost,     // too many rejected estimates in a row (ControlLoop)
};

struct Status {
  StatusCode code = StatusCode::kOk;
  // Static text, or text owned by the object that reported the status (valid as long as that object).
  const char* message = "";

  bool ok() const { return code == StatusCode::kOk; }
};

// Base of classes whose constructor can fail. Use an object only when `status().ok()`.
class Checked {
 public:
  Status status() const { return status_; }

 protected:
  // Records the first failed check; later failures keep it.
  bool require(bool condition, const char* message, StatusCode code = StatusCode::kInvalidArgument) {
    if (!condition && status_.ok()) status_ = {code, message};
    return condition;
  }
  bool require(const Status& part) {
    if (!part.ok() && status_.ok()) status_ = part;
    return part.ok();
  }

  Status status_{};
};

}  // namespace maglevcontrol
