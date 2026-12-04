/* C interface of the maglevcontrol library, for hosts that cannot use the C++ classes directly
 * (the Python adapter uses it through ctypes). Every function that returns int returns 0 on success;
 * on failure (non-zero or NULL) mlc_last_error() describes the error. Arrays are row-major doubles.
 * A create function fails when the constructor check of its stage fails (the stage `status()`).
 * Poses are [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]; Hall data (tile_count, 50, 3) counts [By, Bx, Bz];
 * coil currents and commands (tile_count, 24, 3). */
#ifndef MAGLEVCONTROL_C_API_H
#define MAGLEVCONTROL_C_API_H

#ifdef _WIN32
#define MLC_API __declspec(dllexport)
#else
#define MLC_API __attribute__((visibility("default")))
#endif

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_plant mlc_plant;
typedef struct mlc_reference mlc_reference;
typedef struct mlc_compensation mlc_compensation;
typedef struct mlc_estimator mlc_estimator;
typedef struct mlc_motion_filter mlc_motion_filter;
typedef struct mlc_controller mlc_controller;
typedef struct mlc_actuation mlc_actuation;
typedef struct mlc_control_loop mlc_control_loop;
typedef struct mlc_configured_loop mlc_configured_loop;
typedef struct mlc_configured_initial_pose mlc_configured_initial_pose;

/* maglevcontrol::StatusCode and maglevcontrol::Rejection. */
enum {
  MLC_STATUS_OK = 0,
  MLC_STATUS_INVALID_ARGUMENT,
  MLC_STATUS_NOT_INITIALIZED,
  MLC_STATUS_NUMERICAL_FAILURE,
  MLC_STATUS_DEVICE_ERROR,
  MLC_STATUS_ESTIMATOR_LOST
};
enum {
  MLC_REJECTION_NONE = 0,
  MLC_REJECTION_HALL_DATA,
  MLC_REJECTION_COMPENSATION,
  MLC_REJECTION_ESTIMATOR,
  MLC_REJECTION_NOT_FINITE,
  MLC_REJECTION_WORKSPACE,
  MLC_REJECTION_TILT,
  MLC_REJECTION_INNOVATION
};

typedef struct {
  int grid_rows;
  int grid_cols;
  double tile_size_m;
  const double* sensor_positions_m; /* (tile_count * 50, 3), world frame */
  double sensor_element_offsets_m[9]; /* (3, 3): row c is the element that measures world component c */
  const double* coil_centers_m; /* (tile_count * 24, 2) */
  const unsigned char* coil_is_x; /* (tile_count * 24) */
  int magnet_count;
  const double* magnet_offsets_m; /* (magnet_count, 3) */
  const double* magnet_dimensions_m;
  const double* magnet_polarizations_t;
  double counts_per_tesla;
  double coil_limit_incr;
  double mover_mass_kg;
  double inertia_kg_m2[3];
  double linear_damping_N_s_per_m[3];
  double angular_damping_N_m_s_per_rad[3];
  double gravity_m_s2[3];
  double com_offset_local_m[3];
  double dt_s;
} mlc_plant_config;

typedef struct {
  double process_psd[6];
  double measurement_std[6];
  double initial_rate_std[6];
  double initial_acceleration_std[6];
} mlc_kalman_config;

typedef struct {
  double cutoff_rad_s[6];
} mlc_low_pass_config;

typedef struct {
  double position_kp_per_s[6];
  double velocity_kp[6];
  double velocity_ki[6];
  double wrench_offset[6];
} mlc_cascaded_pid_config;

typedef struct {
  double max_velocity[6];
  double acceleration[6];
  double deceleration[6];
} mlc_motion_limits;

typedef struct {
  double lambda_velocity_s[6];
  double position_to_velocity_ratio;
  double integral_time_to_lambda_ratio;
} mlc_imc_tuning_config;

typedef struct {
  double halbach_offset_large_mm;
  double halbach_offset_small_mm;
  double halbach_dims_mm[2];
  double coil_dims_mm[2];
  double pole_pair_length_mm;
  double coil_ref_offset_mm;
  double phi_offset_rad[2];
  double force_k_xy_N_per_incr;
  double force_k_z_poly[3];
} mlc_halbach_actuation_config;

typedef struct {
  double max_hall_counts;
  double x_range_mm[2];
  double y_range_mm[2];
  double z_range_mm[2];
  double max_tilt_deg;
  double max_innovation[6];
  int max_rejected_cycles;
} mlc_plausibility_config;

enum { MLC_IDENTITY = 0, MLC_RELU, MLC_GELU, MLC_SILU, MLC_ELU, MLC_TANH, MLC_LEAKY_RELU };
enum { MLC_DIRECT_DECODER = 0, MLC_UNIT_VECTOR_DECODER = 1 };

typedef struct {
  int in_dim;
  int out_dim;
  const float* weights; /* (out_dim, in_dim) */
  const float* bias;
  int activation;
} mlc_dense_layer;

enum { MLC_NETWORK_MLP = 0, MLC_NETWORK_GNN, MLC_NETWORK_SET_TRANSFORMER, MLC_NETWORK_CNN };
enum { MLC_CNN_STAGGERED_10X5 = 0, MLC_CNN_CHECKERBOARD_ZERO_10X10 = 1 };

typedef struct {
  const char* name; /* PyTorch state_dict name of the MagLevPoseEstimation model */
  int rank;
  long long shape[4];
  const float* values; /* row-major */
} mlc_network_weight;

typedef struct {
  int kind;
  int activation;
  int num_heads;  /* set transformer */
  int layer_norm; /* GNN */
  int residual;   /* GNN */
  int cnn_layout;
  int weight_count;
  const mlc_network_weight* weights;
} mlc_network_description;

MLC_API const char* mlc_last_error(void);

MLC_API mlc_plant* mlc_plant_create(const mlc_plant_config* config);
MLC_API void mlc_plant_destroy(mlc_plant* plant);

MLC_API mlc_reference* mlc_piecewise_constant_reference_create(int count, const double* times_s, const double* poses);
MLC_API mlc_reference* mlc_trapezoidal_motion_profile_create(const mlc_motion_limits* limits, const double* initial_pose);
/* `count` targets: times_s[i] starts a move to poses[6 i .. 6 i + 5] (maglevcontrol::ScheduledMotionProfile). */
MLC_API mlc_reference* mlc_scheduled_motion_profile_create(const mlc_motion_limits* limits, const double* initial_pose,
                                                           int count, const double* times_s, const double* poses);
MLC_API int mlc_motion_profile_move_to(mlc_reference* reference, const double* target, double time_s);
MLC_API int mlc_motion_profile_done(const mlc_reference* reference, double time_s, int* done_out);
MLC_API int mlc_reference_pose(const mlc_reference* reference, double time_s, double* pose_out);
MLC_API void mlc_reference_destroy(mlc_reference* reference);

MLC_API mlc_compensation* mlc_no_coil_field_compensation_create(void);
MLC_API int mlc_compensation_compensate(mlc_compensation* compensation, int tile_count, const double* hall_counts,
                                        const double* coil_currents_abc, double* compensated_out);
MLC_API void mlc_compensation_destroy(mlc_compensation* compensation);

MLC_API mlc_estimator* mlc_gauss_newton_estimator_create(const mlc_plant* plant, int max_iterations, double step_tolerance);
MLC_API mlc_estimator* mlc_neural_estimator_create(const mlc_plant* plant, int layer_count, const mlc_dense_layer* layers,
                                                   const float* input_mean, const float* input_std,
                                                   const float* output_mean, const float* output_std, int decoder,
                                                   int uz_from_tilt);
/* 1 when the library was built with the CUDA and TensorRT stages (MAGLEVCONTROL_CUDA), else 0. Without them the two
 * functions below fail. */
MLC_API int mlc_cuda_available(void);
/* Gauss-Newton on the GPU. fast_field != 0: field evaluated at each sensor package centre and shifted linearly to the
 * Hall elements (an approximation). */
MLC_API mlc_estimator* mlc_cuda_gauss_newton_estimator_create(const mlc_plant* plant, int max_iterations,
                                                              double step_tolerance, int fast_field);
/* Neural estimator whose network runs as a TensorRT engine (float32). */
MLC_API mlc_estimator* mlc_tensorrt_neural_estimator_create(const mlc_plant* plant, const mlc_network_description* network,
                                                            const float* input_mean, const float* input_std,
                                                            const float* output_mean, const float* output_std,
                                                            int decoder, int uz_from_tilt);
MLC_API mlc_estimator* mlc_oracle_estimator_create(void);
MLC_API int mlc_oracle_estimator_set_pose(mlc_estimator* estimator, const double* pose);
MLC_API int mlc_estimator_estimate(mlc_estimator* estimator, int tile_count, const double* hall_counts,
                                   const double* prior, const double* initial, double* pose_out);
MLC_API void mlc_estimator_destroy(mlc_estimator* estimator);

// `plant` may be NULL: then the filter has no input model. With a plant, `predict` uses the input wrench.
MLC_API mlc_motion_filter* mlc_kalman_filter_create(const mlc_kalman_config* config, double dt_s, const mlc_plant* plant);
/* No pose smoothing: the estimate passes through, the velocity is the low-pass-filtered backward difference. */
MLC_API mlc_motion_filter* mlc_low_pass_difference_filter_create(const mlc_low_pass_config* config, double dt_s);
MLC_API int mlc_motion_filter_reset(mlc_motion_filter* filter, const double* initial_pose);
// `input_wrench` (6 values) may be NULL (unknown input).
MLC_API int mlc_motion_filter_predict(mlc_motion_filter* filter, const double* input_wrench, double* pose_out);
/* `pose` may be NULL (a rejected estimate): the result is the prediction. */
MLC_API int mlc_motion_filter_update(mlc_motion_filter* filter, const double* pose, double* pose_out, double* velocity_out);
MLC_API void mlc_motion_filter_destroy(mlc_motion_filter* filter);

MLC_API mlc_controller* mlc_cascaded_pid_controller_create(const mlc_cascaded_pid_config* config, double dt_s);
MLC_API int mlc_controller_reset(mlc_controller* controller);
/* achieved_wrench may be NULL (first cycle). */
MLC_API int mlc_controller_compute(mlc_controller* controller, const double* pose, const double* velocity,
                                   const double* reference, const double* achieved_wrench, double* wrench_out);
MLC_API void mlc_controller_destroy(mlc_controller* controller);

MLC_API mlc_actuation* mlc_halbach_dq_actuation_create(const mlc_plant* plant, const mlc_halbach_actuation_config* config);
MLC_API int mlc_actuation_compute(mlc_actuation* actuation, int tile_count, const double* wrench, const double* pose,
                                  double* command_out, double* achieved_wrench_out);
MLC_API void mlc_actuation_destroy(mlc_actuation* actuation);

MLC_API int mlc_imc_cascade_gains(const mlc_imc_tuning_config* tuning, const mlc_plant* plant,
                                  mlc_cascaded_pid_config* gains_out);
MLC_API int mlc_process_psd_for_bandwidth(const double* bandwidth_rad_s, const mlc_kalman_config* config, double dt_s,
                                          double* psd_out);
MLC_API int mlc_kalman_config_for_controller(const mlc_kalman_config* config, const double* bandwidth_factor,
                                             const mlc_cascaded_pid_config* controller, const mlc_plant* plant,
                                             mlc_kalman_config* config_out);
MLC_API int mlc_low_pass_config_for_controller(const double* bandwidth_factor, const mlc_cascaded_pid_config* controller,
                                               const mlc_plant* plant, mlc_low_pass_config* config_out);

/* Two-phase set-up as ControlLoop: create, then init with the stages. The loop does not own the stages:
 * keep their handles alive while the loop uses them. */
MLC_API mlc_control_loop* mlc_control_loop_create(void);
MLC_API int mlc_control_loop_init(mlc_control_loop* loop, mlc_compensation* compensation, mlc_estimator* estimator,
                                  mlc_motion_filter* motion_filter, mlc_controller* controller, mlc_actuation* actuation,
                                  int tile_count, const mlc_plausibility_config* plausibility, const double* initial_pose);
MLC_API int mlc_control_loop_reset(mlc_control_loop* loop, const double* initial_pose);
/* cycle_out (30): estimated pose, filtered pose, velocity, wrench, achieved wrench.
 * state_out (3): MLC_STATUS_*, MLC_REJECTION_*, rejected estimates in a row.
 * Returns 0 when the cycle ran, also when the loop has stopped (status not OK, zero command; mlc_last_error() then
 * holds the reason). Non-zero for invalid arguments and a missing init. */
MLC_API int mlc_control_loop_step(mlc_control_loop* loop, int tile_count, const double* hall_counts,
                                  const double* coil_currents_abc, const double* reference, double* command_out,
                                  double* cycle_out, int* state_out);
MLC_API void mlc_control_loop_destroy(mlc_control_loop* loop);

/* Start pose from a parameter text and the network file (maglevcontrol::ConfiguredInitialPose): `add` one Hall
 * frame per call until `done_out` is 1, then `pose`. */
MLC_API mlc_configured_initial_pose* mlc_configured_initial_pose_create(const char* parameters, size_t parameters_size,
                                                                        const unsigned char* network,
                                                                        size_t network_size);
MLC_API int mlc_configured_initial_pose_add(mlc_configured_initial_pose* initial, const double* hall_counts,
                                            int* done_out);
MLC_API int mlc_configured_initial_pose_pose(const mlc_configured_initial_pose* initial, double* pose_out);
MLC_API void mlc_configured_initial_pose_destroy(mlc_configured_initial_pose* initial);

/* The CPU loop built from a parameter text and, for `estimator = neural`, a network file (maglevcontrol::ConfiguredLoop).
 * `network` may be NULL for Gauss-Newton. The compensation stays owned by the caller and must outlive the loop.
 * `initial_pose`: the start pose of the host (e.g. from mlc_configured_initial_pose). */
MLC_API mlc_configured_loop* mlc_configured_loop_create(const char* parameters, size_t parameters_size,
                                                        const unsigned char* network, size_t network_size,
                                                        mlc_compensation* compensation, const double* initial_pose);
MLC_API int mlc_configured_loop_tile_count(const mlc_configured_loop* loop, int* tile_count_out);
/* Setpoint of the motion sequence of the parameter file at `time_s`. */
MLC_API int mlc_configured_loop_reference_pose(const mlc_configured_loop* loop, double time_s, double* pose_out);
/* Back to the start pose of mlc_configured_loop_create. */
MLC_API int mlc_configured_loop_reset(mlc_configured_loop* loop);
/* As mlc_control_loop_step. */
MLC_API int mlc_configured_loop_step(mlc_configured_loop* loop, const double* hall_counts,
                                     const double* coil_currents_abc, const double* reference, double* command_out,
                                     double* cycle_out, int* state_out);
MLC_API void mlc_configured_loop_destroy(mlc_configured_loop* loop);

#ifdef __cplusplus
}
#endif

#endif /* MAGLEVCONTROL_C_API_H */
