///////////////////////////////////////////////////////////////////////////////
// NeuralControl.cpp -- TwinCAT module: loads libmaglevctl.so and calls mlc_cycle with its data areas every cycle.
// Optional: runs the trajectory planner of the same library (maglevtraj.h) and gives its reference to the controller.
///////////////////////////////////////////////////////////////////////////////
#include "TcPch.h"
#pragma hdrstop

#if defined(__linux__) || defined(__GNUC__)
extern "C" void* dlopen(const char* filename, int flags) __attribute__((weak));
extern "C" void* dlsym(void* handle, const char* symbol) __attribute__((weak));
extern "C" int dlclose(void* handle) __attribute__((weak));
#define RTLD_NOW 2
#endif

#include "NeuralControl.h"
#include "NeuralControlServices.h"

#ifdef _DEBUG
#define new DEBUG_NEW
#endif

// ── edit these paths ────────────────────────────────────────────────────────────────────────────────────────────────
static const char* TCNC_MLC_LIB_PATH = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/build/libmaglevctl.so";
static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/apm4330.ini";
// Thesis estimators: comment out the line above and uncomment ONE line below. kf_: Kalman filter, without: low-pass;
// _cpu: ONNX Runtime, without: TensorRT (GPU). These configs use the IMC controller ([controller] name = imc), not the PID.
// Gauss-Newton
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/gauss_newton.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_gauss_newton.ini";
// Log-MLP
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_mlp.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_mlp.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_mlp_cpu.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_mlp_cpu.ini";
// Log-CNN
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_cnn.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_cnn.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_cnn_cpu.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_cnn_cpu.ini";
// Log-GNN
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_gnn.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_gnn.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_gnn_cpu.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_gnn_cpu.ini";
// Log-Transformer
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_transformer_s.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_transformer_s.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/log_transformer_s_cpu.ini";
// static const char* TCNC_MLC_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/thesis/kf_log_transformer_s_cpu.ini";
// Trajectory planner config: "" = none (the controller holds the pose it takes over at). The program file is set in
// it ([program] file).
static const char* TCNC_MLT_CONFIG = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/configs/trajectory/beckhoff_default.ini";
static const double TCNC_DT_S = 0.00025;     // task cycle time, s
// Cycle log: every entry into OP writes a new file here (~6 MB/s; reader: python/maglevlog). "" = no log.
static const char* TCNC_MLC_LOG_DIR = "/media/internal/nvme/phhartmann/src/online-RL/student_review/MagLevClosedLoop/maglevctl/logs";

// a per-tile field of a data area: scalar (one tile) or array (one entry per tile)
template <class T> static inline T& tc_at(T& x, int) { return x; }
template <class T, decltype(sizeof(0)) N> static inline T& tc_at(T (&a)[N], int t) { return a[t]; }

typedef MlcHandle* (*mlc_create_t)(const char*, char*, int);
typedef int (*mlc_tiles_t)(MlcHandle*);
typedef void (*mlc_destroy_t)(MlcHandle*);
typedef int (*mlc_cycle_t)(MlcHandle*, const MlcTcInput*, MlcTcOutput*, MlcTcInfo*);
typedef int (*mlc_set_reference_t)(MlcHandle*, const float*, const float*, const float*);
typedef int (*mlc_state_t)(MlcHandle*);
typedef int (*mlc_log_start_t)(MlcHandle*, const char*, const char*, char*, int);
typedef MltHandle* (*mlt_create_t)(const char*, char*, int);
typedef void (*mlt_destroy_t)(MltHandle*);
typedef int (*mlt_start_t)(MltHandle*, const float*);
typedef int (*mlt_step_t)(MltHandle*, double, float*, float*, float*);

static void* g_mlc_lib = nullptr;
static mlc_create_t g_mlc_create = nullptr;
static mlc_destroy_t g_mlc_destroy = nullptr;
static mlc_cycle_t g_mlc_cycle = nullptr;
static mlc_tiles_t g_mlc_tiles = nullptr;
static mlc_set_reference_t g_mlc_set_reference = nullptr;
static mlc_state_t g_mlc_state = nullptr;
static mlc_log_start_t g_mlc_log_start = nullptr;   // optional: nullptr with an older library

static mlt_create_t g_mlt_create = nullptr;
static mlt_destroy_t g_mlt_destroy = nullptr;
static mlt_start_t g_mlt_start = nullptr;
static mlt_step_t g_mlt_step = nullptr;

static bool LoadMaglevCtl()
{
	if (g_mlc_lib) return true;
	if (!dlopen || !dlsym) return false;
	g_mlc_lib = dlopen(TCNC_MLC_LIB_PATH, RTLD_NOW);
	if (!g_mlc_lib) return false;
	g_mlc_create = (mlc_create_t)dlsym(g_mlc_lib, "mlc_create");
	g_mlc_destroy = (mlc_destroy_t)dlsym(g_mlc_lib, "mlc_destroy");
	g_mlc_cycle = (mlc_cycle_t)dlsym(g_mlc_lib, "mlc_cycle");
	g_mlc_tiles = (mlc_tiles_t)dlsym(g_mlc_lib, "mlc_tiles");
	g_mlc_set_reference = (mlc_set_reference_t)dlsym(g_mlc_lib, "mlc_set_reference");
	g_mlc_state = (mlc_state_t)dlsym(g_mlc_lib, "mlc_state");
	g_mlc_log_start = (mlc_log_start_t)dlsym(g_mlc_lib, "mlc_log_start");
	return g_mlc_create && g_mlc_destroy && g_mlc_cycle && g_mlc_tiles && g_mlc_set_reference && g_mlc_state;
}

static bool LoadTrajectory()   // from the already loaded libmaglevctl.so
{
	if (!g_mlc_lib) return false;
	g_mlt_create = (mlt_create_t)dlsym(g_mlc_lib, "mlt_create");
	g_mlt_destroy = (mlt_destroy_t)dlsym(g_mlc_lib, "mlt_destroy");
	g_mlt_start = (mlt_start_t)dlsym(g_mlc_lib, "mlt_start");
	g_mlt_step = (mlt_step_t)dlsym(g_mlc_lib, "mlt_step");
	return g_mlt_create && g_mlt_destroy && g_mlt_start && g_mlt_step;
}

static void UnloadMaglevCtl()
{
	if (g_mlc_lib && dlclose) dlclose(g_mlc_lib);
	g_mlc_lib = nullptr;
	g_mlc_create = nullptr; g_mlc_destroy = nullptr; g_mlc_cycle = nullptr; g_mlc_tiles = nullptr;
	g_mlc_set_reference = nullptr; g_mlc_state = nullptr; g_mlc_log_start = nullptr;
	g_mlt_create = nullptr; g_mlt_destroy = nullptr; g_mlt_start = nullptr; g_mlt_step = nullptr;
}

///////////////////////////////////////////////////////////////////////////////
// CNeuralControl
///////////////////////////////////////////////////////////////////////////////
BEGIN_INTERFACE_MAP(CNeuralControl)
	INTERFACE_ENTRY_ITCOMOBJECT()
	INTERFACE_ENTRY(IID_ITcADI, ITcADI)
	INTERFACE_ENTRY(IID_ITcWatchSource, ITcWatchSource)
	INTERFACE_ENTRY(IID_ITcCyclic, ITcCyclic)
	///<AutoGeneratedContent id="InterfaceMap">
	INTERFACE_ENTRY(IID_ITcCyclic, ITcCyclic)
	///</AutoGeneratedContent>
END_INTERFACE_MAP()

HRESULT CNeuralControl::GetClassId(GUID& classId)
{
	classId = CID_NeuralControlCNeuralControl;
	return S_OK;
}

GUID CNeuralControl::GetClassId()
{
	return CID_NeuralControlCNeuralControl;
}

IMPLEMENT_ITCOMOBJECT(CNeuralControl)
IMPLEMENT_ITCOMOBJECT_SETSTATE_LOCKOP2(CNeuralControl)
IMPLEMENT_ITCADI(CNeuralControl)
IMPLEMENT_ITCWATCHSOURCE(CNeuralControl)

BEGIN_SETOBJPARA_MAP(CNeuralControl)
	SETOBJPARA_DATAAREA_MAP()
	SETOBJPARA_VALUE(PID_TcTraceLevel, m_TraceLevelMax)
	SETOBJPARA_ITFPTR(PID_Ctx_TaskOid, m_spCyclicCaller)
	///<AutoGeneratedContent id="SetObjectParameterMap">
	SETOBJPARA_VALUE(PID_TcTraceLevel, m_TraceLevelMax)
	SETOBJPARA_ITFPTR(PID_Ctx_TaskOid, m_spCyclicCaller)
	///</AutoGeneratedContent>
END_SETOBJPARA_MAP()

BEGIN_GETOBJPARA_MAP(CNeuralControl)
	GETOBJPARA_DATAAREA_MAP()
	GETOBJPARA_VALUE(PID_TcTraceLevel, m_TraceLevelMax)
	GETOBJPARA_ITFPTR(PID_Ctx_TaskOid, m_spCyclicCaller)
	///<AutoGeneratedContent id="GetObjectParameterMap">
	GETOBJPARA_VALUE(PID_TcTraceLevel, m_TraceLevelMax)
	GETOBJPARA_ITFPTR(PID_Ctx_TaskOid, m_spCyclicCaller)
	///</AutoGeneratedContent>
END_GETOBJPARA_MAP()

BEGIN_OBJPARAWATCH_MAP(CNeuralControl)
	OBJPARAWATCH_DATAAREA_MAP()
	///<AutoGeneratedContent id="ObjectParameterWatchMap">
	///</AutoGeneratedContent>
END_OBJPARAWATCH_MAP()

BEGIN_OBJDATAAREA_MAP(CNeuralControl)
	///<AutoGeneratedContent id="ObjectDataAreaMap">
	OBJDATAAREA_VALUE(ADI_NeuralControlinput_dat, m_input_dat)
	OBJDATAAREA_VALUE(ADI_NeuralControloutput_dat, m_output_dat)
	OBJDATAAREA_VALUE(ADI_NeuralControlinfo_dat, m_info_dat)
	///</AutoGeneratedContent>
END_OBJDATAAREA_MAP()

CNeuralControl::CNeuralControl()
	: m_Trace(m_TraceLevelMax, m_spSrv)
	, m_mlc(nullptr)
	, m_mlt(nullptr)
	, m_traj(TRAJ_OFF)
{
	m_TraceLevelMax = tlAlways;
	memset(&m_output_dat, 0, sizeof(m_output_dat));
	memset(&m_input_dat, 0, sizeof(m_input_dat));
	memset(&m_info_dat, 0, sizeof(m_info_dat));
	memset(m_d, 0, sizeof(m_d)); memset(m_q, 0, sizeof(m_q)); memset(m_phi, 0, sizeof(m_phi));
	memset(m_ab, 0, sizeof(m_ab)); memset(m_cw, 0, sizeof(m_cw));
	memset(&m_tc_info, 0, sizeof(m_tc_info));
	m_tc_in.hall_sens = m_hall; m_tc_in.temps = m_temps; m_tc_in.statusflag = m_status;
	m_tc_in.psu_input_time_to_shutdown_ms = m_psu_ms;
	m_tc_out.d = m_d; m_tc_out.q = m_q; m_tc_out.phi = m_phi; m_tc_out.alphabeta = m_ab; m_tc_out.controlword = m_cw;
}

CNeuralControl::~CNeuralControl()
{
}

IMPLEMENT_ITCOMOBJECT_SETOBJSTATE_IP_PI(CNeuralControl)

HRESULT CNeuralControl::SetObjStatePS(PTComInitDataHdr pInitData)
{
	HRESULT hr = S_OK;
	IMPLEMENT_ITCOMOBJECT_EVALUATE_INITDATA(pInitData);

	if (!LoadMaglevCtl()) {
		m_Trace.Log(tlError, "NeuralControl: cannot load %s", TCNC_MLC_LIB_PATH);
		return E_FAIL;
	}
	if (TCNC_MLT_CONFIG[0] && !LoadTrajectory()) {
		m_Trace.Log(tlError, "NeuralControl: %s has no trajectory planner (mlt_*)", TCNC_MLC_LIB_PATH);
		UnloadMaglevCtl();
		return E_FAIL;
	}
	return hr;
}

// every entry into OP starts fresh: new controller (start-up from rest) and planner; they are destroyed in OS
HRESULT CNeuralControl::SetObjStateSO()
{
	char err[512] = "";
	m_mlc = g_mlc_create(TCNC_MLC_CONFIG, err, (int)sizeof(err));
	if (!m_mlc) {
		m_Trace.Log(tlError, "NeuralControl: maglevctl config %s: %s", TCNC_MLC_CONFIG, err);
		return E_FAIL;
	}
	if (g_mlc_tiles(m_mlc) != TCNC_TILES) {
		m_Trace.Log(tlError, "NeuralControl: config %s has %d tiles, the data areas %d", TCNC_MLC_CONFIG,
			g_mlc_tiles(m_mlc), TCNC_TILES);
		DestroyHandles();
		return E_FAIL;
	}
	if (TCNC_MLT_CONFIG[0]) {
		if (!(m_mlt = g_mlt_create(TCNC_MLT_CONFIG, err, (int)sizeof(err)))) {
			m_Trace.Log(tlError, "NeuralControl: trajectory config %s: %s", TCNC_MLT_CONFIG, err);
			DestroyHandles();
			return E_FAIL;
		}
		m_traj = TRAJ_WAIT;
	}
	if (TCNC_MLC_LOG_DIR[0]) {   // a log that cannot start does not stop the controller
		if (!g_mlc_log_start) m_Trace.Log(tlWarning, "NeuralControl: %s cannot log (no mlc_log_start)", TCNC_MLC_LIB_PATH);
		else if (g_mlc_log_start(m_mlc, TCNC_MLC_LOG_DIR, TCNC_MLT_CONFIG, err, (int)sizeof(err)) != 0)
			m_Trace.Log(tlWarning, "NeuralControl: no cycle log: %s", err);
	}
	memset(&m_output_dat, 0, sizeof(m_output_dat));
	memset(m_d, 0, sizeof(m_d)); memset(m_q, 0, sizeof(m_q)); memset(m_phi, 0, sizeof(m_phi));
	memset(m_ab, 0, sizeof(m_ab)); memset(m_cw, 0, sizeof(m_cw));
	m_info_dat.m_counter = 0;

	HRESULT hr = AddModuleToCaller();
	if (FAILED(hr)) {
		RemoveModuleFromCaller();
		DestroyHandles();
	}
	return hr;
}

HRESULT CNeuralControl::SetObjStateOS()
{
	RemoveModuleFromCaller();
	DestroyHandles();
	return S_OK;
}

HRESULT CNeuralControl::SetObjStateSP()
{
	UnloadMaglevCtl();
	return S_OK;
}

VOID CNeuralControl::DestroyHandles()
{
	if (m_mlt && g_mlt_destroy) g_mlt_destroy(m_mlt);
	m_mlt = nullptr;
	m_traj = TRAJ_OFF;
	if (m_mlc && g_mlc_destroy) g_mlc_destroy(m_mlc);
	m_mlc = nullptr;
}

///<AutoGeneratedContent id="ImplementationOf_ITcCyclic">
HRESULT CNeuralControl::CycleUpdate(ITcTask* ipTask, ITcUnknown* ipCaller, ULONG_PTR context)
{
	if (!m_mlc || !g_mlc_cycle) {   // no library: zero current
		for (int i = 0; i < 24 * TCNC_TILES; ++i) {
			m_output_dat.d[i] = 0; m_output_dat.q[i] = 0; m_output_dat.phi[i] = 0;
			m_output_dat.alphabeta[2 * i] = 0; m_output_dat.alphabeta[2 * i + 1] = 0;
		}
		return E_FAIL;
	}

	// input data area -> library
	for (int i = 0; i < 150 * TCNC_TILES; ++i) m_hall[i] = m_input_dat.hall_sens[i];
	for (int i = 0; i < 6 * TCNC_TILES; ++i) m_temps[i] = m_input_dat.temps[i];
	for (int t = 0; t < TCNC_TILES; ++t) {
		m_status[t] = tc_at(m_input_dat.statusflag, t);
		m_psu_ms[t] = tc_at(m_input_dat.PSU_input_time_to_shutdown_ms, t);
	}

	// m_d .. m_cw hold the command sent last cycle (= applied now); mlc_cycle overwrites them with the new one
	g_mlc_cycle(m_mlc, &m_tc_in, &m_tc_out, &m_tc_info);   // on an error it returns zero current

	// trajectory: starts at the estimate once the controller is ready (it holds that pose); its reference is used from
	// the next cycle. The program runs once; if the controller stops before the program has landed (drives off, overheat), the
	// trajectory is dropped and the controller holds the pose it takes over at after the restart.
	const bool ready = g_mlc_state(m_mlc) == MLC_STATE_READY;
	if (m_traj == TRAJ_WAIT && ready) {
		g_mlt_start(m_mlt, m_tc_info.pos);
		m_traj = TRAJ_RUN;
	}
	if (m_traj == TRAJ_RUN) {
		if (!ready) m_traj = TRAJ_DONE;
		else {
			float pose[6], vel[6], acc[6];
			const int state = g_mlt_step(m_mlt, TCNC_DT_S, pose, vel, acc);
			g_mlc_set_reference(m_mlc, state == MLT_LANDED ? nullptr : pose, vel, acc);
			if (state == MLT_LANDED) m_traj = TRAJ_DONE;
		}
	}

	// library -> output and info data areas
	for (int i = 0; i < 24 * TCNC_TILES; ++i) {
		m_output_dat.d[i] = m_d[i];
		m_output_dat.q[i] = m_q[i];
		m_output_dat.phi[i] = m_phi[i];
	}
	for (int i = 0; i < 48 * TCNC_TILES; ++i) m_output_dat.alphabeta[i] = m_ab[i];
	for (int t = 0; t < TCNC_TILES; ++t) tc_at(m_output_dat.controlword, t) = m_cw[t];
	for (int i = 0; i < 6; ++i) {
		m_info_dat.pos[i] = m_tc_info.pos[i];
		m_info_dat.setpos[i] = m_tc_info.setpos[i];
	}
	m_info_dat.m_counter = m_tc_info.m_counter;
	return S_OK;
}
///</AutoGeneratedContent>

HRESULT CNeuralControl::AddModuleToCaller()
{
	HRESULT hr = S_OK;
	if (m_spCyclicCaller.HasOID()) {
		if (SUCCEEDED_DBG(hr = m_spSrv->TcQuerySmartObjectInterface(m_spCyclicCaller))) {
			if (FAILED(hr = m_spCyclicCaller->AddModule(m_spCyclicCaller, THIS_CAST(ITcCyclic)))) {
				m_spCyclicCaller = NULL;
			}
		}
	}
	else {
		hr = ADS_E_INVALIDOBJID;
		SUCCEEDED_DBGT(hr, "Invalid OID specified for caller task");
	}
	return hr;
}

VOID CNeuralControl::RemoveModuleFromCaller()
{
	if (m_spCyclicCaller) {
		m_spCyclicCaller->RemoveModule(m_spCyclicCaller);
	}
	m_spCyclicCaller = NULL;
}
