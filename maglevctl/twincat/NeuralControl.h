///////////////////////////////////////////////////////////////////////////////
// NeuralControl.h -- TwinCAT module that copies its data areas to / from libmaglevctl.so (mlc_cycle); optionally
// with the trajectory planner of the same library (maglevtraj.h).
// Any tile count: TCNC_TILES follows from the size of hall_sens in the input data area (150 per tile). The per-tile
// fields (statusflag, PSU_input_time_to_shutdown_ms, controlword) may be scalars (one tile) or arrays (one per tile).
///////////////////////////////////////////////////////////////////////////////
#pragma once

#include "NeuralControlInterfaces.h"
#include "maglevctl.h"
#include "maglevtraj.h"

static const int TCNC_TILES = (int)(sizeof(NeuralControlinput_dat::hall_sens) / sizeof(NeuralControlinput_dat::hall_sens[0]) / 150);

class CNeuralControl
	: public ITComObject
	, public ITcADI
	, public ITcWatchSource
	, public ITcCyclic
{
public:
	DECLARE_IUNKNOWN()
	DECLARE_IPERSIST_LIB()
	DECLARE_ITCOMOBJECT_LOCKOP()
	DECLARE_ITCADI()
	DECLARE_ITCWATCHSOURCE()
	DECLARE_OBJPARAWATCH_MAP()
	DECLARE_OBJDATAAREA_MAP()

	CNeuralControl();
	virtual ~CNeuralControl();

	virtual HRESULT TCOMAPI CycleUpdate(ITcTask* ipTask, ITcUnknown* ipCaller, ULONG_PTR context);

protected:
	DECLARE_ITCOMOBJECT_SETSTATE();

	HRESULT AddModuleToCaller();
	VOID RemoveModuleFromCaller();
	VOID DestroyHandles();

	CTcTrace m_Trace;

	TcTraceLevel m_TraceLevelMax;
	NeuralControlinput_dat m_input_dat;
	NeuralControloutput_dat m_output_dat;
	NeuralControlinfo_dat m_info_dat;
	ITcCyclicCallerInfoPtr m_spCyclicCaller;

	MlcHandle* m_mlc;          // the controller (libmaglevctl.so), created in SetObjStateSO
	MltHandle* m_mlt;          // the trajectory planner (mlt_*, libmaglevctl.so), nullptr if none
	enum { TRAJ_OFF, TRAJ_WAIT, TRAJ_RUN, TRAJ_DONE } m_traj;   // WAIT: until the controller has taken over

	// the library's view of the data areas (per tile, tile after tile)
	int16_t m_hall[150 * TCNC_TILES];
	int32_t m_temps[6 * TCNC_TILES];
	int32_t m_status[TCNC_TILES];
	float m_psu_ms[TCNC_TILES];
	int16_t m_d[24 * TCNC_TILES];        // m_d .. m_cw: the command sent last cycle; mlc_cycle replaces it
	int16_t m_q[24 * TCNC_TILES];
	uint16_t m_phi[24 * TCNC_TILES];
	int32_t m_ab[48 * TCNC_TILES];
	int32_t m_cw[TCNC_TILES];
	MlcTcInput m_tc_in;
	MlcTcOutput m_tc_out;
	MlcTcInfo m_tc_info;
};
