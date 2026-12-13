// Pose network: TensorRT (GPU) or ONNX Runtime (CPU). See network.hpp.
#include "support/network/network.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <onnxruntime_cxx_api.h>

namespace mlc {

class NetworkImpl {
public:
    virtual ~NetworkImpl() = default;
    virtual bool infer(const float* in, float* out, std::string& err) = 0;
    unsigned n_in = 0, n_out = 0;
};

namespace {

bool read_file(const std::string& path, std::vector<char>& data)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

uint64_t fnv1a(const std::vector<char>& data)
{
    uint64_t h = 14695981039346656037ull;
    for (char c : data) h = (h ^ (unsigned char)c) * 1099511628211ull;
    return h;
}

// ── TensorRT ─────────────────────────────────────────────────────────────────────────────────────────────────────────
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity s, const char* msg) noexcept override { if (s <= Severity::kERROR) last = msg; }
    std::string last;
};

size_t volume(const nvinfer1::Dims& d)
{
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= (size_t)(d.d[i] > 0 ? d.d[i] : 1);
    return v;
}

// ONNX -> TensorRT engine, fp32 (TF32 off)
bool build_engine(const std::string& onnx, TrtLogger& lg, std::vector<char>& plan, std::string& err)
{
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(lg));
    std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, lg));
    if (!parser->parseFromFile(onnx.c_str(), (int)nvinfer1::ILogger::Severity::kERROR)) {
        err = "TensorRT cannot parse " + onnx;
        return false;
    }
    std::unique_ptr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
    cfg->clearFlag(nvinfer1::BuilderFlag::kTF32);
    std::unique_ptr<nvinfer1::IHostMemory> ser(builder->buildSerializedNetwork(*net, *cfg));
    if (!ser) { err = "TensorRT engine build failed: " + lg.last; return false; }
    plan.assign((const char*)ser->data(), (const char*)ser->data() + ser->size());
    return true;
}

class TrtNet : public NetworkImpl {
public:
    ~TrtNet() override
    {
        ctx_.reset();
        engine_.reset();
        runtime_.reset();
        if (d_in_) cudaFree(d_in_);
        if (d_out_) cudaFree(d_out_);
#ifndef MLC_NO_CUDA_GRAPH
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
        if (graph_) cudaGraphDestroy(graph_);
#endif
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool load(const std::string& path, bool cuda_graph, std::string& err)
    {
        // the engine is built once and stored as <file>.plan, behind a hash of the .onnx: a changed .onnx rebuilds it
        std::vector<char> onnx, plan;
        if (!read_file(path, onnx)) { err = "cannot read " + path; return false; }
        const uint64_t key = fnv1a(onnx);
        const std::string plan_path = path + ".plan";
        if (read_file(plan_path, plan) && plan.size() > sizeof key && std::memcmp(plan.data(), &key, sizeof key) == 0)
            plan.erase(plan.begin(), plan.begin() + sizeof key);
        else {
            if (!build_engine(path, lg_, plan, err)) return false;
            std::ofstream f(plan_path, std::ios::binary);
            f.write((const char*)&key, sizeof key);
            f.write(plan.data(), (std::streamsize)plan.size());
        }
        runtime_.reset(nvinfer1::createInferRuntime(lg_));
        engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
        if (!engine_) { err = "TensorRT cannot load " + plan_path + " (delete it to rebuild)"; return false; }
        ctx_.reset(engine_->createExecutionContext());
        if (engine_->getNbIOTensors() != 2) { err = "the network must have one input and one output"; return false; }
        in_name_ = engine_->getIOTensorName(0);
        out_name_ = engine_->getIOTensorName(1);
        n_in = (unsigned)volume(engine_->getTensorShape(in_name_.c_str()));
        n_out = (unsigned)volume(engine_->getTensorShape(out_name_.c_str()));
        if (cudaStreamCreate(&stream_) != cudaSuccess || cudaMalloc((void**)&d_in_, n_in * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_out_, n_out * sizeof(float)) != cudaSuccess) {
            err = "CUDA allocation failed";
            return false;
        }
        ctx_->setTensorAddress(in_name_.c_str(), d_in_);
        ctx_->setTensorAddress(out_name_.c_str(), d_out_);
        std::vector<float> x(n_in, 0.f), y(n_out);
        if (!infer(x.data(), y.data(), err)) return false;   // first run (allocates)
        return !cuda_graph || capture_graph(x, y, err);
    }

    bool infer(const float* in, float* out, std::string& err) override
    {
        cudaMemcpyAsync(d_in_, in, n_in * sizeof(float), cudaMemcpyHostToDevice, stream_);
#ifndef MLC_NO_CUDA_GRAPH
        if (graph_exec_) {
            if (cudaGraphLaunch(graph_exec_, stream_) != cudaSuccess) { err = "CUDA graph launch failed"; return false; }
        } else
#endif
        if (!ctx_->enqueueV3(stream_)) { err = "TensorRT enqueue failed"; return false; }
        cudaMemcpyAsync(out, d_out_, n_out * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) { err = "CUDA error"; return false; }
        return true;
    }

private:
    // CUDA graph: the kernels of one enqueueV3 recorded once and started as one launch (saves the CPU launch gaps
    // between kernels). The copies stay outside (pageable host memory). Checked against a plain run on x.
    bool capture_graph(const std::vector<float>& x, const std::vector<float>& plain, std::string& err)
    {
#ifdef MLC_NO_CUDA_GRAPH
        err = "cuda_graph = 1, but built with CUDA_GRAPH=0";
        return false;
#else
        const std::string hint = " (set cuda_graph = 0)";
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "CUDA graph capture cannot start" + hint;
            return false;
        }
        const bool enqueued = ctx_->enqueueV3(stream_);
        const bool captured = cudaStreamEndCapture(stream_, &graph_) == cudaSuccess;
        if (!enqueued || !captured || cudaGraphInstantiate(&graph_exec_, graph_, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "TensorRT enqueue cannot be captured as a CUDA graph" + hint;
            return false;
        }
        std::vector<float> y(n_out);
        if (!infer(x.data(), y.data(), err)) return false;
        if (y != plain) { err = "CUDA graph output differs from the plain run" + hint; return false; }
        return true;
#endif
    }

    TrtLogger lg_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> ctx_;
    std::string in_name_, out_name_;
    cudaStream_t stream_ = nullptr;
    float *d_in_ = nullptr, *d_out_ = nullptr;
#ifndef MLC_NO_CUDA_GRAPH
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
#endif
};

// ── ONNX Runtime (CPU) ───────────────────────────────────────────────────────────────────────────────────────────────
class OrtNet : public NetworkImpl {
public:
    bool load(const std::string& path, std::string& err)
    {
        try {
            Ort::SessionOptions so;
            so.SetIntraOpNumThreads(1);
            so.SetInterOpNumThreads(1);
            session_.reset(new Ort::Session(env_, path.c_str(), so));
            if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
                err = "the network must have one input and one output";
                return false;
            }
            Ort::AllocatorWithDefaultOptions alloc;
            in_name_ = session_->GetInputNameAllocated(0, alloc).get();
            out_name_ = session_->GetOutputNameAllocated(0, alloc).get();
            Ort::TypeInfo tin = session_->GetInputTypeInfo(0), tout = session_->GetOutputTypeInfo(0);
            in_shape_ = tin.GetTensorTypeAndShapeInfo().GetShape();
            out_shape_ = tout.GetTensorTypeAndShapeInfo().GetShape();
            n_in = n_out = 1;
            for (auto& d : in_shape_) { if (d < 0) d = 1; n_in *= (unsigned)d; }
            for (auto& d : out_shape_) { if (d < 0) d = 1; n_out *= (unsigned)d; }
            in_buf_.assign(n_in, 0.f);
            out_buf_.assign(n_out, 0.f);
            Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            in_val_ = Ort::Value::CreateTensor<float>(mi, in_buf_.data(), n_in, in_shape_.data(), in_shape_.size());
            out_val_ = Ort::Value::CreateTensor<float>(mi, out_buf_.data(), n_out, out_shape_.data(), out_shape_.size());
            binding_.reset(new Ort::IoBinding(*session_));
            binding_->BindInput(in_name_.c_str(), in_val_);
            binding_->BindOutput(out_name_.c_str(), out_val_);
            session_->Run(Ort::RunOptions{}, *binding_);   // first run (allocates)
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool infer(const float* in, float* out, std::string& err) override
    {
        std::memcpy(in_buf_.data(), in, n_in * sizeof(float));
        try {
            session_->Run(Ort::RunOptions{}, *binding_);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        std::memcpy(out, out_buf_.data(), n_out * sizeof(float));
        return true;
    }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "maglevctl"};
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::IoBinding> binding_;
    std::string in_name_, out_name_;
    std::vector<int64_t> in_shape_, out_shape_;
    std::vector<float> in_buf_, out_buf_;
    Ort::Value in_val_{nullptr}, out_val_{nullptr};
};

}  // namespace

Network::Network() = default;
Network::~Network() = default;

bool Network::load(const std::string& path, const std::string& backend, bool cuda_graph, std::string& err)
{
    if (backend == "tensorrt") {
        std::unique_ptr<TrtNet> n(new TrtNet());
        if (!n->load(path, cuda_graph, err)) return false;
        impl_ = std::move(n);
    } else if (backend == "cpu") {
        std::unique_ptr<OrtNet> n(new OrtNet());
        if (!n->load(path, err)) return false;
        impl_ = std::move(n);
    } else {
        err = "network.backend: tensorrt or cpu";
        return false;
    }
    return true;
}

bool Network::infer(const float* in, float* out) { return impl_ && impl_->infer(in, out, err_); }
unsigned Network::in_size() const { return impl_ ? impl_->n_in : 0; }
unsigned Network::out_size() const { return impl_ ? impl_->n_out : 0; }

}  // namespace mlc
