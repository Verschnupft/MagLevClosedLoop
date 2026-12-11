#include "support/network/pose_network.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <vector>

#include "support/util/gn_math.hpp"

namespace mlc {
namespace {

// Minimal protobuf reader for ModelProto.metadata_props (field 14: StringStringEntryProto, key = 1, value = 2).
struct Reader {
    const unsigned char* p;
    const unsigned char* end;
    bool varint(uint64_t& v)
    {
        v = 0;
        for (int shift = 0; p < end && shift < 64; shift += 7) {
            const unsigned char b = *p++;
            v |= (uint64_t)(b & 0x7f) << shift;
            if (!(b & 0x80)) return true;
        }
        return false;
    }
    // next field: number, wire type; for wire type 2 the payload [a, b)
    bool field(uint64_t& number, int& type, const unsigned char*& a, const unsigned char*& b)
    {
        uint64_t tag, v;
        if (!varint(tag)) return false;
        number = tag >> 3;
        type = (int)(tag & 7);
        switch (type) {
        case 0: return varint(v);
        case 1: if (end - p < 8) return false; p += 8; return true;
        case 5: if (end - p < 4) return false; p += 4; return true;
        case 2:
            if (!varint(v) || v > (uint64_t)(end - p)) return false;
            a = p; b = p + v; p = b;
            return true;
        default: return false;
        }
    }
};

bool onnx_metadata(const std::string& path, std::map<std::string, std::string>& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    const std::vector<unsigned char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Reader model{data.data(), data.data() + data.size()};
    while (model.p < model.end) {
        uint64_t number;
        int type;
        const unsigned char *a = nullptr, *b = nullptr;
        if (!model.field(number, type, a, b)) return false;
        if (number != 14 || type != 2) continue;
        Reader entry{a, b};
        std::string key, value;
        while (entry.p < entry.end) {
            const unsigned char *x = nullptr, *y = nullptr;
            if (!entry.field(number, type, x, y)) return false;
            if (type == 2 && number == 1) key.assign((const char*)x, (const char*)y);
            if (type == 2 && number == 2) value.assign((const char*)x, (const char*)y);
        }
        out[key] = value;
    }
    return true;
}

}  // namespace

bool PoseNetwork::load(const std::string& path, const std::string& backend, bool cuda_graph, std::string& err)
{
    if (!net_.load(path, backend, cuda_graph, err)) return false;
    if (net_.out_size() != 8) { err = "not 8 outputs"; return false; }
    metadata_.clear();
    if (!onnx_metadata(path, metadata_)) { err = "cannot read the ONNX metadata"; return false; }
    return true;
}

std::string PoseNetwork::metadata(const std::string& key) const
{
    const auto it = metadata_.find(key);
    return it == metadata_.end() ? "" : it->second;
}

bool PoseNetwork::infer(const float* in, float* p, float* R, std::string& err)
{
    float out[8];
    if (!net_.infer(in, out)) { err = "pose network: " + net_.last_error(); return false; }
    prm::features8_to_pose(out, p, R);
    return true;
}

}  // namespace mlc
