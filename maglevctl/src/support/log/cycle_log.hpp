// Cycle log: one fixed-size record per cycle, from the real-time thread through a preallocated ring buffer to a file.
// The real-time side (slot, put, commit) does no allocation, no locking and no file I/O: if the buffer is full, the
// record is dropped and counted. A normal-priority thread, not on an isolated CPU, writes the file.
// File: "MLCLOG1\n", uint32 length of the JSON header, the header (fields with numpy type, count, offset; config text;
// start time), then the records. Reader: python/maglevlog.
#pragma once

#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mlc {

class CycleLog {
public:
    ~CycleLog() { close(); }

    // Not real-time. Declares the fields (before open); returns the field's index for put().
    int field(const char* name, const char* numpy_type, int count);
    // Creates <dir>/<date>_<time>_<label>.mlclog (never an existing file: then _2, _3 ...) and starts the writer.
    bool open(const std::string& dir, const std::string& label, const std::string& header_extra, std::string& err);
    void close();   // writes what is left
    const std::string& path() const { return path_; }

    // Real-time.
    bool slot();    // false: buffer full, this record is dropped
    template <class T> void put(int f, const T* v) { std::memcpy(cur_ + fields_[f].offset, v, fields_[f].bytes); }
    template <class T> void put1(int f, T v) { put(f, &v); }
    void commit() { head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }
    uint32_t dropped() const { return dropped_; }

private:
    struct Field { std::string name, type; int count; size_t offset, bytes; };
    static void* writer_entry(void* self) { static_cast<CycleLog*>(self)->writer(); return nullptr; }
    void writer();
    bool write_all(const void* data, size_t n);

    std::vector<Field> fields_;
    size_t record_ = 0;
    uint64_t capacity_ = 0;
    std::vector<uint8_t> ring_;
    uint8_t* cur_ = nullptr;
    uint32_t dropped_ = 0;                       // real-time side only
    std::atomic<uint64_t> head_{0}, tail_{0};    // records written into / out of the ring
    std::atomic<bool> stop_{false}, failed_{false};
    int fd_ = -1;
    bool running_ = false;
    pthread_t thread_{};
    std::string path_;
};

int64_t monotonic_ns();
std::string json_escape(const std::string& s);

}  // namespace mlc
