#include "support/log/cycle_log.hpp"

#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace mlc {

static const uint64_t RING_RECORDS = 16384;                 // ~4 s at 4 kHz: bridges a stalled disk
static const uint64_t MIN_FREE_BYTES = 50ull << 30;         // stop logging when the disk has less free space
static const long POLL_NS = 5000000;                        // writer: 5 ms

int64_t monotonic_ns()
{
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

std::string json_escape(const std::string& s)
{
    std::string o;
    char b[8];
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c < 0x20) { std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o;
}

int CycleLog::field(const char* name, const char* type, int count)
{
    const size_t bytes = (size_t)(type[2] - '0') * (size_t)count;   // "<f4": 4 bytes each
    fields_.push_back({name, type, count, record_, bytes});
    record_ += bytes;
    return (int)fields_.size() - 1;
}

// all CPUs but the isolated ones (the TwinCAT real-time core)
static void normal_cpus(cpu_set_t& set)
{
    CPU_ZERO(&set);
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    for (long i = 0; i < n && i < CPU_SETSIZE; ++i) CPU_SET((int)i, &set);
    std::ifstream f("/sys/devices/system/cpu/isolated");   // "2,5-7"
    std::string s;
    std::getline(f, s);
    for (const char* p = s.c_str(); *p >= '0' && *p <= '9';) {
        char* e;
        long a = std::strtol(p, &e, 10), b = a;
        if (*e == '-') b = std::strtol(e + 1, &e, 10);
        for (; a <= b && a < CPU_SETSIZE; ++a) CPU_CLR((int)a, &set);
        p = *e == ',' ? e + 1 : e;
    }
}

bool CycleLog::write_all(const void* data, size_t n)
{
    const char* p = (const char*)data;
    while (n > 0) {
        const ssize_t k = ::write(fd_, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k;
        n -= (size_t)k;
    }
    return true;
}

bool CycleLog::open(const std::string& dir, const std::string& label, const std::string& header_extra, std::string& err)
{
    if (running_) { err = "already logging to " + path_; return false; }
    struct stat ds;
    if (mkdir(dir.c_str(), 0775) != 0 && errno != EEXIST) { err = dir + ": " + std::strerror(errno); return false; }
    if (stat(dir.c_str(), &ds) != 0 || !S_ISDIR(ds.st_mode)) { err = dir + " is not a folder"; return false; }

    timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    const int64_t mono = monotonic_ns();
    tm lt;
    localtime_r(&now.tv_sec, &lt);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", &lt);
    for (int k = 1; fd_ < 0; ++k) {
        path_ = dir + "/" + stamp + "_" + label + (k > 1 ? "_" + std::to_string(k) : "") + ".mlclog";
        fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0664);   // O_EXCL: never overwrites
        if (fd_ < 0 && errno != EEXIST) { err = path_ + ": " + std::strerror(errno); return false; }
    }
    // TwinCAT runs as root: the file belongs to the owner of the folder
    if (fchmod(fd_, 0664) != 0 || fchown(fd_, ds.st_uid, ds.st_gid) != 0) {}

    std::string j = "{\"record_bytes\": " + std::to_string(record_) + ", \"start_unix_ns\": " +
                    std::to_string((int64_t)now.tv_sec * 1000000000 + now.tv_nsec) + ", \"start_monotonic_ns\": " +
                    std::to_string(mono) + ", " + header_extra + ", \"fields\": [";
    for (size_t i = 0; i < fields_.size(); ++i) {
        const Field& f = fields_[i];
        j += (i ? ", [\"" : "[\"") + f.name + "\", \"" + f.type + "\", " + std::to_string(f.count) + ", " +
             std::to_string(f.offset) + "]";
    }
    j += "]}";
    const uint32_t n = (uint32_t)j.size();
    if (!write_all("MLCLOG1\n", 8) || !write_all(&n, 4) || !write_all(j.data(), n)) {
        err = path_ + ": " + std::strerror(errno);
        ::close(fd_);
        fd_ = -1;
        return false;
    }

    capacity_ = RING_RECORDS;
    ring_.assign(capacity_ * record_, 0);   // also touches the pages: no page faults in the cycle
    head_ = 0; tail_ = 0; dropped_ = 0; stop_ = false; failed_ = false;

    // the creator may be a real-time thread: own policy and CPUs, no signals
    pthread_attr_t at;
    pthread_attr_init(&at);
    sched_param sp{};
    pthread_attr_setinheritsched(&at, PTHREAD_EXPLICIT_SCHED);
    pthread_attr_setschedpolicy(&at, SCHED_OTHER);
    pthread_attr_setschedparam(&at, &sp);
    cpu_set_t cpus;
    normal_cpus(cpus);
    pthread_attr_setaffinity_np(&at, sizeof cpus, &cpus);
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    const int rc = pthread_create(&thread_, &at, writer_entry, this);
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    pthread_attr_destroy(&at);
    if (rc != 0) {
        err = std::string("log thread: ") + std::strerror(rc);
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    running_ = true;
    return true;
}

bool CycleLog::slot()
{
    const uint64_t head = head_.load(std::memory_order_relaxed);
    if (failed_.load(std::memory_order_relaxed) || head - tail_.load(std::memory_order_acquire) >= capacity_) {
        ++dropped_;
        return false;
    }
    cur_ = ring_.data() + (head % capacity_) * record_;
    return true;
}

void CycleLog::writer()
{
    uint64_t tail = 0;
    int64_t checked = 0;
    for (;;) {
        const bool last = stop_.load(std::memory_order_acquire);   // before head: nothing committed is missed
        const uint64_t head = head_.load(std::memory_order_acquire);
        while (tail < head && !failed_) {
            const uint64_t i = tail % capacity_, n = std::min(head - tail, capacity_ - i);
            if (!write_all(ring_.data() + i * record_, n * record_)) failed_ = true;
            tail += n;
            tail_.store(tail, std::memory_order_release);
        }
        if (last || failed_) return;
        const int64_t now = monotonic_ns();
        if (now - checked > 1000000000) {
            checked = now;
            struct statvfs v;
            if (fstatvfs(fd_, &v) == 0 && (uint64_t)v.f_bavail * v.f_frsize < MIN_FREE_BYTES) failed_ = true;
        }
        const timespec ts = {0, POLL_NS};
        nanosleep(&ts, nullptr);
    }
}

void CycleLog::close()
{
    if (!running_) return;
    stop_.store(true, std::memory_order_release);
    pthread_join(thread_, nullptr);
    ::close(fd_);
    fd_ = -1;
    running_ = false;
}

}  // namespace mlc
