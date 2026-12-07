#pragma once
// The Fusionator trace's phase for the graphs computed in a scope (ggml-ftrace.h): the constructor keeps the phase it
// finds and sets its own, the destructor puts the kept one back. Without the trace knob the phase is a value nothing reads.
#include "ggml-ftrace.h"

class FtracePhase {
public:
    explicit FtracePhase(enum ggml_ftrace_phase phase) : prev_(ggml_ftrace_get_phase()) { ggml_ftrace_set_phase(phase); }
    ~FtracePhase() { ggml_ftrace_set_phase(prev_); }
    FtracePhase(const FtracePhase &)             = delete;
    FtracePhase & operator=(const FtracePhase &) = delete;

private:
    enum ggml_ftrace_phase prev_;
};
