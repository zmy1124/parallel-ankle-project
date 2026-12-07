#include "CustomParallelAnkle.hpp"
#include <cmath>
#include <exception>
#include <string>
static thread_local std::string last_error;
extern "C" const char* ankle_last_error() { return last_error.c_str(); }
// Input/output: 4 positions, 4 velocities, 4 torques. 0 = success.
extern "C" int ankle_convert(int inverse, const double* in, double* out) {
    try {
        for (int i=0;i<12;++i) if (!std::isfinite(in[i])) throw std::runtime_error("Nonfinite input");
        CustomParallelAnkle ankle;
        if (inverse) {
            JointSpace s{};
            for(int i=0;i<4;++i){s.q_a_s[i]=in[i];s.qdot_a_s[i]=in[i+4];s.tor_a_s[i]=in[i+8];}
            auto p=ankle.s_to_p(s);
            for(int i=0;i<4;++i){out[i]=p.q_a_p[i];out[i+4]=p.qdot_a_p[i];out[i+8]=p.tor_a_p[i];}
        } else {
            MotorSpace p{};
            for(int i=0;i<4;++i){p.q_a_p[i]=in[i];p.qdot_a_p[i]=in[i+4];p.tor_a_p[i]=in[i+8];}
            auto s=ankle.p_to_s(p);
            for(int i=0;i<4;++i){out[i]=s.q_a_s[i];out[i+4]=s.qdot_a_s[i];out[i+8]=s.tor_a_s[i];}
        }
        for(int i=0;i<12;++i) if(!std::isfinite(out[i])) throw std::runtime_error("Nonfinite output");
        last_error.clear();return 0;
    } catch(const std::exception& e) { last_error=e.what();return 1; }
}
