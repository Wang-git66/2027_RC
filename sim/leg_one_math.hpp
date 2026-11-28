// leg_one_math.hpp —— 一条腿的步态数学（leg_one.cpp 和 leg_one_mjview.cpp 共用）
//
// 坐标系：y 向前、z 向上（足端在下面，z 为负），平面 y-z，关节绕 +x 轴转。
// 参数来自 2027_ROBOCON_DOG：L1=0.135、L2=0.260、步长 0.14、站高 0.274、
// 抬脚 0.03、支撑相 60%、周期 1 s。
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace legone {

constexpr double kPi = 3.14159265358979323846;

constexpr double kL1 = 0.135;            // 大腿（髋 -> 膝）
constexpr double kL2 = 0.260;            // 小腿（膝 -> 足端闭链点）
constexpr double kStandZ = -0.274;       // 站立时足端 z
constexpr double kStepLen = 0.14;        // 名义单步步长（= 名义速度 × 支撑相时长）
constexpr double kStepHeight = 0.015;     // 抬脚高度
constexpr double kSupportRatio = 0.6;    // 支撑相占比
constexpr double kPeriod = 1.0;          // 步态周期 s

constexpr double kMinReach = 0.14;
constexpr double kMaxReach = 0.35;
constexpr double kMaxJointRate = 28.0;   // rad/s

struct Vec2 {
    double y = 0.0;
    double z = 0.0;
};

struct FootTarget {
    Vec2 pos;
    Vec2 vel;
};

struct LegSample {
    double phase = 0.0;
    bool support = true;
    Vec2 pos;
    Vec2 vel;
    double theta1 = 0.0, theta2 = 0.0;
    double dtheta1 = 0.0, dtheta2 = 0.0;
};

// ---------------------------------------------------------------- 动态步长（启发式落点）
// p_foot = p_hip + (T_stance / 2) · v_base   <=>   步长 S = v_base · T_stance
// 速度快 -> S 大（落点靠前）；速度慢 -> S 小（落点靠后）
inline double& stepLenRef() {
    static double s = kStepLen;
    return s;
}

inline void setStepLen(double s) { stepLenRef() = s; }

// 抬脚高度（摆动相圆弧的“高度”，可运行时改）
inline double& stepHeightRef() {
    static double h = kStepHeight;
    return h;
}
inline void setStepHeight(double h) { stepHeightRef() = h; }
inline double stepHeight() { return stepHeightRef(); }

inline double stepLen() { return stepLenRef(); }

inline double stepLenForSpeed(double v_base) {
    return v_base * (kPeriod * kSupportRatio);
}

inline double nominalSpeed() { return kStepLen / (kPeriod * kSupportRatio); }

inline double wrapPhase(double p) {
    while (p < 0.0) p += 1.0;
    while (p >= 1.0) p -= 1.0;
    return p;
}

// 支撑相：脚踩地不动，足端从 +S/2 匀速移到 -S/2，高度不变
inline FootTarget supportTarget(double u, double Tsp) {
    const double S = stepLen();          // 动态步长
    FootTarget t;
    t.pos = {S / 2.0 - S * u, kStandZ};
    t.vel = {-S / Tsp, 0.0};
    return t;
}

// 摆动相：五次多项式前摆 + sin² 抬脚
inline FootTarget swingTarget(double u, double Tsw, double Tsp) {
    const double uu = u * u;
    const double uuu = uu * u;
    const double uuuu = uuu * u;
    const double uuuuu = uuuu * u;
    const double S = stepLen();          // 动态步长
    const double vsp = S / Tsp;

    FootTarget t;
    t.pos.y = -S / 2.0 - vsp * Tsw * u +
              (S + vsp * Tsw) * (10.0 * uuu - 15.0 * uuuu + 6.0 * uuuuu);
    t.vel.y = -vsp + (S + vsp * Tsw) / Tsw * 30.0 * uu * (1.0 - u) * (1.0 - u);

    const double s = std::sin(kPi * u);
    const double H = stepHeight();        // 动态抬脚高度（圆弧大小）
    t.pos.z = kStandZ + H * s * s;
    t.vel.z = (kPi * H) / Tsw * std::sin(2.0 * kPi * u);
    return t;
}

inline LegSample targetAt(double phase) {
    const double Tsp = kPeriod * kSupportRatio;
    const double Tsw = kPeriod * (1.0 - kSupportRatio);

    LegSample s;
    s.phase = phase;

    FootTarget t;
    if (phase < kSupportRatio) {
        s.support = true;
        t = supportTarget(phase / kSupportRatio, Tsp);
    } else {
        s.support = false;
        t = swingTarget((phase - kSupportRatio) / (1.0 - kSupportRatio), Tsw, Tsp);
    }
    s.pos = t.pos;
    s.vel = t.vel;
    return s;
}

// 五连杆闭链腿逆解：theta1 = eta + alpha，theta2 = eta - alpha
inline LegSample solveLeg(LegSample s) {
    const double y = s.pos.y, z = s.pos.z;
    const double dy = s.vel.y, dz = s.vel.z;

    const double r2 = y * y + z * z;
    const double r = std::sqrt(r2);
    if (r >= kMaxReach || r <= kMinReach) {
        throw std::runtime_error("足端超出腿的可达范围（r=" + std::to_string(r) + "）");
    }

    const double eta = std::atan2(z, y);
    double c = (kL1 * kL1 + r2 - kL2 * kL2) / (2.0 * kL1 * r);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    const double alpha = std::acos(c);

    const double t1 = eta + alpha;
    const double t2 = eta - alpha;

    const double c1 = std::cos(t1), s1 = std::sin(t1);
    const double c2 = std::cos(t2), s2 = std::sin(t2);
    double dt1 = ((y - kL1 * c1) * dy + (z - kL1 * s1) * dz) / (kL1 * (z * c1 - y * s1));
    double dt2 = ((y - kL1 * c2) * dy + (z - kL1 * s2) * dz) / (kL1 * (z * c2 - y * s2));

    if (dt1 > kMaxJointRate) dt1 = kMaxJointRate;
    if (dt1 < -kMaxJointRate) dt1 = -kMaxJointRate;
    if (dt2 > kMaxJointRate) dt2 = kMaxJointRate;
    if (dt2 < -kMaxJointRate) dt2 = -kMaxJointRate;

    s.theta1 = t1;
    s.theta2 = t2;
    s.dtheta1 = dt1;
    s.dtheta2 = dt2;
    return s;
}

inline LegSample sampleAt(double phase) { return solveLeg(targetAt(phase)); }

// 膝关节位置（大腿末端）
inline Vec2 kneeOf(double theta) { return {kL1 * std::cos(theta), kL1 * std::sin(theta)}; }

// 小腿相对大腿的转角：给定大腿角 theta 和足端目标 C，返回 knee joint 的 qpos
inline double kneeAngle(double theta, const Vec2& target) {
    const Vec2 k = kneeOf(theta);
    return std::atan2(target.z - k.z, target.y - k.y) - theta;
}

}  // namespace legone
