// GaitHook: 把 SDK 风格的步态（MotorCmd）注入官方 simulate 的物理循环
#include <mujoco/mujoco.h>

#include "unitreeMotor/unitreeMotor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Leg {
  MotorCmd cmd;
  int joint = -1, qadr = 0, dadr = 0;
  double fwd = 1, up = 1, phase = 0;
  bool thigh = true;
};

std::vector<Leg> g_legs;
bool g_ready = false;

// ===== 低速低频直线步态参数 =====
constexpr double kFreq = 0.5;        // 步频 Hz（低频）
constexpr double kThighAmp = 0.30;   // 大腿摆幅 rad
constexpr double kKneeBase = 0.15;   // 小腿基础角 rad
constexpr double kKneeAmp = 0.22;    // 抬脚幅度 rad
constexpr double kKp = 40.0, kKd = 3.0, kTauMax = 60.0;
constexpr double kBaseHeight = 0.30; // 机身高度 m
constexpr double kVx = 0.05;         // 前进速度 m/s（低速）
constexpr double kRampTime = 2.0;    // 加速时间 s（平滑起步）
constexpr int kBaseBody = 1;

void quatAxisAngle(const double* q, double* axis, double* angle) {
  const double n = std::sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  *angle = 2.0 * std::atan2(n, q[0]);
  for (int i = 0; i < 3; ++i) axis[i] = (n > 1e-9) ? q[1 + i] / n : 0.0;
}

void Init(mjModel* m, mjData* d) {
  static mjData* scratch = nullptr;
  if (!scratch) scratch = mj_makeData(m);
  std::memcpy(scratch->qpos, d->qpos, sizeof(double) * m->nq);
  mj_forward(m, scratch);

  for (int j = 0; j < m->njnt; ++j) {
    const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
    if (!jn || std::strstr(jn, "thigh") == nullptr) continue;
    std::string thigh_name = jn, knee_name = thigh_name;
    knee_name.replace(knee_name.find("thigh"), 5, "calf");
    const int kj = mj_name2id(m, mjOBJ_JOINT, knee_name.c_str());
    const int kb = mj_name2id(m, mjOBJ_BODY, knee_name.substr(0, knee_name.size() - 6).c_str());
    if (kj < 0 || kb < 0) continue;

    const int qa = m->jnt_qposadr[j];
    const int qk = m->jnt_qposadr[kj];
    scratch->qpos[qa] = 0.2; mj_forward(m, scratch); const double x1 = scratch->xpos[3 * kb];
    scratch->qpos[qa] = -0.2; mj_forward(m, scratch); const double x2 = scratch->xpos[3 * kb];
    scratch->qpos[qa] = d->qpos[qa];
    scratch->qpos[qk] = 0.2; mj_forward(m, scratch); const double z1 = scratch->xpos[3 * kb + 2];
    scratch->qpos[qk] = -0.2; mj_forward(m, scratch); const double z2 = scratch->xpos[3 * kb + 2];
    scratch->qpos[qk] = d->qpos[qk];
    mj_forward(m, scratch);

    const double fwd = (x1 >= x2) ? 1.0 : -1.0;
    const double up = (z1 >= z2) ? 1.0 : -1.0;
    const int leg_index = static_cast<int>(g_legs.size() / 2);
    const double phase = (leg_index % 2) * M_PI;

    for (int pass = 0; pass < 2; ++pass) {
      Leg leg;
      leg.joint = pass == 0 ? j : kj;
      leg.qadr = m->jnt_qposadr[leg.joint];
      leg.dadr = m->jnt_dofadr[leg.joint];
      leg.fwd = fwd; leg.up = up; leg.phase = phase; leg.thigh = (pass == 0);
      leg.cmd.motorType = MotorType::A1;
      leg.cmd.mode = queryMotorMode(MotorType::A1, MotorMode::FOC);
      leg.cmd.id = static_cast<unsigned short>(g_legs.size());
      leg.cmd.kp = static_cast<float>(kKp);
      leg.cmd.kd = static_cast<float>(kKd);
      leg.cmd.q = 0; leg.cmd.dq = 0; leg.cmd.tau = 0;
      g_legs.push_back(leg);
    }
  }
  g_ready = true;
}

}  // namespace

extern "C" void GaitHook(mjModel* m, mjData* d) {
  // 设 MUJOCO_NO_GAIT=1 就退化为"纯官方 simulate"（不加步态控制）
  if (std::getenv("MUJOCO_NO_GAIT")) return;
  if (!g_ready) Init(m, d);
  if (g_legs.empty()) return;

  static long long n = 0;
  if (++n % 1000 == 0) {  // 每 2 秒打印一次（dt=2ms）
    std::fprintf(stderr, "[SDK gait] t=%.2fs  x=%.3f y=%.3f  高度=%.3f  腿数=%zu\n",
                 d->time, d->qpos[0], d->qpos[1], d->qpos[2], g_legs.size() / 2);
  }

  const double t = d->time;
  const double ph0 = 2 * M_PI * kFreq * t;

  // 1) 步态：写 SDK 的 MotorCmd
  for (Leg& leg : g_legs) {
    const double ph = ph0 + leg.phase;
    if (leg.thigh) {
      leg.cmd.q = static_cast<float>(kThighAmp * leg.fwd * std::sin(ph));
    } else {
      leg.cmd.q = static_cast<float>(kKneeBase + kKneeAmp * leg.up * std::max(0.0, std::cos(ph)));
    }
  }

  // 2) "仿真后端"：MotorCmd -> 关节力矩
  for (Leg& leg : g_legs) {
    const double q = d->qpos[leg.qadr];
    const double dq = d->qvel[leg.dadr];
    double tau = leg.cmd.kp * (leg.cmd.q - q) + leg.cmd.kd * (leg.cmd.dq - dq) + leg.cmd.tau;
    tau = std::max(-kTauMax, std::min(kTauMax, tau));
    d->qfrc_applied[leg.dadr] = tau;
  }

  // 3) 机身"虚拟吊架"：x 方向按指令匀速前进，y 保持直线，高度/姿态保持
  const double* p = d->xpos + 3 * kBaseBody;
  const double* v = d->cvel + 6 * kBaseBody;
  const double kp_p = 3000.0, kd_p = 150.0, kp_r = 300.0, kd_r = 25.0;

  // 速度斜坡：0 -> kVx，用时 kRampTime
  const double T = kRampTime;
  const double vt = kVx * std::min(1.0, t / T);                     // 当前目标速度
  const double x_des = (t < T) ? kVx * t * t / (2.0 * T)
                               : kVx * (t - 0.5 * T);               // 目标位置（速度积分）
  d->xfrc_applied[6 * kBaseBody + 0] = kp_p * (x_des - p[0]) - kd_p * (v[3] - vt);
  d->xfrc_applied[6 * kBaseBody + 1] = kp_p * (0.0 - p[1]) - kd_p * v[4];  // 直线：y 保持 0
  d->xfrc_applied[6 * kBaseBody + 2] = kp_p * (kBaseHeight - p[2]) - kd_p * v[5];
  double axis[3], angle;
  quatAxisAngle(d->qpos + 3, axis, &angle);
  for (int k = 0; k < 3; ++k)
    d->xfrc_applied[6 * kBaseBody + 3 + k] = -kp_r * angle * axis[k] - kd_r * v[k];
}
