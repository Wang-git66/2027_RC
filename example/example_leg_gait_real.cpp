// example_leg_gait_real.cpp —— 一条腿完整流程上真机（GO-M8010-6 × 2）
//
// 状态机：
//   RAMP_TUCK(从起始位置收到收腿位) -> TUCK(保持) -> SWINGIN(落地+前上方伸推，一条连续曲线)
//   -> HOLD -> GAIT(正常步态) -> RESET(回到起始位置)
//
// 关键约定：**不管正常结束、保护停机还是 Ctrl+C，最后都平滑回到启动时的位置。**
//
// 角度来源：sim/leg_one_math.hpp（足端轨迹 + 五连杆逆解）
// 电机映射：q_rotor = sign × (θ − off) × 6.33
//
// 用法：
//   ./leg_gait_real --dry                 只看数值
//   ./leg_gait_real --read                只读当前角度（算 off）
//   ./leg_gait_real --calib 1|2|3         标定（±5° 慢摆）
//   ./leg_gait_real --duration 20 --amp 0.5 --slow 0.3 --v-base 0.20 \
//       --rotate-deg 90 --step-height 0.08 --kp 25 --kd 2 --smooth 0.06 \
//       --off1 -1.6245 --off2 -4.4299

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "../sim/leg_one_math.hpp"
#include "serialPort/SerialPort.h"
#include "unitreeMotor/unitreeMotor.h"

using namespace legone;

namespace {
volatile sig_atomic_t g_stop = 0;
void onSigint(int) { g_stop = 1; }

double smooth(double k) {
    if (k < 0) k = 0;
    if (k > 1) k = 1;
    return k * k * (3.0 - 2.0 * k);
}

// 三点 Catmull-Rom（标量）：u ∈ [0,2]，中间点不停顿
double hermite3(double p0, double p1, double p2, double u) {
    int seg = (u <= 1.0) ? 0 : 1;
    double lu = u - seg;
    if (lu < 0) lu = 0;
    if (lu > 1) lu = 1;
    const double pa = (seg == 0) ? p0 : p1;
    const double pb = (seg == 0) ? p1 : p2;
    const double m0 = (seg == 0) ? (p1 - p0) : (p2 - p0) / 2.0;
    const double m1 = (seg == 0) ? (p2 - p0) / 2.0 : (p2 - p1);
    const double h00 = 2 * lu * lu * lu - 3 * lu * lu + 1;
    const double h10 = lu * lu * lu - 2 * lu * lu + lu;
    const double h01 = -2 * lu * lu * lu + 3 * lu * lu;
    const double h11 = lu * lu * lu - lu * lu;
    return h00 * pa + h10 * m0 + h01 * pb + h11 * m1;
}

bool ikAt(double y, double z, double* t1, double* t2) {
    LegSample s;
    s.pos = {y, z};
    s.vel = {0.0, 0.0};
    try {
        s = solveLeg(s);
    } catch (...) {
        return false;
    }
    *t1 = s.theta1;
    *t2 = s.theta2;
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::string port = "/dev/ttyUSB3";
    int id1 = 0, id2 = 1;
    int sign1 = 1, sign2 = 1;
    double off1 = 0.0, off2 = 0.0;
    double kp_out = 30.0, kd_out = 2.0;
    double slow = 0.3, amp = 0.5, v_base = 0.20;
    double duration = 30.0;
    double tuck_z = -0.20, land_z = kStandZ;
    double tuck_hold = 2.0, land_time = 2.0, reach_time = 1.5, hold = 0.0;
    double pre_tuck_z = -0.210;   // 起步前"小幅收腿"的足端高度（比全收 -0.20 浅）
    double pre_tuck_time = 0.6;   // 小幅收腿用时
    double forward_time = 0.8;    // 前伸用时
    double reset_time = 2.0, tuck_time = 1.0, home_time = 3.0;
    double step_blend = 0.3;   // 收腿位 -> 抬到摆动位 的过渡时间
    double limit_deg = 85.0;
    double rotate_deg = 0.0;
    double smooth_tau = 0.06;
    double step_height = kStepHeight;
    double max_rate = 4.0;   // 指令最大变化率 rad/s（防突跳）
    int calib = 0;
    bool dry = false, read_only = false, save_home = false, use_home_file = true;
    bool lock_off = false;
    bool only_pretuck = false;
    bool assume_home = true;
    double pretuck_scale = 1.0;   // 收腿幅度倍数（相对 home->pretuck 的差值）
    bool off_from_cli = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (!std::strcmp(a, "--port")) { if (auto v = next()) port = v; }
        else if (!std::strcmp(a, "--id1")) { if (auto v = next()) id1 = std::atoi(v); }
        else if (!std::strcmp(a, "--id2")) { if (auto v = next()) id2 = std::atoi(v); }
        else if (!std::strcmp(a, "--sign1")) { if (auto v = next()) sign1 = std::atoi(v); }
        else if (!std::strcmp(a, "--sign2")) { if (auto v = next()) sign2 = std::atoi(v); }
        else if (!std::strcmp(a, "--off1")) { if (auto v = next()) { off1 = std::atof(v); off_from_cli = true; } }
        else if (!std::strcmp(a, "--off2")) { if (auto v = next()) { off2 = std::atof(v); off_from_cli = true; } }
        else if (!std::strcmp(a, "--kp")) { if (auto v = next()) kp_out = std::atof(v); }
        else if (!std::strcmp(a, "--kd")) { if (auto v = next()) kd_out = std::atof(v); }
        else if (!std::strcmp(a, "--slow")) { if (auto v = next()) slow = std::atof(v); }
        else if (!std::strcmp(a, "--amp")) { if (auto v = next()) amp = std::atof(v); }
        else if (!std::strcmp(a, "--v-base")) { if (auto v = next()) v_base = std::atof(v); }
        else if (!std::strcmp(a, "--duration")) { if (auto v = next()) duration = std::atof(v); }
        else if (!std::strcmp(a, "--tuck-z")) { if (auto v = next()) tuck_z = std::atof(v); }
        else if (!std::strcmp(a, "--land-z")) { if (auto v = next()) land_z = std::atof(v); }
        else if (!std::strcmp(a, "--tuck-hold")) { if (auto v = next()) tuck_hold = std::atof(v); }
        else if (!std::strcmp(a, "--land-time")) { if (auto v = next()) land_time = std::atof(v); }
        else if (!std::strcmp(a, "--reach-time")) { if (auto v = next()) reach_time = std::atof(v); }
        else if (!std::strcmp(a, "--hold")) { if (auto v = next()) hold = std::atof(v); }
        else if (!std::strcmp(a, "--limit")) { if (auto v = next()) limit_deg = std::atof(v); }
        else if (!std::strcmp(a, "--reset-time")) { if (auto v = next()) reset_time = std::atof(v); }
        else if (!std::strcmp(a, "--tuck-time")) { if (auto v = next()) tuck_time = std::atof(v); }
        else if (!std::strcmp(a, "--home-time")) { if (auto v = next()) home_time = std::atof(v); }
        else if (!std::strcmp(a, "--pre-tuck-z")) { if (auto v = next()) pre_tuck_z = std::atof(v); }
        else if (!std::strcmp(a, "--pre-tuck-time")) { if (auto v = next()) pre_tuck_time = std::atof(v); }
        else if (!std::strcmp(a, "--forward-time")) { if (auto v = next()) forward_time = std::atof(v); }
        else if (!std::strcmp(a, "--only-pretuck")) { only_pretuck = true; }
        else if (!std::strcmp(a, "--no-assume-home")) { assume_home = false; }
        else if (!std::strcmp(a, "--pretuck-scale")) { if (auto v = next()) pretuck_scale = std::atof(v); }
        else if (!std::strcmp(a, "--rotate-deg")) { if (auto v = next()) rotate_deg = std::atof(v); }
        else if (!std::strcmp(a, "--smooth")) { if (auto v = next()) smooth_tau = std::atof(v); }
        else if (!std::strcmp(a, "--step-height")) { if (auto v = next()) step_height = std::atof(v); }
        else if (!std::strcmp(a, "--max-rate")) { if (auto v = next()) max_rate = std::atof(v); }
        else if (!std::strcmp(a, "--calib")) { if (auto v = next()) calib = std::atoi(v); }
        else if (!std::strcmp(a, "--dry")) { dry = true; }
        else if (!std::strcmp(a, "--read")) { read_only = true; }
        else if (!std::strcmp(a, "--save-home")) { save_home = true; }
        else if (!std::strcmp(a, "--no-home")) { use_home_file = false; }
        else if (!std::strcmp(a, "--lock-off")) { lock_off = true; }
        else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            std::printf(
                "用法: leg_gait_real [选项]\n"
                "  --dry / --read / --calib 1|2|3\n"
                "  --port /dev/ttyUSB3 --id1 0 --id2 1\n"
                "  --sign1 1 --sign2 1 --off1 0 --off2 0\n"
                "  --kp 30 --kd 2 --slow 0.3 --amp 0.5 --v-base 0.20 --duration 30\n"
                "  --tuck-z -0.20 --tuck-time 1.5 --tuck-hold 3 --land-time 2 --reach-time 1.5 --hold 0\n"
                "  --rotate-deg 0 --step-height 0.03 --smooth 0.06 --reset-time 2 --limit 85\n");
            return 0;
        } else {
            std::printf("不认识的参数: %s（--help 看用法）\n", a);
            return 2;
        }
    }

    if (v_base > 0) setStepLen(stepLenForSpeed(v_base));
    setStepHeight(step_height);

    const double gear = queryGearRatio(MotorType::GO_M8010_6);
    const float kp_rotor = static_cast<float>(kp_out / (gear * gear));
    const float kd_rotor = static_cast<float>(kd_out / (gear * gear));

    double tuck1, tuck2, land1, land2;
    if (!ikAt(0.0, tuck_z, &tuck1, &tuck2)) { std::printf("收腿逆解失败\n"); return 2; }
    if (!ikAt(0.0, land_z, &land1, &land2)) { std::printf("落地逆解失败\n"); return 2; }
    double pre1, pre2;
    bool pretuck_from_file = false;
    {
        // 优先用「实测保存的收腿姿态」~/.leg_gait_pretuck.txt（θ1 θ2 单位：度）
        bool loaded = false;
        if (FILE* f = std::fopen("/home/wh/.leg_gait_pretuck.txt", "r")) {
            double a = 0, b = 0;
            if (std::fscanf(f, "%lf %lf", &a, &b) == 2) {
                pre1 = a * M_PI / 180.0;
                pre2 = b * M_PI / 180.0;
                loaded = true;
                std::printf("  收腿姿态来自文件：θ1=%+.1f° θ2=%+.1f°\n", a, b);
            }
            std::fclose(f);
        }
        pretuck_from_file = loaded;
        if (!loaded && !ikAt(0.0, pre_tuck_z, &pre1, &pre2)) {
            std::printf("小幅收腿逆解失败\n");
            return 2;
        }
    }
    const LegSample reach = sampleAt(0.90);
    const LegSample stand = sampleAt(0.30);

    // 给定相位 -> 两个关节角（含旋转、幅度、逆解），失败返回 false
    auto gaitTheta = [&](double phase, double& a1, double& a2) -> bool {
        LegSample tgt = targetAt(phase);
        const double rot = -rotate_deg * M_PI / 180.0;
        const double cr = std::cos(rot), sr = std::sin(rot);
        const double dy0 = tgt.pos.y;
        const double dz0 = tgt.pos.z - kStandZ;
        LegSample s2;
        s2.pos.y = cr * dy0 - sr * dz0;
        s2.pos.z = kStandZ + (sr * dy0 + cr * dz0);
        s2.vel = {0.0, 0.0};
        try { s2 = solveLeg(s2); } catch (...) { return false; }
        a1 = stand.theta1 + amp * (s2.theta1 - stand.theta1);
        a2 = stand.theta2 + amp * (s2.theta2 - stand.theta2);
        return true;
    };

    std::printf("一条腿：收腿 -> 落地 -> 前上方伸推 -> 步态 -> 回原位\n");
    std::printf("  串口 %s  ID %d/%d  sign %+d/%+d  off %+.4f/%+.4f  减速比 %.2f\n",
                port.c_str(), id1, id2, sign1, sign2, off1, off2, gear);
    std::printf("  收腿 θ=(%+.1f°,%+.1f°)  落地 θ=(%+.1f°,%+.1f°)  伸推 θ=(%+.1f°,%+.1f°)\n",
                tuck1 * 180 / M_PI, tuck2 * 180 / M_PI, land1 * 180 / M_PI, land2 * 180 / M_PI,
                reach.theta1 * 180 / M_PI, reach.theta2 * 180 / M_PI);
    std::printf("  旋转 %+.0f°  抬脚 %.3f m  幅度 %.0f%%  放慢 x%.2f  平滑 %.3f s\n\n",
                rotate_deg, step_height, amp * 100, slow, smooth_tau);

    if (dry) {
        auto show = [&](const char* name, double th1v, double th2v) {
            std::printf("%-6s θ1=%+7.1f° θ2=%+7.1f°  |  电机1 q=%+8.1f°  电机2 q=%+8.1f°\n", name,
                        th1v * 180 / M_PI, th2v * 180 / M_PI,
                        sign1 * (th1v - off1) * gear * 180 / M_PI,
                        sign2 * (th2v - off2) * gear * 180 / M_PI);
        };
        show("TUCK", tuck1, tuck2);
        show("LAND", land1, land2);
        show("REACH", reach.theta1, reach.theta2);
        show("GAIT", stand.theta1, stand.theta2);
        std::printf("\n（--dry 只打印，不连电机）\n");
        return 0;
    }

    SerialPort* serial = nullptr;
    try {
        serial = new SerialPort(port.c_str());
    } catch (const std::exception& e) {
        std::printf("打开串口失败: %s\n", e.what());
        return 1;
    }

    MotorCmd cmd[2];
    MotorData data[2];
    for (int k = 0; k < 2; ++k) {
        cmd[k].motorType = MotorType::GO_M8010_6;
        cmd[k].mode = queryMotorMode(MotorType::GO_M8010_6, MotorMode::FOC);
        cmd[k].id = (k == 0) ? id1 : id2;
        cmd[k].kp = kp_rotor;
        cmd[k].kd = kd_rotor;
        cmd[k].tau = 0.0f;
        cmd[k].q = 0.0f;
        cmd[k].dq = 0.0f;
        data[k].motorType = MotorType::GO_M8010_6;
    }

    // 固定的零偏：优先用 --off，其次用 ~/.leg_gait_off.txt（和 home 配套，定死后不再变）
    const char* off_path = "/home/wh/.leg_gait_off.txt";
    if (!off_from_cli) {
        if (FILE* f = std::fopen(off_path, "r")) {
            double a = 0, b = 0;
            if (std::fscanf(f, "%lf %lf", &a, &b) == 2) {
                off1 = a; off2 = b;
                std::printf("  固定零偏（%s）: off1=%+.4f off2=%+.4f\n", off_path, off1, off2);
            }
            std::fclose(f);
        }
    }

    // 读启动位置：始终先读实际角度；再把「定死的 home」作为起止点
    const char* home_path = "/home/wh/.leg_gait_home.txt";
    double th_actual1 = stand.theta1, th_actual2 = stand.theta2;
    for (int k = 0; k < 2; ++k) {
        MotorCmd probe = cmd[k];
        probe.kp = 0; probe.kd = 0;
        if (serial->sendRecv(&probe, &data[k])) {
            const double th = data[k].q / (gear * ((k == 0) ? sign1 : sign2)) +
                              ((k == 0) ? off1 : off2);
            if (k == 0) th_actual1 = th; else th_actual2 = th;
        }
        usleep(3000);
    }
    std::printf("  实际位置: θ1=%+.1f°  θ2=%+.1f°\n",
                th_actual1 * 180 / M_PI, th_actual2 * 180 / M_PI);

    // 若启用 assume_home：把「启动时的实际姿态」当作定死的 home，反推零点
    // （适用于每次启动前都把腿摆在 home 的用法；断电后编码器零点变化也不影响）
    if (assume_home) {
        const double s1 = (sign1 > 0) ? 1.0 : -1.0;
        const double s2 = (sign2 > 0) ? 1.0 : -1.0;
        if (use_home_file) {
            if (FILE* f = std::fopen(home_path, "r")) {
                double a = 0, b = 0;
                if (std::fscanf(f, "%lf %lf", &a, &b) == 2) {
                    const double h1 = a * M_PI / 180.0;
                    const double h2 = b * M_PI / 180.0;
                    const double n1 = h1 - data[0].q / (s1 * gear);
                    const double n2 = h2 - data[1].q / (s2 * gear);
                    if (std::fabs(n1 - off1) > 0.02 || std::fabs(n2 - off2) > 0.02) {
                        std::printf("  [assume-home] 当前姿态视为 home，零点自动修正："
                                    "off1 %+.4f -> %+.4f, off2 %+.4f -> %+.4f\n",
                                    off1, n1, off2, n2);
                    }
                    off1 = n1;
                    off2 = n2;
                }
                std::fclose(f);
            }
        }
    }

    // home：优先用文件（定死的位置）
    double th_start1 = th_actual1, th_start2 = th_actual2;
    bool home_from_file = false;
    if (use_home_file) {
        if (FILE* f = std::fopen(home_path, "r")) {
            double a = 0, b = 0;
            if (std::fscanf(f, "%lf %lf", &a, &b) == 2) {
                th_start1 = a * M_PI / 180.0;
                th_start2 = b * M_PI / 180.0;
                home_from_file = true;
                std::printf("  定死 home: θ1=%+.1f°  θ2=%+.1f°（%s）\n",
                            a, b, home_path);
            }
            std::fclose(f);
        }
    }
    if (lock_off) {
        // 当前姿态就是 home：反过来算 off，使 θ(当前) == home
        const double s1 = (sign1 > 0) ? 1.0 : -1.0;
        const double s2 = (sign2 > 0) ? 1.0 : -1.0;
        off1 = th_start1 - data[0].q / (s1 * gear);
        off2 = th_start2 - data[1].q / (s2 * gear);
        if (FILE* f = std::fopen(off_path, "w")) {
            std::fprintf(f, "%.6f %.6f\n", off1, off2);
            std::fclose(f);
            std::printf("  已锁定零偏 -> %s : off1=%+.4f off2=%+.4f\n", off_path, off1, off2);
        }
    }
    if (save_home) {
        if (FILE* f = std::fopen(home_path, "w")) {
            std::fprintf(f, "%.4f %.4f\n", th_actual1 * 180 / M_PI, th_actual2 * 180 / M_PI);
            std::fclose(f);
            std::printf("  已把当前位置保存为 home -> %s\n", home_path);
        }
        th_start1 = th_actual1;
        th_start2 = th_actual2;
    }
    if (pretuck_from_file && pretuck_scale != 1.0) {
        pre1 = th_start1 + pretuck_scale * (pre1 - th_start1);
        pre2 = th_start2 + pretuck_scale * (pre2 - th_start2);
        std::printf("  收腿幅度 x%.2f -> θ1=%+.1f° θ2=%+.1f°\n",
                    pretuck_scale, pre1 * 180 / M_PI, pre2 * 180 / M_PI);
    }
    std::printf("\n");

    // ---------- 只读 ----------
    if (read_only) {
        std::printf("只读模式（电机不发力）：\n");
        for (int k = 0; k < 2; ++k) {
            MotorCmd probe = cmd[k];
            probe.kp = 0; probe.kd = 0;
            if (serial->sendRecv(&probe, &data[k])) {
                std::printf("  ID %d: 转子 %+9.2f°  输出轴 %+8.2f°  %d℃  merror=0x%02X\n",
                            cmd[k].id, data[k].q * 180.0 / M_PI,
                            data[k].q / gear * 180.0 / M_PI, data[k].temp, data[k].merror);
            } else {
                std::printf("  ID %d: 无响应\n", cmd[k].id);
            }
            usleep(3000);
        }
        std::printf("\n若此刻腿在「落地姿态」，零偏这样算：\n");
        std::printf("  --off1 %.4f   --off2 %.4f\n",
                    stand.theta1 - (data[0].q / (sign1 * gear)),
                    stand.theta2 - (data[1].q / (sign2 * gear)));
        delete serial;
        return 0;
    }

    // ---------- 标定 ----------
    if (calib) {
        double q0[2] = {0.0, 0.0};
        for (int k = 0; k < 2; ++k) {
            MotorCmd probe = cmd[k];
            probe.kp = 0; probe.kd = 0;
            if (serial->sendRecv(&probe, &data[k])) q0[k] = data[k].q;
            usleep(5000);
        }
        std::printf("标定：%s ±5° 慢摆 10 秒（q0: %.1f° / %.1f°）\n",
                    calib == 1 ? "电机1" : calib == 2 ? "电机2" : "两个电机",
                    q0[0] * 180 / M_PI, q0[1] * 180 / M_PI);
        std::signal(SIGINT, onSigint);
        const auto t0 = std::chrono::steady_clock::now();
        const double amp_rad = 5.0 * M_PI / 180.0 * gear;
        while (!g_stop) {
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (t > 10.0) break;
            const double s = std::sin(2 * M_PI * 0.25 * t);
            for (int k = 0; k < 2; ++k) {
                const bool move = (calib == 3) || (calib == k + 1);
                cmd[k].q = static_cast<float>(q0[k] + (move ? amp_rad * s : 0.0));
                serial->sendRecv(&cmd[k], &data[k]);
                usleep(2000);
            }
        }
        for (int k = 0; k < 2; ++k) { cmd[k].kp = 0; cmd[k].kd = 0; serial->sendRecv(&cmd[k], &data[k]); }
        delete serial;
        std::printf("标定结束\n");
        return 0;
    }

    // ---------- 状态机 ----------
    std::signal(SIGINT, onSigint);
    const auto t0 = std::chrono::steady_clock::now();
    auto last_print = t0;
    const char* state = "GOTO_HOME";
    double state_t0 = 0.0;
    int abort_reason = 0;
    double th1 = th_actual1, th2 = th_actual2;      // 首个指令 = 实际位置
    double th1_f = th_actual1, th2_f = th_actual2;
    bool resetting = false;
    int ik_fail = 0;
    double gait_phase0 = 0.30;
    double fwd1 = th_start1, fwd2 = th_start2;
    double reset_th1 = th_actual1, reset_th2 = th_actual2;

    std::printf("状态机：GOTO_HOME -> PRE_TUCK(小收) -> FORWARD(前伸) -> GAIT -> RESET\n");

    while (!g_stop) {
        const auto now = std::chrono::steady_clock::now();
        const double t = std::chrono::duration<double>(now - t0).count();
        if (t >= duration) break;
        const double el = t - state_t0;

        if (!resetting && t >= duration - reset_time) {
            resetting = true;
            reset_th1 = th1;
            reset_th2 = th2;
            state = "RESET";
            state_t0 = t;
            std::printf("[状态] RESET（回到起始位置）\n");
        }

        if (!std::strcmp(state, "GOTO_HOME")) {
            const double T = (home_time > 1e-3) ? home_time : 1e-3;
            const double u = smooth(el / T);
            th1 = (1 - u) * th_actual1 + u * th_start1;
            th2 = (1 - u) * th_actual2 + u * th_start2;
            if (el >= T) { state = "PRE_TUCK"; state_t0 = t; std::printf("[状态] PRE_TUCK（先小收腿）\n"); }

        } else if (!std::strcmp(state, "PRE_TUCK")) {
            // 第一段：先小收腿（足端从站高抬到 pre_tuck_z）
            const double k = smooth(el / (pre_tuck_time > 1e-3 ? pre_tuck_time : 1e-3));
            th1 = (1 - k) * th_start1 + k * pre1;
            th2 = (1 - k) * th_start2 + k * pre2;
            if (el >= pre_tuck_time) {
                if (only_pretuck) { state = "HOLD_PRE"; state_t0 = t; std::printf("[状态] HOLD_PRE（停在收腿位，观察方向）\n"); }
                else { state = "FORWARD"; state_t0 = t; std::printf("[状态] FORWARD（再前伸）\n"); }
            }

        } else if (!std::strcmp(state, "HOLD_PRE")) {
            th1 = pre1; th2 = pre2;

        } else if (!std::strcmp(state, "FORWARD")) {
            // 第二段：从前收位伸到摆动相位 0.90，再进入步态
            const double k = smooth(el / (forward_time > 1e-3 ? forward_time : 1e-3));
            double g1, g2;
            if (!gaitTheta(0.90, g1, g2)) { g1 = reach.theta1; g2 = reach.theta2; }
            th1 = (1 - k) * pre1 + k * g1;
            th2 = (1 - k) * pre2 + k * g2;
            if (el >= forward_time) { state = "GAIT"; gait_phase0 = 0.90; state_t0 = t;
                std::printf("[状态] GAIT（前伸后进入步态）\n"); }

        } else if (!std::strcmp(state, "RESET")) {
            const double k = smooth(el / reset_time);
            th1 = (1 - k) * reset_th1 + k * th_start1;
            th2 = (1 - k) * reset_th2 + k * th_start2;

        } else {  // GAIT
            const double phase = std::fmod(gait_phase0 + el * slow / kPeriod, 1.0);
            double g1, g2;
            if (gaitTheta(phase, g1, g2)) {
                th1 = g1;
                th2 = g2;
                ik_fail = 0;
            } else {
                ++ik_fail;
                th1 = th1_f;
                th2 = th2_f;
                if (ik_fail > 200) {
                    std::printf("\n⚠ 足端目标连续不可达，停止\n");
                    abort_reason = 3;
                    break;
                }
            }
        }

        // 指令一阶低通：状态切换处不出速度突变
        {
            const double dt = 0.001;
            const double aa = dt / (smooth_tau + dt);
            th1_f += aa * (th1 - th1_f);
            th2_f += aa * (th2 - th2_f);
        }
        // ---- 指令速率限制：每 1 ms 最多变化 max_rate*0.001 rad ----
        {
            static double last1 = th_start1, last2 = th_start2;
            static bool first = true;
            if (first) { last1 = th1_f; last2 = th2_f; first = false; }
            const double dmax = max_rate * 0.001;
            double d1 = th1_f - last1;
            double d2 = th2_f - last2;
            if (d1 > dmax) d1 = dmax;
            if (d1 < -dmax) d1 = -dmax;
            if (d2 > dmax) d2 = dmax;
            if (d2 < -dmax) d2 = -dmax;
            last1 += d1;
            last2 += d2;
            th1_f = last1;
            th2_f = last2;
        }
        const double cmd1 = th1_f, cmd2 = th2_f;

        const double lim = limit_deg * M_PI / 180.0;
        if (std::fabs(cmd1 - th_start1) > lim || std::fabs(cmd2 - th_start2) > lim) {
            std::printf("\n⚠ 关节偏离超限 θ1=%.1f° θ2=%.1f°，停止\n",
                        cmd1 * 180 / M_PI, cmd2 * 180 / M_PI);
            abort_reason = 2;
            break;
        }

        cmd[0].q = static_cast<float>(sign1 * (cmd1 - off1) * gear);
        cmd[1].q = static_cast<float>(sign2 * (cmd2 - off2) * gear);
        cmd[0].dq = 0.0f;
        cmd[1].dq = 0.0f;

        serial->sendRecv(&cmd[0], &data[0]);
        serial->sendRecv(&cmd[1], &data[1]);

        for (int k = 0; k < 2; ++k) {
            if (data[k].merror != 0) {
                std::printf("\n⚠ ID %d merror=0x%02X，停止\n", cmd[k].id, data[k].merror);
                abort_reason = 1;
            }
            if (data[k].temp > 70) {
                std::printf("\n⚠ ID %d 温度 %d℃ 过高，停止\n", cmd[k].id, data[k].temp);
                abort_reason = 1;
            }
        }
        if (abort_reason) break;

        if (std::chrono::duration<double>(now - last_print).count() >= 0.25) {
            last_print = now;
            std::printf("t=%5.1fs [%-8s] θ1=%+6.1f° θ2=%+6.1f° | ID%d %+6.1f° %2d℃  ID%d %+6.1f° %2d℃\n",
                        t, state, cmd1 * 180 / M_PI, cmd2 * 180 / M_PI,
                        id1, data[0].q / gear * 180 / M_PI, data[0].temp,
                        id2, data[1].q / gear * 180 / M_PI, data[1].temp);
            std::fflush(stdout);
        }
        usleep(1000);
    }

    // ---------- 收尾：无论如何都回起始位置 ----------
    {
        const double th1_now = th1_f, th2_now = th2_f;
        const double T = (reset_time > 0.2) ? reset_time : 0.2;
        const int steps = static_cast<int>(T * 1000);
        std::printf("[退出] 平滑回到起始位置（%.1f s）\n", T);
        for (int i = 0; i <= steps; ++i) {
            const double k = smooth(static_cast<double>(i) / steps);
            const double a1 = (1 - k) * th1_now + k * th_start1;
            const double a2 = (1 - k) * th2_now + k * th_start2;
            cmd[0].q = static_cast<float>(sign1 * (a1 - off1) * gear);
            cmd[1].q = static_cast<float>(sign2 * (a2 - off2) * gear);
            cmd[0].dq = 0.0f;
            cmd[1].dq = 0.0f;
            serial->sendRecv(&cmd[0], &data[0]);
            serial->sendRecv(&cmd[1], &data[1]);
            usleep(1000);
        }
        for (int n = 0; n < 300; ++n) {
            serial->sendRecv(&cmd[0], &data[0]);
            serial->sendRecv(&cmd[1], &data[1]);
            usleep(1000);
        }
        // 松开前读一次实际角度，和起始位置对比
        double end_th1 = th_start1, end_th2 = th_start2;
        for (int k = 0; k < 2; ++k) {
            MotorCmd probe = cmd[k];
            probe.kp = 0; probe.kd = 0;
            if (serial->sendRecv(&probe, &data[k])) {
                if (k == 0) end_th1 = data[k].q / (gear * sign1) + off1;
                else end_th2 = data[k].q / (gear * sign2) + off2;
            }
            usleep(3000);
        }
        std::printf("[回位检查] 起始 θ1=%+.1f° θ2=%+.1f° | 结束 θ1=%+.1f° θ2=%+.1f° | 偏差 %.2f° / %.2f°\n",
                    th_start1 * 180 / M_PI, th_start2 * 180 / M_PI,
                    end_th1 * 180 / M_PI, end_th2 * 180 / M_PI,
                    (end_th1 - th_start1) * 180 / M_PI, (end_th2 - th_start2) * 180 / M_PI);
        for (int k = 0; k < 2; ++k) { cmd[k].kp = 0; cmd[k].kd = 0; serial->sendRecv(&cmd[k], &data[k]); }
    }

    delete serial;
    std::printf("\n结束%s\n", abort_reason ? "（有保护触发，已回原位）" : "（已回原位）");
    return abort_reason ? 1 : 0;
}
