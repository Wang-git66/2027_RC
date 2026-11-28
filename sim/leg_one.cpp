// leg_one.cpp —— 从「一条腿」开始写步态（命令行版：打印/检查/导出）
//
// 数学部分在 leg_one_math.hpp，3D 可视化在 leg_one_mjview.cpp（MuJoCo 窗口）。
//
// 用法：
//   ./leg_one                                    # 一个周期，每 50 ms 一行
//   ./leg_one --check                            # 自检：闭链、分支、相位连续、解析速度、限幅
//   ./leg_one --ascii                            # 终端里画足端轨迹
//   ./leg_one --csv out.csv --hz 200 --cycles 2  # 导出数据（给 render_leg_frames.py 画 GIF）

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "leg_one_math.hpp"

using namespace legone;

namespace {

void printHelp() {
    std::printf(
        "用法: leg_one [选项]\n"
        "  --cycles N     打印/导出的周期数（默认 1）\n"
        "  --hz N         采样频率（默认 200，仅 --csv 用）\n"
        "  --csv PATH     导出 CSV：t,phase,support,y,z,dy,dz,theta1,theta2,dtheta1,dtheta2\n"
        "  --check        跑自检\n"
        "  --ascii        在终端画足端轨迹\n"
        "  --v-base V     机身速度 m/s -> 动态步长 S = V·T_stance（启发式落点）\n"
        "  --step S       直接指定步长 m（默认 0.14）\n"
        "  --help         显示本帮助\n");
}

int runChecks() {
    int failures = 0;
    auto check = [&](bool ok, const char* name, double err, double tol) {
        std::printf("%s  %-44s 误差=%.3e  容差=%.0e\n", ok ? "[ OK ]" : "[FAIL]", name, err, tol);
        if (!ok) ++failures;
    };

    // 1) 几何：两个膝到足端的距离都必须等于 L2，且 theta1 在 theta2 上方
    double max_closure = 0.0, min_branch = 1e9;
    for (int i = 0; i < 400; ++i) {
        const LegSample s = sampleAt(i / 400.0);
        const Vec2 e1 = kneeOf(s.theta1), e2 = kneeOf(s.theta2);
        const double d1 = std::hypot(s.pos.y - e1.y, s.pos.z - e1.z);
        const double d2 = std::hypot(s.pos.y - e2.y, s.pos.z - e2.z);
        max_closure = std::fmax(max_closure, std::fmax(std::fabs(d1 - kL2), std::fabs(d2 - kL2)));
        min_branch = std::fmin(min_branch, s.theta1 - s.theta2);
    }
    check(max_closure < 1e-9, "闭链：两条小腿长度都等于 L2", max_closure, 1e-9);
    check(min_branch > 0.0, "分支：theta1 始终大于 theta2", min_branch, 0.0);

    // 2) 相位连续：支撑↔摆动 两个接缝
    const double h = 1e-9;
    const LegSample sup_end = sampleAt(wrapPhase(kSupportRatio - h));
    const LegSample swi_beg = sampleAt(kSupportRatio + h);
    const LegSample swi_end = sampleAt(wrapPhase(1.0 - h));
    const LegSample sup_beg = sampleAt(0.0);
    const double seam1 = std::hypot(sup_end.pos.y - swi_beg.pos.y, sup_end.pos.z - swi_beg.pos.z);
    const double seam2 = std::hypot(swi_end.pos.y - sup_beg.pos.y, swi_end.pos.z - sup_beg.pos.z);
    check(seam1 < 1e-6 && seam2 < 1e-6, "相位：支撑↔摆动 接缝处位置连续",
          std::fmax(seam1, seam2), 1e-6);

    // 3) 角速度：解析 dtheta vs 数值差分
    double max_rate_err = 0.0;
    for (int i = 0; i < 400; ++i) {
        const double p = (i + 0.37) / 400.0;
        const LegSample s = sampleAt(p);
        const LegSample sp = sampleAt(wrapPhase(p + 1e-6));
        const LegSample sm = sampleAt(wrapPhase(p - 1e-6));
        const double fd1 = (sp.theta1 - sm.theta1) / 2e-6;
        const double fd2 = (sp.theta2 - sm.theta2) / 2e-6;
        max_rate_err = std::fmax(max_rate_err,
                                 std::fmax(std::fabs(fd1 - s.dtheta1), std::fabs(fd2 - s.dtheta2)));
    }
    check(max_rate_err < 1e-3, "速度：解析角速度 vs 数值差分", max_rate_err, 1e-3);

    // 4) 限幅
    double max_rate = 0.0;
    for (int i = 0; i < 2000; ++i) {
        const LegSample s = sampleAt(i / 2000.0);
        max_rate = std::fmax(max_rate, std::fmax(std::fabs(s.dtheta1), std::fabs(s.dtheta2)));
    }
    check(max_rate <= kMaxJointRate + 1e-9, "限幅：关节角速度不超过 28 rad/s", max_rate, kMaxJointRate);

    std::printf("\n%s（%d 项失败）\n", failures == 0 ? "全部通过" : "有失败", failures);
    return failures == 0 ? 0 : 1;
}

int runAscii() {
    const int W = 61, H = 19;
    const double yMin = -0.10, yMax = 0.10;
    const double zMin = -0.30, zMax = -0.24;
    std::vector<std::string> grid(H, std::string(W, ' '));

    auto put = [&](double y, double z, char ch) {
        const int ix = static_cast<int>((y - yMin) / (yMax - yMin) * (W - 1) + 0.5);
        const int iz = static_cast<int>((z - zMin) / (zMax - zMin) * (H - 1) + 0.5);
        if (ix >= 0 && ix < W && iz >= 0 && iz < H) grid[H - 1 - iz][ix] = ch;
    };

    for (int i = 0; i <= 2000; ++i) {
        const LegSample s = sampleAt(i / 2000.0);
        put(s.pos.y, s.pos.z, s.support ? '.' : 'o');
    }
    for (int k = 0; k < 8; ++k) put(sampleAt(k / 8.0).pos.y, sampleAt(k / 8.0).pos.z, '#');

    std::printf("足端轨迹（y 向右=前进，z 向上；'.'支撑  'o'摆动  '#'每 1/8 周期位置）\n\n");
    std::printf("z=%.2f\n", zMax);
    for (const auto& row : grid) std::printf("|%s|\n", row.c_str());
    std::printf("z=%.2f   y: %.2f .. %.2f\n", zMin, yMin, yMax);
    return 0;
}

void printTable() {
    std::printf("一条腿的步态（周期 %.2f s，支撑相 %d%%）\n\n", kPeriod, int(kSupportRatio * 100));
    std::printf("%6s %6s %7s %8s %8s %8s %9s %9s %9s\n", "t[s]", "相", "y[m]", "z[m]", "dth1",
                "dth2", "th1[deg]", "th2[deg]", "dth1[deg/s]");
    const int n = static_cast<int>(kPeriod / 0.05 + 0.5);
    for (int i = 0; i <= n; ++i) {
        const double t = i * 0.05;
        const LegSample s = sampleAt(wrapPhase(t / kPeriod));
        std::printf("%6.2f %6s %7.3f %8.3f %8.2f %8.2f %9.1f %9.1f %9.1f\n", t,
                    s.support ? "支撑" : "摆动", s.pos.y, s.pos.z, s.dtheta1, s.dtheta2,
                    s.theta1 * 180.0 / kPi, s.theta2 * 180.0 / kPi, s.dtheta1 * 180.0 / kPi);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int cycles = 1;
    double hz = 200.0;
    std::string csv;
    bool check = false, ascii = false, table = true;
    double v_base = 0.0, step = -1.0;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--cycles") && i + 1 < argc) {
            cycles = std::atoi(argv[++i]);
        } else if (!std::strcmp(a, "--hz") && i + 1 < argc) {
            hz = std::atof(argv[++i]);
        } else if (!std::strcmp(a, "--csv") && i + 1 < argc) {
            csv = argv[++i];
            table = false;
        } else if (!std::strcmp(a, "--check")) {
            check = true;
            table = false;
        } else if (!std::strcmp(a, "--v-base") && i + 1 < argc) {
            v_base = std::atof(argv[++i]);
        } else if (!std::strcmp(a, "--step-height") && i + 1 < argc) {
            setStepHeight(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--step") && i + 1 < argc) {
            step = std::atof(argv[++i]);
        } else if (!std::strcmp(a, "--ascii")) {
            ascii = true;
            table = false;
        } else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            printHelp();
            return 0;
        } else {
            std::printf("不认识的参数: %s\n", a);
            printHelp();
            return 2;
        }
    }

    if (step > 0) {
        setStepLen(step);
    } else if (v_base > 0) {
        setStepLen(stepLenForSpeed(v_base));
    }
    if (step > 0 || v_base > 0) {
        std::printf("动态落点：v_base=%.3f m/s -> 步长 S=%.3f m（落点 +%.3f m），名义速度 %.3f m/s\n\n",
                    v_base > 0 ? v_base : stepLen() / (kPeriod * kSupportRatio), stepLen(),
                    stepLen() / 2.0, nominalSpeed());
    }

    int rc = 0;
    if (check) rc = runChecks();
    if (ascii) rc = runAscii();
    if (table) printTable();

    if (!csv.empty()) {
        FILE* f = std::fopen(csv.c_str(), "w");
        if (!f) {
            std::printf("打不开 %s\n", csv.c_str());
            return 1;
        }
        std::fprintf(f, "t,phase,support,y,z,dy,dz,theta1,theta2,dtheta1,dtheta2\n");
        const long total = static_cast<long>(hz * kPeriod * cycles);
        for (long i = 0; i < total; ++i) {
            const double t = i / hz;
            const double phase = wrapPhase(t / kPeriod);
            const LegSample s = sampleAt(phase);
            std::fprintf(f, "%.6f,%.6f,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n", t, phase,
                         s.support ? 1 : 0, s.pos.y, s.pos.z, s.vel.y, s.vel.z, s.theta1, s.theta2,
                         s.dtheta1, s.dtheta2);
        }
        std::fclose(f);
        std::printf("已写入 %s（%ld 行，%.0f Hz，%d 个周期）\n", csv.c_str(), total, hz, cycles);
    }
    return rc;
}
