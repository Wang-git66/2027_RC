// leg_one_mjview.cpp —— 在 MuJoCo 窗口里看这条腿的步态
//
// 模型 leg_one_leg.xml 是「髋固定 + 五连杆单腿 + 足端轨迹点」，
// 这个程序只做一件事：每个周期按相位算出 theta1/theta2，再推出两个膝关节角，
// 写进 qpos，mj_forward，渲染。也就是 ROBOCON 的 kinematic 预览模式。
//
// 用法：
//   ./leg_one_mjview                 # 打开窗口（空格暂停，R 重置，Esc 退出）
//   ./leg_one_mjview --speed 0.5     # 慢放
//   ./leg_one_mjview --shot a.ppm --phase 0.8   # 不开窗，渲染一帧存 PPM
//
// 编译见 build_leg_one.sh。

#include <mujoco/mujoco.h>

#include <GLFW/glfw3.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "leg_one_math.hpp"

using namespace legone;

namespace {

const char* kDefaultModel = LEG_MODEL_PATH;

struct LegJoints {
    int id[4] = {-1, -1, -1, -1};  // hip1, knee1, hip2, knee2
    int adr[4] = {0, 0, 0, 0};
};

bool findJoints(const mjModel* m, LegJoints* j, std::string* err) {
    const char* names[4] = {"hip1", "knee1", "hip2", "knee2"};
    for (int i = 0; i < 4; ++i) {
        j->id[i] = mj_name2id(m, mjOBJ_JOINT, names[i]);
        if (j->id[i] < 0) {
            *err = std::string("模型里没有关节 ") + names[i];
            return false;
        }
        j->adr[i] = m->jnt_qposadr[j->id[i]];
    }
    return true;
}

// 按相位把四个关节角写进 qpos
void poseAt(const LegJoints& j, mjData* d, double phase) {
    const LegSample s = sampleAt(phase);
    d->qpos[j.adr[0]] = s.theta1;
    d->qpos[j.adr[1]] = kneeAngle(s.theta1, s.pos);
    d->qpos[j.adr[2]] = s.theta2;
    d->qpos[j.adr[3]] = kneeAngle(s.theta2, s.pos);
}

void savePPM(const char* path, int w, int h, const std::vector<unsigned char>& rgb) {
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "打不开 %s\n", path);
        return;
    }
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; --y) std::fwrite(&rgb[static_cast<size_t>(y) * w * 3], 1,
                                                 static_cast<size_t>(w) * 3, f);
    std::fclose(f);
    std::printf("已写出 %s（%dx%d）\n", path, w, h);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = kDefaultModel;
    std::string shot;
    double speed = 1.0;
    double shot_phase = 0.3;
    bool hidden = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(a, "--speed") && i + 1 < argc) speed = std::atof(argv[++i]);
        else if (!std::strcmp(a, "--shot") && i + 1 < argc) { shot = argv[++i]; hidden = true; }
        else if (!std::strcmp(a, "--phase") && i + 1 < argc) shot_phase = std::atof(argv[++i]);
        else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            std::printf("用法: leg_one_mjview [--model x.xml] [--speed 1.0] [--shot out.ppm --phase 0.3]\n");
            return 0;
        }
    }

    // ---- 模型 ----
    char error[1000] = "";
    mjModel* m = mj_loadXML(model_path.c_str(), nullptr, error, sizeof(error));
    if (!m) {
        std::fprintf(stderr, "加载模型失败: %s\n  %s\n", model_path.c_str(), error);
        return 1;
    }
    mjData* d = mj_makeData(m);

    LegJoints joints;
    std::string jerr;
    if (!findJoints(m, &joints, &jerr)) {
        std::fprintf(stderr, "%s\n", jerr.c_str());
        return 1;
    }

    // ---- 窗口 ----
    glfwSetErrorCallback([](int code, const char* msg) {
        std::fprintf(stderr, "GLFW 错误 %d: %s\n", code, msg);
    });
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit 失败（没有图形环境？用 --shot 或看 leg_one 命令行版）\n");
        return 1;
    }
    if (hidden) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    GLFWwindow* win = glfwCreateWindow(1280, 800, "一条腿的步态 - MuJoCo", nullptr, nullptr);
    if (!win) {
        std::fprintf(stderr, "创建窗口失败\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);

    mjvScene scn;
    mjv_defaultScene(&scn);
    mjv_makeScene(m, &scn, 4000);
    mjvCamera cam;
    mjv_defaultCamera(&cam);
    mjvOption opt;
    mjv_defaultOption(&opt);
    mjrContext con;
    mjr_defaultContext(&con);
    mjr_makeContext(m, &con, mjFONTSCALE_150);

    cam.type = mjCAMERA_FREE;
    cam.lookat[0] = 0.0;
    cam.lookat[1] = 0.0;
    cam.lookat[2] = -0.14;
    cam.distance = 0.75;
    cam.azimuth = 0.0;     // 从 +x 侧看，正对 y-z 平面
    cam.elevation = -8.0;

    int width = 0, height = 0;
    glfwGetFramebufferSize(win, &width, &height);

    auto renderFrame = [&](double phase) {
        poseAt(joints, d, phase);
        mj_forward(m, d);

        glfwGetFramebufferSize(win, &width, &height);
        mjrRect viewport{0, 0, width, height};
        mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
        mjr_render(viewport, &scn, &con);

        const LegSample s = sampleAt(phase);
        char line1[256], line2[256];
        std::snprintf(line1, sizeof(line1), "phase %.2f   %s", phase,
                      s.support ? "SUPPORT (foot on ground)" : "SWING (foot in the air)");
        std::snprintf(line2, sizeof(line2), "theta1 %6.1f deg   theta2 %6.1f deg   foot y %+.3f m  z %+.3f m",
                      s.theta1 * 180.0 / kPi, s.theta2 * 180.0 / kPi, s.pos.y, s.pos.z);
        mjr_overlay(mjFONT_NORMAL, mjGRID_BOTTOMLEFT, viewport, line1, line2, &con);
    };

    if (hidden) {
        renderFrame(shot_phase);
        std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
        savePPM(shot.c_str(), width, height, rgb);
    } else {
        const double t0 = glfwGetTime();
        double paused_at = -1.0;
        bool paused = false;
        while (!glfwWindowShouldClose(win)) {
            if (glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS) break;
            if (glfwGetKey(win, GLFW_KEY_SPACE) == GLFW_PRESS) {
                if (!paused) {
                    paused = true;
                    paused_at = glfwGetTime();
                }
            } else if (glfwGetKey(win, GLFW_KEY_R) == GLFW_PRESS) {
                paused = false;
            } else if (paused && paused_at > 0 && glfwGetTime() - paused_at > 0.25) {
                paused = false;
            }

            const double t = (glfwGetTime() - t0) * speed;
            renderFrame(wrapPhase(t / kPeriod));
            glfwSwapBuffers(win);
            glfwPollEvents();
        }
    }

    mjr_freeContext(&con);
    mjv_freeScene(&scn);
    glfwDestroyWindow(win);
    glfwTerminate();
    mj_deleteData(d);
    mj_deleteModel(m);
    return 0;
}
