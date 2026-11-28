// gait_sim.cpp —— 在 Unitree 执行器 SDK 里写步态，用 MuJoCo 显示
//
// 思路：
//   1. 步态逻辑写在 SDK 的数据结构上：每条腿两个 MotorCmd（thigh / calf），
//      填 kp / kd / q / dq / tau —— 和真机代码完全一样的写法；
//   2. 用一个"仿真后端"代替 SerialPort：把 MotorCmd 算成的力矩作用到 MuJoCo 模型上，
//      再把模型状态回填进 MotorData（q / dq / tau）；
//   3. 用 MuJoCo + GLFW 打开 3D 窗口实时显示。
//
//   → 想把同一套步态跑到真机上，只需把仿真后端换成 SerialPort::sendRecv()。
//
// 编译运行（见 sim/build.sh）：
//   ./build.sh
//   ./gait_sim                    # 打开窗口
//   ./gait_sim --shot --t 2.0     # 不开窗，存一帧
//
#include <mujoco/mujoco.h>

#include "unitreeMotor/unitreeMotor.h"  // MotorCmd / MotorData / MotorType / queryMotorMode

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// GLFW 最小声明（复用 pip 包里的 libglfw.so）
// ---------------------------------------------------------------------------
typedef struct GLFWwindow GLFWwindow;
extern "C" {
int glfwInit(void);
void glfwTerminate(void);
void glfwWindowHint(int hint, int value);
GLFWwindow* glfwCreateWindow(int width, int height, const char* title, void* monitor, void* share);
void glfwDestroyWindow(GLFWwindow* window);
void glfwMakeContextCurrent(GLFWwindow* window);
void glfwSwapBuffers(GLFWwindow* window);
void glfwSwapInterval(int interval);
void glfwPollEvents(void);
int glfwWindowShouldClose(GLFWwindow* window);
void glfwGetFramebufferSize(GLFWwindow* window, int* width, int* height);
int glfwGetKey(GLFWwindow* window, int key);
void glfwGetCursorPos(GLFWwindow* window, double* x, double* y);
void glfwSetCursorPosCallback(GLFWwindow* window, void (*cb)(GLFWwindow*, double, double));
void glfwSetMouseButtonCallback(GLFWwindow* window, void (*cb)(GLFWwindow*, int, int, int));
void glfwSetScrollCallback(GLFWwindow* window, void (*cb)(GLFWwindow*, double, double));
void glfwSetKeyCallback(GLFWwindow* window, void (*cb)(GLFWwindow*, int, int, int, int));
double glfwGetTime(void);
typedef void (*GLFWerrorfun)(int, const char*);
GLFWerrorfun glfwSetErrorCallback(GLFWerrorfun callback);
}
enum { GLFW_SAMPLES = 0x0002100D, GLFW_KEY_ESCAPE = 256, GLFW_PRESS = 1 };

// ---------------------------------------------------------------------------
// 输入状态（给 mjui 面板用）
// ---------------------------------------------------------------------------
struct InputState {
  double x = 0, y = 0;          // 光标（左上原点）
  int left = 0, right = 0, middle = 0;
  int press = 0, release = 0;   // 本帧按下/松开
  int button = 0;               // 1=左 2=右 3=中
  double sx = 0, sy = 0;        // 滚轮
  int key = 0, keypress = 0;
};
static InputState g_in;
static int g_width = 1280, g_height = 720;

static void cbCursor(GLFWwindow*, double x, double y) { g_in.x = x; g_in.y = y; }
static void cbButton(GLFWwindow*, int button, int action, int) {
  const int down = (action == 1);
  if (button == 0) { g_in.left = down; g_in.button = 1; }
  else if (button == 1) { g_in.right = down; g_in.button = 2; }
  else { g_in.middle = down; g_in.button = 3; }
  if (down) g_in.press = 1; else g_in.release = 1;
}
static void cbScroll(GLFWwindow*, double sx, double sy) { g_in.sx += sx; g_in.sy += sy; }
static void cbKey(GLFWwindow*, int key, int, int action, int) {
  if (action == 1) { g_in.key = key; g_in.keypress = 1; }
}

// ---------------------------------------------------------------------------
// 步态参数（改这里就是改步态）
// ---------------------------------------------------------------------------
static double kGaitFreq = 0.5;         // 步频 Hz（低频）
static double kSpeed = 0.05;           // 前进速度 m/s（低速）
constexpr double kRampTime = 2.0;      // 速度斜坡 s
static double kThighAmp = 0.30;     // 大腿摆幅 rad（输出侧）
static double kKneeBase = 0.15;     // 小腿基础角 rad
static double kKneeAmp = 0.22;      // 抬脚幅度 rad
static double kBaseHeight = 0.30;   // 机身目标高度 m
constexpr double kKp = 40.0;           // 电机位置增益
constexpr double kKd = 3.0;            // 电机阻尼
constexpr double kTauMax = 60.0;
static int g_run = 1;                  // 1=运行 0=暂停（面板按钮切换）

struct Motor {
  MotorCmd cmd;
  MotorData data;
  int joint;       // MuJoCo joint id
  int qadr, dadr;  // qpos / dof 地址
  double fwd;      // 大腿 +q 时脚往 x 正方向
  double up;       // 小腿 +q 时脚抬高
  double phase;
  bool is_thigh;
};

// 四元数 -> 旋转轴 + 转角
static void quatAxisAngle(const double* q, double* axis, double* angle) {
  const double n = std::sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  *angle = 2.0 * std::atan2(n, q[0]);
  for (int i = 0; i < 3; ++i) axis[i] = (n > 1e-9) ? q[1 + i] / n : 0.0;
}

int main(int argc, char** argv) {
  bool shot = false;
  double shot_time = 2.0;
  std::string path = SIM_MODEL_PATH;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--shot") == 0) shot = true;
    else if (std::strcmp(argv[i], "--t") == 0 && i + 1 < argc) shot_time = std::atof(argv[++i]);
    else if (argv[i][0] != '-') path = argv[i];
  }

  char err[1024] = "";
  mjModel* m = mj_loadXML(path.c_str(), nullptr, err, sizeof(err));
  if (!m) { std::printf("加载 MuJoCo 模型失败 %s: %s\n", path.c_str(), err); return 1; }
  mjData* d = mj_makeData(m);
  mj_resetData(m, d);
  d->qpos[2] = kBaseHeight;
  mj_forward(m, d);
  const int base_body = 1;

  // ---- 建立 "电机" 列表：每条腿的 thigh / calf 各一个 MotorCmd ------------
  std::vector<Motor> motors;
  auto addMotor = [&](int joint, int knee_body, double fwd, double up, double phase, bool thigh) {
    Motor mt{};
    mt.cmd.motorType = MotorType::A1;                          // 按 A1 配置（和真机一致）
    mt.cmd.mode = queryMotorMode(MotorType::A1, MotorMode::FOC);
    mt.cmd.id = static_cast<unsigned short>(motors.size());
    mt.cmd.hex_len = 0;
    mt.cmd.kp = kKp;
    mt.cmd.kd = kKd;
    mt.cmd.q = 0; mt.cmd.dq = 0; mt.cmd.tau = 0;
    mt.joint = joint;
    mt.qadr = m->jnt_qposadr[joint];
    mt.dadr = m->jnt_dofadr[joint];
    mt.fwd = fwd; mt.up = up; mt.phase = phase;
    mt.is_thigh = thigh;
    motors.push_back(mt);
    (void)knee_body;
  };

  for (int j = 0; j < m->njnt; ++j) {
    const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
    if (!jn || std::strstr(jn, "thigh") == nullptr) continue;
    std::string thigh_j = jn, knee_j = thigh_j;
    knee_j.replace(knee_j.find("thigh"), 5, "calf");
    const int kj = mj_name2id(m, mjOBJ_JOINT, knee_j.c_str());
    const int kb = mj_name2id(m, mjOBJ_BODY, knee_j.substr(0, knee_j.size() - 6).c_str());
    if (kj < 0 || kb < 0) continue;
    const int leg_index = static_cast<int>(motors.size() / 2);
    const double phase = (leg_index % 2) * M_PI;

    // 探测方向：大腿 +0.2 时脚 x 变化；小腿 +0.2 时脚 z 变化
    d->qpos[m->jnt_qposadr[j]] = 0.2; mj_forward(m, d); const double x1 = d->xpos[3 * kb];
    d->qpos[m->jnt_qposadr[j]] = -0.2; mj_forward(m, d); const double x2 = d->xpos[3 * kb];
    d->qpos[m->jnt_qposadr[j]] = 0.0;
    d->qpos[m->jnt_qposadr[kj]] = 0.2; mj_forward(m, d); const double z1 = d->xpos[3 * kb + 2];
    d->qpos[m->jnt_qposadr[kj]] = -0.2; mj_forward(m, d); const double z2 = d->xpos[3 * kb + 2];
    d->qpos[m->jnt_qposadr[kj]] = 0.0;
    mj_forward(m, d);

    const double fwd = (x1 >= x2) ? 1.0 : -1.0;
    const double up = (z1 >= z2) ? 1.0 : -1.0;
    addMotor(j, kb, fwd, up, phase, true);   // thigh
    addMotor(kj, kb, fwd, up, phase, false); // calf
  }
  std::printf("SDK 步态: %zu 个电机(A1), 步频 %.1f Hz\n", motors.size(), kGaitFreq);

  // ---- 开窗口 -----------------------------------------------------------
  glfwSetErrorCallback([](int code, const char* desc) { std::printf("GLFW 错误 %d: %s\n", code, desc); });
  if (!glfwInit()) { std::printf("GLFW 初始化失败\n"); return 1; }
  glfwWindowHint(GLFW_SAMPLES, 4);
  int W = 1280, H = 720;
  GLFWwindow* win = glfwCreateWindow(W, H, "Unitree SDK gait -> MuJoCo", nullptr, nullptr);
  if (!win) { std::printf("窗口创建失败\n"); return 1; }
  glfwMakeContextCurrent(win);
  glfwSwapInterval(1);

  mjvScene scn; mjv_defaultScene(&scn); mjv_makeScene(m, &scn, 8000);
  mjrContext con;
  mjr_defaultContext(&con);
  // mjui 需要一个离屏 buffer（aux 0），尺寸在 makeContext 之前指定
  mjr_makeContext(m, &con, mjFONTSCALE_150);
  mjr_addAux(0, 1920, 1080, 0, &con);   // mjui 用的离屏 buffer
  mjr_restoreBuffer(&con);
  mjvCamera cam; mjv_defaultCamera(&cam);
  cam.lookat[0] = 0; cam.lookat[1] = 0; cam.lookat[2] = 0.22;
  cam.distance = 1.5; cam.elevation = -12; cam.azimuth = 130;
  mjvOption opt; mjv_defaultOption(&opt);

  // ---- 左侧 mjui 控制面板 ------------------------------------------------
  static mjUI ui;
  ui.spacing = mjui_themeSpacing(0);
  ui.color = mjui_themeColor(0);
  ui.predicate = nullptr;
  ui.userdata = nullptr;
  ui.rectid = 1;
  ui.auxid = 0;
  ui.radiocol = 0;
  mjuiDef defs[] = {
      {mjITEM_SECTION, "Simulation", mjSECT_OPEN, nullptr, "", 0},
      {mjITEM_BUTTON, "Pause / Run", 2, nullptr, "", 0},
      {mjITEM_BUTTON, "Reset", 2, nullptr, "", 0},
      {mjITEM_SLIDERNUM, "Step freq [Hz]", 2, &kGaitFreq, "0.2 2.5", 0},
      {mjITEM_SLIDERNUM, "Speed [m/s]", 2, &kSpeed, "0 0.15", 0},
      {mjITEM_SLIDERNUM, "Thigh amp [rad]", 2, &kThighAmp, "0 0.6", 0},
      {mjITEM_SLIDERNUM, "Knee base [rad]", 2, &kKneeBase, "0 0.8", 0},
      {mjITEM_SLIDERNUM, "Knee amp [rad]", 2, &kKneeAmp, "0 0.5", 0},
      {mjITEM_SLIDERNUM, "Body height [m]", 2, &kBaseHeight, "0.15 0.5", 0},
      {mjITEM_END, "", 0, nullptr, "", 0},
  };
  mjui_add(&ui, defs);
  mjui_resize(&ui, &con);
  int panel_w = ui.width;

  glfwSetCursorPosCallback(win, cbCursor);
  glfwSetMouseButtonCallback(win, cbButton);
  glfwSetScrollCallback(win, cbScroll);
  glfwSetKeyCallback(win, cbKey);

  const double dt = m->opt.timestep;
  const int shot_steps = static_cast<int>(shot_time / dt);
  long long frame = 0;

  // ---- 主循环 -----------------------------------------------------------
  const int n_steps = shot ? shot_steps : 100000000;
  for (int i = 0; i < n_steps; ++i) {
    if (!shot && (glfwWindowShouldClose(win) || glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS))
      break;

    glfwGetFramebufferSize(win, &W, &H);
    if (panel_w <= 0) panel_w = 300;
    mjuiState st{};
    st.nrect = 2;
    st.rect[0] = {0, 0, W, H};
    st.rect[1] = {0, 0, panel_w, H};
    st.x = g_in.x;
    st.y = H - g_in.y;
    st.left = g_in.left; st.right = g_in.right; st.middle = g_in.middle;
    st.button = g_in.button;
    st.sx = g_in.sx; st.sy = g_in.sy;
    st.key = g_in.key;
    st.type = mjEVENT_NONE;
    if (g_in.press) st.type = mjEVENT_PRESS;
    else if (g_in.release) st.type = mjEVENT_RELEASE;
    else if (g_in.sx != 0 || g_in.sy != 0) st.type = mjEVENT_SCROLL;
    else if (g_in.keypress) st.type = mjEVENT_KEY;

    mjuiItem* hit = mjui_event(&ui, &st, &con);
    if (hit) {
      if (std::strcmp(hit->name, "Pause / Run") == 0) g_run = !g_run;
      if (std::strcmp(hit->name, "Reset") == 0) {
        mj_resetData(m, d);
        d->qpos[2] = kBaseHeight;
        mj_forward(m, d);
      }
    }
    g_in.press = g_in.release = g_in.keypress = 0;
    g_in.sx = g_in.sy = 0;
    mjui_update(-1, -1, &ui, &st, &con);

    const double t = d->time;

    // (1) 步态：写 MotorCmd（真机上这里就是发给电机的指令）
    const double ph0 = 2 * M_PI * kGaitFreq * t;
    for (Motor& mt : motors) {
      const double ph = ph0 + mt.phase;
      if (mt.is_thigh) {
        mt.cmd.q = static_cast<float>(kThighAmp * mt.fwd * std::sin(ph));
      } else {
        mt.cmd.q = static_cast<float>(kKneeBase + kKneeAmp * mt.up * std::max(0.0, std::cos(ph)));
      }
      mt.cmd.dq = 0;      // 不使用速度前馈
      mt.cmd.tau = 0;     // 不使用力矩前馈
    }

    // (2) 仿真后端代替 SerialPort：MotorCmd -> 关节力矩，并把状态写回 MotorData
    for (Motor& mt : motors) {
      const double q = d->qpos[mt.qadr];
      const double dq = d->qvel[mt.dadr];
      double tau = mt.cmd.kp * (mt.cmd.q - q) + mt.cmd.kd * (mt.cmd.dq - dq) + mt.cmd.tau;
      tau = std::max(-kTauMax, std::min(kTauMax, tau));
      d->qfrc_applied[mt.dadr] = tau;
      mt.data.q = static_cast<float>(q);      // 电机反馈（真机由电机回传）
      mt.data.dq = static_cast<float>(dq);
      mt.data.tau = static_cast<float>(tau);
      mt.data.correct = true;
    }

    // (3) 机身"虚拟吊架"，否则八腿开环会摔倒
    {
      const double* p = d->xpos + 3 * base_body;
      const double* v = d->cvel + 6 * base_body;  // [角速度; 线速度]
      const double kp_p = 3000.0, kd_p = 150.0, kp_r = 300.0, kd_r = 25.0;
      const double T = kRampTime;
      const double vt = kSpeed * std::min(1.0, t / T);
      const double x_des = (t < T) ? kSpeed * t * t / (2.0 * T) : kSpeed * (t - 0.5 * T);
      d->xfrc_applied[6 * base_body + 0] = kp_p * (x_des - p[0]) - kd_p * (v[3] - vt);
      d->xfrc_applied[6 * base_body + 1] = kp_p * (0.0 - p[1]) - kd_p * v[4];
      d->xfrc_applied[6 * base_body + 2] = kp_p * (kBaseHeight - p[2]) - kd_p * v[5];
      double axis[3], angle;
      quatAxisAngle(d->qpos + 3, axis, &angle);
      for (int k = 0; k < 3; ++k)
        d->xfrc_applied[6 * base_body + 3 + k] = -kp_r * angle * axis[k] - kd_r * v[k];
    }

    if (g_run) mj_step(m, d);
    ++frame;

    if (!shot) {
      mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
      glfwGetFramebufferSize(win, &W, &H);
      mjrRect vp = {0, 0, W, H};
      mjr_render(vp, &scn, &con);
      mjui_render(&ui, &st, &con);
      glfwSwapBuffers(win);
      glfwPollEvents();
      struct timespec ts = {0, static_cast<long>(dt * 1e9)};
      nanosleep(&ts, nullptr);
    }
  }

  if (shot) {
    mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
    glfwGetFramebufferSize(win, &W, &H);
    mjrRect vp = {0, 0, W, H};
    mjr_render(vp, &scn, &con);
    mjuiState st2{};
    st2.nrect = 2;
    st2.rect[0] = {0, 0, W, H};
    st2.rect[1] = {0, 0, ui.width > 0 ? ui.width : 300, H};
    mjui_render(&ui, &st2, &con);
    std::vector<unsigned char> rgb(static_cast<size_t>(W) * H * 3);
    mjr_readPixels(rgb.data(), nullptr, vp, &con);
    FILE* fp = std::fopen("out_gait_sim.ppm", "wb");
    if (fp) {
      std::fprintf(fp, "P6\n%d %d\n255\n", W, H);
      for (int y = H - 1; y >= 0; --y)
        std::fwrite(&rgb[static_cast<size_t>(y) * W * 3], 1, static_cast<size_t>(W) * 3, fp);
      std::fclose(fp);
      std::printf("已保存 out_gait_sim.ppm (t=%.2fs)\n", d->time);
    }
  }

  std::printf("结束: 仿真 %.2fs, %lld 帧, x=%.3f y=%.3f 高度=%.3f\n", d->time, frame,
              d->qpos[0], d->qpos[1], d->qpos[2]);
  mjr_freeContext(&con); mjv_freeScene(&scn);
  glfwDestroyWindow(win); glfwTerminate();
  mj_deleteData(d); mj_deleteModel(m);
  return 0;
}
