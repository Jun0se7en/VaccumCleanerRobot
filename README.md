# **Chuyên đề nghiên cứu và ứng dụng về Công nghệ tri thức - CS2307.CH190**
## **Giới thiệu môn học**
### **Tên môn học:** Chuyên đề nghiên cứu và ứng dụng về Công nghệ tri thức
### **Niên khoá:** 2025-2026
### **Giảng viên hướng dẫn:** TS. Huỳnh Thị Thanh Thương - <a href="thuonghtt@uit.edu.vn">thuonghtt@uit.edu.vn</a>
## **Thành viên nhóm**
<table>
  <tr>
    <th align="left"> Họ và tên </th>
    <th align="left"> MSHV </th>
    <th align="left"> Email </th>
  </tr>
  <tr>
    <th align="left"> Đỗ Minh Khôi </th>
    <th align="left"> 240101051 </th>
    <th align="left"> <a href="khoidm.19@grad.uit.edu.vn" >khoidm.19@grad.uit.edu.vn</a> </th>
  </tr>
  <tr>
    <th align="left"> Hoàng Công Danh </th>
    <th align="left"> 240101039 </th>
    <th align="left"> <a href="danhhc.19@grad.uit.edu.vn" >danhhc.19@grad.uit.edu.vn</a> </th>
  </tr>
  <tr>
    <th align="left"> Cao Quyết Chiến </th>
    <th align="left"> 240101005 </th>
    <th align="left"> <a href="chiencq.19@grad.uit.edu.vn" >chiencq.19@grad.uit.edu.vn</a> </th>
  </tr>
</table>

## **Final Project**

This project aims to develop a grid-world simulator and RL playground for training a vacuum-cleaner agent to navigate, avoid obstacles, and collect dust. It includes classic tabular baselines (Monte Carlo, Q-Learning) and a modern PPO implementation with GAE, clipping, entropy bonus, and checkpoint/resume. The environment is configurable (map size, start/goal, obstacles, dust) and supports real-time visualization via Pygame—plus hotkeys to inject new dust/obstacles while the agent runs. Reward shaping and compact observations are provided to stabilize learning, and scripts let you train or play a trained policy from the command line. This repo is ideal for experimenting with RL algorithms on a clear, interpretable task.

The robot first needs to head to the goal position and try to collect all the dust in the room and keep distance from obstacles and then head back to the start point.

## **1. Repository Layout**

```text
.
├─ models/ # Pretrained Checkpoints
├─ references/ # References
├─ scripts/
│ ├─ train.py # Train policy
│ └─ play.py # Play pretrained policy
├─ source/
│ ├─ env.py # Define Vaccum Robot Grid World
│ ├─ algorithm.py # PPO, Q-learning, MonteCarlo, DQN
│ ├─ config.py # Env, Rewards, PPO, DQN, Classical Algorithm configs
│ ├─ architecture.py # Define Deep Neural Architecture
│ ├─ rewards.py # Define reward utils functions 
│ └─ utils.py # Define utils funtions
├─ requirements.txt
└─ README.md 
```

## **2. Quick Start**
### **2.1. Clone Repository**
```code
git clone https://github.com/Jun0se7en/VaccumCleanerRobot.git
cd VaccumCleanerRobot
```
### **2.2. Install Dependencies**
```code
pip install -r requirements.txt
```
### **2.3. Run Demo Env**
```code
python ./scripts/demo.py
```
### **2.3. Train Policy**
```code
python ./scripts/train.py --algorithm PPO --save_dir ./models
```
### **2.4. Play Policy**
```code
python ./scripts/play.py --algorithm PPO
```

## **3. Demo**

<p align="center"> <img src="/demo/demo.gif" width="48%"/> </p>

## **4. References**
```text
https://github.com/FareedKhan-dev/all-rl-algorithms
https://arxiv.org/pdf/2208.08211
```
