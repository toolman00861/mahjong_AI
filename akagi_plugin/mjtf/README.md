# MJTF Transformer 插件（Akagi v3）

将本仓库的 40M `TileTransformer` 麻将 AI 接入 **Akagi v3** 实时对局 HUD。

## 架构

```text
雀魂客户端 ──▶ Akagi v3 (Windows, 抓包 + 协议转 mjai + HUD)
                  │  stdin / stdout (JSONL 批量事件)
                  ▼
           mjai_bot/mjtf/bot.py (纯 Python 标准库，免 uv sync)
                  │  HTTP POST http://127.0.0.1:18765/react
                  ▼
       mjtf/serve_akagi.py (Docker / WSL2: Linux x86_64 + Py3.11 + libriichi.so)
```

## 使用步骤

### 1. 准备主模型权重
从仓库 GitHub Releases（tag `1`）下载 `final_rl_it40.pth` 放入项目根目录的 `models/` 文件夹。

### 2. 启动推理服务（二选一）

**方式 A：Docker（推荐，Windows 免装 WSL/编译）**
先启动 Docker Desktop，然后在项目根目录运行：
```powershell
docker compose -f deploy/docker-compose.yml up -d --build
```
检查服务健康状态：
```powershell
Invoke-RestMethod http://127.0.0.1:18765/health
```

**方式 B：WSL2 / Linux**
在 Python 3.11 环境安装 `torch` 与 `numpy` 后运行：
```bash
PYTHONPATH=engine:mjtf python mjtf/serve_akagi.py --ckpt models/final_rl_it40.pth --cpu
```
> 暂无权重时可加 `--rule` 先用规则引擎联调通路。

### 3. 安装到 Akagi v3
1. 从 [Akagi Releases](https://github.com/shinkuan/Akagi/releases) 下载 `akagi-<version>-windows-x64.zip` 并解压。
2. 将本文件夹 `akagi_plugin/mjtf/` 整个复制到 Akagi 解压目录下的 `mjai_bot/mjtf/`。
3. 打开 Akagi → **Bots** 标签页 → 点击 **Refresh** → 在 4-player 槽位启用 **MJTF Transformer (40M)**。
4. 建议先在雀魂**友人场 / 人机对战**中验证 HUD 推荐与响应速度。
