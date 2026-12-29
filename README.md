# MemTrace

**给大模型智能体（LLM Agent）用的、可以自己部署的记忆系统。**

核心差异两点：

1. **记忆全链路可溯源**——每条记忆都能追回来源对话和模型调用（版本链 + 决策节点编号 + 调用链回放）
2. **记忆可自我迭代**——反馈 + 策略注册表 + 评测关卡，形成进化闭环

> 当前版本：v0.1（开发完成，待发布），只做「写进去 / 取出来」的最小可用版本。

## 快速上手

### 1. 安装

需要 Python 3.12+。

```bash
git clone <repo-url>
cd memtraceai
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -e ".[server]"
```

### 2. 配置模型接口

全部走 OpenAI 兼容接口，用环境变量配置（也可以写进 `.env`）。最快的方式是复制模板再填自己的 Key：

```bash
cp .env.example .env
```

模板内容示例：

```bash
# 对话模型示例：Kimi Coding Plan
MEMTRACE_CHAT_BASE_URL=https://api.kimi.com/coding/v1
MEMTRACE_CHAT_API_KEY=你的Kimi_Key
MEMTRACE_CHAT_MODEL=kimi-for-coding

# 向量模型示例：硅基流动
MEMTRACE_EMBED_BASE_URL=https://api.siliconflow.cn/v1
MEMTRACE_EMBED_API_KEY=你的硅基流动_Key
MEMTRACE_EMBED_MODEL=BAAI/bge-m3

# 可选：SQLite 文件位置，默认值就是下面这个
MEMTRACE_DATABASE_PATH=./data/memtrace.db
```

对话和向量可分别配置，四个独立地址和 Key 的优先级更高；同一平台也可以只填 `MEMTRACE_BASE_URL`、`MEMTRACE_API_KEY` 和两个模型名。未配置时默认连接本机 Ollama（`http://localhost:11434/v1`，`qwen2.5:7b` + `bge-m3`）。项目根目录的 `.env` 已被 Git 忽略，不要提交密钥。

### 3. 用起来

SDK 方式：

```python
from memtraceai import MemoryClient

mem = MemoryClient()                       # 读环境变量里的配置
mem.add_turns(agent_id="demo", turns=[
    {"role": "user", "content": "我在北京做医疗软件"},
])
hits = mem.recall(agent_id="demo", query="这个人是做什么的？", top_k=5)
print(hits)
```

HTTP 方式：

```bash
uvicorn memtraceai.api:app --host 0.0.0.0 --port 8000

curl http://localhost:8000/health
```

## 开发

```bash
pip install -e ".[dev,server]"
pytest
mypy memtraceai
python -m memtraceai.eval.run  # 需要真实模型配置，使用独立临时数据库
```

## 验证结果

- 干净虚拟环境安装：通过；真实 SDK 写入 / 召回通过，`pip check` 无依赖问题。
- 自动化测试：44 项通过；mypy：13 个源码文件无错误。
- Kimi `kimi-k3.1-pro` 真实记忆抽取：通过；对话与向量分服务配置：通过。
- SDK 与 uvicorn 实际 HTTP 链路：通过（模型侧使用本地 OpenAI 协议桩，不作为模型效果分数）。
- 性能：本机 10,000 条、1024 维向量，进程内索引预热后的召回 P50 为 33.96ms，不含模型网络耗时。
- 中文 recall@5：三次真实评测均为 **95.83%（23/24）**；当前配置为 Kimi `kimi-k3.1-pro` + 硅基流动 `BAAI/bge-m3`，不同轮次的漏检用例会变化。
- 无答案问题：3 条均返回了旧记忆，低相关拒答率为 0%；v0.1 不做自动拒答，调用方需要自行判断结果是否可用。
