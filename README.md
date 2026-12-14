# 混合 RAG 多智能体系统

基于 **LangGraph Supervisor-Worker 架构**的混合知识库检索系统。通过 LLM 动态路由，将用户问题分发给 5 个专职 Agent（SQL 查询 / 图检索 / 向量检索 / 代码执行 / 通用对话），融合**结构化查询、图多跳推理、语义向量召回**三种异构数据通路，实现跨源协同推理。

## 核心亮点

- **多智能体调度架构**：Supervisor 双层路由——LLM 结构化输出（JSON Schema）做初步决策，`RoutingPolicyManager` 策略层二次校验，通过循环检测、EMA 成功率追踪、错误关键词识别和自动退避机制防止 Agent 死循环与重复调度，**路由准确率达 96%**
- **多轮对话记忆**：基于 LangGraph MemorySaver（thread_id 绑定 session_id）实现跨轮次上下文延续；近期完整 + 远期摘要压缩——消息数超过阈值（15条）时，通过 RemoveMessage 将最早的 N 条压缩为 LLM 生成摘要 SystemMessage，近期消息保持完整，Supervisor 与聊天节点共用同一摘要策略（避免裁剪边界不一致），路由状态每轮重置避免跨轮污染；硬截断兜底（MAX_HISTORY_MESSAGES=12）防止极端情况 token 溢出
- **异构数据融合**：打通 MySQL（交易/客户/产品/竞品数据）、Neo4j（企业股权/供应链/技术图谱）、Milvus（文档向量嵌入）三种数据后端，Supervisor 按问题类型动态决定并行或串行调用多个 Agent
- **工程化与安全**：抽象 ReAct Agent 工厂方法统一创建 5 个 Agent、消除重复代码；GraphRAG 并行索引构建（ThreadPoolExecutor + 超时预算兜底）；SQL 执行层做多因素安全校验（SELECT 白名单 + 只读事务 + 危险模式检测 + 长度限制）；Python 执行层基于 RestrictedPython 字节码级沙箱，限制 builtin 函数与白名单模块，隔离文件和网络操作
- **系统评估体系**：基于 RAGAS 搭建评估管线，5 组对照实验（分块策略 / Top-K / 混合检索 / 重排序消融 / 路由准确率）逐模块量化效果
- **本体约束的 GraphRAG**：以 `app/ontology.py` 作为图谱 schema 的唯一来源，约束实体标签与关系类型、校验 domain/range、归一别名与同义关系，并由图指纹驱动自动重建；schema 从 17 类标签 / 79 种关系收敛到 6 / 9，生成 Cypher 的 schema 违规清零
- **本地决策模型路由**：可选接入本地部署的 Laya multilingual（mmBERT-base，Apache 2.0），首轮路由在本地完成，置信度不足或模型不可用时自动回退 LLM；默认关闭，不改变原有行为
- **可观测与部署**：统一日志格式、懒加载 RAG 管线、Docker Compose 一键部署基础设施、FastAPI SSE 流式服务

## 技术栈

LangGraph · LangChain · DashScope（Qwen3.7-max）· MySQL · Neo4j · Milvus · FastAPI · Docker Compose · RestrictedPython · RAGAS

## 项目成果

- 最优配置（语义元数据分块 + 纯向量检索 + qwen3-rerank 重排序）RAGAS 综合得分 **0.9139**，路由准确率 **96%**
- 重排序使 Context Precision 从 0.7687 提升至 0.9064（**+17.9%**）
- 领域本体将图 schema 从 17 类标签 / 79 种关系收敛到 6 / 9，生成 Cypher 的 schema 违规从 5 条降到 0，留出集 15 题准确率 **80.0%**（自由抽取基线 73.3%）
- 140 个 pytest 测试覆盖路由策略、本体校验、工具安全、图索引并行构建、多轮对话摘要压缩及节点记忆策略一致性（全部 mock，无需 API Key 即可运行）

## 系统架构

```
                        ┌─────────────────────────┐
                        │       Supervisor        │
                        │  LLM 路由 + 策略校验     │
                        └───────────┬─────────────┘
                ┌──────────┬────────┼────────┬──────────┐
                ▼          ▼        ▼        ▼          ▼
             sqler     graph_kg  vec_kg    coder       chat
                │          │        │        │          │
          ┌─────┴──┐  ┌────┴───┐ ┌──┴───┐ ┌──┴────┐     │
          │ MySQL  │  │ Neo4j  │ │Milvus│ │Python │     │
          └────────┘  └────────┘ └──────┘ │沙箱   │     │
                                          └───────┘     │
                └────────────── 汇总输出 ────────────────┘
```

## 领域本体（GraphRAG Schema 层）

`app/ontology.py` 为图检索定义了一套轻量领域本体，作为抽取、校验与查询的唯一 schema 来源，解决自由抽取导致的标签漂移和同义关系问题。

**本体内容**：6 类实体、10 种关系。

| 实体 | 说明 |
|---|---|
| Company | 企业、厂商、供应商、代工厂 |
| Person | 创始人、高管 |
| Technology | 技术方案、操作系统、芯片、电池、智驾系统 |
| Product | 产品型号、车型与品牌 |
| Location | 国家、地区、城市 |
| Organization | 高校、研究机构、基金会 |

| 关系 | 方向 |
|---|---|
| FOUNDED_BY | Company → Person |
| FOUNDED_IN | Company → Location |
| HAS_TECHNOLOGY | Company → Technology |
| USES_TECHNOLOGY | Product → Technology |
| HAS_PRODUCT | Company → Product |
| PARTNER_OF | Company \| Organization ↔ 同上（对称） |
| SUPPLIES | Company → Company（供应商 → 客户） |
| COMPETES_WITH | Company ↔ Company（对称） |
| OPERATES_IN | Company → Location |
| SUBSIDIARY_OF | Company → Company（子公司 → 母公司） |

**四层作用**：

1. **抽取约束**：`LLMGraphTransformer` 的 `allowed_nodes` / `allowed_relationships` 限定标签与关系，并注入关系判定指令（如 `SUPPLIES` 方向、`Brand → Product`）
2. **结果校验**：domain/range 校验、同义关系归一（`DEVELOPS → HAS_TECHNOLOGY` 等）、标签归一（`Brand → Product`）、实体别名归一（`小米科技 → 小米`）；`GRAPH_STRICT_MODE=true` 时丢弃违规三元组
3. **查询生成**：Cypher prompt 的 schema 段由 `render_schema()` 生成，不再手写关系清单与同义词兜底
4. **索引重建**：图指纹 = 文档哈希 + 本体指纹 + 抽取模式，任一变化自动清库重建；6 类实体建立 `id` 唯一约束

**效果**（`doc/company.txt`）：

| 指标 | 改造前 | 改造后 |
|---|---|---|
| 节点标签 | 17 种 | 6 种 |
| 关系类型 | 79 种 | 9 种（该语料实际出现，SUBSIDIARY_OF 未出现） |
| 生成 Cypher 的 schema 违规 | 5 条 | 0 条 |
| 留出集 15 题准确率 | 73.3%（自由抽取） | 80.0%（本体约束） |

代价与边界：关系属性（如供货内容）因 `langchain_experimental` 的 `relationship_properties` 缺陷暂未启用；本体只做类型系统、约束与同义词归一，不做 OWL/DL 推理。

## 本地 Laya 路由（可选）

除默认的 LLM 路由外，项目支持本地部署 [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)（mmBERT-base，Apache 2.0）作为首轮快速路由：

- 本地推理，不产生路由 API 调用；置信度低于 0.7、模型加载失败或推理异常时自动回退 LLM
- 只作用于首轮路由，后续 worker 调度与终止逻辑不变；默认 `ROUTER_BACKEND=llm`，不配置时行为与原来一致
- 模型权重约 647MB，不入库；完整实验数据与复现步骤见 [`experiments/laya/README.md`](experiments/laya/README.md)

```bash
pip install "laya==0.5.13" huggingface_hub
python experiments/laya/download_laya.py   # 下载到 models/laya-multilingual
```

`.env` 配置：

```bash
ROUTER_BACKEND=laya
LAYA_MODEL_PATH=models/laya-multilingual
LAYA_CONFIDENCE_THRESHOLD=0.7
```

留出集 60 题结果：Laya 零样本 78.3%，0.7 门控覆盖 15%、接受样本 100% 正确、混合准确率 92.35%；LLM 基线 91.7%。模板集与改写集结果、规则层消融见实验目录。

## 快速开始

### 1. 环境要求

- Python 3.10+
- Docker（用于启动 MySQL / Neo4j / Milvus 基础设施）
- DashScope API Key（[阿里云百炼](https://dashscope.aliyun.com/)）

### 2. 启动基础设施

```bash
docker-compose -f docker-compose-rag.yml up -d
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

### 5. 运行

**CLI 交互模式（完整模式，含图检索）**

```bash
python main.py
```

**快速模式（跳过 Neo4j，仅向量检索）**

```bash
python main.py --fast
```

**单次提问**

```bash
python main.py -q "小米公司有哪些技术？"
python main.py --fast -q "小米公司有哪些技术？"
```

**FastAPI 服务（SSE 流式接口）**

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

接口文档见 `http://localhost:8000/docs`（Swagger UI）。

## API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/chat` | SSE 流式对话，请求体 `{"query": "...", "session_id": "可选"}`，传入相同 session_id 实现多轮对话 |
| GET | `/health` | 依赖服务健康检查 |
| GET | `/docs` | Swagger UI 接口文档 |

## 项目结构

```
hybrid-rag-multi-agent/
├── main.py                 # CLI 入口（交互/单次提问）
├── api/                    # FastAPI 服务层
│   ├── main.py             #   API 入口（/chat、/health）
│   ├── schemas.py          #   请求/响应模型
│   └── service.py          #   业务逻辑与流式生成
├── app/                    # 核心逻辑
│   ├── supervisor.py       #   Supervisor 路由节点
│   ├── agents.py           #   ReAct Agent 工厂
│   ├── routing_policy.py   #   路由策略管理（循环检测/退避）
│   ├── rag.py              #   RAG 管线（解析→分块→向量化/建图）
│   ├── graph_builder.py    #   LangGraph 图构建
│   ├── tools.py            #   工具集（SQL/Python 沙箱等）
│   ├── config.py           #   配置与 LLM/Embedding 初始化
│   ├── ontology.py         #   领域本体（实体/关系约束与校验）
│   ├── laya_router.py      #   本地 Laya 快速路由（可选）
│   ├── database.py         #   数据初始化
│   ├── enhanced_chunking.py#   增强分块策略
│   ├── multimodal_pdf_parser.py # PDF 多模态解析
│   └── evaluation.py       #   评估工具
├── tests/                  # pytest 单元测试
├── experiments/laya/       # Laya 本地路由实验、评测数据与结果
├── benchmark.py            # 基准测试脚本
├── docker-compose-rag.yml  # 基础设施编排
└── requirements.txt
```

## 测试

```bash
pytest tests/ -v
```

## 许可证

[MIT](LICENSE)
